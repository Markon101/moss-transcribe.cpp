#!/usr/bin/env python3
"""Download audio-only links and transcribe them with the Termux HTP runner."""
import argparse
import fcntl
from itertools import islice
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
import wave

from telemetry import describe
from termux_audio import ffmpeg_environment
from observatory import BatchObservatory, options, worker_options

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_RATE = 16000
DEFAULT_CHUNK_SECONDS = 60
DEFAULT_MAX_NEW = 640
ENCODER_TUNING = {
    'MTD_HTP_TILE': 'encoder_tile',
    'MTD_HTP_CONV_TILE': 'conv_tile',
    'MTD_HTP_FAST_GELU': 'encoder_fast_gelu',
}
OPTIMIZED_ENCODER_TUNING = {
    'MTD_HTP_TILE': '768',
    'MTD_HTP_CONV_TILE': '512',
    'MTD_HTP_FAST_GELU': '1',
}
DECODER_SWITCHES = {
    'MTD_HTP_PACKED_PROJECTIONS': 'packed_projections_requested',
    'MTD_HTP_HOST_ARGMAX': 'host_argmax_requested',
    'MTD_HTP_HOST_GATHER': 'host_gather_requested',
    'MTD_HTP_FUSED_SWIGLU': 'fused_swiglu_requested',
}


def read_urls():
    if sys.stdin.isatty():
        print('Paste one URL per line. Press Enter on a blank line to start.', file=sys.stderr)
    urls = []
    for line in sys.stdin:
        url = line.strip()
        if not url:
            break
        urls.append(url)
    return urls


def yt_dlp_json(url, log_path, options):
    command = ['yt-dlp', '--ignore-config', '--no-playlist', '--playlist-items', '1', '--no-progress',
               '--socket-timeout', '20', '--retries', '2', '--fragment-retries', '2',
               *options, '--', url]
    with log_path.open('w') as log:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=log, text=True, encoding='utf-8', check=True)
    return json.loads(result.stdout)


def save_title(folder, title):
    if not isinstance(title, str) or not title.strip():
        raise ValueError('YouTube did not provide a video title')
    title = title.strip()
    replace_text(folder / 'video-title.txt', title + '\n')
    return title


def download_audio(url, folder):
    data = yt_dlp_json(url, folder / 'download.log', [
        '--format', 'bestaudio', '--output', str(folder / 'source.%(ext)s'),
        '--print', 'after_move:{"path":%(filepath)j,"title":%(title)j}',
    ])
    if not isinstance(data, dict) or not isinstance(data.get('path'), str):
        raise ValueError('expected one audio file from the URL')
    source = Path(data['path']).resolve()
    if source.parent != folder or not source.is_file():
        raise ValueError('downloaded audio is missing from the output folder')
    if isinstance(data.get('title'), str) and data['title'].strip():
        save_title(folder, data['title'])
    return source


def convert_audio(source, folder, input_options=()):
    wav = folder / 'audio.wav'
    temporary = wav.with_suffix('.partial.wav')
    command = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
               *input_options, '-i', str(source), '-map', '0:a:0', '-vn',
               '-ac', '1', '-ar', str(SAMPLE_RATE), '-c:a', 'pcm_s16le', str(temporary)]
    with (folder / 'ffmpeg.log').open('w') as log:
        subprocess.run(command, stdin=subprocess.DEVNULL, stderr=log,
                       env=ffmpeg_environment(), check=True)
    temporary.replace(wav)
    return wav


def chunks(wav, seconds):
    limit = seconds * SAMPLE_RATE
    with wave.open(str(wav), 'rb') as source:
        if source.getnframes() <= limit:
            yield wav, 0
            return
        params = source.getparams()
        for number, start in enumerate(range(0, source.getnframes(), limit), 1):
            name = wav.with_name(f'chunk-{number:03}.wav')
            if not name.is_file():
                temporary = name.with_suffix('.partial.wav')
                source.setpos(start)
                with wave.open(str(temporary), 'wb') as target:
                    target.setparams(params)
                    target.writeframes(source.readframes(limit))
                temporary.replace(name)
            yield name, start / SAMPLE_RATE


def transcribe_chunks(wavs, command, env, completed, observatory=None):
    results = []
    for wav in wavs:
        result = wav.with_suffix('.json')
        try:
            rows = json.loads(result.read_text())
        except (FileNotFoundError, ValueError):
            rows = None
        if isinstance(rows, list):
            print(f'  Reusing {result.name}', file=sys.stderr, flush=True)
            results.append(rows)
        else:
            results.append(None)

    pending = [i for i, rows in enumerate(results) if rows is None]
    if not pending:
        return results
    first = wavs[pending[0]]
    temporary = first.with_suffix('.partial.json')
    log_path = first.with_suffix('.log')
    run_command = [*command, str(first)]
    if len(pending) == 2:
        run_command.extend(['--pair-with', str(wavs[pending[1]])])
    record = None
    if observatory:
        observatory.begin([wavs[index] for index in pending])
    with temporary.open('w') as output, log_path.open('a') as log:
        with subprocess.Popen(run_command, stdin=subprocess.DEVNULL,
                              stdout=output, stderr=subprocess.PIPE, text=True, env=env) as process:
            try:
                detail = ''
                for line in process.stderr:
                    if observatory and observatory.line(line):
                        continue
                    log.write(line)
                    log.flush()
                    if line.startswith('Run records: '):
                        record = Path(line.removeprefix('Run records: ').strip())
                    elif line.startswith(('Speed:', 'Device averages:', 'Device sample:',
                                          'NPU profile:', 'NPU profiled active clock:',
                                          'Observatory batch:', 'Observatory FastRPC:')):
                        if observatory:
                            observatory.display.clear()
                        print(line.rstrip(), file=sys.stderr, flush=True)
                    elif line.strip():
                        detail = line.strip()
                code = process.wait()
            except KeyboardInterrupt:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                    process.wait()
                raise
            finally:
                if observatory:
                    observatory.end(record)
    if code:
        raise ValueError(f'HTP exited with status {code}. {detail} Log: {log_path}')
    payload = json.loads(temporary.read_text())
    rows_by_clip = [payload] if len(pending) == 1 else payload
    if (not isinstance(rows_by_clip, list) or len(rows_by_clip) != len(pending)
            or not all(isinstance(rows, list) for rows in rows_by_clip)):
        raise ValueError(f'Invalid transcript for {first.name}')
    for index, rows in zip(pending, rows_by_clip):
        target = wavs[index].with_suffix('.json')
        if len(pending) == 1:
            temporary.replace(target)
        else:
            replace_text(target, json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
        results[index] = rows
    temporary.unlink(missing_ok=True)
    if record:
        try:
            status = json.loads((record / 'status.json').read_text())
            if status.get('audio_s', 0) > 0:
                completed.append(status)
        except (OSError, ValueError) as error:
            print(f'Run summary unavailable: {error}', file=sys.stderr)
    return results


def timestamp(seconds):
    whole, millis = divmod(round(seconds * 1000), 1000)
    minutes, seconds = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02}:{minutes:02}:{seconds:02}.{millis:03}'


def replace_text(path, text):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def plain_transcript(segments):
    return ''.join(f'{segment["text"]}\n' for segment in segments)


def write_transcripts(folder, segments):
    replace_text(folder / 'transcript.json', json.dumps(segments, ensure_ascii=False, indent=2) + '\n')
    text = [f'{timestamp(s["start"])} --> {timestamp(s["end"])} [{s["speaker"]}] {s["text"]}'
            for s in segments]
    replace_text(folder / 'transcript.txt', '\n'.join(text) + '\n')
    replace_text(folder / 'transcript.plain.txt', plain_transcript(segments))


def export_transcripts(folder, destination):
    title_path = folder / 'video-title.txt'
    if title_path.is_file():
        title = title_path.read_text(encoding='utf-8').strip()
    else:
        # Older batches saved the URL and audio but no video metadata.
        url = (folder / 'source-url.txt').read_text().strip()
        title = save_title(folder, yt_dlp_json(url, folder / 'title.log', [
            '--skip-download', '--print', '%(title)j',
        ]))

    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]', '_', title)
    return export_named_transcripts(folder, destination, ' '.join(stem.split()).strip(' .'))


def export_named_transcripts(folder, destination, stem):
    stem = stem.encode('utf-8', errors='replace')[:220].decode('utf-8', errors='ignore').rstrip(' .')
    stem = stem or 'Transcript'
    payloads = {suffix: (folder / f'transcript.{suffix}').read_bytes() for suffix in ('txt', 'json')}
    plain = folder / 'transcript.plain.txt'
    payloads['plain.txt'] = (plain.read_bytes() if plain.is_file()
                             else plain_transcript(json.loads(payloads['json'])).encode('utf-8'))
    destination.mkdir(parents=True, exist_ok=True)

    # Serialize name selection for concurrent batches from this checkout.
    lock_path = ROOT / '.cache/transcript-export.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        number = 1
        while True:
            name = stem if number == 1 else f'{stem} ({number})'
            paths = {suffix: destination / f'{name}.{suffix}' for suffix in payloads}
            if all(not path.is_symlink() and (not path.exists() or
                   (path.is_file() and path.stat().st_size == len(payloads[suffix]) and
                    path.read_bytes() == payloads[suffix]))
                   for suffix, path in paths.items()):
                break
            number += 1

        for suffix, path in paths.items():
            if path.exists():
                continue
            with tempfile.NamedTemporaryFile(dir=destination, prefix='.moss-', delete=False) as file:
                temporary = Path(file.name)
                try:
                    file.write(payloads[suffix])
                    file.close()
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
    return paths['txt']


def first_chunk_status(folder):
    logs = sorted(folder.glob('chunk-*.log'))
    if (folder / 'audio.log').is_file():
        logs.insert(0, folder / 'audio.log')
    if not logs:
        return None
    for line in reversed(logs[0].read_text().splitlines()):
        if line.startswith('Run records: '):
            status_path = Path(line.removeprefix('Run records: ')) / 'status.json'
            if status_path.is_file():
                return json.loads(status_path.read_text())
    return {}


def link_profile(folder, args):
    profile_path = folder / 'settings.json'
    model = str(args.model.resolve())
    encoder_flash = args.encoder_flash_attn
    if encoder_flash is None and 'MTD_ENCODER_FLASH_ATTN' in os.environ:
        encoder_flash = os.environ['MTD_ENCODER_FLASH_ATTN'] == '1'
    requested = {'chunk_seconds': args.chunk_seconds, 'max_new': args.max_new,
                 'no_flash_attn': args.no_flash_attn, 'encoder': args.encoder,
                 'encoder_flash': encoder_flash, 'batch_size': args.batch_size}
    requested_switches = {name: os.environ[name] == '1'
                          for name in DECODER_SWITCHES if name in os.environ}
    requested_tiles = {name: os.environ[name] or '0'
                       for name in ENCODER_TUNING if name in os.environ}
    optimized = False
    if profile_path.is_file():
        profile = json.loads(profile_path.read_text())
        has_settings = 'decoder_switches' in profile and ENCODER_TUNING.keys() <= profile.get('encoder_tuning', {}).keys()
        status = None if has_settings else first_chunk_status(folder)
    else:
        status = first_chunk_status(folder)
        profile = {'model': model, 'chunk_seconds': DEFAULT_CHUNK_SECONDS,
                   'max_new': DEFAULT_MAX_NEW, 'no_flash_attn': False}
        # Batches from the first release predate settings.json. Recover their
        # split size and inference settings from the files that already exist.
        first = folder / 'chunk-001.wav'
        if first.is_file():
            with wave.open(str(first), 'rb') as wav:
                profile['chunk_seconds'] = wav.getnframes() // wav.getframerate()
        if status is not None:
            profile['max_new'] = 512
            if status:
                command = status['command']
                profile['model'] = command[2]
                profile['max_new'] = int(command[command.index('--max-new') + 1])
                profile['no_flash_attn'] = not status.get('flash_requested', True)
                profile['encoder'] = status.get('encoder', 'cpu')
                profile['encoder_flash'] = status.get('encoder_flash_requested', False)
                profile['batch_size'] = 2 if '--pair-with' in command else 1
        else:
            optimized = args.optimized
            if optimized:
                profile.update(encoder='htp', encoder_flash=args.encoder != 'cpu')
            profile.update({key: value for key, value in requested.items() if value is not None})

    defaults = {name: (requested_switches.get(name, optimized) if status is None
                       else status.get(key, False))
                for name, key in DECODER_SWITCHES.items()}
    switches = profile.setdefault('decoder_switches', defaults)
    if any(switches[name] != value for name, value in requested_switches.items()):
        raise ValueError('Resume with the original decoder switches')
    encoder_defaults = OPTIMIZED_ENCODER_TUNING if optimized else {}
    tile_defaults = {name: (requested_tiles.get(name, encoder_defaults.get(name, '0')) if status is None
                            else status.get(key) or '0')
                     for name, key in ENCODER_TUNING.items()}
    tuning = profile.setdefault('encoder_tuning', {})
    for name, default in tile_defaults.items():
        tuning.setdefault(name, default)
    if any(tuning[name] != value for name, value in requested_tiles.items()):
        raise ValueError('Resume with the original encoder settings')
    profile.setdefault('encoder', 'cpu')
    profile.setdefault('encoder_flash', False)
    profile.setdefault('batch_size', 1)
    if profile['batch_size'] not in (1, 2):
        raise ValueError('Saved batch size must be 1 or 2')
    if profile['model'] != model or any(value is not None and profile[key] != value
                                          for key, value in requested.items()):
        raise ValueError('Resume with the original model, chunk length, token cap, attention settings and batch size')
    if profile['batch_size'] == 2 and profile['no_flash_attn']:
        raise ValueError('Two-chunk batching requires HTP decoder flash attention')
    replace_text(profile_path, json.dumps(profile, indent=2) + '\n')
    return profile


def transcribe_audio(folder, wav, command, profile, optimized, completed, observatory=None):
    command = [*command, '--max-new', str(profile['max_new']), '--encoder', profile['encoder']]
    if profile['encoder_flash']:
        command.append('--encoder-flash-attn')
    if not profile['no_flash_attn']:
        command.append('--flash-attn')
    env = os.environ.copy()
    if optimized:
        env.setdefault('MTD_MEL_THREADS', '4')
        env.setdefault('MTD_AUDIO_CACHE_DIR', str(ROOT / '.cache/audio-embeddings'))
    env.update({name: '1' if enabled else '0' for name, enabled in profile['decoder_switches'].items()})
    env.update(profile['encoder_tuning'])
    with wave.open(str(wav), 'rb') as audio:
        frames = audio.getnframes()
    if not frames:
        raise ValueError('The audio is empty')
    limit = profile['chunk_seconds'] * SAMPLE_RATE
    total = (frames + limit - 1) // limit
    progress = folder / 'progress.json'
    recorded = json.loads(progress.read_text())['completed'] if progress.is_file() else 0
    segments = []
    indexed = enumerate(chunks(wav, profile['chunk_seconds']), 1)
    while group := list(islice(indexed, profile['batch_size'])):
        wavs = [clip for _, (clip, _) in group]
        names = ', '.join(clip.name for clip in wavs)
        print(f'  Processing {names} on HTP', file=sys.stderr, flush=True)
        results = transcribe_chunks(wavs, command, env, completed, observatory)
        for (number, (clip, offset)), rows in zip(group, results):
            for segment in rows:
                item = dict(segment)
                item['start'] = round(item['start'] + offset, 3)
                item['end'] = round(item['end'] + offset, 3)
                if clip != wav:
                    # Speaker IDs are local to each independent transcription.
                    item['speaker'] = f'C{number:03}-{item["speaker"]}'
                    item['chunk'] = number
                item['id'] = f'seg_{len(segments) + 1:04}'
                segments.append(item)
            if number > recorded or number == total:
                write_transcripts(folder, segments)
                state = {'completed': number, 'total': total, 'complete': number == total}
                replace_text(progress, json.dumps(state, indent=2) + '\n')


def process_link(folder, command, args, completed, observatory=None):
    profile = link_profile(folder, args)
    wav = folder / 'audio.wav'
    if not wav.is_file():
        saved = [path for path in folder.glob('source.*')
                 if path.is_file() and path.name.count('.') == 1
                 and path.suffix not in ('.part', '.ytdl')]
        url = (folder / 'source-url.txt').read_text().strip()
        source = saved[0] if len(saved) == 1 else download_audio(url, folder)
        wav = convert_audio(source, folder)
    title = folder / 'video-title.txt'
    if observatory and title.is_file():
        observatory.label = title.read_text(encoding='utf-8').strip()
    transcribe_audio(folder, wav, command, profile, args.optimized, completed, observatory)
    transcript = folder / 'transcript.txt'
    if args.transcript_dir is not None:
        transcript = export_transcripts(folder, args.transcript_dir)
    print(transcript, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('urls', nargs='*', help='Read URL lines from stdin when omitted')
    parser.add_argument('--model', type=Path, default=ROOT / 'models/moss-transcribe-q8_0.gguf')
    parser.add_argument('--runtime', type=Path, default=ROOT / '.cache/npu-runtime')
    parser.add_argument('--build', type=Path, default=ROOT / 'build')
    parser.add_argument('--output-dir', type=Path, default=ROOT / '.cache/link-transcripts')
    parser.add_argument('--transcript-dir', type=Path, help='Export completed timed text, plain text and JSON by video title')
    parser.add_argument('--resume', type=Path, help='Resume an existing batch or link directory')
    parser.add_argument('--chunk-seconds', type=int, choices=range(1, 61), metavar='1..60')
    parser.add_argument('--batch-size', type=int, choices=(1, 2), help='Decode up to two independent chunks together')
    parser.add_argument('--max-new', type=int, choices=range(1, 8193), metavar='1..8192')
    parser.add_argument('--no-flash-attn', action='store_true', default=None, help='Use the F32-KV HTP decoder')
    parser.add_argument('--encoder', choices=['cpu', 'htp'], help='Whisper placement')
    parser.add_argument('--encoder-flash-attn', action='store_true', default=None,
                        help='Use fused Whisper attention')
    parser.add_argument('--optimized', action='store_true', help='Enable the optimized HTP profile for new links')
    parser.add_argument('--allow-background', action='store_true', help='Continue across Android scheduling groups')
    parser.add_argument('--ram-guard', action=argparse.BooleanOptionalAction, default=True,
                        help='Check available RAM at launch and during inference')
    options(parser)
    parser.add_argument('--min-available-mib', type=int)
    args = parser.parse_args()
    if args.resume:
        if args.urls:
            parser.error('Use --resume or supply URLs')
        batch = args.resume.resolve()
        folders = ([batch] if (batch / 'source-url.txt').is_file() else
                   sorted(path for path in batch.glob('link-*') if (path / 'source-url.txt').is_file()))
        if not folders:
            parser.error('No saved links found in the resume directory')
        urls = [(folder / 'source-url.txt').read_text().strip() for folder in folders]
    else:
        urls = args.urls or read_urls()
        if not urls:
            return 0
    for url in urls:
        try:
            parsed = urlsplit(url)
        except ValueError:
            parser.error(f'Invalid URL: {url}')
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or any(c.isspace() for c in url):
            parser.error(f'Expected an HTTP(S) URL: {url}')
    for program in ('yt-dlp', 'ffmpeg'):
        if shutil.which(program) is None:
            parser.error(f'{program} is required')
    if not args.model.is_file():
        parser.error('Pass --model with a local MOSS GGUF checkpoint')
    if not (args.build / 'moss-transcribe').is_file() or not (args.runtime / 'manifest.json').is_file():
        parser.error('Build the Termux HTP CLI and prepare its runtime first')

    if not args.resume:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        batch = Path(tempfile.mkdtemp(prefix='batch-', dir=output))
        folders = []
        for number, url in enumerate(urls, 1):
            folder = batch / f'link-{number:03}'
            folder.mkdir()
            (folder / 'source-url.txt').write_text(url + '\n')
            folders.append(folder)

    print(f'Batch output: {batch}', file=sys.stderr, flush=True)
    command = [sys.executable, str(ROOT / 'tools/termux/run.py'),
               '--model', str(args.model), '--runtime', str(args.runtime),
               '--build', str(args.build), '--device', 'htp', '--format', 'json']

    if args.allow_background:
        command.append('--allow-background')
    if not args.ram_guard:
        command.append('--no-ram-guard')
    command.extend(worker_options(args))
    if args.min_available_mib is not None:
        command.extend(['--min-available-mib', str(args.min_available_mib)])
    completed = []
    failed = False
    with BatchObservatory(args, args.transcript_dir or batch) as observatory:
        for number, folder in enumerate(folders, 1):
            observatory.label = f'Link {number}'
            print(f'Link {number}/{len(folders)}', file=sys.stderr, flush=True)
            try:
                with (folder / '.lock').open('a') as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as error:
                        raise ValueError('Another transcription is using this link directory') from error
                    process_link(folder, command, args, completed, observatory)
            except KeyboardInterrupt:
                print(f'Paused. Resume with --resume "{batch}"', file=sys.stderr)
                return 130
            except (OSError, ValueError, wave.Error, subprocess.CalledProcessError) as error:
                print(f'Link {number} paused: {error}. Resume with --resume "{folder}"',
                      file=sys.stderr)
                failed = True
    if completed:
        seconds = sum(s['audio_s'] for s in completed)
        wall = sum(s['wall_s'] for s in completed)
        print(f'Batch transcription: {seconds:.2f}s audio | {wall:.2f}s child wall | '
              f'RTF {wall/seconds:.3f} | {seconds/wall:.2f}x', file=sys.stderr)
        totals, counts, states = {}, {}, set()
        for status in completed:
            states.update(status['battery_states'])
            for key, mean in status['device_means'].items():
                count = status['device_samples'][key]
                counts[key] = counts.get(key, 0) + count
                totals[key] = totals.get(key, 0) + count * mean
        print('Batch device averages: ' + describe({k: v/counts[k] for k,v in totals.items()}, states),
              file=sys.stderr)
        profiles = [status.get('htp_profile', {}) for status in completed]
        batches = sum(profile.get('batches', 0) for profile in profiles)
        op_us = sum(profile.get('dsp_op_us', 0) for profile in profiles)
        if batches:
            print(f'Batch NPU profile: {batches} batches | {op_us/batches/1000:.2f} ms mean DSP '
                  f'op time/batch | {op_us/1e6:.2f}s summed DSP op time', file=sys.stderr)
        clock_us = sum(profile.get('clock_sample_us', 0) for profile in profiles)
        if clock_us:
            mhz_us = sum(profile.get('clock_sample_us', 0) * profile.get('active_clock_mhz', 0)
                         for profile in profiles)
            print(f'Batch NPU profiled active clock: {mhz_us/clock_us:.0f} MHz', file=sys.stderr)
    return int(failed)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
