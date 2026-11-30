#!/usr/bin/env python3
"""Download audio-only links and transcribe them with the Termux HTP runner."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
import wave

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_RATE = 16000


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


def download_audio(url, folder):
    command = ['yt-dlp', '--ignore-config', '--no-playlist', '--playlist-items', '1', '--no-progress',
               '--socket-timeout', '20', '--retries', '2', '--fragment-retries', '2',
               '--format', 'bestaudio', '--output', str(folder / 'source.%(ext)s'),
               '--print', 'after_move:filepath', '--', url]
    with (folder / 'download.log').open('w') as log:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=log, text=True, check=True)
    files = result.stdout.splitlines()
    if len(files) != 1:
        raise ValueError('expected one audio file from the URL')
    source = Path(files[0]).resolve()
    if source.parent != folder or not source.is_file():
        raise ValueError('downloaded audio is missing from the output folder')
    return source


def convert_audio(source, folder):
    wav = folder / 'audio.wav'
    env = os.environ.copy()
    prefix = env.get('PREFIX')
    if env.get('TERMUX_VERSION') and prefix:
        libc = Path(prefix) / 'lib' / 'libc++_shared.so'
        if libc.is_file():
            preload = env.get('LD_PRELOAD')
            env['LD_PRELOAD'] = f'{libc}:{preload}' if preload else str(libc)
    command = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-n',
               '-i', str(source), '-map', '0:a:0', '-vn', '-ac', '1', '-ar', str(SAMPLE_RATE),
               '-c:a', 'pcm_s16le', str(wav)]
    with (folder / 'ffmpeg.log').open('w') as log:
        subprocess.run(command, stdin=subprocess.DEVNULL, stderr=log, env=env, check=True)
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
            with wave.open(str(name), 'wb') as target:
                target.setparams(params)
                target.writeframes(source.readframes(limit))
            yield name, start / SAMPLE_RATE


def transcribe_chunk(wav, command):
    result = wav.with_suffix('.json')
    with result.open('w') as output, wav.with_suffix('.log').open('w') as log:
        with subprocess.Popen([*command, str(wav)], stdin=subprocess.DEVNULL,
                              stdout=output, stderr=log) as process:
            try:
                code = process.wait()
            except KeyboardInterrupt:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                    process.wait()
                raise
        if code:
            raise ValueError(f'HTP exited with status {code}. See {wav.with_suffix(".log")}')
    return json.loads(result.read_text())


def timestamp(seconds):
    whole, millis = divmod(round(seconds * 1000), 1000)
    minutes, seconds = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02}:{minutes:02}:{seconds:02}.{millis:03}'


def process_link(url, folder, command, seconds):
    (folder / 'source-url.txt').write_text(url + '\n')
    wav = convert_audio(download_audio(url, folder), folder)
    segments = []
    for number, (clip, offset) in enumerate(chunks(wav, seconds), 1):
        print(f'  Transcribing {clip.name} on HTP', file=sys.stderr, flush=True)
        for segment in transcribe_chunk(clip, command):
            item = dict(segment)
            item['start'] = round(item['start'] + offset, 3)
            item['end'] = round(item['end'] + offset, 3)
            if clip != wav:
                # Speaker IDs are local to each independent transcription.
                item['speaker'] = f'C{number:03}-{item["speaker"]}'
                item['chunk'] = number
            item['id'] = f'seg_{len(segments) + 1:04}'
            segments.append(item)
    (folder / 'transcript.json').write_text(json.dumps(segments, ensure_ascii=False, indent=2) + '\n')
    text = [f'{timestamp(s["start"])} --> {timestamp(s["end"])} [{s["speaker"]}] {s["text"]}'
            for s in segments]
    (folder / 'transcript.txt').write_text('\n'.join(text) + '\n')
    print(folder / 'transcript.txt', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('urls', nargs='*', help='Read URL lines from stdin when omitted')
    parser.add_argument('--model', type=Path, default=ROOT / 'models/moss-transcribe-q8_0.gguf')
    parser.add_argument('--runtime', type=Path, default=ROOT / '.cache/npu-runtime')
    parser.add_argument('--build', type=Path, default=ROOT / 'build')
    parser.add_argument('--output-dir', type=Path, default=ROOT / '.cache/link-transcripts')
    parser.add_argument('--chunk-seconds', type=int, default=50, choices=range(1, 61), metavar='1..60')
    parser.add_argument('--max-new', type=int, default=512, choices=range(1, 8193), metavar='1..8192')
    parser.add_argument('--no-flash-attn', action='store_true', help='Use the F32-KV HTP decoder')
    args = parser.parse_args()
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

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix='batch-', dir=output))
    print(f'Batch output: {batch}', file=sys.stderr, flush=True)
    command = [sys.executable, str(ROOT / 'tools/termux/run.py'),
               '--model', str(args.model), '--runtime', str(args.runtime),
               '--build', str(args.build), '--device', 'htp', '--format', 'json',
               '--max-new', str(args.max_new)]
    if not args.no_flash_attn:
        command.append('--flash-attn')

    failed = False
    for number, url in enumerate(urls, 1):
        folder = batch / f'link-{number:03}'
        folder.mkdir()
        print(f'Link {number}/{len(urls)}', file=sys.stderr, flush=True)
        try:
            process_link(url, folder, command, args.chunk_seconds)
        except (OSError, ValueError, wave.Error, subprocess.CalledProcessError) as error:
            print(f'Link {number} failed: {error}. Logs: {folder}', file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
