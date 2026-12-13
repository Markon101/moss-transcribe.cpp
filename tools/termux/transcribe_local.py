#!/usr/bin/env python3
"""Transcribe local recordings with the optimized Termux HTP profile."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import wave

from observatory import BatchObservatory, options, worker_options
from transcribe_links import (
    DEFAULT_MAX_NEW,
    ROOT,
    convert_audio,
    export_named_transcripts,
    ffmpeg_environment,
    link_profile,
    transcribe_audio,
)

DEFAULT_DIRECTORY = Path('/sdcard/STT')
DEFAULT_MODEL = ROOT.parent / 'models/moss-transcribe-q4_0.gguf'
if not DEFAULT_MODEL.is_file():
    DEFAULT_MODEL = ROOT / 'models/moss-transcribe-q4_0.gguf'
CACHE = ROOT / '.cache/local-transcripts'
LOCAL_INPUT = ('-protocol_whitelist', 'file')


def file_identity(path):
    info = path.stat()
    return str(path), info.st_size, info.st_mtime_ns, info.st_ctime_ns


def has_audio(source, env):
    result = subprocess.run(
        ['ffprobe', '-v', 'error', *LOCAL_INPUT, '-select_streams', 'a:0',
         '-show_entries', 'stream=index', '-of', 'csv=p=0', '-i', str(source)],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
    )
    return result.returncode == 0 and bool(result.stdout.strip())


def process_recording(source, command, args, model_identity, probe_env, observatory=None):
    identity = file_identity(source)
    key = json.dumps([identity, model_identity, args.batch_size, args.max_new])
    folder = CACHE / hashlib.sha256(key.encode('utf-8')).hexdigest()
    progress = folder / 'progress.json'
    complete = progress.is_file() and json.loads(progress.read_text())['complete']
    if not complete:
        if not folder.is_dir() and not has_audio(source, probe_env):
            return False
        print(f'Transcribing {source.name}', file=sys.stderr, flush=True)
        folder.mkdir(exist_ok=True)
        profile = link_profile(folder, args)
        wav = folder / 'audio.wav'
        if not wav.is_file():
            try:
                wav = convert_audio(source, folder, (*LOCAL_INPUT, '-xerror'))
            except subprocess.CalledProcessError as error:
                raise ValueError(f'FFmpeg could not decode the audio. Log {folder / "ffmpeg.log"}') from error
        if file_identity(source) != identity:
            raise ValueError('The recording changed during conversion. Rerun after it finishes writing.')
        if observatory:
            observatory.label = source.name
        transcribe_audio(folder, wav, command, profile, args.optimized, [], observatory)
    if file_identity(source) != identity:
        raise ValueError('The recording changed during transcription. Rerun after it finishes writing.')
    transcript = export_named_transcripts(folder, source.parent, source.name)
    for wav in folder.glob('*.wav'):
        wav.unlink()
    print(f'Cached {transcript}' if complete else str(transcript), flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(prog='local-transcribe', description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=DEFAULT_DIRECTORY,
                        help=f'Directory to scan (default: {DEFAULT_DIRECTORY})')
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL,
                        help='Local GGUF checkpoint (default: moss-transcribe-q4_0.gguf)')
    parser.add_argument('--batch-size', type=int, choices=(1, 2), default=2,
                        help='Chunks per decoder batch (default: 2)')
    parser.add_argument('--max-new', type=int, default=DEFAULT_MAX_NEW,
                        help=f'Token cap per chunk (default: {DEFAULT_MAX_NEW})')
    parser.add_argument('--allow-background', action=argparse.BooleanOptionalAction, default=True,
                        help='Continue across Android scheduling groups (default: enabled)')
    parser.add_argument('--ram-guard', action=argparse.BooleanOptionalAction, default=False,
                        help='Check available RAM at launch and during inference (default: disabled)')
    options(parser)
    parser.set_defaults(optimized=True, chunk_seconds=None, no_flash_attn=None,
                        encoder=None, encoder_flash_attn=None)
    args = parser.parse_args()
    if not 1 <= args.max_new <= 8192:
        parser.error('--max-new must be from 1 to 8192')

    if args.directory == DEFAULT_DIRECTORY:
        args.directory.mkdir(exist_ok=True)
    directory = args.directory.resolve()
    sources = sorted(path for path in directory.iterdir()
                     if path.is_file() and path.suffix.lower() not in {'.json', '.txt'})
    if not sources:
        print(f'No audio files found in {directory}')
        return 0
    for program in ('ffmpeg', 'ffprobe'):
        if not shutil.which(program):
            parser.error(f'{program} is required. Install the Termux ffmpeg package.')
    args.model = args.model.resolve()
    if not args.model.is_file():
        parser.error(f'Model not found at {args.model}. Pass --model with a local MOSS GGUF.')
    model_identity = file_identity(args.model)
    command = [sys.executable, str(ROOT / 'tools/termux/run.py'), '--model', str(args.model),
               '--device', 'htp', '--format', 'json', '--no-placement']
    command.extend(worker_options(args))
    if args.allow_background:
        command.append('--allow-background')
    if not args.ram_guard:
        command.append('--no-ram-guard')

    CACHE.mkdir(parents=True, exist_ok=True)
    probe_env = ffmpeg_environment()
    found = failed = False
    with (CACHE / '.lock').open('a') as lock, BatchObservatory(args, directory) as observatory:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another local-transcribe run is active')
        for source in sources:
            try:
                found |= process_recording(source, command, args, model_identity, probe_env, observatory)
            except (OSError, ValueError, wave.Error, EOFError) as error:
                print(f'{source.name}: {error}', file=sys.stderr, flush=True)
                failed = True
    if not found and not failed:
        print(f'No audio files found in {directory}')
    return int(failed)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('Paused. Rerun local-transcribe to resume.', file=sys.stderr)
        raise SystemExit(130)
    except OSError as error:
        print(f'local-transcribe: {error}', file=sys.stderr)
        raise SystemExit(1)
