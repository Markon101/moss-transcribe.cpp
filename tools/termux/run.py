#!/usr/bin/env python3
"""Run MOSS on Termux with foreground, memory and timeout guards."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import wave

ROOT = Path(__file__).resolve().parents[2]
MIB = 1024**2


def memory():
    wanted = {'MemAvailable', 'SwapFree'}
    return {key: int(value.split()[0]) / 1024
            for key, value in (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
            if key in wanted}


def foreground(pid='self'):
    try:
        return any(line.endswith(':/top-app')
                   for line in Path(f'/proc/{pid}/cgroup').read_text().splitlines())
    except OSError:
        return False


def child_status(pid):
    wanted = {'Cpus_allowed_list', 'VmRSS'}
    try:
        return {name: value.strip()
                for name, value in (line.split(':', 1) for line in Path(f'/proc/{pid}/status').read_text().splitlines())
                if name in wanted}
    except (OSError, ProcessLookupError):
        return {}


def runtime_environment(runtime):
    lib = runtime / 'lib'
    manifest_bytes = (runtime / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    for name, digest in manifest['files'].items():
        with (runtime / name).open('rb') as file:
            if hashlib.file_digest(file, 'sha256').hexdigest() != digest:
                raise SystemExit(f'Runtime checksum mismatch: {name}')
    env = os.environ.copy()
    env.pop('LD_PRELOAD', None)
    env.update(LD_LIBRARY_PATH=f'{lib}:/system/lib64:/vendor/lib64',
               ADSP_LIBRARY_PATH=str(lib),
               OCL_ICD_VENDORS='/vendor/lib64/libOpenCL.so',
               GGML_HEXAGON_HOSTBUF='0',
               MTD_AUDIO_CACHE_RUNTIME=hashlib.sha256(manifest_bytes).hexdigest())
    for name, value in {'MTD_THREADS': '4', 'GGML_HEXAGON_NHVX': '4',
                        'GGML_HEXAGON_OPPOLL': '1'}.items():
        env.setdefault(name, value)
    return env


def run(command, env, record, minimum, floor, timeout):
    signals = signal.SIGINT, signal.SIGTERM
    received_signal = None

    def remember(signum, _frame):
        nonlocal received_signal
        received_signal = signum

    previous = {signum: signal.signal(signum, remember) for signum in signals}
    start = time.monotonic()
    stop_reason = None
    proc = None
    try:
        with (record / 'memory.jsonl').open('w', buffering=1) as log:
            proc = subprocess.Popen(command, env=env, start_new_session=True)
            while proc.poll() is None:
                elapsed = time.monotonic() - start
                sample = memory()
                sample.update(child_status(proc.pid), elapsed_s=elapsed, foreground=foreground(proc.pid))
                if proc.poll() is not None:
                    break
                if not sample['foreground'] and 'VmRSS' not in sample:
                    # Android can clear the cgroup before waitpid sees the exit.
                    try:
                        proc.wait(timeout=0.1)
                    except subprocess.TimeoutExpired:
                        pass
                    else:
                        break
                log.write(json.dumps(sample) + '\n')
                if received_signal:
                    stop_reason = signal.Signals(received_signal).name
                elif elapsed >= timeout:
                    stop_reason = 'timeout'
                elif not sample['foreground']:
                    stop_reason = 'lost foreground'
                elif sample['MemAvailable'] < floor:
                    stop_reason = 'memory floor'
                if stop_reason:
                    print(f'Stopping MOSS: {stop_reason}', file=sys.stderr)
                    break
                time.sleep(min(0.5, timeout - elapsed))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            code = proc.wait()
            status = {'command': command, 'device': env['MTD_DEVICE'],
                      'encoder': env['MTD_HTP_ENCODER'],
                      'flash_requested': env.get('MTD_HTP_FLASH_ATTN') == '1',
                      'fused_swiglu_requested': env.get('MTD_HTP_FUSED_SWIGLU') == '1',
                      'host_gather_requested': env.get('MTD_HTP_HOST_GATHER') == '1',
                      'packed_projections_requested': env.get('MTD_HTP_PACKED_PROJECTIONS') == '1',
                      'host_argmax_requested': env.get('MTD_HTP_HOST_ARGMAX') == '1',
                      'encoder_flash_requested': env.get('MTD_ENCODER_FLASH_ATTN') == '1',
                      'child_exit': code,
                      'stop_reason': stop_reason, 'wall_s': time.monotonic() - start,
                      'admission_mib': minimum}
            (record / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    if received_signal:
        return 128 + received_signal
    if stop_reason == 'timeout':
        return 124
    if stop_reason:
        return 1
    return code if code >= 0 else 128 - code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audio', nargs='?', type=Path)
    parser.add_argument('--runtime', type=Path, default=ROOT / '.cache/npu-runtime')
    parser.add_argument('--build', type=Path, default=ROOT / 'build')
    parser.add_argument('--model', type=Path, default=ROOT / 'models/moss-transcribe-q8_0.gguf')
    parser.add_argument('--device', choices=['cpu', 'htp'], default='htp')
    parser.add_argument('--encoder', choices=['cpu', 'htp'], default='cpu', help='Whisper placement in HTP mode')
    parser.add_argument('--cpu', dest='device', action='store_const', const='cpu', help='Alias for --device cpu')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--check', action='store_true', help='Check runtime and resources without inference')
    parser.add_argument('--flash-attn', action='store_true', help='Use HTP flash attention with F16 KV')
    parser.add_argument('--encoder-flash-attn', action='store_true', help='Use fused Whisper attention')
    parser.add_argument('--max-new', type=int, default=256)
    parser.add_argument('--format', choices=['text', 'json', 'srt', 'ass'], default='text')
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--no-placement', action='store_true', help='Disable graph logging for timing comparisons')
    args = parser.parse_args()
    if args.flash_attn and args.device != 'htp':
        parser.error('--flash-attn requires the HTP device')
    if not 1 <= args.max_new <= 8192 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('Use --max-new 1..8192 and a positive finite --timeout')

    env = runtime_environment(args.runtime.resolve())
    env.update(MTD_DEVICE='cpu' if args.device == 'cpu' else 'HTP0',
               MTD_HTP_ENCODER=args.encoder)
    if args.flash_attn:
        env.update(MTD_HTP_FLASH_ATTN='1', MTD_FLASH_ATTN='1')
    if args.encoder_flash_attn:
        env['MTD_ENCODER_FLASH_ATTN'] = '1'
    if args.check:
        print(json.dumps({'runtime': 'hashes verified', 'model_exists': args.model.is_file(),
                          'foreground': foreground(), 'memory_mib': memory()}, indent=2))
        return 0
    if args.probe:
        command = [str((args.build / 'moss-npu-probe').resolve())]
        minimum, floor = 256, 128
    else:
        if not args.audio or not args.audio.is_file() or not args.model.is_file():
            parser.error('Supply a PCM WAV and an existing GGUF (--model)')
        try:
            with wave.open(str(args.audio)) as wav:
                duration = wav.getnframes() / wav.getframerate()
        except (OSError, wave.Error, EOFError):
            parser.error('Supply a readable PCM WAV')
        positions = math.ceil(duration * 12.5) + 101 + args.max_new + 16
        kv_mib = positions * 28 * 2 * 128 * 8 * 4 / MIB
        minimum = max(2560, args.model.stat().st_size / MIB + kv_mib + 1536)
        floor = 768
        command = [str((args.build / 'moss-transcribe').resolve()), 'transcribe',
                   str(args.model.resolve()), str(args.audio.resolve()),
                   '--max-new', str(args.max_new), '--format', args.format]
    if not foreground():
        raise SystemExit('Put Termux in the foreground before starting MOSS')
    available = memory()['MemAvailable']
    if available < minimum:
        raise SystemExit(f'Need {minimum:.0f} MiB available, have {available:.0f} MiB')

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    record = ROOT / '.cache' / 'runs' / stamp
    record.mkdir(parents=True)
    if args.no_placement:
        env.pop('MTD_PLACEMENT_TRACE', None)
    else:
        env['MTD_PLACEMENT_TRACE'] = str(record / 'placement.jsonl')
    print(f'Run records: {record}', file=sys.stderr)
    return run(command, env, record, minimum, floor, args.timeout)


if __name__ == '__main__':
    raise SystemExit(main())
