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
import shutil
import subprocess
import sys
import time
import wave
from contextlib import nullcontext

from telemetry import DeviceMonitor, describe
from observatory import (ARTIFACTS, EVENT_PREFIX, Display, SessionLog, display_enabled, event,
                         new_folder, options, sampled_event)
from observatory_profiles import fastrpc_profile, hexagon_profile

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


def run(command, env, record, minimum, floor, timeout, duration,
        allow_background, args):
    signals = signal.SIGINT, signal.SIGTERM
    received_signal = None

    def remember(signum, _frame):
        nonlocal received_signal
        received_signal = signum

    previous = {signum: signal.signal(signum, remember) for signum in signals}
    stop_reason = None
    monitor = DeviceMonitor() if args.telemetry != 'off' else None
    display = Display(display_enabled(args))
    observing = args.telemetry != 'off' or args.htp_profile or args.htp_mappings or args.fastrpc_profile
    folder = new_folder(args.telemetry_dir) if args.telemetry_dir else record
    session = SessionLog(folder, 'batch') if observing else None
    next_sample = 0
    previous_sample = None
    proc = None
    if args.htp_profile:
        env['GGML_HEXAGON_PROFILE'] = str(args.htp_profile)
    if args.htp_mappings and env.get('GGML_HEXAGON_VERBOSE', '0') in ('', '0'):
        env['GGML_HEXAGON_VERBOSE'] = '1'
    if args.fastrpc_profile:
        env.update(FASTRPC_PERF_KERNEL='1', FASTRPC_PERF_ADSP='1',
                   FASTRPC_PERF_FREQ=str(args.fastrpc_freq))
    htp_profile = env.get('GGML_HEXAGON_PROFILE', '0') not in ('', '0')
    rpc_profile = any(env.get(key, '0') not in ('', '0')
                      for key in ('FASTRPC_PERF_KERNEL', 'FASTRPC_PERF_ADSP'))
    if session is None and (htp_profile or rpc_profile):
        session = SessionLog(folder, 'batch')
    capture_htp = htp_profile or args.htp_mappings
    profile_path = record / ('htp-profile.log' if capture_htp else 'engine.log')
    profile_output = nullcontext()
    if capture_htp or rpc_profile:
        try:
            profile_output = profile_path.open('w')
        except OSError as error:
            print(f'Observatory diagnostic log unavailable: {error}', file=sys.stderr)

    def observe(row):
        session.write(row)
        display.update(row)
        if args.telemetry_feed and row['event'] in ('inventory', 'sample'):
            print(EVENT_PREFIX + json.dumps(row, ensure_ascii=False), file=sys.stderr, flush=True)

    def capture_hardware(pid, host, elapsed, phase):
        nonlocal previous_sample
        sample_started = time.perf_counter()
        hardware = monitor.sample(pid, host)
        previous_sample = sampled_event(
            hardware, elapsed, args.telemetry_interval, previous_sample,
            (time.perf_counter() - sample_started) * 1000, phase=phase,
            foreground=host.get('foreground'), allowed_cpus=host.get('Cpus_allowed_list'),
        )
        observe(previous_sample)
        return hardware

    if monitor:
        observe(event('inventory', **monitor.inventory()))
        observe(event('kernel_start', cooling=monitor.kernel_history()))
    start = time.monotonic()
    try:
        with (record / 'memory.jsonl').open('w', buffering=1) as log, profile_output as profile:
            proc = subprocess.Popen(command, env=env, stderr=profile, start_new_session=True)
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
                if monitor and elapsed >= next_sample:
                    sample.update(capture_hardware(proc.pid, sample, elapsed, 'inference'))
                    next_sample = elapsed + args.telemetry_interval
                log.write(json.dumps(sample) + '\n')
                if received_signal:
                    stop_reason = signal.Signals(received_signal).name
                elif elapsed >= timeout:
                    stop_reason = 'timeout'
                elif not allow_background and not sample['foreground']:
                    stop_reason = 'lost foreground'
                elif floor is not None and sample['MemAvailable'] < floor:
                    stop_reason = 'memory floor'
                if stop_reason:
                    print(f'Stopping MOSS: {stop_reason}', file=sys.stderr)
                    break
                # Wake on exit without rounding each batch up to a watchdog tick.
                try:
                    proc.wait(timeout=min(0.5, timeout - elapsed))
                except subprocess.TimeoutExpired:
                    pass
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
                      'runtime_manifest_sha256': env.get('MTD_AUDIO_CACHE_RUNTIME'),
                      'runtime_dir': str(args.runtime.resolve()),
                      'encoder': env['MTD_HTP_ENCODER'],
                      'flash_requested': env.get('MTD_HTP_FLASH_ATTN') == '1',
                      'fused_swiglu_requested': env.get('MTD_HTP_FUSED_SWIGLU') == '1',
                      'host_gather_requested': env.get('MTD_HTP_HOST_GATHER') == '1',
                      'packed_projections_requested': env.get('MTD_HTP_PACKED_PROJECTIONS') == '1',
                      'host_argmax_requested': env.get('MTD_HTP_HOST_ARGMAX') == '1',
                      'encoder_flash_requested': env.get('MTD_ENCODER_FLASH_ATTN') == '1',
                      'child_exit': code,
                      'stop_reason': stop_reason, 'wall_s': time.monotonic() - start,
                      'admission_mib': minimum,
                      'ram_guard': floor is not None}
            evidence = {}
            if monitor:
                if previous_sample is None or status['wall_s'] - previous_sample['elapsed_s'] >= 0.25:
                    capture_hardware(None, memory(), status['wall_s'], 'end')
                observe(event('kernel_end', cooling=monitor.kernel_history()))
            if capture_htp:
                try:
                    profile = hexagon_profile(record, profile_path, env.get('GGML_HEXAGON_PROFILE'))
                    evidence['ggml_htp'] = status['htp_profile'] = profile
                    if profile['batches']:
                        print(f"NPU profile: {profile['batches']} dispatches | "
                              f"{profile['dsp_op_us']/1e6:.2f}s summed DSP op time | "
                              f"{profile['execution_cycles']:,} summed cycles", file=sys.stderr)
                    if 'active_clock_mhz' in profile:
                        print(f"NPU profiled active clock: ~{profile['active_clock_mhz']:.0f} MHz",
                              file=sys.stderr)
                    print(f'HTP profile log: {profile_path}', file=sys.stderr)
                except OSError as error:
                    print(f'HTP profile processing unavailable: {error}', file=sys.stderr)
            if rpc_profile:
                try:
                    evidence['fastrpc'] = rpc = fastrpc_profile(record, proc.pid, profile_path, env)
                    print(f"Observatory FastRPC: {rpc['records']} structured records · {rpc['logcat']}",
                          file=sys.stderr)
                except OSError as error:
                    print(f'FastRPC profile processing unavailable: {error}', file=sys.stderr)
            if evidence:
                status['profile_evidence'] = evidence
            if code and (capture_htp or rpc_profile) and profile_path.is_file():
                print(f'Inference stderr: {profile_path}', file=sys.stderr)
            averages = monitor.summary() if monitor else {}
            status.update(device_samples={k: v[1] for k, v in monitor.totals.items()} if monitor else {},
                          device_means=averages, device_peaks=monitor.peaks if monitor else {},
                          battery_states=sorted(monitor.states) if monitor else [], allow_background=allow_background,
                          hvx_workers=env.get('GGML_HEXAGON_NHVX'), opbatch=env.get('GGML_HEXAGON_OPBATCH'),
                          htp_vmem_mib=env.get('GGML_HEXAGON_VMEM'),
                          cpu_threads=env.get('MTD_THREADS'), mel_threads=env.get('MTD_MEL_THREADS'),
                          encoder_tile=env.get('MTD_HTP_TILE'), conv_tile=env.get('MTD_HTP_CONV_TILE'),
                          encoder_fast_gelu=env.get('MTD_HTP_FAST_GELU'))
            if duration > 0 and code == 0 and not stop_reason:
                wall = status['wall_s']
                status.update(audio_s=duration, rtf=wall/duration, speed_x=duration/wall)
                print(f"Speed: {wall:.2f}s for {duration:.2f}s audio | RTF {wall/duration:.3f} | {duration/wall:.2f}x", file=sys.stderr)
            if monitor:
                print('Device averages: ' + describe(averages, monitor.states), file=sys.stderr)
            (record / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
            if session:
                observe(event('batch_end', status=status))
                throughput, energy = session.headline()
                print(f'Observatory batch: {throughput} · {session.thermal_brief()} · {energy}',
                      file=sys.stderr)
                if args.telemetry_dir:
                    for name in ARTIFACTS:
                        if (record / name).is_file():
                            try:
                                shutil.copyfile(record / name, folder / name)
                            except OSError as error:
                                print(f'Observatory profile export unavailable: {error}', file=sys.stderr)
        if monitor:
            monitor.close()
        if session:
            session.finish()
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
    parser.add_argument('--pair-with', type=Path, help='Share HTP decoder projections with a second WAV')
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
    parser.add_argument('--allow-background', action='store_true', help='Continue across Android scheduling groups')
    options(parser, worker=True)
    parser.add_argument('--telemetry-check', action='store_true', help='Inspect sensors without loading a model')
    parser.add_argument('--min-available-mib', type=int, help='Override the estimated launch headroom')
    parser.add_argument('--ram-guard', action=argparse.BooleanOptionalAction, default=True,
                        help='Check available RAM at launch and during inference')
    args = parser.parse_args()
    if args.min_available_mib is not None and args.min_available_mib < 1:
        parser.error('--min-available-mib must be positive')
    if args.flash_attn and args.device != 'htp':
        parser.error('--flash-attn requires the HTP device')
    if args.pair_with and (not args.audio or args.probe or args.check or
                           not args.flash_attn or args.format != 'json'):
        parser.error('--pair-with requires two WAVs, --flash-attn and --format json')
    if not 1 <= args.max_new <= 8192 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('Use --max-new 1..8192 and a positive finite --timeout')

    if args.telemetry_check:
        monitor = DeviceMonitor(battery_ipc=False)
        print(json.dumps(monitor.inventory() | {'sample': monitor.sample(os.getpid(), memory()),
                                                'kernel_history': monitor.kernel_history()}, indent=2))
        return 0

    env = runtime_environment(args.runtime.resolve())
    env.update(MTD_DEVICE='cpu' if args.device == 'cpu' else 'HTP0',
               MTD_HTP_ENCODER=args.encoder, MTD_NO_CLI_SPEED='1')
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
        durations = []
        try:
            for path in ([args.audio, args.pair_with] if args.pair_with else [args.audio]):
                with wave.open(str(path)) as wav:
                    durations.append(wav.getnframes() / wav.getframerate())
        except (OSError, wave.Error, EOFError):
            parser.error('Supply readable PCM WAVs')
        duration = sum(durations)
        positions = sum(math.ceil(seconds * 12.5) + 101 + args.max_new + 16
                        for seconds in durations)
        kv_bytes = 2 if args.device == 'htp' and env.get('MTD_HTP_FLASH_ATTN') == '1' else 4
        kv_mib = positions * 28 * 2 * 128 * 8 * kv_bytes / MIB
        minimum = max(2560, args.model.stat().st_size / MIB + kv_mib + 1536)
        floor = 768
        command = [str((args.build / 'moss-transcribe').resolve()), 'transcribe',
                   str(args.model.resolve()), str(args.audio.resolve()),
                   '--max-new', str(args.max_new), '--format', args.format]
        if args.pair_with:
            command.extend(['--pair-with', str(args.pair_with.resolve())])
    if not args.allow_background and not foreground():
        raise SystemExit('Put Termux in the foreground before starting MOSS')
    if args.ram_guard:
        if args.min_available_mib is not None:
            minimum = max(floor, args.min_available_mib)
        available = memory()['MemAvailable']
        if available < minimum:
            raise SystemExit(f'Need {minimum:.0f} MiB available, have {available:.0f} MiB')
    else:
        minimum = floor = None

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    record = ROOT / '.cache' / 'runs' / stamp
    record.mkdir(parents=True)
    if args.no_placement:
        env.pop('MTD_PLACEMENT_TRACE', None)
    else:
        env['MTD_PLACEMENT_TRACE'] = str(record / 'placement.jsonl')
    print(f'Run records: {record}', file=sys.stderr)
    return run(command, env, record, minimum, floor, args.timeout,
               0 if args.probe else duration, args.allow_background, args)


if __name__ == '__main__':
    raise SystemExit(main())
