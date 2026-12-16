"""Foreground Termux standalone stream control. Run from the repository root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import threading
import time
import wave


def pcm(path):
    with wave.open(str(path)) as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
            raise ValueError(f'{path}: expected mono PCM16 at 16 kHz')
        return wav.readframes(wav.getnframes())


def rss(path):
    return int(re.search(r'VmRSS:\s+(\d+)', (path / 'status').read_text())[1])


def sample(pid, start):
    worker = Path('/proc') / str(pid)
    masks = {t.name: sorted(os.sched_getaffinity(int(t.name)))
             for t in (worker / 'task').iterdir()}
    group = next(line for line in (worker / 'cgroup').read_text().splitlines()
                 if ':cpuset:' in line)
    temps = {}
    for zone in (1, 16, 60):
        sensor = Path(f'/sys/class/thermal/thermal_zone{zone}')
        try:
            temps[(sensor / 'type').read_text().strip()] = int((sensor / 'temp').read_text())
        except (OSError, ValueError):
            pass
    return dict(seconds=time.monotonic() - start, masks=masks, group=group,
                rss_kib=rss(worker) + rss(Path('/proc/self')), thermal_raw=temps)


def monitor(process, start, samples, path):
    with path.open('w') as output:
        while process.poll() is None:
            try:
                row = sample(process.pid, start)
            except (OSError, TypeError, StopIteration):
                if process.poll() is None:
                    print('Incomplete worker sample', flush=True)
                return
            samples.append(row)
            print(json.dumps(row), file=output, flush=True)
            time.sleep(.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('--threads', type=int, required=True, choices=(2, 4, 6))
    parser.add_argument('--pin', help='Comma-separated CPU IDs')
    parser.add_argument('--second', type=Path, help='Append another speaker after 500 ms')
    parser.add_argument('--long', action='store_true', help='Add three 44 s requests')
    args = parser.parse_args()
    allowed = os.sched_getaffinity(0)
    mask = set(map(int, args.pin.split(','))) if args.pin else allowed
    if not mask <= allowed or len(mask) < args.threads:
        parser.error(f'Insufficient allowed CPUs: {allowed}')
    if 'cpuset:/top-app\n' not in Path('/proc/self/cgroup').read_text():
        parser.error('Keep Termux in the foreground')
    short = pcm('tests/fixtures/short.wav')
    clip = short + bytes(16000) + pcm(args.second) if args.second else short
    requests = [('first', short), ('trial1', clip), ('trial2', clip)]
    if args.long:
        requests.extend((f'long{i}', pcm('tests/fixtures/long.wav')) for i in range(3))
    Path('.cache').mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='cpu-run-', dir='.cache'))
    print(out, flush=True)
    build = args.build.resolve()
    cache = (build / 'CMakeCache.txt').read_text()
    if 'MT_GGML_RUNTIME_DIR:PATH=\n' not in cache:
        parser.error('Expected standalone build')
    env = {k: v for k, v in os.environ.items() if not k.startswith('MTD_')}
    env.update(MTD_DEVICE='cpu', MTD_THREADS=str(args.threads), MTD_MEL_THREADS='1',
               MTD_TIMING='1', LD_LIBRARY_PATH=str(build / 'third_party/ggml/src'))
    command = [str(build / 'moss-transcribe'), 'stream', str(args.model), '--max-new', '384']
    summary = dict(command=command, threads=args.threads, expected=sorted(mask),
                   native=re.search(r'GGML_NATIVE:BOOL=(\w+)', cache)[1], results=[])
    samples = []
    log = out / 'worker.log'
    start = time.monotonic()
    with log.open('w') as stderr, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, env=env,
            preexec_fn=(lambda: os.sched_setaffinity(0, mask)) if args.pin else None) as p:
        watcher = threading.Thread(target=monitor, args=(p, start, samples, out / 'samples.jsonl'))
        watcher.start()
        try:
            if not json.loads(p.stdout.readline()).get('ready'):
                raise RuntimeError('Worker failed to load')
            summary['ready_s'] = time.monotonic() - start
            for name, audio in requests:
                frame = struct.pack('<I', len(audio) // 2) + audio
                before = time.monotonic()
                p.stdin.write(frame)
                p.stdin.flush()
                line = p.stdout.readline()
                elapsed = time.monotonic() - before
                (out / f'{name}.json').write_bytes(line)
                if not json.loads(line)['segments']:
                    raise RuntimeError('Empty result')
                row = dict(name=name, wall_s=elapsed, rtf=elapsed * 32000 / len(audio),
                           pcm_sha256=hashlib.sha256(audio).hexdigest(),
                           output_sha256=hashlib.sha256(line).hexdigest())
                summary['results'].append(row)
                print(name, round(elapsed, 3), round(row['rtf'], 3), flush=True)
        finally:
            p.stdin.close()
            p.wait()
            watcher.join()
    logs = log.read_text()
    if (p.returncode or 'backend: CPU' not in logs or f'CPU threads: {args.threads}\n' not in logs
            or re.findall(r'htp_ops=(\d+)', logs) != ['0'] * len(requests)):
        raise RuntimeError(f'Check CPU placement in {log}')
    summary['load_ms'] = float(re.search(r'time live model and backend: ([\d.]+)', logs)[1])
    summary['peak_kib'] = max(s['rss_kib'] for s in samples)
    summary['controlled'] = (max(len(s['masks']) for s in samples) >= args.threads
                             and all(s['group'].endswith(':/top-app') and s['masks']
                                     and all(m == sorted(mask) for m in s['masks'].values())
                                     for s in samples)
                             and time.monotonic() - start - samples[-1]['seconds'] < 1)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if not summary['controlled']:
        raise SystemExit('Exclude run: check worker affinity and foreground samples')


if __name__ == '__main__':
    main()
