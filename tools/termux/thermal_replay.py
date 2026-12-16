"""Back-to-back, fixed-content S25 thermal replay with one resident worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import select
import struct
import subprocess
import tempfile
import time

from benchmark_cpu import pcm
from run import ROOT, DeviceMonitor, child_status, foreground, memory
from transcribe_live import worker_environment


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device', choices=['cpu', 'htp'])
    parser.add_argument('build', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('--seconds', type=int, default=600)
    parser.add_argument('--cooldown', action='store_true',
                        help='Log idle recovery for 1–4 minutes after successful replay')
    args = parser.parse_args()
    build = args.build.resolve()
    args.runtime = ROOT / '.cache/npu-runtime'
    args.profile_stages = True
    args.ephemeral = True
    htp = args.device == 'htp'
    if args.seconds < 1 or not foreground():
        parser.error('Use a positive duration in foreground Termux')
    expected = str(args.runtime) if htp else ''
    if f'MT_GGML_RUNTIME_DIR:PATH={expected}\n' not in (build / 'CMakeCache.txt').read_text():
        parser.error('Wrong build for requested device')
    for key in list(os.environ):
        if key.startswith(('MTD_', 'GGML_HEXAGON_')):
            del os.environ[key]
    env = worker_environment(args) if htp else dict(
        os.environ, MTD_DEVICE='cpu', MTD_THREADS='6', MTD_MEL_THREADS='1',
        MTD_TIMING='1', LD_LIBRARY_PATH=str(build / 'third_party/ggml/src'))
    clip = ROOT / 'tests/fixtures/long.wav'
    audio = pcm(clip)
    frame = struct.pack('<I', len(audio) // 2) + audio
    exe = build / 'moss-transcribe'
    command = [str(exe), 'stream', str(args.model), '--max-new', '384']
    monitor = DeviceMonitor(battery_ipc=False)
    (ROOT / '.cache').mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f'thermal-{args.device}-', dir=ROOT / '.cache'))
    print(out, flush=True)
    meta = dict(command=command, seconds=args.seconds, model=sha(args.model), wav=sha(clip),
                binary=sha(exe), inventory=monitor.inventory(), history=monitor.kernel_history(),
                settings={k: v for k, v in env.items() if k.startswith(('MTD_', 'GGML_HEXAGON_'))})
    (out / 'start.json').write_text(json.dumps(meta, indent=2))
    log = out / 'worker.log'
    start = time.monotonic()
    with (out / 'events.jsonl').open('w') as events, log.open('w') as err:
        def record(**data):
            print(json.dumps(dict(t=time.monotonic()-start, utc=time.time(), **data)),
                  file=events, flush=True)

        def sample(pid, index):
            host = memory() | child_status(pid)
            metrics = monitor.sample(pid, host)['metrics']
            masks = {t.name: sorted(os.sched_getaffinity(int(t.name)))
                     for t in Path(f'/proc/{pid}/task').iterdir()}
            top = foreground(pid)
            record(index=index, metrics=metrics, masks=masks, top=top, host=host)
            if not top or host['MemAvailable'] < 512 or metrics.get('battery_C', 100) >= 42:
                raise RuntimeError(f'Stopped at request {index}: foreground={top}, '
                                   f'available MiB={host["MemAvailable"]}, '
                                   f'battery C={metrics.get("battery_C")}')

        sample(os.getpid(), -1)
        p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=err, env=env)
        try:
            def response(index):
                before = time.monotonic()
                while True:
                    sample(p.pid, index)
                    if select.select([p.stdout], [], [], 1)[0]:
                        return json.loads(p.stdout.readline())
                    if time.monotonic() - before > 180:
                        raise TimeoutError('Worker response')

            if not response(0).get('ready'):
                raise RuntimeError('Model load failed')
            record(ready=True)
            begin = time.monotonic()
            index = 0
            while time.monotonic() - begin < args.seconds:
                index += 1
                before = time.monotonic()
                p.stdin.write(frame)
                p.stdin.flush()
                result = response(index)
                elapsed = time.monotonic() - before
                if not result['segments']:
                    raise RuntimeError('Empty transcript')
                record(index=index, elapsed=elapsed, rtf=elapsed*32000/len(audio), result=result)
                print(index, round(elapsed, 3), flush=True)
                if index == 1:
                    ops = re.findall(r'htp_ops=(\d+)', log.read_text())
                    if not ops or (int(ops[-1]) > 0) != htp:
                        raise RuntimeError('Unexpected placement')
            p.stdin.close()
            if p.wait(timeout=15):
                raise RuntimeError('Worker failed')
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            (out / 'end.json').write_text(json.dumps(monitor.kernel_history(), indent=2))


    if args.cooldown:
        cooldown(out)


def cooldown(out):
    monitor = DeviceMonitor(battery_ipc=False)
    start = time.monotonic()
    with (out / 'rest.jsonl').open('w') as stream:
        while True:
            values = monitor.sample(None, memory())['metrics']
            elapsed = time.monotonic() - start
            print(json.dumps(dict(utc=time.time(), t=elapsed, metrics=values, top=foreground())),
                  file=stream, flush=True)
            if elapsed >= 240 or (elapsed >= 60 and values.get('battery_C', 100) <= 35):
                break
            time.sleep(5)


if __name__ == '__main__':
    main()
