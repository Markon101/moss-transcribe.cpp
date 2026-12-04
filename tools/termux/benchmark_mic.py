#!/usr/bin/env python3
"""Compare local microphone capture paths. Keep only aggregate samples."""

import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

from run import child_status, foreground


def child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def measure(backend, seconds):
    command = [sys.executable, str(Path(__file__).with_name('transcribe_live.py')),
               '--mic-check', '--capture', backend, '--duration', str(seconds)]
    states, cpus = set(), set()
    cpu_started = child_cpu()
    started = time.monotonic()
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as work:
        while work.poll() is None:
            states.add(foreground(work.pid))
            if mask := child_status(work.pid).get('Cpus_allowed_list'):
                cpus.add(mask)
            if time.monotonic() - started > seconds + 25:
                work.terminate()
                try:
                    work.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    work.kill()
                break
            time.sleep(0.1)
        output, error = work.communicate()
    data = dict(backend=backend, exit=work.returncode, foreground_states=sorted(states),
                allowed_cpus=sorted(cpus), wall_s=round(time.monotonic() - started, 4),
                process_cpu_s=round(child_cpu() - cpu_started, 4))
    if not work.returncode:
        result = json.loads(output)
        data.update(result)
        data['cpu_core_pct'] = round(100 * data['process_cpu_s'] / result['recorded_audio_s'], 2)
    else:
        data['diagnostic'] = (error or output).strip()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', nargs='+', choices=('aaudio', 'pulse', 'sox', 'termux-api'),
                        default=['aaudio', 'pulse', 'sox'])
    parser.add_argument('--seconds', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 60 or not 1 <= args.repeats <= 10:
        parser.error('Use 1–60 seconds and 1–10 repeats')
    for repetition in range(args.repeats):
        offset = repetition % len(args.capture)
        for backend in args.capture[offset:] + args.capture[:offset]:
            print(json.dumps({'round': repetition + 1, **measure(backend, args.seconds)}), flush=True)


if __name__ == '__main__':
    main()
