#!/usr/bin/env python3
"""Measure Hexagon Observatory host overhead without a model or DSP workload."""

import argparse
import json
import os
from pathlib import Path
import statistics
import tempfile
import time

from observatory import Display, SessionLog, event, sampled_event
from run import child_status, foreground, memory
from telemetry import DeviceMonitor


class TerminalSink:
    """Exercise ANSI rendering without terminal-emulator or screen-refresh cost."""

    def isatty(self):
        return True

    def write(self, _text):
        pass

    def flush(self):
        pass


def watchdog(pid):
    return memory() | child_status(pid) | {'foreground': foreground(pid)}


def measure(folder, iterations, mode):
    pid = os.getpid()
    monitor = DeviceMonitor(battery_ipc=False) if mode != 'watchdog' else None
    log = SessionLog(folder, 'benchmark') if monitor else None
    display = Display(mode == 'render', repaint=True, stream=TerminalSink())
    before = None
    if monitor:
        row = event('inventory', **monitor.inventory())
        log.write(row)
        display.update(row)
    wall_ms = []
    foreground_states, allowed_cpus = set(), set()
    cpu_start = time.process_time()
    for _ in range(iterations):
        start = time.perf_counter()
        host = watchdog(pid)
        foreground_states.add(host['foreground'])
        if (cpus := host.get('Cpus_allowed_list')) is not None:
            allowed_cpus.add(cpus)
        if monitor:
            values = monitor.sample(pid, host)
            before = sampled_event(values, time.monotonic(), 2, before, 0)
            log.write(before)
            display.update(before)
        wall_ms.append((time.perf_counter() - start) * 1000)
    cpu_ms = (time.process_time() - cpu_start) * 1000 / iterations
    if monitor:
        monitor.close()
        log.finish()
    return {
        'wall_median_ms': round(statistics.median(wall_ms), 4),
        'wall_p95_ms': round(sorted(wall_ms)[int((iterations - 1) * 0.95)], 4),
        'cpu_mean_ms': round(cpu_ms, 4),
        'foreground_states': sorted(foreground_states),
        'allowed_cpus': sorted(allowed_cpus),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iterations', type=int, default=160, help='Samples per measurement arm')
    parser.add_argument('--repeats', type=int, default=3, help='Rotated measurement rounds')
    args = parser.parse_args()
    if args.iterations < 2 or args.repeats < 1:
        parser.error('Use at least two iterations and one repeat')
    modes = ('watchdog', 'logging', 'render')
    output = {mode: [] for mode in modes}
    # Use Termux private tmp (TMPDIR) or the usual Python fallback.
    with tempfile.TemporaryDirectory(prefix='moss-observatory-benchmark-') as directory:
        for offset in range(args.repeats):
            for mode in modes[offset % len(modes):] + modes[:offset % len(modes)]:
                output[mode].append(measure(Path(directory) / f'{mode}-{offset}', args.iterations, mode))
    print(json.dumps({
        'foreground': foreground(), 'allowed_cpus': child_status(os.getpid()).get('Cpus_allowed_list'),
        'iterations': args.iterations, 'repeats': args.repeats,
        'battery_ipc_enabled': False, 'terminal': 'ANSI serialization to a sink',
        'unit': 'milliseconds per hardware sample', 'arms': output,
    }, indent=2))


if __name__ == '__main__':
    main()
