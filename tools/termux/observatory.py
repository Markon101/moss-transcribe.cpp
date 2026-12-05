"""Hexagon Observatory session records, argument forwarding and terminal view."""

import argparse
from collections import deque
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import unicodedata

from telemetry import CDSP, HMX, HVX

FAST_RPC = ('FASTRPC_PERF_KERNEL', 'FASTRPC_PERF_ADSP', 'FASTRPC_PERF_FREQ')
EVENT_PREFIX = 'Observatory sample: '
POWER_KEYS = ('battery_discharge_gauge_W', 'battery_discharge_W')
ARTIFACTS = ('htp-profile.log', 'htp-operators.csv', 'htp-dispatches.csv',
             'fastrpc.log', 'fastrpc-counters.csv')


def options(parser, worker=False, profiling=True):
    parser.add_argument('--telemetry', choices=('auto', 'live', 'log', 'off'), default='auto',
                        help='Auto display on a terminal, force live display, log only, or disable')
    parser.add_argument('--telemetry-interval', type=interval, default=2.0, metavar='SECONDS',
                        help='Hardware sample interval (minimum 0.5 seconds, default 2)')
    parser.add_argument('--telemetry-dir', type=Path, help='Override the session report directory')
    parser.add_argument('--live-stats', action='store_true', help='Show samples even when stderr is redirected')
    if profiling:
        parser.add_argument('--htp-profile', dest='htp_profile', action='store_const', const=1,
                            help='Record DSP operator timings and execution cycles')
        parser.add_argument('--htp-pmu', dest='htp_profile', action='store_const', const=2,
                            help='Also record the eight configured Hexagon PMU counter slots')
        parser.add_argument('--htp-mappings', action='store_true',
                            help='Capture verbose ggml FastRPC map/unmap messages (higher overhead)')
        parser.add_argument('--fastrpc-profile', action='store_true',
                            help='Request vendor kernel and DSP FastRPC counters')
        parser.add_argument('--fastrpc-freq', type=positive_int, default=1, metavar='N',
                            help='FastRPC diagnostic sampling cadence in invocations (default 1)')
    if worker:
        parser.add_argument('--telemetry-feed', action='store_true', help=argparse.SUPPRESS)


def interval(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0.5:
        raise ValueError('Telemetry interval must be finite and at least 0.5 seconds')
    return seconds


def positive_int(value):
    result = int(value)
    if result < 1:
        raise ValueError('Use a positive RPC interval')
    return result


def display_enabled(args):
    return (args.telemetry == 'live' or
            (args.telemetry == 'auto' and (sys.stderr.isatty() or args.live_stats)))


def worker_options(args):
    flags = ['--telemetry', 'off' if args.telemetry == 'off' else 'log',
             '--telemetry-interval', str(args.telemetry_interval)]
    if display_enabled(args):
        flags.append('--telemetry-feed')
    if args.htp_profile:
        flags.append('--htp-pmu' if args.htp_profile == 2 else '--htp-profile')
    if args.htp_mappings:
        flags.append('--htp-mappings')
    if args.fastrpc_profile:
        flags.extend(['--fastrpc-profile', '--fastrpc-freq', str(args.fastrpc_freq)])
    return flags


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def new_folder(base):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    return base / f'moss-observatory-{stamp}'


def event(kind, **fields):
    return {'event': kind, 'utc': utc_now(), 'monotonic_ns': time.monotonic_ns(), **fields}


def with_unit(value, unit='', precision=1):
    return f'{value:.{precision}f}{unit}' if value is not None else '—'


def fit_terminal(line, width):
    width_used = 0
    for index, char in enumerate(line):
        if unicodedata.combining(char):
            continue
        width_used += 2 if unicodedata.east_asian_width(char) in ('W', 'F') else 1
        if width_used > width:
            return line[:index]
    return line


def bar(value, limit, width=8):
    if value is None or not limit:
        return '·' * width
    count = round(width * min(1, max(0, value / limit)))
    return '━' * count + '┄' * (width - count)


class Display:
    def __init__(self, enabled, repaint=False, stream=None):
        self.stream = sys.stderr if stream is None else stream
        self.enabled = enabled
        self.tty = self.stream.isatty() and os.environ.get('TERM') != 'dumb'
        self.color = self.tty and 'NO_COLOR' not in os.environ
        self.repaint = repaint and self.tty
        self.lines = 0
        self.schema = {}
        self.maxima = {}
        self.trips = {}
        self.policies = {}
        self.label = ''

    def paint(self, text, code):
        return f'\033[{code}m{text}\033[0m' if self.color else text

    def clear(self):
        if self.repaint and self.lines:
            self.stream.write(f'\033[{self.lines}F\033[J')
        self.lines = 0

    def update(self, row):
        if row['event'] == 'inventory':
            self.schema = row['metrics']
            self.trips = row['thermal_trip_C']
            self.policies = row['cpu_policies']
            self.maxima = {}
            return
        if not self.enabled or row['event'] != 'sample':
            return
        metrics = row['metrics']
        for name, value in metrics.items():
            self.maxima[name] = max(value, self.maxima.get(name, value))
        warnings = row['warnings']
        groups = []
        for group, names in (('HMX', HMX), ('HVX', HVX)):
            prefix = f'{group}  ' + ' '.join(f'{with_unit(metrics.get(name + "_C")):>5}' for name in names)
            hot = metrics.get(group + '_hot_C')
            channel = row['hotspots'].get(group)
            channel_id = f'#{channel.rsplit("-", 1)[-1]}' if channel else ''
            meter = bar(hot, self.trips.get(channel), width=5)
            groups.append(f'{prefix:<28} avg {with_unit(metrics.get(group + "_avg_C"), "°")} '
                          f'hot {with_unit(hot, "°")}{channel_id} '
                          f'peak {with_unit(self.maxima.get(group + "_hot_C"), "°")} {meter}')
        cpu_rows = []
        for key in sorted(k for k in metrics if k.startswith('policy') and k.endswith('_MHz')
                          and not k.endswith(('_limit_MHz', '_max_MHz'))):
            name = key.removesuffix('_MHz')
            busy = metrics.get(f'{name}_busy_pct')
            estimate = '~' if self.schema.get(f'{name}_busy_pct', {}).get('kind') == 'estimated' else ''
            clock = ' req' if self.schema.get(key, {}).get('kind') == 'requested' else ''
            cluster = self.policies.get(name, {}).get('cluster_id')
            label = f'C{cluster}' if cluster is not None else name
            cpu_rows.append(f'CPU {label:<3} {bar(busy, 100)} '
                            f'{estimate}{with_unit(busy, "%", 0):>4}  '
                            f'{with_unit(metrics[key], " MHz", 0):>8}{clock}  '
                            f'hot {with_unit(metrics.get(f"{name}_hot_C"), "°C")}')
        htp = ', '.join(f'{with_unit(v, " MHz", 0)} reported' for k, v in metrics.items()
                        if k.startswith('htp.') and k.endswith('_MHz')) or 'clock —'
        loads = ', '.join(with_unit(v, '%', 0) for k, v in metrics.items()
                          if k.startswith('htp.') and k.endswith('_load_pct')) or '—'
        battery = metrics.get('battery_C', metrics.get('battery_api_C'))
        power_key, power = next(((k, metrics[k]) for k in POWER_KEYS if k in metrics), (None, None))
        approx = '~' if power_key == 'battery_discharge_W' else ''
        power_label = f'{approx}{power:.2f} W discharge' if power is not None else 'power —'
        ddr = max((v for k, v in metrics.items() if k.startswith('ddr') and k.endswith('_C')), default=None)
        cooling = row['cooling']
        states = ' '.join(f'{label}:{with_unit(cooling.get(key, {}).get("state"), precision=0)}'
                          for key, label in zip(CDSP, ('SS', 'HW', 'DSP', 'HVX', 'HMX')))
        other = []
        for label, prefixes in (('CPU', ('cpu', 'pause-cpu', 'thermal-pause')),
                                ('GPU', ('gpu', 'kgsl')), ('DDR', ('ddr',))):
            known = [v['state'] for k, v in cooling.items()
                     if k.startswith(prefixes) and v['state'] is not None]
            state = ('active' if any(known) else 'idle') if known else '—'
            other.append(f'{label} {state}')
        if not self.tty:
            flat = ' | '.join(part.strip() for part in groups)
            print(f'Observatory {row["elapsed_s"]:.1f}s | {flat} | DDR {with_unit(ddr, "°C")} | '
                  f'battery {with_unit(battery, "°C")} {power_label}'
                  + (f' | {warnings[0]}' if warnings else ''), file=self.stream, flush=True)
            return
        try:
            width = os.get_terminal_size(self.stream.fileno()).columns
        except (AttributeError, OSError):
            width = 0
        width = max(20, width or shutil.get_terminal_size((78, 24)).columns)
        lines = [
            ('◈ HEXAGON OBSERVATORY', '1;96'),
            (f'  {row["elapsed_s"]:6.1f}s   {self.label}   {row["utc"][11:19]} UTC', '2'),
            *[(f'  {group} │ °C', '93' if warnings else '96') for group in groups],
            *[(f'  {line}', '94') for line in cpu_rows],
            (f'  DDR {with_unit(ddr, "°C")}   BAT {with_unit(battery, "°C")}   {power_label}', '92'),
            (f'  HTP {htp}   load {loads}   cooling  ' + ' · '.join(other), '2'),
            (f'  CDSP  {states}', '93' if warnings else '2'),
        ]
        if warnings:
            lines.append((f'  ▲ {warnings[0]}', '1;91'))
        self.clear()
        self.stream.write(''.join(self.paint(fit_terminal(line, width-1), style) + '\n' for line, style in lines))
        self.stream.flush()
        self.lines = len(lines)


class SessionLog:
    """Write self-describing events and a long-form CSV without buffering samples in memory."""

    def __init__(self, folder, scope):
        self.folder = folder
        self.scope = scope
        self.started = time.monotonic()
        self.schema = {}
        self.metadata = {}
        self.stats = {}
        self.batches = []
        self.batch_count = self.batch_failed = 0
        self.batch_audio = self.batch_wall = 0.0
        self.live_end = {}
        self.warnings = set()
        self.unavailable = {}
        self.cooling = {}
        self.transitions = deque(maxlen=40)
        self.transition_count = 0
        self.last = {}
        self.kernel_start = {}
        self.kernel_end = {}
        self.kernel_deltas = {}
        self.energy_J = 0.0
        self.energy_s = 0.0
        self.sample_count = 0
        self.sample_wall_ms = self.sample_peak_ms = 0.0
        self.jsonl = None
        self.csv_file = None
        self.failed = False

    def write(self, row):
        if self.failed:
            return
        try:
            if self.jsonl is None:
                self.folder.mkdir(parents=True, exist_ok=True)
                self.jsonl = (self.folder / 'telemetry.jsonl').open('w', encoding='utf-8', buffering=1)
                self.csv_file = (self.folder / 'telemetry.csv').open('w', encoding='utf-8', newline='')
                self.csv = csv.writer(self.csv_file)
                self.csv.writerow(('utc', 'monotonic_ns', 'batch', 'recording', 'elapsed_s',
                                   'metric', 'value', 'unit', 'kind', 'source'))
                self.jsonl.write(json.dumps(event('session_start', schema=1, scope=self.scope)) + '\n')
            self.jsonl.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
            self.observe(row)
        except (OSError, ValueError) as error:
            self.failed = True
            print(f'Observatory logging stopped: {error}', file=sys.stderr)

    def observe(self, row):
        kind = row['event']
        if kind == 'inventory':
            self.schema = row['metrics']
            self.metadata.update(self.schema)
            self.unavailable.update(row['unavailable'])
            self.last = {}
        elif kind == 'kernel_start':
            self.kernel_start = row['cooling']
        elif kind == 'kernel_end':
            self.kernel_end = row['cooling']
            self.record_kernel_delta()
        elif kind == 'sample':
            self.record_sample(row)
        elif kind == 'batch_end':
            status = row['status']
            self.batch_count += 1
            self.batch_failed += bool(status.get('child_exit') or status.get('stop_reason'))
            self.batch_audio += status.get('audio_s', 0)
            self.batch_wall += status.get('wall_s', 0)
            if self.scope != 'live':
                self.batches.append(status)
            self.csv_file.flush()
        elif kind == 'live_end':
            self.live_end = row

    def record_sample(self, row):
        values = row['metrics']
        lead = [row.get(k) for k in ('utc', 'monotonic_ns', 'batch', 'recording', 'elapsed_s')]
        for name, value in values.items():
            meta = self.schema.get(name, {})
            self.csv.writerow((*lead, name, round(value, 6), meta.get('unit'),
                               meta.get('kind'), meta.get('source')))
            total, count, peak = self.stats.get(name, (0, 0, value))
            self.stats[name] = (total + value, count + 1, max(peak, value))
        self.warnings.update(row['warnings'])
        if 'sample_wall_ms' in row:
            self.sample_count += 1
            self.sample_wall_ms += row['sample_wall_ms']
            self.sample_peak_ms = max(self.sample_peak_ms, row['sample_wall_ms'])
        for transition in row.get('cooling_transitions', ()):
            self.transitions.append((row['utc'], row.get('batch'), transition))
            self.transition_count += 1
        self.energy_J += row.get('interval_energy_J', 0)
        self.energy_s += row.get('energy_covered_s', 0)
        for name, cooler in row['cooling'].items():
            state = cooler['state']
            before = self.last.pop(name, None)
            if state is None:
                continue
            tracker = self.cooling.setdefault(name, {'peak': state, 'max': cooler['max'],
                                                    'changes': 0, 'active_s': 0.0})
            tracker['peak'] = max(state, tracker['peak'])
            if before is not None:
                tracker['changes'] += before[0] != state
                dt = row['elapsed_s'] - before[1]
                if before[0] > 0 and 0 < dt <= row['interval_s'] * 2:
                    tracker['active_s'] += dt
            self.last[name] = (state, row['elapsed_s'])

    def record_kernel_delta(self):
        for name, end in self.kernel_end.items():
            start = self.kernel_start.get(name, {})
            end_times = dict(state_times(end))
            start_times = dict(state_times(start))
            if (start.get('path') != end.get('path')
                    or any(end_times.get(state, value) < value for state, value in start_times.items())
                    or end.get('total_trans', 0) < start.get('total_trans', 0)):
                continue
            for key, before, after in (
                ('transitions', start.get('total_trans'), end.get('total_trans')),
                *((f'state {state} ms', value, end_times.get(state))
                  for state, value in start_times.items()),
            ):
                if before is not None and after is not None and after >= before:
                    counts = self.kernel_deltas.setdefault(name, {})
                    counts[key] = counts.get(key, 0) + after - before

    def ingest(self, record, batch, label):
        """Copy one worker's records into the session with its recording and batch keys."""
        source = record / 'telemetry.jsonl'
        fields = {'batch': batch, 'recording': label}
        try:
            if source.is_file():
                with source.open(encoding='utf-8') as log:
                    for line in log:
                        row = json.loads(line)
                        if row['event'] not in ('session_start', 'session_end'):
                            self.write(row | fields)
            artifacts = [file for name in ARTIFACTS if (file := record / name).is_file()]
            if artifacts:
                target = self.folder / f'batch-{batch:04d}'
                target.mkdir(parents=True, exist_ok=True)
                for file in artifacts:
                    shutil.copyfile(file, target / file.name)
        except (OSError, ValueError) as error:
            print(f'Observatory batch record unavailable: {error}', file=sys.stderr)

    def finish(self):
        if self.jsonl is None:
            return
        try:
            self.write(event('session_end', wall_s=round(time.monotonic() - self.started, 3)))
            lines = self.report()
            (self.folder / 'session-summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
            if self.scope == 'session':
                print(f'◈ Observatory session · {lines[2]}', file=sys.stderr)
                print(f'  {self.thermal_brief()} · {lines[3]}', file=sys.stderr)
                print(f'  Session report: {self.folder / "session-summary.txt"}', file=sys.stderr)
        except OSError as error:
            print(f'Observatory summary unavailable: {error}', file=sys.stderr)
        finally:
            for stream in (self.jsonl, self.csv_file):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError as error:
                        print(f'Observatory log could not be flushed: {error}', file=sys.stderr)

    def headline(self):
        audio, wall, failed = self.batch_audio, self.batch_wall, self.batch_failed
        throughput = f'{audio/wall:.2f}× · RTF {wall/audio:.3f}' if audio and wall else 'throughput unavailable'
        coverage_wall = time.monotonic() - self.started if self.scope == 'live' else wall
        coverage = min(1, self.energy_s / coverage_wall) if coverage_wall else 0
        energy = (f'~{self.energy_J:.1f} J battery discharge, {self.energy_s:.1f}s covered ({coverage:.0%})'
                  if self.energy_s else 'Battery energy unavailable')
        if coverage >= 0.8 and not failed:
            energy_audio = self.live_end.get('recorded_audio_s', 0) if self.scope == 'live' else audio
            if energy_audio:
                energy += f' · ~{self.energy_J * 60 / energy_audio:.2f} J/audio min over observed intervals'
            if voiced := self.live_end.get('voiced_audio_s'):
                energy += f' · ~{self.energy_J * 60 / voiced:.2f} J/VAD-voiced min'
        throughput = (f'{self.batch_count} batches ({failed} failed) · {audio:.2f}s audio · '
                      f'{wall:.2f}s inference wall · {throughput}')
        return throughput, energy

    def thermal_brief(self):
        groups = []
        for group in ('HMX', 'HVX'):
            average = self.stats.get(f'{group}_avg_C')
            peak = self.stats.get(f'{group}_hot_C')
            if average and peak:
                groups.append(f'{group} {average[0] / average[1]:.1f}° avg / {peak[2]:.1f}° peak')
        if self.cooling:
            groups.append(f'{self.transition_count} observed mitigation changes')
        return ' · '.join(groups) or 'Thermals unavailable'

    def report(self):
        result = [
            'HEXAGON OBSERVATORY  /  MOSS TRANSCRIPTION', '',
            *self.headline(), f'Session elapsed {time.monotonic() - self.started:.2f}s',
            '', 'SAMPLED METRICS                         MEAN         PEAK    SAMPLES  BASIS',
        ]
        for key, (total, count, peak) in sorted(self.stats.items()):
            if not key.startswith('cooling.'):
                meta = self.metadata.get(key, {})
                result.append(f'{key:36} {total/count:12.2f} {peak:12.2f} {count:9}  '
                              f'{meta.get("kind", "reported")} {meta.get("unit", "")}')
        result.extend(('', 'THERMAL MITIGATION                      PEAK/MAX   CHANGES   ACTIVE≈s   KERNEL DELTAS'))
        for key, value in sorted(self.cooling.items()):
            deltas = ' '.join(f'{k}={v}' for k, v in self.kernel_deltas.get(key, {}).items()
                              if v or k == 'transitions')
            result.append(f'{key:36} {str(value["peak"]) + "/" + str(value["max"]):>8} '
                          f'{value["changes"]:9} {value["active_s"]:10.2f}   {deltas or "—"}')
        if self.transitions:
            result.extend(('', f'OBSERVED TRANSITIONS (last {len(self.transitions)} of {self.transition_count})'))
            for utc, batch, transition in self.transitions:
                result.append(f'{utc}  batch {batch or 1}  {transition["device"]}: '
                              f'{transition["from"]} → {transition["to"]}')
        result.extend(('', 'PROFILE EVIDENCE'))
        for index, status in enumerate(self.batches, 1):
            if (profile := status.get('profile_evidence')):
                result.append(f'Batch {index}')
                if (htp := profile.get('ggml_htp')) is not None:
                    result.append(f'  ggml / {htp["operators"]} operators · {htp["execution_cycles"]:,} summed cycles'
                                  if htp['operators'] else '  ggml / no structured operators observed')
                    if 'active_clock_mhz' in htp:
                        result.append(f'  DSP active clock estimate {htp["active_clock_mhz"]:.0f} MHz')
                    if 'vtcm_capacity_reported_mib' in htp:
                        result.append(f'  VTCM capacity (MiB) {htp["vtcm_capacity_reported_mib"]}')
                    if 'mapping_budget_reported_bytes' in htp:
                        result.append(f'  DSP virtual mapping budget (bytes) {htp["mapping_budget_reported_bytes"]}')
                    if 'observed_mapping_peak_bytes' in htp:
                        result.append(f'  Peak observed registered buffer bytes {htp["observed_mapping_peak_bytes"]:,}')
                    for name, latency in htp.get('operator_latency_us', {}).items():
                        result.append(f'    {name:26} {latency["mean"]:10.2f} µs mean  '
                                      f'{latency["peak"]:10.2f} µs peak  ({latency["count"]})')
                if (rpc := profile.get('fastrpc')) is not None:
                    result.append(f'  FastRPC / {rpc["records"]} structured records · logcat {rpc["logcat"]}')
        result.extend(('', 'UNAVAILABLE / LIMITATIONS'))
        result.extend(f'{key}: {value}' for key, value in self.unavailable.items())
        if not self.energy_s:
            result.append('Battery discharge energy: no pairs of usable discharging current and voltage samples.')
        if self.warnings:
            result.extend(('', 'THERMAL WARNINGS', *sorted(self.warnings)))
        missing = sorted(set(self.metadata) - self.stats.keys())
        if missing:
            result.append('No sample: ' + ', '.join(missing))
        if self.sample_count:
            result.extend(('', f'Sensor read elapsed: mean {self.sample_wall_ms/self.sample_count:.2f} ms, '
                               f'peak {self.sample_peak_ms:.2f} ms ({self.sample_count} samples).'))
        return result


def state_times(snapshot):
    for line in snapshot.get('time_in_state_ms', '').splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1].isdigit():
            yield fields[0].removeprefix('state'), int(fields[1])


def sampled_event(hardware, elapsed, interval_s, before, wall_ms, **context):
    row = event('sample', elapsed_s=round(elapsed, 6), interval_s=interval_s,
                sample_wall_ms=round(wall_ms, 4), **hardware, **context)
    if before:
        prior = before['cooling']
        transitions = []
        for device, reading in row['cooling'].items():
            old = prior.get(device, {}).get('state')
            new = reading['state']
            if old is not None and new is not None and old != new:
                transitions.append({'device': device, 'from': old, 'to': new})
        if transitions:
            row['cooling_transitions'] = transitions
    if before:
        for key in POWER_KEYS:
            power, old_power = row['metrics'].get(key), before['metrics'].get(key)
            if power is not None and old_power is not None:
                dt = row['elapsed_s'] - before['elapsed_s']
                if 0 < dt <= interval_s * 2:
                    row.update(interval_energy_J=(power + old_power) * dt / 2, energy_covered_s=dt,
                               energy_source=key)
                break
    return row


class BatchObservatory:
    def __init__(self, args, base):
        self.args = args
        self.display = Display(display_enabled(args), repaint=True)
        inherited = any(os.environ.get(key, '0') not in ('', '0') for key in
                        ('GGML_HEXAGON_PROFILE', *FAST_RPC[:2]))
        self.log = (SessionLog(new_folder(args.telemetry_dir or base), 'session')
                    if args.telemetry != 'off' or args.htp_profile or args.htp_mappings
                    or args.fastrpc_profile or inherited else None)
        self.batch = 0
        self.label = ''

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.display.clear()
        if self.log:
            self.log.finish()

    def begin(self, files):
        self.batch += 1
        label = ''.join(char if char.isprintable() else ' ' for char in self.label)
        self.display.label = f'#{self.batch:03d} {label} · {len(files)} chunk(s)'

    def line(self, line):
        if line.startswith(EVENT_PREFIX):
            try:
                self.display.update(json.loads(line.removeprefix(EVENT_PREFIX)))
            except ValueError:
                pass
            return True
        return False

    def end(self, record):
        self.display.clear()
        if record and self.log:
            self.log.ingest(record, self.batch, self.label)
