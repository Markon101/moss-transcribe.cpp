"""Optional ggml Hexagon and vendor FastRPC diagnostics."""

from collections import defaultdict
import csv
import re
import shutil
import subprocess

from observatory import FAST_RPC

OP = re.compile(r'profile-op ([\w.]+)(?:\|.*?\||: .*? : )usec (\d+) cycles (\d+) start (\d+) mhz [\d.]+(?: pmu \[([\d,]+)\])?')
DISPATCH = re.compile(r'profile-batch n-ops (\d+) batch-dur-usec (\d+) htp-ops-usec (\d+)')
HWINFO = re.compile(r'(HTP\d+) hwinfo: threads (\d+), hvx (\d+), hmx (\d+), vtcm (\d+) MB')
PMU_CONFIG = re.compile(r'Profiling mode (\d+) : pmu-evt \[([^]]*)\]')
MAPPING = re.compile(r'(HTP\d+) (mapped|unmapped) buffer: base (\S+) size (\d+) fd (\d+)')
VMEM = re.compile(r'(HTP\d+) op batching: .*? vmem (\d+)')
RPC_FIELDS = re.compile(r'([A-Z_]+):(0x[0-9a-fA-F]+|\d+)(?: (ns|us))?')


def hexagon_profile(record, path, pmu_events):
    profile = {'batches': 0, 'dsp_op_us': 0, 'execution_cycles': 0, 'operators': 0}
    timed_cycles = timed_us = 0
    capacities = {}
    vmem = {}
    maps, mapped_now, mapped_peak = {}, 0, None
    groups = defaultdict(lambda: [0, 0, 0])
    with (record / 'htp-operators.csv').open('w', newline='') as operators, (
        record / 'htp-dispatches.csv'
    ).open('w', newline='') as dispatches, path.open(errors='replace') as raw:
        op_csv, dispatch_csv = csv.writer(operators), csv.writer(dispatches)
        op_csv.writerow(('operator', 'latency_us', 'cycles', 'start_cycle', 'pmu_slots'))
        dispatch_csv.writerow(('operators', 'dispatch_wall_us', 'dsp_op_us'))
        for line in raw:
            if match := OP.search(line):
                name, usec, cycles, start, pmu = match.groups()
                usec, cycles = int(usec), int(cycles)
                op_csv.writerow((name, usec, cycles, start, pmu))
                profile['operators'] += 1
                profile['execution_cycles'] += cycles
                if usec > 0 and cycles > 0:
                    timed_cycles += cycles
                    timed_us += usec
                counts = groups[name]
                counts[0] += 1
                counts[1] += usec
                counts[2] = max(counts[2], usec)
            elif match := DISPATCH.search(line):
                dispatch_csv.writerow(match.groups())
                profile['batches'] += 1
                profile['dsp_op_us'] += int(match[3])
            elif match := PMU_CONFIG.search(line):
                profile['profile_mode_reported'] = int(match[1])
                profile['pmu_events_reported'] = [item.strip() for item in match[2].split(',') if item.strip()]
            elif match := HWINFO.search(line):
                capacities[match[1]] = int(match[5])
            elif match := VMEM.search(line):
                vmem[match[1]] = int(match[2])
            elif match := MAPPING.search(line):
                device, action, base, size, fd = match.groups()
                key = (device, base, fd)
                mapped_now -= maps.pop(key, 0)
                if action == 'mapped':
                    maps[key] = int(size)
                    mapped_now += int(size)
                    mapped_peak = max(mapped_peak or 0, mapped_now)
    if timed_us:
        profile.update(active_clock_mhz=timed_cycles / timed_us, clock_sample_us=timed_us,
                       active_clock_kind='estimated from profiled DSP cycles/µs')
    if capacities:
        profile['vtcm_capacity_reported_mib'] = capacities
    if vmem:
        profile['mapping_budget_reported_bytes'] = vmem
    if mapped_peak is not None:
        profile['observed_mapping_peak_bytes'] = mapped_peak
    if groups:
        profile['operator_latency_us'] = {
            name: {'count': count, 'mean': round(total / count, 2), 'peak': peak}
            for name, (count, total, peak) in sorted(groups.items())
        }
    if pmu_events is not None:
        profile['profile_config_requested'] = pmu_events
    return profile


def fastrpc_profile(record, pid, path, env):
    log_path = record / 'fastrpc.log'
    logcat = shutil.which('logcat')
    status = {'requested': {key: env[key] for key in FAST_RPC if key in env},
              'logcat': 'unavailable', 'records': 0}
    # Take a bounded post-run snapshot for the owned PID. This can miss records
    # overwritten in logd or filtered by firmware/SELinux.
    result = None
    if logcat:
        try:
            result = subprocess.run([logcat, '-d', '-t', '4000', f'--pid={pid}', '-v', 'threadtime'],
                                    capture_output=True, text=True, errors='replace', timeout=3)
            status['logcat'] = 'readable snapshot' if result.returncode == 0 else f'exit {result.returncode}'
        except (OSError, subprocess.TimeoutExpired):
            pass
    with (record / 'fastrpc-counters.csv').open('w', newline='') as file, (
        log_path.open('w', encoding='utf-8')
    ) as log:
        writer = csv.writer(file)
        writer.writerow(('source', 'record', 'domain', 'field', 'value', 'unit'))
        if result is not None and result.returncode and result.stderr:
            log.write(result.stderr)
        for source in ('stderr', 'logcat'):
            if source == 'logcat':
                if result is not None:
                    count_rpc(result.stdout.splitlines(), source, writer, log, status)
            elif path.is_file():
                with path.open(errors='replace') as raw:
                    count_rpc(raw, source, writer, log, status)
    return status


def count_rpc(lines, source, writer, log, status):
    for line in lines:
        if not re.search(r'RPCPERF|fastrpc[._]perf|fastrpc\.dsp\.|FastRPC dsp perf', line, re.I):
            continue
        log.write(line.rstrip() + '\n')
        if match := re.search(r'RPCPERF-([KD])\s+(.*)', line):
            fields = RPC_FIELDS.findall(match[2])
            if any(unit for _, _, unit in fields):
                status['records'] += 1
                for key, value, unit in fields:
                    writer.writerow((source, status['records'], match[1], key, value,
                                     unit or ('hex' if value.startswith('0x') else 'count')))
        elif match := re.search(r'fastrpc\.dsp\.([\w]+)\s*:\s*(\d+)\s*(us)?', line):
            status['records'] += 1
            writer.writerow((source, status['records'], 'D', match[1], match[2], match[3] or 'count'))
