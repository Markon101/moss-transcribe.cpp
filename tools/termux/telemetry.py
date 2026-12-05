"""Best-effort Linux/Android observations. Values are sampled without changing policy."""
import json
import math
import os
from pathlib import Path
import re
import sys
import shutil
import signal
import subprocess
import time

from termux_ipc import run_termux_api


def read(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return None


def number(path):
    try:
        return int(read(path))
    except (TypeError, ValueError):
        return None


def battery_properties():
    # Android 17 IBatteryPropertiesRegistrar.getProperty. Accept only the
    # known parcel layout and a recognized status before using this provider.
    getprop = shutil.which('getprop')
    if not getprop:
        return {}
    try:
        sdk = subprocess.run([getprop, 'ro.build.version.sdk'], capture_output=True,
                             text=True, timeout=0.4).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if sdk != '37':
        return {}
    info = {}
    for prop, key in [(6, 'status'), (4, 'percentage'), (2, 'current'), (1, 'charge')]:
        try:
            output = subprocess.run(['/system/bin/service', 'call', 'batteryproperties', '1', 'i32', str(prop)],
                                    capture_output=True, text=True, timeout=0.4).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        words = []
        for line in output.splitlines():
            match = re.match(r"0x[0-9a-f]+:\s*((?:[0-9a-f]{8}\s+)+)", line)
            if match:
                words.extend(int(word, 16) for word in match[1].split())
        if len(words) < 5 or words[:3] != [0, 0, 1]:
            continue
        value = (words[4] << 32) | words[3]
        if value >= 1 << 63:
            value -= 1 << 64
        if key == 'status':
            value = {2: 'CHARGING', 3: 'DISCHARGING', 4: 'NOT_CHARGING', 5: 'FULL'}.get(value)
        if key == 'charge' and not 0 <= value <= 100_000_000:
            continue
        if key == 'current' and abs(value) > 100_000_000:
            continue
        if value is not None and (key != 'percentage' or 0 <= value <= 100):
            info[key] = value
    return info | {'source': 'Android BatteryProperties'} if 'status' in info else {}


def termux_battery():
    executable = shutil.which('termux-battery-status')
    if not executable:
        return {}
    try:
        result = run_termux_api([executable], timeout=2)
        info = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {}
    if result.returncode or not isinstance(info, dict) or 'status' not in info:
        return {}
    voltage = info.get('voltage')
    if isinstance(voltage, (int, float)) and 0 < voltage <= 30000:
        info['voltage'] = voltage * 1000  # API mV -> µV
    else:
        info.pop('voltage', None)
    return {key: info[key] for key in ('status', 'plugged', 'percentage', 'temperature', 'current', 'voltage')
            if key in info} | {'source': 'termux-battery-status'}


def android_battery():
    # Prefer the direct provider on supported Android versions. It avoids an
    # extra app round trip and the Termux:API helper on this phone.
    if info := battery_properties() or termux_battery():
        print(json.dumps(info))


HMX = tuple(f'nsphmx-{i}' for i in range(4))
HVX = tuple(f'nsphvx-{i}' for i in range(3))
CDSP = ('cdsp_ss', 'cdsp_hw', 'cdsp', 'cdsp_sw_hvx', 'cdsp_sw_hmx')
INTERFACES = ('class/devfreq', 'class/devfreq-event', 'kernel/debug/clk',
              'kernel/debug/interconnect', 'kernel/debug/fastrpc', 'kernel/tracing')


def listing(path, pattern='*'):
    try:
        return sorted(p for p in path.iterdir() if p.match(pattern)), 'readable'
    except OSError as error:
        return [], error.strerror or type(error).__name__


def cpu_list(line):
    if not line:
        return ()
    cpus = []
    for low, high in re.findall(r'(\d+)(?:-(\d+))?', line):
        cpus.extend(range(int(low), int(high or low) + 1))
    return tuple(cpus)


def temperature(path):
    value = number(path)
    return value / 1000 if value is not None and -100_000 < value < 200_000 else None


def cpu_ticks(line):
    ticks = {}
    for item in (line or '').splitlines():
        match = re.match(r'cpu(\d+)\s+(.*)', item)
        if match:
            fields = list(map(int, match[2].split()[:8]))
            if len(fields) >= 5:
                ticks[int(match[1])] = (sum(fields), fields[3] + fields[4])
    return ticks


class DeviceMonitor:
    def __init__(self, sysroot=Path('/sys'), procroot=Path('/proc'), battery_ipc=True):
        self.sysroot = sysroot
        self.procroot = procroot
        self.zones = {}
        self.trips = {}
        self.coolers = {}
        self.policies = {}
        self.devices = {}
        self.metrics = {}
        self.interface_status = {}
        therm = sysroot / 'class/thermal'
        for zone in listing(therm, 'thermal_zone*')[0]:
            name = read(zone / 'type')
            if not name or not re.match(r'^(cpu-|cpuss-|nsphmx-|nsphvx-|ddr|battery|gpuss-|npu|cdsp)', name):
                continue
            key = name if name not in self.zones else f'{name}@{zone.name}'
            self.zones[key] = zone / 'temp'
            self.register(f'{key}_C', '°C', str(zone / 'temp'))
            trips = (temperature(path) for path in listing(zone, 'trip_point_*_temp')[0]
                     if read(path.with_name(path.name.removesuffix('_temp') + '_type'))
                     in ('passive', 'hot', 'critical'))
            self.trips[key] = min((trip for trip in trips if trip is not None), default=None)
        for cooler in listing(therm, 'cooling_device*')[0]:
            name = read(cooler / 'type')
            if name and (name in CDSP or re.match(r'^(cpu|pause-cpu|thermal-pause|gpu|kgsl|ddr)', name)):
                key = name if name not in self.coolers else f'{name}@{cooler.name}'
                self.coolers[key] = (cooler, number(cooler / 'max_state'))
                self.register(f'cooling.{key}', 'state', str(cooler / 'cur_state'))
        cpuroot = sysroot / 'devices/system/cpu'
        self.proc_stat = read(procroot / 'stat') is not None
        for policy in listing(cpuroot / 'cpufreq', 'policy*')[0]:
            cpus = cpu_list(read(policy / 'related_cpus'))
            cluster = number(cpuroot / f'cpu{cpus[0]}/topology/cluster_id') if cpus else None
            idle = {cpu: [state / 'time' for state in listing(cpuroot / f'cpu{cpu}/cpuidle', 'state*')[0]]
                    for cpu in cpus} if not self.proc_stat else {}
            clock = 'cpuinfo_cur_freq' if number(policy / 'cpuinfo_cur_freq') is not None else 'scaling_cur_freq'
            self.policies[policy.name] = {
                'path': policy, 'cpus': cpus, 'cluster_id': cluster, 'idle': idle, 'clock': clock,
                'maximum': number(policy / 'cpuinfo_max_freq'),
            }
            self.register(f'{policy.name}_MHz', 'MHz', str(policy / clock),
                          'measured' if clock == 'cpuinfo_cur_freq' else 'requested')
            self.register(f'{policy.name}_limit_MHz', 'MHz', str(policy / 'scaling_max_freq'), 'requested')
            self.register(f'{policy.name}_max_MHz', 'MHz', str(policy / 'cpuinfo_max_freq'), 'reported')
            source = str(procroot / 'stat') if self.proc_stat else 'cpuidle/*/time and monotonic intervals'
            self.register(f'{policy.name}_busy_pct', '%', source, 'measured' if self.proc_stat else 'estimated')
            if cluster is not None:
                for suffix in ('avg', 'hot'):
                    self.register(f'{policy.name}_{suffix}_C', '°C', f'cpu-{cluster} / cpuss-{cluster} zones', 'derived')
        for interface in INTERFACES:
            nodes, access = listing(sysroot / interface)
            self.interface_status[interface] = access if access != 'readable' or nodes else 'empty'
            if interface == 'class/devfreq':
                for node in nodes:
                    label = f'{node.name} {read(node / "name") or ""}'.lower()
                    if re.search(r'cdsp|hexagon|\bnpu\b|\bhtp\b', label):
                        self.discover_device(f'htp.{node.name}', node)
        for node in listing(sysroot / 'class/kgsl', 'kgsl-*')[0]:
            self.discover_device(f'gpu.{node.name}', node / 'devfreq', node / 'gpu_busy_percentage')
        power_root = sysroot / 'class/power_supply'
        self.battery_root = next((node for node in listing(power_root)[0]
                                  if read(node / 'type') == 'Battery'), power_root / 'battery')
        self.battery_keys = {key: (file, scale) for key, file, scale in (
            ('percentage', 'capacity', 1), ('temperature', 'temp', 10),
            ('current', 'current_now', 1), ('voltage', 'voltage_now', 1),
            ('power', 'power_now', 1), ('charge', 'charge_counter', 1),
        ) if number(self.battery_root / file) is not None}
        self.battery_status = read(self.battery_root / 'status') is not None
        self.battery = None
        self.next_battery = 0
        self.api = battery_ipc and (shutil.which('getprop') or shutil.which('termux-battery-status'))
        self.latest_battery = {}
        self.latest_battery_at = None
        self.tick_rate = os.sysconf('SC_CLK_TCK')
        self.previous = None
        self.previous_cpu = {}
        self.totals = {}
        self.peaks = {}
        self.states = set()
        for name, unit, source, kind in (
            ('ram_available_mib', 'MiB', str(procroot / 'meminfo'), 'measured'),
            ('process_rss_mib', 'MiB', '/proc/<child>/status VmRSS', 'measured'),
            ('process_cpu_pct', '% of one CPU', '/proc/<child>/stat tick delta', 'measured'),
            ('battery_api_C', '°C', 'battery gauge or Android IPC', 'measured'),
            ('battery_pct', '%', 'battery gauge or Android IPC', 'reported'),
            ('battery_charge_uAh', 'µAh', 'charge counter from battery gauge or Android IPC', 'reported'),
            ('battery_current_uA', 'µA', 'battery gauge or Android IPC', 'reported'),
            ('battery_voltage_uV', 'µV', 'battery gauge or Android IPC', 'reported'),
            ('battery_discharge_W', 'W', 'abs(battery current) × voltage while discharging', 'estimated'),
            ('battery_discharge_gauge_W', 'W', str(self.battery_root / 'power_now'), 'measured'),
        ):
            self.register(name, unit, source, kind)
        for name in (*HMX, *HVX, *CDSP):
            if name in CDSP:
                self.metrics.setdefault(f'cooling.{name}', {'unit': 'state', 'kind': 'unavailable', 'source': 'cooling device type not found'})
            else:
                self.metrics.setdefault(f'{name}_C', {'unit': '°C', 'kind': 'unavailable', 'source': 'thermal zone type not found'})
        for group in ('HMX', 'HVX'):
            for suffix in ('avg', 'hot'):
                self.register(f'{group}_{suffix}_C', '°C', f'readable {group} sensors', 'derived')

    def register(self, name, unit, source, kind='measured'):
        self.metrics[name] = {'unit': unit, 'source': source, 'kind': kind}

    def discover_device(self, key, node, busy_path=None):
        paths = {'MHz': (node / 'cur_freq', 'MHz'), 'load_pct': (busy_path or node / 'load', '%')}
        self.devices[key] = {name: path for name, (path, unit) in paths.items() if read(path) is not None}
        for name, path in self.devices[key].items():
            self.register(f'{key}_{name}', paths[name][1], str(path), 'reported')

    def inventory(self):
        return {
            'metrics': self.metrics, 'interfaces': self.interface_status,
            'cpu_policies': {key: {'cpus': value['cpus'], 'cluster_id': value['cluster_id']}
                             for key, value in self.policies.items()},
            'cooling_max_states': {key: value[1] for key, value in self.coolers.items()},
            'thermal_trip_C': {key: trip for key, trip in self.trips.items() if trip is not None},
            'unavailable': {
                'qnn_profiling': 'MOSS uses ggml/FastRPC, with no QNN graphs or profile handles',
                'ddr_bandwidth': 'no validated readable hardware byte counter; interconnect votes are not throughput',
                'dsp_heap_usage': 'no validated DSP heap counter; optional VTCM capacity is separate',
                **({'htp_frequency': 'no readable HTP devfreq clock; optional active cycles/µs estimate'}
                   if not any(k.startswith('htp.') and 'MHz' in v for k, v in self.devices.items()) else {}),
                **({'htp_utilization': 'no readable HTP devfreq load'}
                   if not any(k.startswith('htp.') and 'load_pct' in v for k, v in self.devices.items()) else {}),
            },
        }

    def kernel_history(self):
        result = {}
        for key, (cooler, _) in self.coolers.items():
            stats = cooler / 'stats'
            history = {name: value for name in ('time_in_state_ms', 'time_in_state', 'trans_table')
                       if (value := read(stats / name)) is not None}
            total = number(stats / 'total_trans')
            if total is not None:
                history['total_trans'] = total
            if history:
                history['path'] = str(stats)
                result[key] = history
        return result

    def close(self):
        if self.battery is not None:
            if self.battery.poll() is None:
                try:
                    os.killpg(self.battery.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.battery.communicate()
            self.battery = None

    def battery_sample(self, now):
        if self.battery is not None:
            if self.battery.poll() is not None:
                output, _ = self.battery.communicate()
                self.battery = None
                try:
                    data = json.loads(output)
                    self.latest_battery = data if isinstance(data, dict) else {}
                    self.latest_battery_at = now
                except ValueError:
                    self.latest_battery = {}
                if not self.latest_battery:
                    self.next_battery = max(self.next_battery, now + 60)
            elif now - self.battery_started > 5:
                self.close()
                self.latest_battery = {}
        if self.api and self.battery is None and now >= self.next_battery:
            self.next_battery = now + 15
            try:
                self.battery = subprocess.Popen([sys.executable, __file__], stdin=subprocess.DEVNULL,
                                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                                start_new_session=True)
                self.battery_started = now
            except OSError:
                self.api = None
        info = {}
        if self.latest_battery and now - self.latest_battery_at <= 20:
            info.update(self.latest_battery, ipc_age_s=round(now - self.latest_battery_at, 3))
        if self.battery_status and (status := read(self.battery_root / 'status')):
            info['status'] = status
        for key, (name, scale) in self.battery_keys.items():
            if (value := number(self.battery_root / name)) is not None:
                info[key] = value / scale
                info[f'{key}_source'] = str(self.battery_root / name)
        return info

    def cpu_sample(self, now, values):
        ticks = cpu_ticks(read(self.procroot / 'stat')) if self.proc_stat else {}
        for key, policy in self.policies.items():
            path = policy['path']
            current = number(path / policy['clock'])
            limit = number(path / 'scaling_max_freq')
            for suffix, value in (('', current), ('_max', policy['maximum']), ('_limit', limit)):
                if value is not None:
                    values[f'{key}{suffix}_MHz'] = value / 1000
            cid = policy['cluster_id']
            temps = [v for name, v in values.items() if cid is not None and name.endswith('_C')
                     and name.startswith((f'cpu-{cid}-', f'cpuss-{cid}-'))]
            if temps:
                values[f'{key}_avg_C'] = sum(temps) / len(temps)
                values[f'{key}_hot_C'] = max(temps)
            online = cpu_list(read(path / 'affected_cpus')) or policy['cpus']
            if not online:
                continue
            if self.proc_stat:
                if any(cpu not in ticks for cpu in online):
                    continue
                totals, idle = zip(*(ticks[cpu] for cpu in online))
                counters = (sum(totals), sum(idle))
            else:
                paths = [p for cpu in online for p in policy['idle'].get(cpu, ())]
                idle_times = [number(p) for p in paths]
                if (not paths or any(not policy['idle'].get(cpu) for cpu in online)
                        or any(v is None for v in idle_times)):
                    self.previous_cpu.pop(key, None)
                    continue
                counters = (now * 1e6 * len(online), sum(idle_times))
            previous = self.previous_cpu.get(key)
            self.previous_cpu[key] = online, counters
            if previous and previous[0] == online:
                total, idle = (new - old for new, old in zip(counters, previous[1]))
                if total > 0 and 0 <= idle <= total * (1 if self.proc_stat else 1.02):
                    values[f'{key}_busy_pct'] = 100 * max(0, 1 - idle / total)

    def sample(self, pid, host):
        now = time.monotonic()
        values = {}
        if (ram := host.get('MemAvailable')) is not None:
            values['ram_available_mib'] = ram
        if (rss := host.get('VmRSS')):
            values['process_rss_mib'] = int(rss.split()[0]) / 1024
        for name, path in self.zones.items():
            if (value := temperature(path)) is not None:
                values[f'{name}_C'] = value
        hotspots = {}
        for group, names in (('HMX', HMX), ('HVX', HVX)):
            temps = {name: values[f'{name}_C'] for name in names if f'{name}_C' in values}
            if temps:
                hotspot = max(temps, key=temps.get)
                values[f'{group}_avg_C'] = sum(temps.values()) / len(temps)
                values[f'{group}_hot_C'] = temps[hotspot]
                hotspots[group] = hotspot
        self.cpu_sample(now, values)
        for name, paths in self.devices.items():
            for field, path in paths.items():
                raw = read(path)
                if field == 'MHz' and raw and raw.isdecimal():
                    values[f'{name}_MHz'] = int(raw) / 1e6
                elif field == 'load_pct' and raw and (match := re.fullmatch(r'(\d+)(?:\s*%|@\d+)?', raw)):
                    if int(match[1]) <= 100:
                        values[f'{name}_load_pct'] = int(match[1])
        cooling = {}
        for name, (path, maximum) in self.coolers.items():
            state = number(path / 'cur_state')
            cooling[name] = {'state': state, 'max': maximum}
            if state is not None:
                values[f'cooling.{name}'] = state
        stat = read(self.procroot / str(pid) / 'stat') if pid is not None else None
        if stat:
            fields = stat.rsplit(')', 1)[-1].split()
            if len(fields) > 12:
                ticks = int(fields[11]) + int(fields[12])
                if self.previous:
                    last, old_ticks = self.previous
                    if now > last and ticks >= old_ticks:
                        values['process_cpu_pct'] = (ticks - old_ticks) * 100 / self.tick_rate / (now - last)
                self.previous = now, ticks
        battery = self.battery_sample(now)
        for key, label in [('temperature', 'battery_api_C'), ('percentage', 'battery_pct'),
                           ('current', 'battery_current_uA'), ('voltage', 'battery_voltage_uV'),
                           ('charge', 'battery_charge_uAh')]:
            if isinstance(battery.get(key), (int, float)) and math.isfinite(battery[key]):
                values[label] = battery[key]
        state = str(battery.get('status', '')).upper()
        if state:
            self.states.add(state)
        current, voltage = values.get('battery_current_uA'), values.get('battery_voltage_uV')
        power = battery.get('power')
        if state == 'DISCHARGING':
            if power is not None:
                values['battery_discharge_gauge_W'] = abs(power) / 1e6
            elif current is not None and voltage is not None and 0 < voltage <= 30_000_000:
                values['battery_discharge_W'] = abs(current) * voltage / 1e12
        warnings = [f'{name} {values[name + "_C"]:.1f}°C near or above {trip:g}°C kernel trip'
                    for name, trip in self.trips.items() if trip is not None
                    and name + '_C' in values and values[name + '_C'] >= trip - 5]
        active = [f'{name} {v["state"]}/{v["max"] if v["max"] is not None else "?"}'
                  for name, v in cooling.items() if v['state'] is not None and v['state'] > 0]
        if active:
            warnings.append('Mitigation ' + ', '.join(active))
        for name, value in values.items():
            total, count = self.totals.get(name, (0, 0))
            self.totals[name] = total + value, count + 1
            self.peaks[name] = max(value, self.peaks.get(name, value))
        return {'metrics': values, 'battery': battery, 'cooling': cooling, 'warnings': warnings,
                'hotspots': hotspots}

    def summary(self):
        return {key: round(total / count, 2) for key, (total, count) in self.totals.items()}


def describe(values, states):
    def group(prefixes):
        temps = [v for k,v in values.items() if k.startswith(prefixes) and k.endswith('_C')]
        return f'{max(temps):.1f} C' if temps else 'unavailable'
    clocks = ', '.join(f'{key.removesuffix("_MHz")} {value:.0f} MHz'
                       for key, value in sorted(values.items())
                       if key.startswith('policy') and key.endswith('_MHz')
                       and not key.endswith(('_max_MHz', '_limit_MHz')))
    npu_clocks = ', '.join(f'{value:.0f} MHz reported' for key, value in values.items()
                           if key.startswith('htp.') and key.endswith('_MHz'))
    loads = ', '.join(f'{value:.0f}%' for key, value in values.items()
                      if key.startswith('htp.') and key.endswith('_load_pct'))
    cpu = f"{values['process_cpu_pct']:.0f}%" if 'process_cpu_pct' in values else 'unavailable'
    level = f"{values['battery_pct']:.0f}%" if 'battery_pct' in values else 'level unavailable'
    current = (f"{values['battery_current_uA']/1000:+.0f} mA"
               if 'battery_current_uA' in values else 'current unavailable')
    ram = (f" | RSS {values['process_rss_mib']:.0f} MiB"
           if 'process_rss_mib' in values else '')
    return (f"CPU process {cpu} | {clocks or 'clocks unavailable'} | "
            f"CPU temp {group(('cpu-', 'cpuss'))} | NPU temp {group(('nsphmx','nsphvx','npu','cdsp'))} | "
            f"NPU clock {npu_clocks or 'unavailable'}, load {loads or 'unavailable'} | "
            f"battery {group(('battery',))}, {level}, {current}, "
            f"{', '.join(sorted(states)) or 'charging state unavailable'}{ram}")


if __name__ == '__main__':
    android_battery()
