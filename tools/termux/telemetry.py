"""Best-effort Linux/Android observations. Values are sampled without changing policy."""
import json
import os
from pathlib import Path
import re
import sys
import shutil
import signal
import subprocess
import time


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def number(path):
    try:
        return int(read(path))
    except (TypeError, ValueError):
        return None


def android_battery():
    # Android 17 IBatteryPropertiesRegistrar.getProperty. Strictly check the
    # parcel layout before accepting its signed 64-bit out parameter.
    getprop = shutil.which('getprop')
    sdk = subprocess.run([getprop, 'ro.build.version.sdk'], capture_output=True, text=True).stdout.strip() if getprop else ''
    if sdk == '37':
        info = {}
        for prop, key in [(4, 'percentage'), (6, 'status'), (2, 'current')]:
            output = subprocess.run(['/system/bin/service', 'call', 'batteryproperties',
                                     '1', 'i32', str(prop)], capture_output=True, text=True).stdout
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
                value = {2:'CHARGING', 3:'DISCHARGING', 4:'NOT_CHARGING', 5:'FULL'}.get(value)
            if key == 'current' and abs(value) > 100_000_000:
                continue
            if value is not None and (key != 'percentage' or 0 <= value <= 100):
                info[key] = value
        if 'status' in info:
            print(json.dumps(info))
            return
    executable = shutil.which('termux-battery-status')
    if executable:
        os.execl(executable, executable)


class DeviceMonitor:
    def __init__(self):
        self.zones = {}
        for zone in Path('/sys/class/thermal').glob('thermal_zone*'):
            name = read(zone / 'type')
            if name:
                self.zones[zone / 'temp'] = name
        self.policies = sorted(Path('/sys/devices/system/cpu/cpufreq').glob('policy*'))
        self.battery = None
        self.next_battery = 0
        self.api = shutil.which('getprop') or shutil.which('termux-battery-status')
        self.tick_rate = os.sysconf('SC_CLK_TCK')
        self.previous = None
        self.totals = {}
        self.peaks = {}
        self.states = set()
        self.latest_battery = {}
        self.npu_freqs = [p for p in Path('/sys/class/devfreq').glob('*')
                          if any(k in p.name.lower() for k in ('cdsp', 'npu', 'hexagon'))]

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
        # Android IPC can stall. Poll the helper independently of the child watchdog.
        if self.battery is not None:
            if self.battery.poll() is not None:
                output, _ = self.battery.communicate()
                self.battery = None
                try:
                    data = json.loads(output)
                    if isinstance(data, dict):
                        self.latest_battery = {k: data[k] for k in
                            ('status', 'plugged', 'percentage', 'temperature', 'current') if k in data}
                except ValueError:
                    pass
            elif now - self.battery_started > 4:
                self.close()
                self.latest_battery = {}
        if self.api and self.battery is None and now >= self.next_battery:
            self.next_battery = now + 15
            try:
                self.battery = subprocess.Popen([sys.executable, __file__], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                               start_new_session=True)
                self.battery_started = now
            except OSError:
                self.api = None
        info = dict(self.latest_battery)
        root = Path('/sys/class/power_supply/battery')
        status = read(root / 'status')
        if status:
            info['status'] = status
        for key, name, scale in [('percentage', 'capacity', 1), ('temperature', 'temp', 10),
                                 ('current', 'current_now', 1), ('voltage', 'voltage_now', 1)]:
            value = number(root / name)
            if value is not None:
                info[key] = value / scale
        return info

    def sample(self, pid, host):
        now = time.monotonic()
        values = {'ram_available_mib': host['MemAvailable']}
        rss = host.get('VmRSS')
        if rss:
            values['process_rss_mib'] = int(rss.split()[0]) / 1024
        for path, name in self.zones.items():
            value = number(path)
            if value is not None:
                values[f'{name}_C'] = value / 1000
        for policy in self.policies:
            current = number(policy / 'scaling_cur_freq')
            maximum = number(policy / 'cpuinfo_max_freq')
            limit = number(policy / 'scaling_max_freq')
            if limit:
                values[f'{policy.name}_limit_MHz'] = limit / 1000
            if current is not None:
                values[f'{policy.name}_MHz'] = current / 1000
                if maximum:
                    values[f'{policy.name}_max_MHz'] = maximum / 1000
                    values[f'{policy.name}_pct_max'] = current * 100 / maximum
        for dev in self.npu_freqs:
            load = read(dev / 'load')
            if load and re.fullmatch(r'\d+(@\d+)?', load) and int(load.split('@')[0]) <= 100:
                values[f'{dev.name}_load_pct'] = int(load.split('@')[0])
            freq = number(dev / 'cur_freq')
            if freq is not None:
                values[f'{dev.name}_MHz'] = freq / 1e6
        stat = read(Path(f'/proc/{pid}/stat'))
        if stat:
            fields = stat.rsplit(')', 1)[-1].split()
            ticks = int(fields[11]) + int(fields[12])
            if self.previous:
                last, old_ticks = self.previous
                values['process_cpu_pct'] = (ticks - old_ticks) * 100 / self.tick_rate / (now - last)
            self.previous = now, ticks
        battery = self.battery_sample(now)
        for key, label in [('temperature', 'battery_api_C'), ('percentage', 'battery_pct'),
                           ('current', 'battery_current_uA'), ('voltage', 'battery_voltage_uV')]:
            if isinstance(battery.get(key), (int, float)):
                values[label] = battery[key]
        state = ' '.join(str(battery[k]) for k in ('status', 'plugged') if k in battery)
        if state:
            self.states.add(state)
        for name, value in values.items():
            total, count = self.totals.get(name, (0, 0))
            self.totals[name] = total + value, count + 1
            self.peaks[name] = max(value, self.peaks.get(name, value))
        return {'metrics': values, 'battery': battery}

    def summary(self):
        return {k: round(total/count, 2) for k, (total, count) in self.totals.items()}


def describe(values, states):
    def group(prefixes):
        temps = [v for k,v in values.items() if k.startswith(prefixes) and k.endswith('_C')]
        return f'{max(temps):.1f} C' if temps else 'unavailable'
    clocks = ', '.join(f'{k[:-4]} {v:.0f}/{values.get(k[:-4]+"_max_MHz", 0):.0f} MHz'
                       for k,v in sorted(values.items()) if k.startswith('policy') and k.endswith('_MHz')
                       and not k.endswith(('_max_MHz', '_limit_MHz')))
    npu_clocks = ', '.join(f'{k[:-4]} {v:.0f} MHz' for k, v in values.items()
                           if k.endswith('_MHz') and not k.startswith('policy'))
    loads = ', '.join(f'{v:.0f}%' for k, v in values.items() if k.endswith('_load_pct'))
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
