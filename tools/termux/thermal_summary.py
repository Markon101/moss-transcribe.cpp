"""Export completed thermal replay requests as CSV, without transcripts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys


def summarize(folder):
    start = json.loads((folder / 'start.json').read_text())
    device = start['settings']['MTD_DEVICE']
    logs = (folder / 'worker.log').read_text()
    ops = re.findall(r'htp_ops=(\d+) cpu_ops=(\d+)', logs)
    stops = re.findall(r'output_tokens=(\d+) stop=(\w+)', logs)
    samples = []
    with (folder / 'events.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            index = row.get('index', 0)
            if index <= 0:
                continue
            if 'metrics' in row:
                samples.append(row)
                continue
            if not samples or any(s['index'] != index for s in samples):
                raise ValueError(f'Incomplete sample coverage for request {index}')
            htp, cpu = map(int, ops[index-1])
            tokens, stop = stops[index-1]
            if (htp > 0) != (device == 'HTP0') or stop != 'eos':
                raise ValueError(f'Unexpected placement or stop for request {index}')
            result = json.dumps(row['result'], sort_keys=True).encode()
            data = dict(device=device, request=index, end_s=round(row['t'], 2),
                        wall_s=round(row['elapsed'], 3), rtf=round(row['rtf'], 4),
                        tokens=tokens, htp_ops=htp, cpu_ops=cpu,
                        output_id=hashlib.sha256(result).hexdigest()[:12],
                        samples=len(samples), top=sum(s['top'] for s in samples))
            for key, stat in [('battery_C', max), ('policy0_hot_C', max),
                              ('policy6_hot_C', max), ('HMX_hot_C', max), ('HVX_hot_C', max),
                              ('policy0_MHz', median), ('policy6_MHz', median),
                              ('policy0_limit_MHz', min), ('policy6_limit_MHz', min)]:
                values = [s['metrics'].get(key) for s in samples]
                data[f'{key}_{stat.__name__}'] = stat(values) if None not in values else None
            active = {key for s in samples for key, value in s['metrics'].items()
                      if key.startswith('cooling.') and value > 0}
            data['active_cooling'] = '|'.join(sorted(active))
            yield data
            samples.clear()
    if samples:
        print(f'{folder}: omitted incomplete request {samples[0]["index"]}', file=sys.stderr)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path)
    writer = None
    for folder in parser.parse_args().folders:
        for row in summarize(folder):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
