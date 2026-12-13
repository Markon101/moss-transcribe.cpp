#!/usr/bin/env python3
"""Group verbose v79 MOSS profile rows by projection and attention geometry."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re
import sys


ROW = re.compile(r'profile-op (FLASH_ATTN_EXT|MUL_MAT): (.*?) : (.*?) -> [\d:]+ : '
                 r'(\w+) .*? : usec (\d+) cycles (\d+)')
WEIGHT = re.compile(r'(?:enc|qwen3|adaptor)\.(?:blk\.\d+\.)?(\w+)\.(?:w|weight)\b')


def group(match):
    op, names, shapes, dtype, _, _ = match.groups()
    left, right = shapes.split(' x ')[:2]
    if op == 'FLASH_ATTN_EXT':
        dim, queries, heads, _ = map(int, left.split(':'))
        _, keys, kv_heads, _ = map(int, right.split(':'))
        if (dim, heads, kv_heads) == (64, 16, 16):
            stage = 'encoder'
        elif (dim, heads, kv_heads) == (128, 16, 8):
            stage = 'decode' if queries == 1 else 'prefill'
        else:
            stage = 'unknown'
        return stage, 'attention', dtype, left, kv_heads, keys

    weight = WEIGHT.search(names)
    projection = weight[1] if weight else 'unknown'
    rows = int(right.split(':')[1]) if ':' in right else 1
    if names.startswith('qwen3.'):
        stage = {1: 'decode', 2: 'paired or two rows'}.get(rows, 'prefill')
    elif names.startswith('adaptor.'):
        stage = 'adaptor'
    elif 'enc.' in names:
        stage = 'encoder'
    else:
        stage = 'unknown'
    return stage, projection, dtype, f'{left} x {right}', '', None


def summarize(lines):
    totals = defaultdict(lambda: [0, 0, 0, None, None])
    for line in lines:
        if 'profile-op FLASH_ATTN_EXT' not in line and 'profile-op MUL_MAT' not in line:
            continue
        match = ROW.search(line)
        if not match:
            raise ValueError('Expected verbose v79 profile lines with tensor shapes')
        *signature, keys = group(match)
        row = totals[tuple(signature)]
        row[0] += 1
        row[1] += int(match[5])
        row[2] += int(match[6])
        if keys is not None:
            row[3] = keys if row[3] is None else min(row[3], keys)
            row[4] = keys if row[4] is None else max(row[4], keys)
    if not totals:
        raise ValueError('No attention or matrix profile records found')
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    args = parser.parse_args()
    try:
        with args.profile.open(errors='replace') as log:
            totals = summarize(log)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    writer = csv.writer(sys.stdout)
    writer.writerow(('stage', 'operation', 'lhs_type', 'query_or_matmul_shape',
                     'kv_heads', 'calls', 'total_us', 'cycles', 'min_keys', 'max_keys'))
    for signature, values in sorted(totals.items(), key=lambda item: -item[1][1]):
        writer.writerow((*signature, *values))


if __name__ == '__main__':
    main()
