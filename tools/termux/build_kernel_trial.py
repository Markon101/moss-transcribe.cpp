#!/usr/bin/env python3
"""Relink one v79 DSP change into a new, isolated MOSS runtime."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

from snapshot import ROOT, snapshot

REVISION = '717597a2aa208a78b773a146544f4d28825ff08b'
LIB = 'libggml-htp-v79.so'
TRIALS = {
    'attention': (
        'hmx-flash-attn-ops.c',
        'use_pipeline = (n_kv_blocks',
        'use_pipeline = !(neq1 == 1 && DK == 128 && DV == 128 && G == 2 && !mask) && (n_kv_blocks',
    ),
    'matmul': (
        'matmul-ops.c',
        '#define MM_SPAD_SRC0_NROWS 16',
        '#define MM_SPAD_SRC0_NROWS 32',
    ),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relink(qwen, build, work, trial):
    dsp = build / 'src/ggml-hexagon/htp-v79-prefix/src/htp-v79-build'
    source = qwen / 'ggml/src/ggml-hexagon/htp'
    objects = Path('CMakeFiles/ggml-htp-v79.dir')
    shutil.copytree(dsp / objects, work / objects)
    commands = subprocess.check_output(
        ['ninja', '-C', dsp, '-t', 'commands', 'ggml-htp-v79'], text=True).splitlines()
    link = shlex.split(commands[-1])
    if (link[:2] != [':', '&&'] or link[-2:] != ['&&', ':'] or
            not link[2].endswith('/hexagon-clang') or ['-o', LIB] != link[link.index('-o'):link.index('-o') + 2]):
        raise SystemExit('Unexpected v79 link rule')
    if trial != 'control':
        name, old, new = TRIALS[trial]
        original = (source / name).read_text()
        if original.count(old) != 1:
            raise SystemExit('Unexpected DSP source')
        modified = work / name
        modified.write_text(original.replace(old, new))
        rules = [shlex.split(line) for line in commands if line.endswith('/' + name)]
        if len(rules) != 1 or rules[0][-1] != str(source / name) or rules[0][0] != link[2]:
            raise SystemExit('Unexpected v79 compile rule')
        subprocess.run([*rules[0][:-1], modified], cwd=work, check=True)
    subprocess.run(link[2:-2], cwd=work, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('qwen', type=Path, help='Trusted, built Qwen3-TTS NPU-Max checkout')
    parser.add_argument('trial', choices=['control', *TRIALS])
    parser.add_argument('output', type=Path, help='New runtime directory')
    args = parser.parse_args()
    qwen = args.qwen.resolve()
    build = qwen / '.cache/npu-max/build'
    out = args.output.absolute()
    if out.exists() or out.is_symlink():
        parser.error('Choose an unused output path')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        runtime = work / 'runtime'
        snapshot(qwen, build, runtime)
        manifest = runtime / 'manifest.json'
        data = json.loads(manifest.read_text())
        baseline = json.loads((ROOT / '.cache/npu-runtime/manifest.json').read_text())
        if data != baseline or data['ggml_source_head'] != REVISION:
            parser.error('Qwen build must match the pinned local MOSS snapshot')
        relink(qwen, build, work, args.trial)
        target = runtime / 'lib' / LIB
        data['original_dsp_sha256'] = digest(target)
        data['kernel_trial'] = args.trial
        shutil.copy2(work / LIB, target)
        data['files']['lib/' + LIB] = digest(target)
        manifest.write_text(json.dumps(data, indent=2) + '\n')
        runtime.rename(out)
    print(out)


if __name__ == '__main__':
    main()
