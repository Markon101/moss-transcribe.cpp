#!/usr/bin/env python3
"""Copy matched ggml headers and binaries from a built Qwen3-TTS NPU-Max tree."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
COMPONENTS = ('ggml', 'ggml-base', 'ggml-cpu', 'ggml-opencl', 'ggml-hexagon', 'ggml-htp-v79')


def snapshot(source, build, destination):
    if destination.exists() or destination.is_symlink():
        raise SystemExit(f'Runtime already exists: {destination}')
    cache = (build / 'CMakeCache.txt').read_text().splitlines()
    for setting in ('GGML_HEXAGON:BOOL=ON', 'GGML_HEXAGON_USE_SPHAL:BOOL=ON',
                    'GGML_HEXAGON_ARCHITECTURES:STRING=v79',
                    f'CMAKE_HOME_DIRECTORY:INTERNAL={source / "ggml"}'):
        if setting not in cache:
            raise SystemExit(f'Required build setting missing: {setting}')
    if subprocess.check_output(['git', '-C', str(source / 'ggml'), '--no-optional-locks',
                                'status', '--porcelain'], text=True).strip():
        raise SystemExit('ggml source is dirty')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / 'runtime'
        shutil.copytree(source / 'ggml/include', staged / 'include')
        libraries = staged / 'lib'
        libraries.mkdir()
        for folder in ('src', 'src/ggml-opencl', 'src/ggml-hexagon'):
            for file in (build / folder).glob('libggml*.so*'):
                target = libraries / file.name
                if file.is_symlink():
                    target.symlink_to(Path(os.readlink(file)).name)
                else:
                    shutil.copy2(file, target)
        for name in COMPONENTS:
            if not (libraries / f'lib{name}.so').is_file():
                raise SystemExit(f'Missing library: {name}')
        files = {}
        for file in sorted(staged.rglob('*')):
            if file.is_file():
                with file.open('rb') as stream:
                    files[str(file.relative_to(staged))] = hashlib.file_digest(stream, 'sha256').hexdigest()
        head = subprocess.check_output(['git', '-C', str(source / 'ggml'), 'rev-parse', 'HEAD'], text=True).strip()
        (staged / 'manifest.json').write_text(json.dumps({'ggml_source_head': head, 'files': files}, indent=2) + '\n')
        staged.rename(destination)
    print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('qwen', type=Path, help='Qwen3-TTS repository containing ggml/')
    parser.add_argument('--build', type=Path, help='Built ggml directory, defaults to .cache/npu-max/build in Qwen')
    parser.add_argument('--output', type=Path, default=ROOT / '.cache/npu-runtime')
    args = parser.parse_args()
    source = args.qwen.resolve()
    snapshot(source, (args.build or source / '.cache/npu-max/build').resolve(), args.output.absolute())


if __name__ == '__main__':
    main()
