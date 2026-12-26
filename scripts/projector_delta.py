"""Interpolate just the two Musci -> AISpeech audio projections, before quantization."""
import argparse
import ctypes as c
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np

from prepare_aispeech_q8 import BASE, ROOT, check, header, mapping

DELTA = ROOT / '.cache/delta'
SOURCE = BASE / 'aispeech.gguf'


def tensors(stream):
    n = int.from_bytes(stream.read(8), 'little')
    if not 0 < n <= 200000:
        raise ValueError('unexpected safetensors header size')
    h = json.loads(stream.read(n))
    h.pop('__metadata__', None)
    return h, n+8


def canonical(key):
    return (key.replace('thinker.audio_tower.proj', 'model.multi_modal_projector.linear_')
            .replace('thinker.audio_tower.', 'model.audio_tower.')
            .replace('thinker.model.', 'model.language_model.'))


def float32(raw):
    bits = np.frombuffer(raw, dtype='<u2').astype('<u4')
    return (bits << 16).view('<f4')


def interpolate(a, b, alpha):
    if a.shape != b.shape or not 0 <= alpha <= 1:
        raise ValueError('incompatible endpoints')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('non-finite weights')
    return ((1-alpha)*a + alpha*b).astype('<f4')


def encode(quant, array, kind, width):
    if kind == 0:
        return array.tobytes()
    if kind != 8 or width % 32:
        raise ValueError('expected Q8_0 or F32')
    block = np.empty(array.size//32*34, dtype=np.uint8)
    if quant(8, array.ctypes.data, block.ctypes.data, 0, array.size//width, width, None) != block.size:
        raise ValueError('unexpected Q8_0 length')
    return block.tobytes()


def patches(alpha):
    check(DELTA/'musci.header', '38fee5a6b4657a6efe0581c0e3f35ffed87296ca691d5cd78cae6ae15bda85e4')
    check(DELTA/'projector.bf16', '1f32c11ac27a4d12f7c7abfbfb051858e6a1a8f13cace0886a9ed2289641955f')
    check(SOURCE, '6cd44c67e981611ef0945b393af677d09140da60187d563c1fc55607a8ad0e60')
    quant = c.CDLL(str(ROOT/'.cache/npu-runtime/lib/libggml-base.so')).ggml_quantize_chunk
    quant.restype = c.c_size_t
    quant.argtypes = [c.c_int,c.c_void_p,c.c_void_p,c.c_int64,c.c_int64,c.c_int64,c.c_void_p]
    with (DELTA/'musci.header').open('rb') as f:
        musci, start = tensors(f)
    parent = {canonical(k):v for k,v in musci.items()}
    raw = (DELTA/'projector.bf16').read_bytes()
    names = mapping()
    with SOURCE.open('rb') as base, (BASE/'model.safetensors').open('rb') as child:
        ai, origin = tensors(child)
        if len(parent) != len(musci) or parent.keys() != ai.keys() or len(ai) != 707:
            raise ValueError('incomplete name match')
        for k,v in parent.items():
            if v['dtype'] != 'BF16' or ai[k]['dtype'] != 'BF16' or v['shape'] != ai[k]['shape']:
                raise ValueError(k)
        _, gg, offset = header(base)
        edits = []
        for layer in (1,2):
            for field in ('bias','weight'):
                name = f'enc.proj{layer}.{field}'
                key = names[name]
                shape, kind, pos = gg[name]
                lo, hi = parent[key]['data_offsets']
                a = float32(raw[lo+start-628744056:hi+start-628744056])
                lo, hi = ai[key]['data_offsets']
                child.seek(origin+lo)
                b = float32(child.read(hi-lo))
                if a.size != math.prod(shape) or shape != ai[key]['shape']:
                    raise ValueError(key)
                candidate = encode(quant, interpolate(a,b,alpha), kind, shape[-1])
                base.seek(offset+pos)
                baseline = base.read(len(candidate))
                if encode(quant,b,kind,shape[-1]) != baseline:
                    raise ValueError('failed exact AISpeech reconstruction for '+key)
                edits.append((offset+pos,candidate))
                print(name, a.size, 'relative L2 delta', float(np.linalg.norm(a-b)/np.linalg.norm(a)),
                      'byte differences', np.count_nonzero(np.frombuffer(candidate,'u1') != np.frombuffer(baseline,'u1')))
        return edits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=['half','parent'])
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    edits = patches({'half':.5, 'parent':0.}[args.variant])
    if not args.write:
        return
    target = BASE/f'projector-{args.variant}.gguf'
    if target.exists() or shutil.disk_usage(BASE).free < SOURCE.stat().st_size + 4*1024**3:
        raise RuntimeError('existing target or insufficient space')
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        model = Path(tmp)/target.name
        shutil.copyfile(SOURCE,model)
        with model.open('r+b') as out:
            # Relabel this temporary experiment without shifting tensor offsets.
            original = b'AISpeech ASR 1206 Q8'
            label = f'ASR proj {args.variant} Q8'.encode().ljust(len(original))
            initial = out.read(512)
            if len(label) != len(original) or initial.count(original) != 1:
                raise ValueError('unexpected model label')
            out.seek(initial.index(original))
            out.write(label)
            for pos,raw in edits:
                out.seek(pos)
                out.write(raw)
        model.rename(target)
    print(target)


if __name__ == '__main__':
    main()
