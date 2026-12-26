"""Build one pinned AISpeech 1206 Q8_0 for the sibling transcribe.cpp CLI.

Reuse the verified Qwen template's frontend, tokenizer and tensor layout.
Read name tables as literals. Never import external Python model code.
"""
import ast
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / '.cache/asr'
CONVERTER = ROOT.parents[1] / 'transcribe.cpp/scripts/convert-qwen3_asr.py'


def check(path, sha):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != sha:
            raise ValueError(f'unexpected revision of {path}')


def mapping():
    check(CONVERTER, '6ff20ae62d9671fbab70902ce4316ad53dc2031c0144a3ea70647a0230d22b9f')
    tables = {n.target.id: ast.literal_eval(n.value) for n in ast.parse(CONVERTER.read_text()).body
              if isinstance(n, ast.AnnAssign) and n.target.id.endswith('_TABLE')}
    result = {}
    for family, source, dest, layers in [('AUDIO','audio_tower','enc',24),
                                         ('TEXT','language_model','dec',28)]:
        for name, target in tables[family+'_TOP_TABLE']:
            key = name.replace('thinker.model.', 'model.language_model.').replace('thinker.', 'model.')
            key = key.replace('model.audio_tower.proj', 'model.multi_modal_projector.linear_')
            result[target] = key
        for i in range(layers):
            for name, target in tables[family+'_BLOCK_TABLE']:
                result[f'{dest}.blocks.{i}.{target}'] = f'model.{source}.layers.{i}.{name}'
    return result


def header(f):
    def num(fmt):
        return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]

    def string():
        return f.read(num('Q')).decode()

    def value(t):
        if t == 8:
            return string()
        if t == 9:
            k = num('I')
            return [value(k) for _ in range(num('Q'))]
        return num('BbHhIif?xxQqd'[t])

    if f.read(8) != b'GGUF\x03\0\0\0':
        raise ValueError('expected GGUF v3')
    count, keys = num('Q'), num('Q')
    meta = {string():value(num('I')) for _ in range(keys)}
    tensors = {}
    for _ in range(count):
        name = string()
        dims = [num('Q') for _ in range(num('I'))]
        tensors[name] = (dims[::-1], num('I'), num('Q'))
    return meta, tensors, (f.tell()+31)//32*32


def verify(meta, tensors, names, weights):
    tokenizer = json.loads((BASE/'tokenizer.json').read_bytes())
    vocab = tokenizer['model']['vocab']
    vocab.update({t['content']:t['id'] for t in tokenizer['added_tokens']})
    if any(meta['tokenizer.ggml.tokens'][i] != t for t,i in vocab.items()) or \
            meta['tokenizer.ggml.merges'] != [' '.join(m) for m in tokenizer['model']['merges']]:
        raise ValueError('tokenizer mismatch')
    if set(tensors) != names.keys() | {'frontend.window','frontend.mel_filterbank'} or \
            set(names.values()) != weights.keys() or len(names) != len(weights):
        raise ValueError('incomplete mapping')
    for target, source in names.items():
        shape, kind, _ = tensors[target]
        w = weights[source]
        lo, hi = w['data_offsets']
        if w['dtype'] != 'BF16' or shape != w['shape'] or kind not in (0,8) or hi-lo != 2*math.prod(shape):
            raise ValueError(target)
    print(f'validated {len(names)} weights, {len(vocab)} tokens and {len(meta["tokenizer.ggml.merges"])} merges')


def convert():
    names = mapping()
    for file, sha in [('qwen.gguf','9a0d81792dfea2d5f278b8a63deb3ea6e02139ce42c2301f32ea19c4f77526b7'),
                      ('tokenizer.json','bd2a97b55c8f7f9c328c73ee9b9178771037e9f566dfca8e238a063d41cbac92'),
                      ('config.json','be0128fac6da0acedf2e8542e67604a981ea86134973ac9b95008af785359602'),
                      ('processor_config.json','bc0b230081b44e629dd5b9045b78495615c1831b4b9f4cffe97bd37e82a6156a'),
                      ('model.safetensors','0f278fd48bb65972097d667c2903f1d47f6edf7237027ec65a6f7ee38ae30801')]:
        check(BASE/file, sha)
    quant = c.CDLL(str(ROOT/'.cache/npu-runtime/lib/libggml-base.so')).ggml_quantize_chunk
    quant.restype = c.c_size_t
    quant.argtypes = [c.c_int,c.c_void_p,c.c_void_p,c.c_int64,c.c_int64,c.c_int64,c.c_void_p]
    dest = BASE/'aispeech.gguf'
    if dest.exists():
        raise FileExistsError(dest)
    partial = BASE/'aispeech.gguf.part'
    with (BASE/'qwen.gguf').open('rb') as template, (BASE/'model.safetensors').open('rb') as src:
        weights = json.loads(src.read(int.from_bytes(src.read(8),'little')))
        weights.pop('__metadata__')
        origin = src.tell()
        meta, tensors, offset = header(template)
        verify(meta, tensors, names, weights)
        template.seek(0)
        raw = template.read(offset)
        # Preserve the deployment profile including Qwen's English prompt.
        for key, text in [('general.name','AISpeech ASR 1206 Q8'),('general.author','AISpeech'),
                          ('general.organization','AISpeech'),('general.basename','aispeech-asr-1206'),
                          ('general.repo_url','https://huggingface.co/AISpeech/aispeech-ASR-1206-hf')]:
            def field(s):
                return struct.pack('<Q',len(s.encode()))+s.encode()
            prefix = field(key)+struct.pack('<I',8)
            old = prefix+field(meta[key])
            if raw.count(old) != 1:
                raise ValueError(key)
            raw = raw.replace(old,prefix+field(text))
        # Recover the exact tensor directory end after metadata length changes.
        import io
        stream = io.BytesIO(raw)
        _, _, start = header(stream)
        with partial.open('xb') as out:
            out.write(raw[:stream.tell()])
            for name,(shape,kind,pos) in tensors.items():
                out.seek(start+pos)
                if name not in names:
                    template.seek(offset+pos)
                    out.write(template.read(math.prod(shape)*4))
                    continue
                src.seek(origin+weights[names[name]]['data_offsets'][0])
                # Convert whole rows in bounded chunks, including the tied embedding.
                width = shape[-1]
                remaining = math.prod(shape)//width
                while remaining:
                    rows = min(remaining, 1048576//width)
                    size = rows*width
                    bits = np.frombuffer(src.read(2*size),dtype='<u2').astype('<u4')
                    x = (bits << 16).view('<f4')
                    if x.size != size or not np.isfinite(x).all():
                        raise ValueError(name)
                    if kind == 8:
                        if width%32:
                            raise ValueError(name)
                        block = np.empty(size//32*34, dtype=np.uint8)
                        if quant(8,x.ctypes.data,block.ctypes.data,0,rows,width,None) != block.size:
                            raise ValueError(name)
                        out.write(block)
                    else:
                        out.write(x)
                    remaining -= rows
            out.truncate(start+(BASE/'qwen.gguf').stat().st_size-offset)
    partial.rename(dest)
    print(dest)


if __name__ == '__main__':
    convert()
