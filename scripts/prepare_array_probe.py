"""Controlled two-channel simulation using only the six public pilot sources."""
import hashlib
import json
from pathlib import Path
import wave

import numpy as np

BASE = Path(__file__).resolve().parents[1] / '.cache/asr'
DELAY = 4  # 250 us at 16 kHz. Known target delay, no room reflections.


def write(path, samples):
    with wave.open(str(path), 'wb') as w:
        w.setparams((1, 2, 16000, 0, 'NONE', 'NONE'))
        w.writeframes(np.rint(samples).astype('<i2').tobytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = BASE / 'array'
    out.mkdir(exist_ok=True)
    manifest = []
    for line in (BASE/'pilot/manifest.jsonl').read_text().splitlines():
        ref = json.loads(line)
        if ref['condition'] != 'original':
            continue
        path = BASE/'pilot'/(ref['id']+'.wav')
        if hashlib.sha256(path.read_bytes()).hexdigest() != ref['sha256']:
            raise ValueError(path)
        with wave.open(str(path)) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(float)
        rng = np.random.default_rng(int(ref['source']))
        noise = rng.standard_normal((2, len(x)+DELAY))
        noise *= np.sqrt(np.mean(x*x) / (10**(-5/10)*np.mean(noise**2, axis=1, keepdims=True)))
        left = x+noise[0,:len(x)]
        right = np.pad(x, (DELAY,0))+noise[1]
        aligned = (left+right[DELAY:])/2
        variants = dict(single=left, unaligned=(left+right[:len(x)])/2, aligned=aligned)
        scale = min(1., 32767/max(np.max(np.abs(a)) for a in variants.values()))
        # A duplicate channel must produce exactly the single-channel input.
        np.testing.assert_array_equal((left+left)/2, left)
        for condition, samples in variants.items():
            key = ref['source']+'-'+condition
            sha = write(out/(key+'.wav'), samples*scale)
            error = np.rint(samples*scale)-x*scale
            snr = 10*np.log10(np.sum((x*scale)**2)/np.sum(error**2))
            manifest.append(dict(ref, id=key, condition=condition, sha256=sha,
                                 signal_to_error_db=float(snr)))
    (out/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in manifest))


if __name__ == '__main__':
    main()
