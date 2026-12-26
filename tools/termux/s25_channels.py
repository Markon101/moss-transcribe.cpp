"""Analyze stereo AAudio PCM16LE at 48 kHz and optionally export matched ASR inputs."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

RATE = 48000


def analyze(samples):
    """GCC-PHAT at 234 Hz to 9.375 kHz. Negative lag means channel 0 leads."""
    x = samples.astype(float)
    x -= x.mean(axis=0)
    frames = x[:len(x)//960*960].reshape(-1, 960, 2)
    if not len(frames) or np.min(x.std(axis=0)) == 0:
        raise ValueError('need at least 20 ms with two non-silent channels')
    spectra = np.fft.rfft(frames*np.hanning(960)[None, :, None], n=2048, axis=1)
    cross = spectra[:, :, 0] * spectra[:, :, 1].conj()
    cross[:, :10] = 0
    cross[:, 400:] = 0
    correlation = np.fft.irfft(cross/(np.abs(cross)+1e-6))
    lags = np.arange(-24, 25)
    peaks = lags[np.argmax(np.abs(correlation[:, lags]), axis=1)]
    loud = np.argsort((frames**2).mean(axis=(1, 2)))[-max(1, len(frames)*2//5):]
    hist = np.bincount(peaks[loud]+24, minlength=49)
    lag = int(hist.argmax())-24
    shifted = align(x[:, 1], lag)
    return dict(lag_samples=lag, lag_us=lag*1e6/RATE, votes=int(hist.max()),
                windows=len(loud), rms=x.std(axis=0).tolist(),
                correlation=float(np.corrcoef(x.T)[0, 1]),
                aligned_correlation=float(np.corrcoef(x[:, 0], shifted)[0, 1]),
                equal_fraction=float(np.mean(samples[:, 0] == samples[:, 1])))


def align(second, lag):
    return np.pad(second, 24)[24-lag:24-lag+len(second)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path)
    p.add_argument('ranges', nargs='+', help='start,end in seconds')
    p.add_argument('--export', type=Path, help='new private directory for 16 kHz WAVs')
    args = p.parse_args()
    audio = np.fromfile(args.raw, dtype='<i2').reshape(-1, 2)
    if args.export:
        args.export.mkdir(mode=0o700)
    for i, span in enumerate(args.ranges):
        a, b = [round(float(t)*RATE) for t in span.split(',')]
        if not 0 <= a < b <= len(audio):
            p.error(f'invalid range {span}')
        data = audio[a:b]
        result = analyze(data)
        print(json.dumps(dict(span=span, **result)))
        if args.export:
            left, right = data.astype(float).T
            for tag, samples in dict(ch0=left, ch1=right, mean=(left+right)/2,
                                     aligned=(left+align(right, result['lag_samples']))/2).items():
                subprocess.run(['ffmpeg', '-v', 'error', '-n', '-f', 's16le', '-ar', str(RATE),
                                '-ac', '1', '-i', 'pipe:0', '-ar', '16000',
                                str(args.export/f'{i}-{tag}.wav')],
                               input=np.rint(samples).astype('<i2').tobytes(), check=True)


if __name__ == '__main__':
    main()
