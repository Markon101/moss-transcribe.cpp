"""Offline stereo delay experiment. No device access, model calls or audio writes."""
from collections import Counter
from pathlib import Path
import argparse
import json
import wave

import numpy as np


def track(x, rate, gated=False):
    """Estimate delays in 20 ms blocks. Positive delay means channel one arrives later."""
    block = rate//50
    limit = round(rate*.00046)
    nfft = 2 ** (2*block-1).bit_length()
    freq = np.fft.rfftfreq(nfft,1/rate)
    band = (freq>=250) & (freq<=7200)
    grid = np.arange(-limit,limit+1)
    hist = np.zeros(len(grid))
    window = np.hanning(block)[:,None]
    lag = 0
    for start in range(0,len(x),block):
        frame = x[start:start+block]
        if len(frame)==block:
            spectra = np.fft.rfft(frame*window,n=nfft,axis=0)
            cross = spectra[:,1]*spectra[:,0].conj()
            phased = cross / np.maximum(np.abs(cross),1e-10)
            corr = np.fft.irfft(phased*band)[grid]*nfft/(2*band.sum())
            if gated:
                # Pause steering on quiet blocks. A low first block helps initialization.
                power = float(np.mean(frame**2))
                floor = min(power, floor*1.003) if start else power
                if power < max(1., 2.*floor):
                    yield lag
                    continue
            hist = .8*hist + .2*corr
            peak = np.argmax(hist)
            if hist[peak]>.065 and hist[peak]-hist[lag+limit]>.025:
                lag = int(grid[peak])
        yield lag


def render(x, rate, delays):
    # Allow one fixed extra lag window for either direction and fade changes.
    block = rate//50
    result = np.empty(len(x))
    old = 0
    for i, lag in enumerate(delays):
        ix = np.arange(i*block,min((i+1)*block,len(x)))
        fade = np.minimum(np.arange(len(ix))/(rate*.005),1)
        def shift(d):
            j = ix+d
            return np.where((j>=0)&(j<len(x)),x[j.clip(0,len(x)-1),1],0)
        result[ix] = .5*(x[ix,0]+(1-fade)*shift(old)+fade*shift(lag))
        old = lag
    return result


def simulated(path, gated=False, moving=False):
    for ref in map(json.loads,(path/'manifest.jsonl').read_text().splitlines()):
        if ref['condition']!='original':
            continue
        with wave.open(str(path/(ref['id']+'.wav'))) as f:
            assert (f.getframerate(),f.getnchannels(),f.getsampwidth()) == (16000,1,2)
            clean = np.frombuffer(f.readframes(f.getnframes()),'<i2').astype(float)
        energy = np.mean(clean**2)
        if moving:
            # Repeat the target from opposite ends, half a second apart.
            gap = np.zeros(8000)
            target = np.concatenate([clean,gap,clean])
            other = np.concatenate([np.roll(clean,4),gap,np.roll(clean,-4)])
            other[:4] = 0
            other[-4:] = 0
            rng = np.random.default_rng(int(ref['source'])+111)
            x = np.stack((target,other),axis=1) + rng.standard_normal((len(target),2))*np.sqrt(energy*10**.5)
            estimates = list(track(x,16000,gated))
            estimated = render(x,16000,estimates)
            gain = np.mean((x.mean(axis=1)-target)**2)/np.mean((estimated-target)**2)
            yield dict(source=ref['source'],gain_db=float(10*np.log10(gain)),
                       changes=sum(i!=j for i,j in zip(estimates,estimates[1:])))
            continue
        rng = np.random.default_rng(int(ref['source']))
        for delay in (4,-4,0):
            noise = rng.standard_normal((2,len(clean)+4))
            noise *= np.sqrt(energy/(10**(-5/10)*np.mean(noise**2,axis=1,keepdims=True)))
            shifted = np.roll(clean,delay)
            if delay>0:
                shifted[:delay] = 0
            if delay<0:
                shifted[delay:] = 0
            x = np.stack([clean,shifted],axis=1)+noise[:,:len(clean)].T
            estimates = list(track(x,16000,gated))
            mixes = {'single':x[:,0], 'mean':x.mean(axis=1),
                     'estimated':render(x,16000,estimates),
                     'known':render(x,16000,[delay]*len(estimates))}
            scores = {k:float(10*np.log10(energy/np.mean((y-clean)**2))) for k,y in mixes.items()}
            yield dict(source=ref['source'],delay=delay,**scores)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,default=Path('.cache/asr/pilot'))
    p.add_argument('--stereo',type=Path,help='Optional consented 48 kHz stereo s16le file')
    p.add_argument('--span',action='append',default=[],help='start,end seconds')
    p.add_argument('--gated',action='store_true')
    p.add_argument('--moving',action='store_true')
    args=p.parse_args()
    for case in simulated(args.pilot,args.gated,args.moving):
        print(json.dumps(case))
    if args.stereo:
        x=np.fromfile(args.stereo,'<i2').astype(float).reshape(-1,2)
        for span in args.span:
            a,b=[round(float(t)*48000) for t in span.split(',')]
            if not 0<=a<b<=len(x):
                p.error('invalid span')
            lags=list(track(x[a:b],48000,args.gated))
            print(json.dumps(dict(span=span,top=Counter(lags).most_common(5),
                changes=sum(i!=j for i,j in zip(lags,lags[1:])))))
