"""Investigate an empty MOSS segment result on a pinned, synthetic speech clip."""
import argparse
from pathlib import Path
import json
import wave

from run_asr_pilot import BASE, MODELS, ROOT, DeviceMonitor, digest, measure, runtime_environment


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--baseline',type=Path,default=BASE/'drugs-m4')
    args=p.parse_args()
    folder=args.folder
    src=BASE/'drugs/drug-9.wav'
    if digest(src)!='e3d24ccac3e06e0f55e52daa17ceddaae5f6e10f539f3e19a071540e4cb9d628':
        raise ValueError('unexpected WAV')
    with wave.open(str(src)) as w:
        x=w.readframes(w.getnframes())
    baseline=json.loads((args.baseline/'profile.json').read_text())
    binary=ROOT/'build/moss-transcribe'
    if digest(binary)!=baseline['binary'] or digest(MODELS['moss4'])!=baseline['model']:
        raise ValueError('baseline changed')
    folder.mkdir()
    env=runtime_environment(ROOT/'.cache/npu-runtime')
    env.update(baseline['profile'],MTD_TIMING='1')
    monitor=DeviceMonitor(battery_ipc=False)
    for model in ('moss4','moss'):
        for ms in (0,400):
            label=f'{model}-{ms}'
            wav=folder/(label+'.wav')
            with wave.open(str(wav),'wb') as w:
                w.setparams((1,2,16000,0,'NONE','NONE'))
                w.writeframes(bytes(ms*32)+x+bytes(ms*32))
            cmd=[str(binary),'transcribe',str(MODELS[model]),str(wav),'--max-new','128','--format','text']
            measure(folder,label,cmd,env,2560,monitor)
            if 'backend=HTP0' not in (folder/(label+'.err')).read_text():
                raise RuntimeError('unconfirmed HTP')
            print(label,(folder/(label+'.out')).read_text().strip(),flush=True)


if __name__=='__main__':
    main()
