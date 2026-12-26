"""Run the fixed S25 accuracy pilot, one monitored fresh process per WAV."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from score_asr import rows, score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools/termux'))
from run import child_status, foreground, memory, runtime_environment
from telemetry import DeviceMonitor

BASE = ROOT / '.cache/asr'
MODELS = {'moss': ROOT.parent / 'models/moss-transcribe-q8_0.gguf',
          'moss4': ROOT.parent / 'models/moss-transcribe-q4_0.gguf',
          'half': BASE / 'projector-half.gguf', 'parent': BASE / 'projector-parent.gguf',
          'qwen': BASE / 'qwen.gguf', 'aispeech': BASE / 'aispeech.gguf'}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def measure(folder, key, command, env, minimum, monitor):
    if not foreground() or memory()['MemAvailable'] < minimum:
        raise RuntimeError(f'need foreground and {minimum} MiB available, saw {memory()}')
    samples = []
    with (folder / (key+'.out')).open('w') as out, (folder / (key+'.err')).open('w') as err, \
            (folder / (key+'.jsonl')).open('w') as log:
        print(json.dumps(dict(command=command, memory=memory())), file=log, flush=True)
        start = time.monotonic()
        proc = subprocess.Popen(command, env=env, stdout=out, stderr=err)
        try:
            while proc.poll() is None:
                host = memory() | child_status(proc.pid)
                host.update(elapsed=time.monotonic()-start, foreground=foreground(proc.pid))
                if proc.poll() is not None:
                    break
                if not host['foreground'] or 'Cpus_allowed_list' not in host:
                    print(json.dumps(dict(invalid_host=host)), file=log, flush=True)
                    if 'VmRSS' in host:
                        raise RuntimeError(f'foreground or CPU list lost {host}')
                    proc.wait(timeout=.1)
                    break
                if host['MemAvailable'] < 768 or host['elapsed'] > 120:
                    raise RuntimeError(f'memory floor or timeout {host}')
                samples.append(host)
                hardware = monitor.sample(proc.pid, host) if len(samples) % 5 == 1 else None
                print(json.dumps(dict(host=host, hardware=hardware)), file=log, flush=True)
                try:
                    proc.wait(timeout=.1)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        wall = time.monotonic()-start
        print(json.dumps(dict(exit=proc.returncode, wall_s=wall)), file=log)
    if proc.returncode or not samples or not foreground():
        raise RuntimeError(f'{key} failed or lost foreground, see {folder}')
    rss = [int(s['VmRSS'].split()[0])/1024 for s in samples if s.get('VmRSS')]
    return dict(wall_s=wall, peak_rss_mib=max(rss, default=None),
                allowed=sorted({s['Cpus_allowed_list'] for s in samples}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name', choices=MODELS)
    p.add_argument('folder', type=Path)
    p.add_argument('--continue-from', type=Path, help='reuse matching completed clips in a fresh directory')
    p.add_argument('--suite', choices=['pilot','array','names','drugs','replicate'], default='pilot')
    args = p.parse_args()
    suite = BASE / args.suite
    model, folder = MODELS[args.name], args.folder
    moss = args.name.startswith('moss')
    binary = (ROOT / 'build/moss-transcribe' if moss else
              ROOT.parents[1] / 'transcribe.cpp/build/bin/transcribe-cli')
    refs = rows(suite / 'manifest.jsonl')
    for key, ref in refs.items():
        if ref['split'] != (args.suite if args.suite in ('names', 'drugs', 'replicate') else 'pilot') or digest(suite / (key+'.wav')) != ref['sha256']:
            raise ValueError(key)
    folder.mkdir(parents=True, exist_ok=False)
    env = None
    if moss:
        env = runtime_environment(ROOT / '.cache/npu-runtime')
        for k in list(env):
            if k.startswith('MTD_'):
                del env[k]
        env.update(MTD_DEVICE='HTP0', MTD_HTP_ENCODER='htp', MTD_THREADS='4',
                   MTD_MEL_THREADS='4', MTD_NO_CLI_SPEED='1', MTD_HTP_TILE='768',
                   MTD_HTP_CONV_TILE='512', MTD_HTP_FAST_GELU='1',
                   MTD_HTP_PACKED_PROJECTIONS='1', MTD_HTP_HOST_ARGMAX='1',
                   MTD_HTP_HOST_GATHER='1', MTD_HTP_FUSED_SWIGLU='1',
                   MTD_FLASH_ATTN='1', MTD_HTP_FLASH_ATTN='1', MTD_ENCODER_FLASH_ATTN='1')
    info = dict(model=digest(model), binary=digest(binary), manifest=digest(suite / 'manifest.jsonl'),
                profile={k:v for k,v in (env or {}).items() if k.startswith(('GGML_', 'MTD_'))})
    (folder / 'profile.json').write_text(json.dumps(info, indent=2))
    monitor = DeviceMonitor(battery_ipc=False)
    output = folder / 'results.jsonl'
    prior = {}
    if args.continue_from:
        if json.loads((args.continue_from/'profile.json').read_text()) != info:
            raise ValueError('profile changed')
        prior = rows(args.continue_from/'results.jsonl')
        if not prior.keys() <= refs.keys():
            raise ValueError('unexpected prior IDs')
        (folder/'parent.txt').write_text(str(args.continue_from.resolve()))
    with output.open('x') as log:
        for key in refs:
            if key in prior:
                print(json.dumps(prior[key]), file=log, flush=True)
                continue
            wav = suite / (key+'.wav')
            if moss:
                cmd = [str(binary),'transcribe',str(model),str(wav),'--max-new','128','--format','json']
            else:
                listing = folder / (key+'.list')
                listing.write_text(str(wav)+'\n')
                cmd = [str(binary),'-m',str(model),'--backend','cpu','--threads','4',
                       '--n-ctx','512','-l','en','--batch',str(listing),'--batch-jsonl']
            stats = measure(folder, key, cmd, env, 2560 if moss else 3200, monitor)
            raw = (folder / (key+'.out')).read_text()
            if moss:
                result = json.loads(raw)
                if 'backend=HTP0' not in (folder / (key+'.err')).read_text():
                    raise RuntimeError('unconfirmed HTP backend')
                text = ' '.join(s['text'] for s in result)
            else:
                header, result = map(json.loads, raw.splitlines())
                if header.get('type') != 'batch_header' or 'using cpu backend (strict)' not in (folder / (key+'.err')).read_text():
                    raise RuntimeError('unconfirmed CPU backend')
                if result.get('error') or result['file'] != str(wav):
                    raise RuntimeError(result)
                text = result['text']
            print(json.dumps(dict(id=key, text=text, status='ok', **stats)), file=log, flush=True)
    print(json.dumps(score(refs, rows(output)), indent=2))


if __name__ == '__main__':
    main()
