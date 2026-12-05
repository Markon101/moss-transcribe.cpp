#!/usr/bin/env python3
"""Create public live controls, replay their PCM, and summarize a live run."""

import argparse
from array import array
import io
import json
import math
from pathlib import Path
import random
import signal
import statistics
import struct
import subprocess
import sys
import time
import wave

ROOT = Path(__file__).resolve().parents[2]
RATE = 16000
FRAME_BYTES = 640


def read_pcm(path):
    with wave.open(str(path), 'rb') as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f'{path} must be mono 16 kHz signed 16-bit WAV')
        return wav.readframes(wav.getnframes())


def silence(seconds):
    return bytes(round(seconds * RATE) * 2)


def fixtures(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    speech = read_pcm(ROOT / 'tests/fixtures/short.wav')
    rng = random.Random(72580)

    def sounds(seconds, sample):
        return array('h', (round(sample(i / RATE)) for i in range(seconds * RATE))).tobytes()

    def music(t):
        root = (110, 123.47, 146.83, 130.81)[int(t / 0.5) % 4]
        return 1800 * math.exp(-4 * (t % 0.5)) * sum(
            math.sin(2 * math.pi * t * root * ratio) for ratio in (1, 1.25, 1.5, 2)
        )

    def environment(t):
        fan = 150 * math.sin(2 * math.pi * 120 * t) + rng.gauss(0, 170)
        impact = 3400 * math.exp(-85 * (t % 1.1)) * rng.uniform(-1, 1)
        return fan + impact

    quiet = array('h', (round(x * 0.09) for x in array('h', speech))).tobytes()
    controls = {
        'silence': (silence(8), False, None),
        'music': (silence(1) + sounds(8, music) + silence(1), False, None),
        'environment': (silence(1) + sounds(8, environment) + silence(1), False, None),
        'quiet': (silence(1) + quiet + silence(2), True, 'bundled English reference attenuated 20.9 dB'),
        'boundaries': (silence(0.08) + speech[:96000] + silence(0.34) + speech[96000:]
                       + silence(0.08) + speech[:35200], True, 'bundled English with cut, pause and abrupt EOF'),
    }
    if args.espeak:
        phrases = (('es', 'Este es un ejemplo de prueba.'),
                   ('cmn', '今天我们测试实时语音转文字。'))
        utterances = []
        for voice, phrase in phrases:
            command = [args.espeak, f'--path={args.espeak_data}'] if args.espeak_data else [args.espeak]
            spoken = subprocess.run([*command, '-v', voice, '--stdout', phrase], check=True, stdout=subprocess.PIPE)
            with wave.open(io.BytesIO(spoken.stdout)) as wav:
                source_rate = wav.getframerate()
                if (wav.getnchannels(), wav.getsampwidth()) != (1, 2):
                    raise ValueError('Expected mono signed 16-bit WAV from eSpeak NG')
                samples = array('h', wav.readframes(wav.getnframes()))
            # Linear resampling is sufficient for these synthetic controls.
            pcm = array('h')
            for i in range(len(samples) * RATE // source_rate):
                index, fraction = divmod(i * source_rate, RATE)
                after = min(index + 1, len(samples) - 1)
                pcm.append(round((samples[index] * (RATE - fraction) + samples[after] * fraction) / RATE))
            utterances.append(pcm.tobytes())
        controls['multilingual'] = (silence(1) + (silence(1.5)).join(utterances) + silence(2),
                                    True, dict(phrases))

    manifest = {}
    for name, (pcm, has_speech, reference) in controls.items():
        with wave.open(str(output / f'{name}.wav'), 'wb') as wav:
            wav.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
            wav.writeframes(pcm)
        manifest[name] = {'seconds': len(pcm) / (RATE * 2), 'speech': has_speech, 'reference': reference}
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')


def replay(args):
    if args.wav:
        pcm = b''.join(read_pcm(path) for path in args.wav)
    else:
        speech = read_pcm(ROOT / 'tests/fixtures/short.wav')
        pcm = silence(2) + speech + silence(2) + speech[:96000] + silence(2)
    if not pcm or args.repeat < 1:
        raise ValueError('Replay needs PCM and a positive repetition count')
    started = time.monotonic()
    sent = 0
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    for _ in range(args.repeat):
        for offset in range(0, len(pcm), FRAME_BYTES):
            if args.paced:
                time.sleep(max(0, started + sent / (RATE * 2) - time.monotonic()))
            frame = pcm[offset:offset + FRAME_BYTES]
            sys.stdout.buffer.write(frame)
            if args.paced:
                sys.stdout.buffer.flush()
            sent += len(frame)


def percentiles(values):
    if not values:
        return None
    ordered = sorted(values)

    def quantile(p):
        i = p * (len(ordered) - 1)
        lo, hi = math.floor(i), math.ceil(i)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (i - lo)

    return {f'p{p}': round(quantile(p / 100), 5) for p in (50, 95, 99)} | {
        'mean': round(statistics.mean(ordered), 5), 'n': len(ordered),
    }


def report(args):
    rows = [json.loads(line) for line in (args.session / 'telemetry.jsonl').read_text().splitlines()]
    samples = [row for row in rows if row['event'] == 'sample']
    batches = [row['status'] for row in rows if row['event'] == 'batch_end']
    ok = [batch for batch in batches if not batch['child_exit']]
    status = next((row for row in rows if row['event'] == 'live_end'), {})
    metrics = {k: [row['metrics'][k] for row in samples if k in row['metrics']]
               for k in ('process_rss_mib', 'process_cpu_pct', 'live_worker_idle_cpu_pct',
                         'live_parent_cpu_pct', 'live_capture_cpu_pct', 'live_worker_fds',
                         'live_parent_fds', 'live_capture_fds', 'battery_C', 'HMX_hot_C',
                         'HVX_hot_C', 'battery_charge_uAh')}
    monotonic_s = sum(row.get('energy_covered_s', 0) for row in samples)
    energy = sum(row.get('interval_energy_J', 0) for row in samples) if monotonic_s else None
    states = {row['battery'].get('status') for row in samples if row.get('battery', {}).get('status')}
    gauge = metrics['battery_charge_uAh']
    charge = (gauge[0] - gauge[-1]) / 1000 if len(gauge) > 1 and states == {'DISCHARGING'} else None
    recorded = status.get('recorded_audio_s')
    voiced = status.get('voiced_audio_s')
    audio_s = sum(batch['audio_s'] for batch in ok)
    wall_s = sum(batch['wall_s'] for batch in ok)
    summary = {
        'status': {key: status.get(key) for key in (
            'recorded_audio_s', 'voiced_audio_s', 'first_pcm_s', 'max_pipe_read_gap_s',
            'ingest_s', 'vad_s', 'segmentation_s', 'chunks_decoded', 'segments_finalized',
            'queue_peak_chunks', 'dropped_audio_s', 'capture_interruptions', 'AAudio capture',
            'unprocessed_queue_audio_s', 'worker_exit')},
        'rtf': wall_s / audio_s if audio_s else None,
        'latency_s': {key: percentiles([batch[key] for batch in ok if key in batch])
                      for key in ('wall_s', 'result_latency_s', 'voice_to_delivery_s', 'endpoint_wait_s',
                                  'queued_s', 'pcm_write_s', 'delivery_s')},
        'sampled': {key: {'first': series[0], 'last': series[-1], 'peak': max(series),
                          'mean': statistics.mean(series), 'n': len(series)}
                    for key, series in metrics.items() if series},
        'foreground_samples': sum(row.get('foreground') is True for row in samples),
        'samples': len(samples),
        'energy_J': energy,
        'energy_covered_s': monotonic_s,
        'energy_J_per_recorded_min': energy * 60 / recorded if energy is not None and recorded else None,
        'energy_J_per_vad_voiced_min': energy * 60 / voiced if energy is not None and voiced else None,
        'charge_consumed_mAh_observed': charge,
    }
    print(json.dumps(summary, indent=2))


def compare(args):
    from transcribe_live import worker_environment

    short = read_pcm(ROOT / 'tests/fixtures/short.wav')
    long = read_pcm(ROOT / 'tests/fixtures/long.wav')[:21 * RATE * 2]
    windows = (short[:RATE * 2], short, long, short[:RATE * 2], short[128000:288000], short, silence(1))
    controls = [
        ('original', args.baseline, args.model, False, False),
        ('current-control', args.current, args.model, False, False),
        ('reuse', args.current, args.model, True, False),
        ('fast-audio', args.current, args.model, False, True),
        ('combined', args.current, args.model, True, True),
    ]
    if args.second_model:
        controls.append(('second-model', args.current, args.second_model, True, True))
    env = worker_environment(args)
    for name in ('MTD_AUDIO_CACHE_DIR', 'MTD_LIVE_PARENT_PID'):
        env.pop(name, None)
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = None
    for name, executable, model, reuse, fast_audio in controls:
        with (args.output / f'{name}.engine.log').open('wb') as log:
            started = time.monotonic()
            command = [str(executable.resolve()), 'stream', str(model.resolve()), '--max-new', '256']
            with subprocess.Popen(command, env=env | {'MTD_LIVE_REUSE': str(int(reuse)),
                                                      'MTD_LIVE_FAST_AUDIO': str(int(fast_audio))},
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log) as worker:
                try:
                    if json.loads(worker.stdout.readline()) != {'ready': True}:
                        raise ValueError('Resident worker did not return ready')
                    startup = time.monotonic() - started
                    results, seconds = [], []
                    for pcm in windows:
                        started = time.monotonic()
                        worker.stdin.write(struct.pack('<I', len(pcm) // 2))
                        worker.stdin.write(pcm)
                        worker.stdin.flush()
                        results.append(json.loads(worker.stdout.readline()))
                        seconds.append(time.monotonic() - started)
                    worker.stdin.close()
                    if worker.wait(timeout=10):
                        raise ValueError('Resident worker failed during shutdown')
                finally:
                    if worker.poll() is None:
                        worker.kill()
        if baseline is None:
            baseline = results
        summary = {'arm': name, 'startup_s': startup, 'latency_s': percentiles(seconds),
                   'request_s': seconds, 'matching_original': [a == b for a, b in zip(baseline, results)],
                   'repeated_short_matches': results[0] == results[3], 'answers': results}
        (args.output / f'{name}.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
        print(name, summary['latency_s'], summary['matching_original'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    create = commands.add_parser('fixtures')
    create.set_defaults(run=fixtures)
    create.add_argument('output', type=Path)
    create.add_argument('--espeak', help='eSpeak NG executable for Spanish and Mandarin controls')
    create.add_argument('--espeak-data', help='Parent directory of espeak-ng-data, if nonstandard')
    play = commands.add_parser('replay')
    play.set_defaults(run=replay)
    play.add_argument('wav', nargs='*', type=Path)
    play.add_argument('--repeat', type=int, default=1)
    play.add_argument('--paced', action=argparse.BooleanOptionalAction, default=True)
    inspect = commands.add_parser('report')
    inspect.set_defaults(run=report)
    inspect.add_argument('session', type=Path)
    workers = commands.add_parser('compare-workers')
    workers.set_defaults(run=compare, profile_stages=True, ephemeral=False)
    workers.add_argument('output', type=Path)
    workers.add_argument('--baseline', type=Path, required=True)
    workers.add_argument('--current', type=Path, default=ROOT / 'build/moss-transcribe')
    workers.add_argument('--runtime', type=Path, default=ROOT / '.cache/npu-runtime')
    workers.add_argument('--model', type=Path, required=True)
    workers.add_argument('--second-model', type=Path)
    workers.add_argument('--device', choices=('htp', 'cpu'), default='htp')
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
