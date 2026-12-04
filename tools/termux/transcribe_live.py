#!/usr/bin/env python3
"""Continuously transcribe a Termux microphone with a resident MOSS worker."""

import argparse
from array import array
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time

from live_audio import ChunkQueue, Deduplicator, Segmenter, VoiceDetector, rounded_frames
from live_capture import PRESETS, open_source, stop_process
from observatory import Display, SessionLog, display_enabled, event, new_folder, options, sampled_event
from run import ROOT, child_status, foreground, memory, runtime_environment
from telemetry import DeviceMonitor
from transcribe_links import DECODER_SWITCHES, OPTIMIZED_ENCODER_TUNING, SAMPLE_RATE, timestamp

MODEL_NAME = 'moss-transcribe-q4_0.gguf'
DEFAULT_MODEL = next((folder / MODEL_NAME for folder in (ROOT / 'models', ROOT.parent / 'models')
                      if (folder / MODEL_NAME).is_file()), ROOT / 'models' / MODEL_NAME)
DEFAULT_OUTPUT = Path('/sdcard/STT')


class Capture:
    def __init__(self, source, stopper, limit, sink):
        self.source = source
        self.stopper = stopper
        self.limit = max(1, round(limit * SAMPLE_RATE)) * 2 if limit > 0 else 0
        self.sink = sink
        self.bytes = self.reads = 0
        self.max_gap = 0.0
        self.zeros = self.max_zeros = 0
        self.first = self.last = None
        self.error = None

    @property
    def seconds(self):
        return self.bytes // 2 / SAMPLE_RATE

    def consume(self, data):
        now = time.monotonic()
        if self.last is None:
            self.first = now
        else:
            self.max_gap = max(self.max_gap, now - self.last)
        self.last = now
        if self.limit:
            data = data[:self.limit - self.bytes]
        self.bytes += len(data)
        self.reads += 1
        if data:
            self.zeros = 0 if any(data) else self.zeros + len(data)
            self.max_zeros = max(self.zeros, self.max_zeros)
            self.sink(data)

    def run(self):
        started = time.monotonic()
        stopped_at = None
        try:
            if self.source.initial:
                self.consume(bytes(self.source.initial))
                self.source.initial.clear()
            while True:
                limited = self.limit and self.bytes >= self.limit
                if (self.stopper.is_set() or limited) and stopped_at is None:
                    stopped_at = time.monotonic()
                    self.source.stop()
                    if self.source.process is None or limited:
                        break
                data = self.source.read()
                if data == b'':
                    if stopped_at is None and self.source.process:
                        raise ValueError(f'{self.source.name} microphone stream ended unexpectedly')
                    break
                if data:
                    self.consume(data)
                now = time.monotonic()
                if stopped_at is not None and now - stopped_at > 9:
                    raise ValueError('Microphone shutdown did not drain within nine seconds')
                if stopped_at is None and now - (self.last or started) > 10:
                    raise ValueError('Microphone stopped delivering PCM for ten seconds')
        except (OSError, ValueError) as error:
            self.error = str(error)
        finally:
            try:
                self.source.close()
            except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                self.error = self.error or str(error)
            self.error = self.error or getattr(self.source, 'error', None)

    def stats(self):
        return {'capture': self.source.name, 'recorded_audio_s': self.seconds,
                'read_blocks': self.reads, 'first_pcm_s': self.source.first_read_s,
                'max_pipe_read_gap_s': round(self.max_gap, 6),
                'observed_span_s': round(self.last - self.first, 6) if self.last is not None else None,
                'max_digital_silence_s': self.max_zeros / (2 * SAMPLE_RATE),
                'capture_error': self.error}


class Inference:
    def __init__(self, process, chunks, results, timeout):
        self.process = process
        self.chunks = chunks
        self.results = results
        self.timeout = timeout
        self.deadline = time.monotonic() + timeout
        self.busy = True
        self.error = None
        self.unfinished = None

    def response(self):
        line = self.process.stdout.readline()
        if not line:
            raise ValueError('Resident MOSS worker disconnected; see engine.log')
        answer = json.loads(line)
        if not isinstance(answer, dict):
            raise ValueError('Invalid resident MOSS response; see engine.log')
        return answer

    def run(self):
        worker = self.process
        try:
            if self.response() != {'ready': True}:
                raise ValueError('Resident MOSS worker did not become ready')
            self.deadline = None
            self.busy = False
            self.results.put(('ready', None))
            while (chunk := self.chunks.get()) is not None:
                self.unfinished = chunk
                started = time.monotonic()
                self.deadline = started + self.timeout
                self.busy = True
                worker.stdin.write(struct.pack('<I', len(chunk.pcm) // 2))
                worker.stdin.write(chunk.pcm)
                worker.stdin.flush()
                answer = self.response()
                finished = time.monotonic()
                self.busy = False
                self.deadline = None
                self.results.put(('transcription', (chunk, answer, started, finished)))
                self.unfinished = None
            worker.stdin.close()
            self.deadline = time.monotonic() + 5
            if worker.wait(timeout=5):
                raise ValueError('Resident MOSS worker failed during shutdown; see engine.log')
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            self.error = str(error)
            self.results.put(('error', self.error))
        finally:
            stop_process(worker)
            worker.stdin.close()
            worker.stdout.close()
            self.busy = False
            self.deadline = None


def worker_environment(args):
    env = runtime_environment(args.runtime)
    env.update(MTD_DEVICE='HTP0' if args.device == 'htp' else 'cpu',
               MTD_HTP_ENCODER=args.device, MTD_NO_CLI_SPEED='1')
    if args.device == 'htp':
        env.update(MTD_HTP_FLASH_ATTN='1', MTD_FLASH_ATTN='1', MTD_ENCODER_FLASH_ATTN='1')
        for name, value in OPTIMIZED_ENCODER_TUNING.items():
            env.setdefault(name, value)
        for name in DECODER_SWITCHES:
            env.setdefault(name, '1')
    else:
        for name in ('MTD_HTP_FLASH_ATTN', 'MTD_FLASH_ATTN', 'MTD_ENCODER_FLASH_ATTN'):
            env.pop(name, None)
    env.setdefault('MTD_MEL_THREADS', '4')
    env.pop('MTD_PLACEMENT_TRACE', None)
    return env


def diagnostics(path):
    data = {}
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        for label in ('AAudio input', 'AAudio capture', 'AAudio timestamps'):
            if line.startswith(label + ' '):
                data[label] = json.loads(line[len(label) + 1:])
    return data


def microphone_check(args, stopper):
    frames = nonzero = energy = 0
    odd_byte = b''

    def sample(data):
        nonlocal frames, nonzero, energy, odd_byte
        data = odd_byte + data
        even = len(data) // 2 * 2
        samples = array('h', data[:even])
        odd_byte = data[even:]
        frames += len(samples)
        nonzero += sum(bool(value) for value in samples)
        energy += sum(value * value for value in samples)

    with tempfile.TemporaryDirectory(prefix='moss-mic-check-') as tmp:
        root = Path(tmp)
        log_path = root / 'capture.log'
        failures = []
        with log_path.open('wb') as log:
            source = open_source(args, root, log, failures)
            capture = Capture(source, stopper, args.duration or 3, sample)
            capture.run()
        print(json.dumps(capture.stats() | diagnostics(log_path) | {
            'sample_rate_hz': SAMPLE_RATE, 'channels': 1, 'frames': frames,
            'nonzero_frames': nonzero,
            'rms_dbfs': round(10 * math.log10(energy / (frames * 32768**2)), 2) if nonzero else None,
            'fallback_attempts': failures,
        }, indent=2))
        return int(not nonzero or capture.error is not None)


class LiveReport:
    def __init__(self, stack, args, folder, pid):
        self.monitor = DeviceMonitor() if args.telemetry != 'off' else None
        self.log = (SessionLog(new_folder(args.telemetry_dir) if args.telemetry_dir else folder, 'live')
                    if self.monitor else None)
        self.display = Display(display_enabled(args), repaint=True)
        self.interval = args.telemetry_interval
        self.next_sample = 0
        self.before = None
        self.started = time.monotonic()
        self.pid = pid
        if self.monitor:
            stack.callback(self.close)
            inventory = self.monitor.inventory()
            for name, unit, description in (
                ('live_recorded_s', 's', 'captured 16 kHz PCM frame count'),
                ('live_queue_chunks', 'windows', 'pending inference queue'),
                ('live_digital_silence_s', 's', 'consecutive zero-valued microphone PCM'),
                ('live_inference_s', 's', 'last resident worker request duration'),
                ('live_result_latency_s', 's', 'last window completion to finalized result'),
            ):
                inventory['metrics'][name] = {'unit': unit, 'kind': 'measured', 'source': description}
            row = event('inventory', **inventory)
            self.log.write(row)
            self.display.update(row)
            self.log.write(event('kernel_start', cooling=self.monitor.kernel_history()))

    def sample(self, capture, segmenter, chunks, inference, latest):
        if not self.monitor:
            return
        now = time.monotonic()
        if now < self.next_sample:
            return
        self.next_sample = now + self.interval
        host = memory() | child_status(self.pid)
        tick = time.perf_counter()
        hardware = self.monitor.sample(self.pid, host)
        depth = chunks.size()
        recorded = capture.seconds
        self.display.label = f'REC {recorded:.1f}s · Q {depth} · ' + (
            'decoding' if inference.busy else ('speech' if segmenter.start is not None else 'waiting'))
        silence = capture.zeros / (2 * SAMPLE_RATE)
        values = {'live_recorded_s': recorded, 'live_queue_chunks': depth,
                  'live_digital_silence_s': silence}
        if silence >= 2 and capture.source.name != 'input-pcm':
            hardware['microphone_warning'] = 'Microphone returned digital silence; check Android capture policy or mute'
        if latest:
            values.update(live_inference_s=latest[0], live_result_latency_s=latest[1])
            self.display.label += f' · lag {latest[1]:.2f}s'
        hardware['metrics'].update(values)
        self.before = sampled_event(
            hardware, now - self.started, self.interval, self.before,
            (time.perf_counter() - tick) * 1000, foreground=foreground(self.pid),
            allowed_cpus=host.get('Cpus_allowed_list'),
        )
        self.log.write(self.before)
        warning = self.before.get('microphone_warning')
        self.display.update(self.before | {'warnings': [*self.before['warnings'], warning]}
                            if warning else self.before)

    def write(self, row):
        if self.log:
            self.log.write(row)

    def close(self):
        self.display.clear()
        self.log.write(event('kernel_end', cooling=self.monitor.kernel_history()))
        self.monitor.close()
        self.log.finish()


def transcribe(args, stopper, abort):
    exe = args.build / 'moss-transcribe'
    if not args.model.is_file() or not exe.is_file():
        raise ValueError(f'Build MOSS and select a local GGUF ({args.model})')
    if args.ram_guard and memory()['MemAvailable'] < 2560:
        raise ValueError('Live RAM guard requires 2560 MiB available before model load')
    env = worker_environment(args)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    folder = args.output_dir.resolve() / f'live-{stamp}'
    folder.mkdir(parents=True)
    failures = []
    lost = failed = finalized = decoded = 0
    latest = None
    reason = None
    chunks = ChunkQueue(args.queue_chunks)
    results = queue.SimpleQueue()
    dedup = Deduplicator()

    def enqueue(chunk):
        if (dropped := chunks.put(chunk)) is not None:
            results.put(('gap', dropped))

    with ExitStack() as stack:
        detector = VoiceDetector(args.vad, args.vad_db, args.vad_mode)
        stack.callback(detector.close)
        capture_log = stack.enter_context((folder / 'capture.log').open('wb'))
        source = open_source(args, folder, capture_log, failures)
        stack.callback(source.close)
        segmenter = Segmenter(detector, args, enqueue)
        capture = Capture(source, stopper, args.duration, segmenter.feed)

        def acquire():
            try:
                capture.run()
                segmenter.finish()
            except (OSError, ValueError) as error:
                capture.error = capture.error or str(error)
            finally:
                chunks.close()

        producer = threading.Thread(target=acquire, name='microphone-reader')
        producer.start()

        def finish_capture():
            stopper.set()
            producer.join()

        stack.callback(finish_capture)
        engine_log = stack.enter_context((folder / 'engine.log').open('wb'))
        process = subprocess.Popen(
            [str(exe), 'stream', str(args.model), '--max-new', str(args.max_new)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=engine_log,
            env=env, start_new_session=True,
        )
        inference = Inference(process, chunks, results, args.chunk_timeout)
        consumer = threading.Thread(target=inference.run, name='resident-moss')
        consumer.start()

        def finish_worker():
            stopper.set()
            if consumer.is_alive():
                chunks.close()
                stop_process(process)
                consumer.join()

        stack.callback(finish_worker)
        report = LiveReport(stack, args, folder, process.pid)
        streams = {ext: stack.enter_context((folder / f'transcript.{ext}').open('w', encoding='utf-8', buffering=1))
                   for ext in ('txt', 'md', 'jsonl')}
        streams['md'].write('# Live MOSS transcript\n\n')
        print(f'Mic {source.name} · VAD {detector.mode} · session {folder}', file=sys.stderr, flush=True)
        for error in failures:
            print(f'Capture fallback · {error}', file=sys.stderr)
        report.write(event('live_start', capture=source.name, vad=detector.mode, worker_pid=process.pid,
                           capture_startup_s=source.first_read_s, fallback_attempts=failures))
        next_guard = 0.0
        announced_stop = False
        killed = False

        def gap(chunk, why):
            row = {'event': 'gap', 'chunk': chunk.index, 'start': chunk.new_start / SAMPLE_RATE,
                   'end': chunk.end / SAMPLE_RATE, 'reason': why}
            streams['jsonl'].write(json.dumps(row) + '\n')
            report.write(event('live_gap', chunk=chunk.index, start=row['start'], end=row['end'], reason=why))
            return row['start']

        while True:
            now = time.monotonic()
            if not killed and (abort.is_set() or (inference.deadline is not None and now >= inference.deadline)):
                reason = reason or ('aborted' if abort.is_set() else 'resident inference timed out')
                stopper.set()
                killed = True
                stop_process(process)
            if now >= next_guard and producer.is_alive() and not stopper.is_set():
                next_guard = now + 0.5
                if not args.allow_background and not foreground():
                    reason = 'Termux left the foreground'
                elif args.ram_guard and memory()['MemAvailable'] < 768:
                    reason = 'live RAM floor reached'
                if reason:
                    stopper.set()
            if stopper.is_set() and not announced_stop:
                report.display.clear()
                print(f'{reason or "Stopping microphone"} · flushing captured audio', file=sys.stderr)
                announced_stop = True
            report.sample(capture, segmenter, chunks, inference, latest)
            try:
                kind, value = results.get(timeout=0.15)
            except queue.Empty:
                if not (producer.is_alive() or consumer.is_alive()):
                    break
                continue
            report.display.clear()
            if kind == 'ready':
                print('Resident MOSS ready', file=sys.stderr)
            elif kind == 'error':
                reason = reason or value
                stopper.set()
                print(value, file=sys.stderr)
            elif kind == 'gap':
                lost += value.end - value.new_start
                start = gap(value, 'inference queue overflow')
                print(f'Queue full · dropped audio at {timestamp(start)}', file=sys.stderr)
            else:
                chunk, answer, started, finished = value
                decoded += 1
                latest = finished - started, finished - chunk.queued_at
                if 'error' in answer:
                    failed += 1
                    gap(chunk, answer['error'])
                    print(f'Chunk {chunk.index} · {answer["error"]}', file=sys.stderr)
                else:
                    for segment in dedup.finalize(chunk, answer['segments'], args.diarize):
                        finalized += 1
                        row = {'event': 'segment', 'chunk': chunk.index, **segment}
                        streams['jsonl'].write(json.dumps(row, ensure_ascii=False) + '\n')
                        text = ' '.join(row['text'].split())
                        speaker = f' [{row["speaker"]}]' if row['speaker'] else ''
                        label = f'{timestamp(row["start"])}–{timestamp(row["end"])}{speaker}'
                        streams['txt'].write(text + '\n')
                        streams['md'].write(f'**{label}** {text}\n\n')
                        print(f'{label}  {text}', flush=True)
                report.write(event('batch_end', batch=chunk.index, status={
                    'audio_s': (chunk.end - chunk.start) / SAMPLE_RATE if 'error' not in answer else 0,
                    'wall_s': latest[0], 'child_exit': int('error' in answer),
                    'result_latency_s': latest[1], 'queued_s': started - chunk.queued_at,
                    'capture_audio_s_at_result': capture.seconds,
                }))
        report.display.clear()
        unprocessed = chunks.discard()
        if inference.unfinished is not None:
            unprocessed.insert(0, inference.unfinished)
        for chunk in unprocessed:
            gap(chunk, reason or 'resident worker exited')
        status = capture.stats() | diagnostics(folder / 'capture.log') | {
            'worker_pid': process.pid, 'worker_exit': process.returncode, 'vad': detector.mode,
            'voiced_audio_s': segmenter.voiced_samples / SAMPLE_RATE, 'capture_attempts': failures,
            'chunks_queued': segmenter.number, 'chunks_decoded': decoded,
            'short_windows_skipped': segmenter.skipped, 'chunks_failed': failed,
            'dropped_audio_s': lost / SAMPLE_RATE, 'queue_peak_chunks': chunks.peak,
            'unprocessed_queue_audio_s': sum(c.end - c.new_start for c in unprocessed) / SAMPLE_RATE,
            'segments_finalized': finalized, 'last_inference_s': latest[0] if latest else None,
            'last_result_latency_s': latest[1] if latest else None, 'stop_reason': reason,
        }
        report.write(event('live_end', **status))
        (folder / 'live-status.json').write_text(json.dumps(status, indent=2) + '\n', encoding='utf-8')
        print(f'Live session · {capture.seconds:.2f}s audio · {decoded} windows · {finalized} segments '
              f'· {lost/SAMPLE_RATE:.2f}s dropped · {folder}', file=sys.stderr)
        if capture.error:
            print(capture.error, file=sys.stderr)
        return 1 if reason or capture.error or failed or lost else 0


def main():
    parser = argparse.ArgumentParser(prog='transcribe-live.sh', description=__doc__)
    parser.add_argument('--capture', choices=('auto', 'aaudio', 'pulse', 'sox', 'termux-api'), default='auto')
    parser.add_argument('--pulse-source', help='Named microphone on a local PulseAudio server')
    parser.add_argument('--preset', choices=PRESETS, default='recognition', help='AAudio microphone preset')
    parser.add_argument('--device-id', type=int, default=0, help='AAudio route ID, 0 for Android default')
    parser.add_argument('--input-pcm', type=Path, metavar='FILE', help='Read 16 kHz mono s16le PCM, or - for stdin')
    parser.add_argument('--mic-check', action='store_true', help='Report microphone samples without loading MOSS')
    parser.add_argument('--duration', type=float, default=0, help='Stop after this many captured seconds')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL,
                        help='MOSS GGUF (default: local Q4_0 checkpoint)')
    parser.add_argument('--runtime', type=Path, default=ROOT / '.cache/npu-runtime')
    parser.add_argument('--build', type=Path, default=ROOT / 'build')
    parser.add_argument('--device', choices=('htp', 'cpu'), default='htp')
    parser.add_argument('--chunk-seconds', type=float, default=12.0)
    parser.add_argument('--overlap-seconds', type=float, default=1.4)
    parser.add_argument('--silence-seconds', type=float, default=0.75)
    parser.add_argument('--queue-chunks', type=int, default=12, help='Maximum waiting windows before dropping oldest')
    parser.add_argument('--chunk-timeout', type=float, default=180, help='Worker load/decode timeout in seconds')
    parser.add_argument('--max-new', type=int, default=256, help='Generation token cap per window')
    parser.add_argument('--vad', choices=('auto', 'webrtc', 'energy', 'off'), default='auto')
    parser.add_argument('--vad-mode', type=int, choices=range(4), default=2, help='WebRTC aggressiveness, 0–3')
    parser.add_argument('--vad-db', type=float, default=-48, help='Energy VAD threshold in dBFS')
    parser.add_argument('--diarize', action='store_true', help='Show MOSS speaker labels scoped to each window')
    parser.add_argument('--allow-background', action='store_true',
                        help='Keep the session running across Android foreground changes')
    parser.add_argument('--ram-guard', action=argparse.BooleanOptionalAction, default=True)
    options(parser, profiling=False)
    args = parser.parse_args()
    if not (1 <= args.chunk_seconds <= 60 and 0 <= args.overlap_seconds < args.chunk_seconds
            and rounded_frames(args.chunk_seconds) - rounded_frames(args.overlap_seconds) >= rounded_frames(0.2)
            and 0.12 <= args.silence_seconds <= args.chunk_seconds):
        parser.error('Use 1–60s chunks, overlap leaving at least 0.2s new audio, and 0.12s–chunk length silence')
    if not (math.isfinite(args.duration) and args.duration >= 0 and 1 <= args.max_new <= 8192
            and 1 <= args.queue_chunks <= 64 and math.isfinite(args.chunk_timeout)
            and args.chunk_timeout > 0 and -100 <= args.vad_db <= 0 and 0 <= args.device_id <= 192000):
        parser.error('Invalid duration, queue depth, timeout, route, VAD threshold or token cap')
    if args.pulse_source and args.capture not in ('auto', 'pulse', 'sox'):
        parser.error('--pulse-source requires PulseAudio or SoX')
    if (args.device_id or args.preset != 'recognition') and args.capture not in ('auto', 'aaudio'):
        parser.error('--device-id and --preset require AAudio')
    if args.pulse_source and (args.device_id or args.preset != 'recognition'):
        parser.error('Select either an AAudio route or a PulseAudio source')
    if args.mic_check and args.input_pcm is not None:
        parser.error('--mic-check requires a microphone backend')
    if args.input_pcm is not None and str(args.input_pcm) == '-' and sys.stdin.isatty():
        parser.error('Pipe 16 kHz mono s16le PCM into --input-pcm -')
    if not args.allow_background and not args.mic_check and not foreground():
        parser.error('Start in Termux foreground or pass --allow-background if Android allows the microphone')
    args.build = args.build.resolve()
    args.model = args.model.resolve()
    stopper, abort = threading.Event(), threading.Event()

    def stop(_signum, _frame):
        if stopper.is_set():
            abort.set()
        stopper.set()

    previous = {signum: signal.signal(signum, stop) for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        return microphone_check(args, stopper) if args.mic_check else transcribe(args, stopper, abort)
    except (OSError, ValueError) as error:
        print(f'transcribe-live: {error}', file=sys.stderr)
        return 1
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == '__main__':
    raise SystemExit(main())
