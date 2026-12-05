#!/usr/bin/env python3
"""Continuously transcribe a Termux microphone with a resident MOSS worker."""

import argparse
from array import array
from contextlib import ExitStack
import ctypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import resource
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time

from live_audio import ChunkQueue, Deduplicator, Segmenter, VoiceDetector, rounded_frames
from live_capture import PRESETS, open_aaudio, open_source, stop_process
from observatory import Display, SessionLog, display_enabled, event, new_folder, options, sampled_event
from run import ROOT, child_status, foreground, memory, runtime_environment
from telemetry import DeviceMonitor
from transcribe_links import DECODER_SWITCHES, OPTIMIZED_ENCODER_TUNING, SAMPLE_RATE, timestamp

MODEL_NAME = 'moss-transcribe-q4_0.gguf'
DEFAULT_MODEL = next((folder / MODEL_NAME for folder in (ROOT / 'models', ROOT.parent / 'models')
                      if (folder / MODEL_NAME).is_file()), ROOT / 'models' / MODEL_NAME)
DEFAULT_OUTPUT = Path('/sdcard/STT')


def protect_ephemeral_process():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.platform.startswith(('linux', 'android')):
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
            raise OSError(ctypes.get_errno(), 'Failed to disable process dumps')


class Capture:
    def __init__(self, source, stopper, limit, sink, *, profile=False):
        self.profile = profile
        self.ingest_s = 0.0
        self.first_read_s = source.first_read_s
        self.source = source
        self.name = source.name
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
        if self.profile:
            self.ingest_s += time.monotonic() - now

    def run(self, retry=None, retries=0, reset_segment=None, report_interruption=None):
        self.run_source()
        while self.error and retry is not None and not self.stopper.is_set():
            interrupted_at = self.last or time.monotonic()
            reset_segment()
            replacement = None
            while retries and not self.stopper.wait(0.15):
                retries -= 1
                try:
                    replacement = retry()
                    break
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    pass
            report_interruption(self.seconds, time.monotonic() - interrupted_at, replacement is not None)
            if replacement is None:
                break
            self.source = replacement
            self.error = None
            self.zeros = 0
            self.run_source()

    def run_source(self):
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
                if stopped_at is None and now - max(self.last or started, started) > 10:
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
        return {'capture': self.name, 'recorded_audio_s': self.seconds,
                'read_blocks': self.reads, 'first_pcm_s': self.first_read_s,
                'max_pipe_read_gap_s': round(self.max_gap, 6),
                'observed_span_s': round(self.last - self.first, 6) if self.last is not None else None,
                'max_digital_silence_s': self.max_zeros / (2 * SAMPLE_RATE),
                'capture_error': self.error}


class Inference:
    def __init__(self, process, chunks, results, timeout, ephemeral=False):
        self.process = process
        self.ephemeral = ephemeral
        self.chunks = chunks
        self.results = results
        self.timeout = timeout
        self.deadline = time.monotonic() + timeout
        self.busy = True
        self.error = None
        self.unfinished = None
        self.requests = 0
        self.delivered = threading.Semaphore(0)

    def response(self):
        line = self.process.stdout.readline()
        if not line:
            raise ValueError('Resident MOSS worker disconnected; see engine.log')
        try:
            answer = json.loads(line)
        except ValueError:
            return None
        return answer if isinstance(answer, dict) else None

    def transcript_response(self):
        answer = self.response()
        rows = answer.get('segments') if answer is not None else None
        if isinstance(rows, list) and all(
            isinstance(row, dict) and isinstance(row.get('text'), str)
            and isinstance(row.get('start'), (int, float)) and isinstance(row.get('end'), (int, float))
            and (row.get('speaker') is None or isinstance(row['speaker'], (str, int)))
            for row in rows
        ):
            return answer
        if not self.ephemeral and answer and isinstance(answer.get('error'), str):
            return {'error': answer['error']}
        return {'error': 'transcription failed' if answer and 'error' in answer
                else 'invalid resident response'}

    def run(self):
        worker = self.process
        try:
            if self.response() != {'ready': True}:
                raise ValueError('Resident MOSS worker did not become ready')
            self.deadline = None
            self.busy = False
            self.results.put(('ready', None))
            while (chunk := self.chunks.get()) is not None:
                self.unfinished = chunk.without_pcm()
                started = time.monotonic()
                self.deadline = started + self.timeout
                self.busy = True
                self.requests += 1
                self.results.put(('deadline', None))
                worker.stdin.write(struct.pack('<I', len(chunk.pcm) // 2))
                worker.stdin.write(chunk.pcm)
                worker.stdin.flush()
                sent = time.monotonic()
                chunk = self.unfinished
                answer = self.transcript_response()
                finished = time.monotonic()
                self.busy = False
                self.deadline = None
                self.results.put(('transcription', (chunk, answer, started, sent, finished)))
                del answer
                self.unfinished = None
                # Bound resident transcript results if the output consumer is slow.
                # The capture thread continues using its own bounded PCM queue.
                self.delivered.acquire()
            worker.stdin.close()
            self.deadline = time.monotonic() + 5
            self.results.put(('deadline', None))
            if worker.wait(timeout=5):
                raise ValueError('Resident MOSS worker failed during shutdown; see engine.log')
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            self.error = 'Resident MOSS worker disconnected or failed' if self.ephemeral else str(error)
            self.results.put(('error', self.error))
        finally:
            stop_process(worker)
            worker.stdin.close()
            worker.stdout.close()
            self.busy = False
            self.deadline = None
            self.results.put(('worker_done', None))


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
    if not args.profile_stages or args.ephemeral:
        env.pop('MTD_PLACEMENT_TRACE', None)
    if args.profile_stages:
        env['MTD_TIMING'] = '1'
    if args.ephemeral:
        env.pop('MTD_AUDIO_CACHE_DIR', None)
    return env


def diagnostics(path):
    data = {}
    with path.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            for label in ('AAudio input', 'AAudio capture', 'AAudio timestamps'):
                if not line.startswith(label + ' '):
                    continue
                try:
                    row = json.loads(line[len(label) + 1:])
                except ValueError:
                    continue
                if old := data.get(label):
                    if label == 'AAudio capture':
                        row = old | {
                            'frames': old['frames'] + row['frames'],
                            'max_read_gap_s': max(old['max_read_gap_s'], row['max_read_gap_s']),
                            'xruns': (old['xruns'] + row['xruns']
                                      if min(old['xruns'], row['xruns']) >= 0 else -1),
                        }
                    elif label == 'AAudio timestamps':
                        count = old['samples'] + row['samples']
                        age = (old['samples'] * old['estimated_tail_age_s']
                               + row['samples'] * row['estimated_tail_age_s']) / count
                        row = {'samples': count, 'estimated_tail_age_s': age}
                data[label] = row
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

    if args.ephemeral:
        with open(os.devnull, 'wb') as log:
            source = open_source(args, None, log, [], stopper)
            capture = Capture(source, stopper, args.duration or 3, sample)
            capture.run()
        print(json.dumps(capture.stats() | {'frames': frames, 'nonzero_frames': nonzero}, indent=2))
        return int(not nonzero or capture.error is not None)

    with tempfile.TemporaryDirectory(prefix='moss-mic-check-') as tmp:
        root = Path(tmp)
        log_path = root / 'capture.log'
        failures = []
        with log_path.open('wb') as log:
            source = open_source(args, root, log, failures, stopper)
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
        display = display_enabled(args)
        self.monitor = (DeviceMonitor() if args.telemetry != 'off'
                        and (folder is not None or args.telemetry_dir or display) else None)
        log_folder = (new_folder(args.telemetry_dir) if args.telemetry_dir else folder) if self.monitor else None
        self.log = SessionLog(log_folder, 'live') if log_folder is not None else None
        self.display = Display(display, repaint=True)
        self.interval = args.telemetry_interval
        self.next_sample = 0
        self.before = None
        self.previous_counters = {}
        self.previous_idle = None
        self.ephemeral = args.ephemeral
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
                ('live_result_latency_s', 's', 'last window completion to worker response'),
                ('live_worker_idle_cpu_pct', '% of one CPU', 'worker CPU over an interval with no requests'),
                ('live_parent_cpu_pct', '% of one CPU', 'launcher /proc stat tick delta'),
                ('live_capture_cpu_pct', '% of one CPU', 'primary capture helper /proc stat tick delta'),
                ('live_parent_fds', 'count', 'launcher accessible /proc fd entries'),
                ('live_capture_fds', 'count', 'primary capture helper accessible /proc fd entries'),
                ('live_worker_fds', 'count', 'worker accessible /proc fd entries'),
            ):
                inventory['metrics'][name] = {'unit': unit, 'kind': 'measured', 'source': description}
            row = event('inventory', **inventory)
            self.write(row)
            self.display.update(row)
            if self.log:
                self.write(event('kernel_start', cooling=self.monitor.kernel_history()))

    def sample_process(self, role, pid, now, metrics):
        if pid is None:
            return
        root = Path('/proc') / str(pid)
        try:
            metrics[f'live_{role}_fds'] = len(os.listdir(root / 'fd'))
        except OSError:
            pass
        if role == 'worker':
            return  # DeviceMonitor already reads this process's CPU counters.
        try:
            fields = (root / 'stat').read_text().rsplit(')', 1)[-1].split()
            ticks = int(fields[11]) + int(fields[12])
        except (OSError, ValueError, IndexError):
            return
        previous = self.previous_counters.get(role)
        if previous:
            previous_pid, previous_time, previous_ticks = previous
            if previous_pid == pid and now > previous_time and ticks >= previous_ticks:
                metrics[f'live_{role}_cpu_pct'] = 100 * (ticks - previous_ticks) / (
                    self.monitor.tick_rate * (now - previous_time))
        self.previous_counters[role] = pid, now, ticks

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
        if silence >= 2 and capture.name != 'input-pcm':
            hardware['microphone_warning'] = 'Microphone returned digital silence; check Android capture policy or mute'
        if latest:
            values.update(live_inference_s=latest[0], live_result_latency_s=latest[1])
            self.display.label += f' · lag {latest[1]:.2f}s'
        self.sample_process('parent', 'self', now, values)
        source = capture.source
        self.sample_process('capture', source.process.pid if source and source.process else None, now, values)
        self.sample_process('worker', self.pid, now, values)
        idle = inference.requests if not inference.busy else None
        if idle is not None and idle == self.previous_idle and 'process_cpu_pct' in hardware['metrics']:
            values['live_worker_idle_cpu_pct'] = hardware['metrics']['process_cpu_pct']
        self.previous_idle = idle
        hardware['metrics'].update(values)
        self.before = sampled_event(
            hardware, now - self.started, self.interval, self.before,
            (time.perf_counter() - tick) * 1000,
            foreground=foreground() if self.ephemeral else foreground(self.pid),
            foreground_basis='launcher' if self.ephemeral else 'worker',
            allowed_cpus=host.get('Cpus_allowed_list'),
        )
        self.write(self.before)
        warning = self.before.get('microphone_warning')
        self.display.update(self.before | {'warnings': [*self.before['warnings'], warning]}
                            if warning else self.before)

    def write(self, row):
        if self.log:
            self.log.write(row)

    def close(self):
        self.display.clear()
        if self.log:
            self.write(event('kernel_end', cooling=self.monitor.kernel_history()))
        self.monitor.close()
        if self.log:
            self.log.finish()


def transcribe(args, stopper, abort, results):
    exe = args.build / 'moss-transcribe'
    if not args.model.is_file() or not exe.is_file():
        raise ValueError(f'Build MOSS and select a local GGUF ({args.model})')
    if args.ram_guard and memory()['MemAvailable'] < 2560:
        raise ValueError('Live RAM guard requires 2560 MiB available before model load')
    env = worker_environment(args)
    env['MTD_LIVE_PARENT_PID'] = str(os.getpid())
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    folder = None if args.ephemeral else args.output_dir.resolve() / f'live-{stamp}'
    if folder:
        folder.mkdir(parents=True)
    failures = []
    lost = failed = finalized = decoded = interrupted = 0
    latest = None
    reason = None
    chunks = ChunkQueue(args.queue_chunks)
    dedup = Deduplicator(args.timestamp_vad_margin)

    def enqueue(chunk):
        if (dropped := chunks.put(chunk)) is not None:
            results.put(('gap', dropped.without_pcm()))

    with ExitStack() as stack:
        detector = VoiceDetector(args.vad, args.vad_db, args.vad_mode)
        stack.callback(detector.close)
        capture_log_path = folder / 'capture.log' if folder else Path(os.devnull)
        capture_log = stack.enter_context(capture_log_path.open('wb'))
        source = open_source(args, folder, capture_log, failures, stopper)
        stack.callback(source.close)
        segmenter = Segmenter(detector, args, enqueue)
        capture = Capture(source, stopper, args.duration, segmenter.feed, profile=args.profile_stages)

        def reopen():
            started = time.monotonic()
            replacement = open_aaudio(args, capture_log)
            try:
                replacement.verify(started, stopper)
                return replacement
            except (OSError, ValueError):
                replacement.close()
                raise

        def report_interruption(position, elapsed, recovered):
            results.put(('interruption', (position, elapsed, recovered)))

        def acquire():
            try:
                capture.run(reopen if source.name == 'aaudio' else None, args.capture_retries,
                            segmenter.discontinuity, report_interruption)
                segmenter.finish()
            except (OSError, ValueError) as error:
                capture.error = capture.error or str(error)
            finally:
                chunks.close()
                results.put(('capture_done', None))

        producer = threading.Thread(target=acquire, name='microphone-reader')
        producer.start()

        def finish_capture():
            stopper.set()
            producer.join()

        stack.callback(finish_capture)
        engine_log = stack.enter_context((folder / 'engine.log' if folder else Path(os.devnull)).open('wb'))
        command = [str(exe), 'stream', str(args.model), '--max-new', str(args.max_new)]
        if args.ephemeral:
            command.append('--ephemeral')
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=engine_log,
            env=env, start_new_session=True,
        )
        inference = Inference(process, chunks, results, args.chunk_timeout, args.ephemeral)
        consumer = threading.Thread(target=inference.run, name='resident-moss')
        consumer.start()

        def finish_worker():
            stopper.set()
            if consumer.is_alive():
                chunks.close()
                inference.delivered.release()
                stop_process(process)
                consumer.join()

        stack.callback(finish_worker)
        report = LiveReport(stack, args, folder, process.pid)
        streams = {}
        if folder:
            streams = {ext: stack.enter_context((folder / f'transcript.{ext}').open('w', encoding='utf-8', buffering=1))
                       for ext in ('txt', 'md', 'jsonl')}
            streams['md'].write('# Live MOSS transcript\n\n')
        destination = f'session {folder}' if folder else 'ephemeral session'
        print(f'Mic {source.name} · VAD {detector.mode} · {destination}', file=sys.stderr, flush=True)
        for error in failures:
            print(f'Capture fallback · {error}', file=sys.stderr)
        report.write(event('live_start', capture=source.name, vad=detector.mode, worker_pid=process.pid,
                           capture_startup_s=source.first_read_s, fallback_attempts=failures))
        next_guard = 0.0
        announced_stop = False
        killed = worker_done = capture_done = False

        def record_gap(row):
            if streams:
                streams['jsonl'].write(json.dumps({'event': 'gap', **row}) + '\n')
            report.write(event('live_gap', **row))

        def gap(chunk, why):
            row = {'chunk': chunk.index, 'start': chunk.new_start / SAMPLE_RATE,
                   'end': chunk.end / SAMPLE_RATE, 'reason': why}
            record_gap(row)
            return row['start']

        while not (worker_done and capture_done):
            now = time.monotonic()
            deadline = inference.deadline
            if not killed and (abort.is_set() or (deadline is not None and now >= deadline)):
                reason = reason or ('aborted' if abort.is_set() else 'resident inference timed out')
                stopper.set()
                killed = True
                stop_process(process)
            check_guards = (not args.allow_background or args.ram_guard) and not capture_done and not stopper.is_set()
            if check_guards and now >= next_guard:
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
            deadlines = []
            if check_guards and not stopper.is_set():
                deadlines.append(next_guard)
            if report.monitor:
                deadlines.append(report.next_sample)
            deadline = inference.deadline
            if not killed and deadline is not None:
                deadlines.append(deadline)
            wait = max(0, min(deadlines) - time.monotonic()) if deadlines else None
            try:
                kind, value = results.get(timeout=wait)
            except queue.Empty:
                continue
            if kind in ('deadline', 'signal'):
                continue
            if kind == 'capture_done':
                capture_done = True
                continue
            if kind == 'worker_done':
                worker_done = True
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
            elif kind == 'interruption':
                start, elapsed, recovered = value
                interrupted += 1
                record_gap({'start': start, 'end': start, 'wall_gap_s': elapsed,
                            'reason': 'microphone interrupted', 'recovered': recovered})
                print(f'Microphone interrupted at {timestamp(start)} · '
                      f'{"reopened" if recovered else "reopen failed"}', file=sys.stderr)
            else:
                chunk, answer, started, sent, finished = value
                delivery_started = time.monotonic()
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
                        text = ' '.join(row['text'].split())
                        speaker = f' [{row["speaker"]}]' if row['speaker'] else ''
                        label = f'{timestamp(row["start"])}–{timestamp(row["end"])}{speaker}'
                        if streams:
                            streams['jsonl'].write(json.dumps(row, ensure_ascii=False) + '\n')
                            streams['txt'].write(text + '\n')
                            streams['md'].write(f'**{label}** {text}\n\n')
                        print(f'{label}  {text}', flush=True)
                        del row, text, segment
                report.write(event('batch_end', batch=chunk.index, status={
                    'audio_s': (chunk.end - chunk.start) / SAMPLE_RATE if 'error' not in answer else 0,
                    'wall_s': latest[0], 'child_exit': int('error' in answer),
                    'result_latency_s': latest[1], 'queued_s': started - chunk.queued_at,
                    'endpoint_wait_s': chunk.queued_at - chunk.voice_at,
                    'voice_to_delivery_s': time.monotonic() - chunk.voice_at,
                    'pcm_write_s': sent - started, 'delivery_s': time.monotonic() - delivery_started,
                    'capture_audio_s_at_result': capture.seconds,
                }))
                del value, answer
                inference.delivered.release()
        report.display.clear()
        unprocessed = chunks.discard()
        if inference.unfinished is not None:
            unprocessed.insert(0, inference.unfinished)
        for chunk in unprocessed:
            gap(chunk, reason or 'resident worker exited')
        status = capture.stats() | (diagnostics(capture_log_path) if folder else {}) | {
            'capture_interruptions': interrupted, 'worker_pid': process.pid, 'worker_exit': process.returncode, 'vad': detector.mode,
            'voiced_audio_s': segmenter.voiced_samples / SAMPLE_RATE, 'capture_attempts': failures,
            'chunks_queued': segmenter.number, 'chunks_decoded': decoded,
            'short_windows_skipped': segmenter.skipped, 'chunks_failed': failed,
            'dropped_audio_s': lost / SAMPLE_RATE, 'queue_peak_chunks': chunks.peak,
            'unprocessed_queue_audio_s': sum(c.end - c.new_start for c in unprocessed) / SAMPLE_RATE,
            'segments_finalized': finalized, 'unsupported_segments': dedup.unsupported_segments,
            'last_inference_s': latest[0] if latest else None,
            'last_result_latency_s': latest[1] if latest else None, 'stop_reason': reason,
        }
        if args.profile_stages:
            status.update(ingest_s=capture.ingest_s, vad_s=segmenter.vad_s, segmentation_s=segmenter.segment_s)
        status['trimmed_tail_s'] = segmenter.trimmed_samples / SAMPLE_RATE
        report.write(event('live_end', **status))
        if folder:
            (folder / 'live-status.json').write_text(json.dumps(status, indent=2) + '\n', encoding='utf-8')
        print(f'Live session · {capture.seconds:.2f}s audio · {decoded} windows · {finalized} segments '
              f'· {lost/SAMPLE_RATE:.2f}s dropped · {destination}', file=sys.stderr)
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
    parser.add_argument('--ephemeral', action='store_true', help='Display text without saving audio or transcripts')
    parser.add_argument('--profile-stages', action='store_true',
                        help='Measure capture and inference stages (engine diagnostics in persistent mode)')
    parser.add_argument('--capture-retries', type=int, default=2, help='AAudio reopen attempts after interruption')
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
    parser.add_argument('--min-voiced-seconds', type=float, default=0.12,
                        help='New voiced audio required per window (default 0.12)')
    parser.add_argument('--speech-tail-seconds', type=float,
                        help='Keep only this much trailing VAD silence in endpoint windows')
    parser.add_argument('--timestamp-vad-margin', type=float, metavar='SECONDS',
                        help='Suppress text timed outside VAD activity plus this margin (optional)')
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
    if not (0 <= args.min_voiced_seconds <= args.chunk_seconds and 0 <= args.capture_retries <= 10
            and (args.speech_tail_seconds is None or 0 <= args.speech_tail_seconds <= args.silence_seconds)):
        parser.error('Invalid minimum voiced duration, speech tail duration or capture retry count')
    if args.timestamp_vad_margin is not None and not 0 <= args.timestamp_vad_margin <= 2:
        parser.error('--timestamp-vad-margin must be between 0 and 2 seconds')
    if args.ephemeral and args.capture == 'termux-api':
        parser.error('--capture termux-api needs an audio recording and is unavailable in ephemeral mode')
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
    results = queue.SimpleQueue()

    def stop(_signum, _frame):
        if stopper.is_set():
            abort.set()
        stopper.set()
        results.put(('signal', None))

    previous = {signum: signal.signal(signum, stop) for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        if args.ephemeral:
            protect_ephemeral_process()
        return microphone_check(args, stopper) if args.mic_check else transcribe(args, stopper, abort, results)
    except (OSError, ValueError) as error:
        print(f'transcribe-live: {error}', file=sys.stderr)
        return 1
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == '__main__':
    raise SystemExit(main())
