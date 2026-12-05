"""Microphone framing, VAD, bounded queues and overlap deduplication."""

from array import array
from collections import deque
import ctypes as C
from dataclasses import dataclass, replace
import math
import re
import threading
import time

from transcribe_links import SAMPLE_RATE

FRAME_SAMPLES = SAMPLE_RATE // 50
FRAME_BYTES = FRAME_SAMPLES * 2
WORDS = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)


class VoiceDetector:
    def __init__(self, mode, dbfs, sensitivity):
        self.mode = mode
        self.threshold = (32768 * 10 ** (dbfs / 20)) ** 2
        self.handle = None
        self.sensitivity = sensitivity
        if mode in ('auto', 'webrtc'):
            try:
                self.lib = C.CDLL('libwebrtc-audio-processing-2.so')
                self.lib.WebRtcVad_Create.restype = C.c_void_p
                self.lib.WebRtcVad_Free.argtypes = (C.c_void_p,)
                self.lib.WebRtcVad_Free.restype = None
                self.lib.WebRtcVad_Init.argtypes = (C.c_void_p,)
                self.lib.WebRtcVad_set_mode.argtypes = (C.c_void_p, C.c_int)
                self.lib.WebRtcVad_Process.argtypes = (C.c_void_p, C.c_int, C.c_void_p, C.c_size_t)
                self.handle = self.lib.WebRtcVad_Create()
                if not self.handle:
                    raise ValueError('WebRTC could not allocate VAD state')
                self.reset()
                self.mode = 'webrtc'
            except (OSError, AttributeError, ValueError) as error:
                self.close()
                if mode == 'webrtc':
                    raise ValueError(f'WebRTC VAD unavailable: {error}') from error
                self.mode = 'energy'

    def reset(self):
        if self.handle and (self.lib.WebRtcVad_Init(self.handle) != 0
                            or self.lib.WebRtcVad_set_mode(self.handle, self.sensitivity) != 0):
            raise ValueError('WebRTC rejected the requested VAD mode')

    def voiced(self, pcm):
        if self.mode == 'off':
            return True
        if self.mode == 'webrtc':
            padded = pcm.ljust(FRAME_BYTES, b'\x00')
            result = self.lib.WebRtcVad_Process(self.handle, SAMPLE_RATE, padded, FRAME_SAMPLES)
            if result < 0:
                raise ValueError('WebRTC rejected the PCM frame')
            return result == 1
        samples = array('h', pcm)
        return sum(v * v for v in samples) > len(samples) * self.threshold

    def close(self):
        if self.handle:
            self.lib.WebRtcVad_Free(self.handle)
            self.handle = None


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int
    end: int
    new_start: int
    pcm: bytes
    queued_at: float
    voice_at: float
    continuing: bool
    voiced_spans: tuple = ()

    def without_pcm(self):
        return replace(self, pcm=b'')


class ChunkQueue:
    def __init__(self, capacity):
        self.capacity = capacity
        self.chunks = deque()
        self.condition = threading.Condition()
        self.closed = False
        self.peak = 0

    def put(self, chunk):
        with self.condition:
            dropped = self.chunks.popleft() if len(self.chunks) == self.capacity else None
            self.chunks.append(chunk)
            self.peak = max(self.peak, len(self.chunks))
            self.condition.notify()
            return dropped

    def get(self):
        with self.condition:
            self.condition.wait_for(lambda: self.chunks or self.closed)
            return self.chunks.popleft() if self.chunks else None

    def size(self):
        with self.condition:
            return len(self.chunks)

    def discard(self):
        with self.condition:
            remaining = list(self.chunks)
            self.chunks.clear()
            return remaining

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()


def rounded_frames(seconds):
    return round(seconds * 50) * FRAME_SAMPLES


class Segmenter:
    def __init__(self, detector, args, emit):
        self.detector = detector
        self.emit = emit
        self.limit = rounded_frames(args.chunk_seconds)
        self.overlap = rounded_frames(args.overlap_seconds)
        self.silence = rounded_frames(args.silence_seconds)
        self.preroll = rounded_frames(0.24)
        self.min_voiced = max(1, rounded_frames(args.min_voiced_seconds))
        self.tail = (None if args.speech_tail_seconds is None
                     else rounded_frames(args.speech_tail_seconds))
        self.profile = args.profile_stages
        self.track_spans = args.timestamp_vad_margin is not None
        self.vad_s = self.segment_s = 0.0
        self.trimmed_samples = 0
        self.ring = deque(maxlen=self.limit // FRAME_SAMPLES + 1)
        self.pending = bytearray()
        self.cursor = self.voiced_samples = self.number = self.skipped = 0
        self.start = None
        self.last_voice_end = 0
        self.last_voice_at = 0.0
        self.last_window_end = 0

    def feed(self, data):
        started = time.monotonic() if self.profile else 0
        vad_before = self.vad_s
        self.pending.extend(data)
        complete = len(self.pending) // FRAME_BYTES * FRAME_BYTES
        for offset in range(0, complete, FRAME_BYTES):
            self.frame(bytes(self.pending[offset:offset + FRAME_BYTES]))
        del self.pending[:complete]
        if self.profile:
            self.segment_s += time.monotonic() - started - (self.vad_s - vad_before)

    def frame(self, pcm):
        start = self.cursor
        self.cursor += len(pcm) // 2
        started = time.monotonic() if self.profile else 0
        voice = self.detector.voiced(pcm)
        if self.profile:
            self.vad_s += time.monotonic() - started
        self.ring.append((start, pcm, voice))
        if voice:
            self.voiced_samples += len(pcm) // 2
            self.last_voice_end = self.cursor
            self.last_voice_at = time.monotonic()
            if self.start is None:
                self.start = max(self.last_window_end, start - self.preroll)
        if self.start is None:
            self.prune_preroll()
            return
        quiet = self.cursor - self.last_voice_end >= self.silence
        full = self.cursor - self.start >= self.limit
        if quiet or full:
            self.enqueue(continuing=full and not quiet)

    def enqueue(self, continuing=False, final=False):
        frames = [f for f in self.ring if f[0] >= self.start]
        newest = max(self.last_window_end, self.start)
        voice = sum(len(pcm) // 2 for start, pcm, voiced in frames if start >= newest and voiced)
        required = 1 if self.detector.mode == 'off' else self.min_voiced
        if final and self.number and newest == self.last_window_end:
            # Preserve a short voiced tail at Ctrl+C without scheduling a window
            # whose only speech is the preceding overlap.
            required = min(required, FRAME_SAMPLES)
        if voice >= required:
            self.number += 1
            end = self.cursor
            if not continuing and self.tail is not None:
                end = min(end, self.last_voice_end + self.tail)
                self.trimmed_samples += self.cursor - end
            self.emit(Chunk(self.number, self.start, end, newest,
                            b''.join(pcm for start, pcm, _ in frames if start < end),
                            time.monotonic(), self.last_voice_at, continuing,
                            self.voiced_spans(frames, end) if self.track_spans else ()))
        elif self.cursor > newest:
            self.skipped += 1
        self.last_window_end = self.cursor
        self.start = self.cursor - self.overlap if continuing else None
        if continuing:
            while self.ring and self.ring[0][0] < self.start:
                self.ring.popleft()
        else:
            self.prune_preroll()

    @staticmethod
    def voiced_spans(frames, end):
        spans = []
        for start, pcm, voiced in frames:
            if start >= end:
                break
            if voiced:
                stop = min(end, start + len(pcm) // 2)
                if spans and start == spans[-1][1]:
                    spans[-1] = spans[-1][0], stop
                else:
                    spans.append((start, stop))
        return tuple(spans)

    def prune_preroll(self):
        keep_from = max(self.cursor - self.preroll, self.last_window_end)
        while self.ring and self.ring[0][0] < keep_from:
            self.ring.popleft()

    def finish(self):
        remaining = len(self.pending) // 2 * 2
        if remaining:
            self.frame(bytes(self.pending[:remaining]))
        if self.start is not None and self.cursor > self.last_window_end:
            self.enqueue(final=True)
        self.pending.clear()
        self.ring.clear()
        self.start = None

    def discontinuity(self):
        self.finish()
        self.last_window_end = self.cursor
        self.detector.reset()


class Deduplicator:
    def __init__(self, timestamp_vad_margin=None):
        self.timestamp_vad_margin = timestamp_vad_margin
        self.unsupported_segments = 0
        self.window_end = 0
        self.tail = deque(maxlen=28)
        self.last_text_end = 0.0

    def finalize(self, chunk, rows, diarize):
        origin = chunk.start / SAMPLE_RATE
        duration = (chunk.end - chunk.start) / SAMPLE_RATE
        cutoff = self.window_end / SAMPLE_RATE
        overlap = chunk.start < self.window_end
        if not overlap:
            self.tail.clear()
        boundary_tail = list(self.tail)
        for row in rows:
            start, end = row['start'], row['end']
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < duration + 0.2):
                continue
            start, end = origin + min(start, duration), origin + min(max(start, end), duration)
            if end <= start:
                continue
            text = row['text'].strip()
            if not text:
                continue
            margin = self.timestamp_vad_margin
            if margin is not None and not any(
                voice_start < (end + margin) * SAMPLE_RATE and voice_end > (start - margin) * SAMPLE_RATE
                for voice_start, voice_end in chunk.voiced_spans
            ):
                self.unsupported_segments += 1
                continue
            removed = 0
            words = list(WORDS.finditer(text))
            if overlap and start < cutoff + 0.12 and start <= self.last_text_end + 0.2 and words:
                incoming = [m[0].casefold().replace('’', "'") for m in words]
                for size in range(min(len(boundary_tail), len(words)), 0, -1):
                    whole = size == len(words)
                    single_in_overlap = (len(incoming[0]) >= 4 and start < cutoff - 0.1
                                         and start < self.last_text_end - 0.2)
                    enough = size >= 2 or single_in_overlap or (whole and end <= self.last_text_end + 0.2)
                    if enough and boundary_tail[-size:] == incoming[:size]:
                        removed = size
                        if not whole:
                            text = text[words[size].start():]
                            if start < self.last_text_end < end:
                                start = self.last_text_end
                        else:
                            text = ''
                        break
            if not text or end <= start:
                continue
            boundary_tail = []
            self.tail.extend(m[0].casefold().replace('’', "'") for m in WORDS.finditer(text))
            self.last_text_end = max(self.last_text_end, end)
            speaker = f'C{chunk.index:03d}-{row["speaker"]}' if diarize and row.get('speaker') else None
            yield {'start': round(start, 3), 'end': round(end, 3), 'text': text,
                   'speaker': speaker, 'deduplicated_words': removed}
        self.window_end = chunk.end
        if not chunk.continuing:
            self.tail.clear()
            self.last_text_end = 0.0
