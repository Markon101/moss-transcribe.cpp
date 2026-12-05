#!/usr/bin/env python3
"""Live protocol and capture regression controls without a model or microphone."""

from pathlib import Path
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / 'tools/termux/transcribe_live.py'
sys.path.insert(0, str(LIVE.parent))
import telemetry
PCM_SECOND = b'\x00\x08' * 16000
PRIVATE = 'EPHEMERAL_TEST_CANARY'

WORKER = r"""
import json, os, struct, sys, time

mode = os.getenv('MOCK_LIVE_MODE', '')
print(json.dumps({'ready': True}), flush=True)
index = 0
for header in iter(lambda: sys.stdin.buffer.read(4), b''):
    frame_count, = struct.unpack('<I', header)
    assert len(sys.stdin.buffer.read(frame_count * 2)) == frame_count * 2
    index += 1
    if mode == 'slow':
        time.sleep(0.1)
    if mode == 'timeout':
        time.sleep(30)
    if mode == 'error' and index == 1:
        print('EPHEMERAL_TEST_CANARY engine diagnostic', file=sys.stderr, flush=True)
        print(json.dumps({'error': 'EPHEMERAL_TEST_CANARY'}), flush=True)
        continue
    if mode == 'invalid' and index == 1:
        print('not-json', flush=True)
        continue
    rows = [{'text': f'EPHEMERAL_TEST_CANARY {index}', 'start': 0, 'end': 0.1}]
    if mode == 'timestamp':
        rows.append({'text': 'UNSUPPORTED_TEST_TEXT', 'start': 0.9, 'end': 1.0})
    print(json.dumps({'segments': rows}), flush=True)
"""

CAPTURE = r"""
import os, signal, sys, time
from pathlib import Path

marker = Path(os.environ['MOCK_MIC_MARKER'])
first = not marker.exists()
marker.touch()
print('AAudio input {"device_id":22}', file=sys.stderr, flush=True)
signal.signal(signal.SIGTERM, lambda *args: sys.exit(0))
for index in range(25 if first else 1000):
    sys.stdout.buffer.write(b'\x00\x08' * 320)
    sys.stdout.buffer.flush()
    time.sleep(0.01)
sys.exit(1)
"""


class LiveTests(unittest.TestCase):
    def setUp(self):
        # Android's Termux prefix may use a different temporary directory.
        temp = tempfile.TemporaryDirectory(prefix='moss-live-test-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / 'sessions'
        self.telemetry = self.root / 'telemetry'
        runtime = self.root / 'runtime'
        runtime.mkdir()
        (runtime / 'manifest.json').write_text('{"files":{}}')
        model = self.root / 'model.gguf'
        model.touch()
        self.write_executable('moss-transcribe', WORKER)
        self.write_executable('moss-live-aaudio', CAPTURE)
        self.command = [sys.executable, str(LIVE), '--model', str(model), '--runtime', str(runtime),
                        '--build', str(self.root), '--output-dir', str(self.output),
                        '--allow-background', '--no-ram-guard', '--device', 'cpu',
                        '--vad', 'off', '--chunk-seconds', '1', '--overlap-seconds', '0']

    def write_executable(self, filename, source):
        path = self.root / filename
        path.write_text(f'#!{sys.executable}\n{source}')
        path.chmod(0o700)

    def run_live(self, *flags, pcm=None, mode='', capture=False):
        env = os.environ | {'MOCK_LIVE_MODE': mode, 'MOCK_MIC_MARKER': str(self.root / 'mic-started')}
        input_flags = ['--capture', 'aaudio'] if capture else ['--input-pcm', '-']
        return subprocess.run([*self.command, *input_flags, *flags], env=env, input=pcm,
                              capture_output=True, timeout=15)

    def read_session(self):
        path, = self.output.iterdir()
        status = json.loads((path / 'live-status.json').read_text())
        rows = [json.loads(line) for line in (path / 'transcript.jsonl').read_text().splitlines()]
        return path, status, rows

    def test_ephemeral_drops_diagnostic_payload_but_delivers_later_text(self):
        result = self.run_live('--ephemeral', '--telemetry', 'log', '--telemetry-dir', str(self.telemetry),
                               pcm=PCM_SECOND * 2, mode='error')
        self.assertEqual(result.returncode, 1)
        self.assertIn(f'{PRIVATE} 2'.encode(), result.stdout)
        self.assertNotIn(PRIVATE.encode(), result.stderr)
        self.assertFalse(self.output.exists())
        telemetry, = self.telemetry.iterdir()
        self.assertEqual({p.name for p in telemetry.iterdir()},
                         {'telemetry.csv', 'telemetry.jsonl', 'session-summary.txt'})
        for path in telemetry.iterdir():
            self.assertNotIn(PRIVATE, path.read_text())

    def test_persistent_output_and_recoverable_invalid_response(self):
        result = self.run_live('--telemetry', 'off', pcm=PCM_SECOND * 2, mode='invalid')
        self.assertEqual(result.returncode, 1)
        path, status, rows = self.read_session()
        self.assertEqual(status['worker_exit'], 0)
        self.assertEqual(status['chunks_failed'], 1)
        self.assertEqual([row['event'] for row in rows], ['gap', 'segment'])
        self.assertIn(f'{PRIVATE} 2', (path / 'transcript.txt').read_text())
        self.assertIn(f'{PRIVATE} 2', (path / 'transcript.md').read_text())

    def test_timestamp_vad_margin_keeps_voiced_results(self):
        pcm = PCM_SECOND[:12800] + bytes(32000)
        result = self.run_live('--telemetry', 'off', '--vad', 'energy', '--chunk-seconds', '2',
                               '--timestamp-vad-margin', '0.20', pcm=pcm, mode='timestamp')
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        self.assertIn(PRIVATE.encode(), result.stdout)
        self.assertNotIn(b'UNSUPPORTED_TEST_TEXT', result.stdout)
        _, status, rows = self.read_session()
        self.assertEqual(status['unsupported_segments'], 1)
        self.assertEqual(len(rows), 1)

    def test_queue_pressure_accounts_for_every_window(self):
        result = self.run_live('--telemetry', 'off', '--queue-chunks', '2',
                               pcm=PCM_SECOND * 24, mode='slow')
        self.assertEqual(result.returncode, 1)
        _, status, rows = self.read_session()
        self.assertGreater(status['dropped_audio_s'], 0)
        self.assertEqual(status['queue_peak_chunks'], 2)
        self.assertEqual(status['chunks_queued'], len(rows))
        self.assertEqual(status['unprocessed_queue_audio_s'], 0)

    def test_timeout_shuts_down_worker(self):
        result = self.run_live('--telemetry', 'off', '--chunk-timeout', '0.35',
                               pcm=PCM_SECOND, mode='timeout')
        self.assertEqual(result.returncode, 1)
        _, status, rows = self.read_session()
        self.assertEqual(status['stop_reason'], 'resident inference timed out')
        self.assertEqual(status['unprocessed_queue_audio_s'], 1)
        self.assertEqual([row['event'] for row in rows], ['gap'])
        self.assertFalse((Path('/proc') / str(status['worker_pid'])).exists())

    def test_ephemeral_shutdown_flushes_last_partial_window(self):
        command = [*self.command, '--input-pcm', '-', '--ephemeral', '--telemetry', 'off']
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            for line in iter(process.stderr.readline, b''):
                if b'Resident MOSS ready' in line:
                    break
            process.stdin.write(PCM_SECOND[:8000])
            process.stdin.flush()
            time.sleep(0.12)
            process.send_signal(signal.SIGTERM)
            # Hold stdin open until after graceful capture shutdown.
            try:
                self.assertEqual(process.wait(timeout=8), 0)
                self.assertIn(PRIVATE.encode(), process.stdout.read())
            finally:
                if process.poll() is None:
                    process.kill()
        self.assertFalse(self.output.exists())

    def test_aaudio_reopen_preserves_worker_and_reports_gap(self):
        result = self.run_live('--duration', '2', '--telemetry', 'off', capture=True)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        _, status, rows = self.read_session()
        self.assertEqual(status['recorded_audio_s'], 2)
        self.assertEqual(status['capture_interruptions'], 1)
        self.assertEqual(status['worker_exit'], 0)
        gaps = [row for row in rows if row['event'] == 'gap']
        self.assertEqual(len(gaps), 1)
        self.assertTrue(gaps[0]['recovered'])
        self.assertEqual(gaps[0]['start'], 0.5)
        self.assertGreater(gaps[0]['wall_gap_s'], 0.15)

    def test_battery_timeout_terminates_descendants(self):
        pidfile = self.root / 'battery-helper-pid'
        self.write_executable('battery-command', f"""
import pathlib, subprocess, sys
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
pathlib.Path({str(pidfile)!r}).write_text(str(child.pid))
child.wait()
""")
        with patch.object(telemetry.shutil, 'which', return_value=str(self.root / 'battery-command')):
            self.assertEqual(telemetry.termux_battery(), {})
        pid = int(pidfile.read_text())
        stat = Path('/proc') / str(pid) / 'stat'
        for _ in range(20):
            try:
                if stat.read_text().rsplit(')', 1)[-1].split()[0] == 'Z':
                    break
            except FileNotFoundError:
                break
            time.sleep(0.05)
        else:
            os.kill(pid, signal.SIGKILL)
            self.fail('BatteryStatus descendant survived its timeout')

    def test_ephemeral_refuses_file_backed_android_capture(self):
        result = subprocess.run([*self.command, '--capture', 'termux-api', '--ephemeral'],
                                capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
