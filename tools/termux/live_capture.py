"""Owned microphone backends delivering signed little-endian 16 kHz mono PCM."""

import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from termux_audio import ffmpeg_environment
from termux_ipc import run_termux_api
from transcribe_links import SAMPLE_RATE

PRESETS = {'mic': 1, 'recognition': 6, 'communication': 7, 'unprocessed': 9}


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class PCMSource:
    def __init__(self, name, process=None, close_owner=None, source=None):
        self.name = name
        self.process = process
        self.close_owner = close_owner
        self.pipe = process.stdout if process else source
        self.initial = bytearray()
        self.first_read_s = None
        self.stopped = False
        self.closed = False

    def read(self, timeout=0.25):
        fd = self.pipe.fileno()
        if select.select([fd], [], [], timeout)[0]:
            return os.read(fd, 4096)
        return None

    def stop(self):
        if not self.stopped:
            self.stopped = True
            if self.process and self.process.poll() is None:
                self.process.terminate()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.stop()
            if self.process:
                stop_process(self.process)
        finally:
            self.pipe.close()
            if self.close_owner:
                self.close_owner()

    def verify(self, started, stopper=None):
        """Keep the startup samples for the pipeline, including its first speech."""
        end = time.monotonic() + (8 if self.name == 'termux-api' else 4)
        while time.monotonic() < end and not (stopper and stopper.is_set()):
            data = self.read()
            if data == b'':
                raise ValueError(f'{self.name} exited before delivering microphone PCM')
            if data:
                if self.first_read_s is None:
                    self.first_read_s = time.monotonic() - started
                self.initial.extend(data)
                if any(data):
                    return
        raise ValueError(f'{self.name} did not deliver nonzero PCM (check the Android microphone permission and mute switch)')


def launch_pcm(name, command, log, env=None, owner=None):
    try:
        return PCMSource(name, subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log,
            bufsize=0, start_new_session=True, env=env), close_owner=owner)
    except OSError:
        if owner:
            owner()
        raise


def pulse_sources(env):
    result = subprocess.run(['pactl', 'list', 'short', 'sources'], timeout=2,
                            capture_output=True, text=True, env=env)
    if result.returncode:
        raise ValueError(result.stderr.strip() or 'PulseAudio source enumeration failed')
    sources = []
    for line in result.stdout.splitlines():
        fields = line.split('\t')
        if len(fields) >= 3 and not fields[1].endswith('.monitor'):
            sources.append(fields[1])
    return sources


def pulse_input(args, log, sox=False):
    client = 'sox' if sox else 'parec'
    if not shutil.which(client) or not shutil.which('pactl'):
        raise ValueError(f'{client} and pactl are required')
    env = os.environ.copy()
    owner = None
    # Attach to an explicitly configured local server or start a private one.
    server = env.get('PULSE_SERVER')
    if server and (not (server.startswith('unix:') or server.startswith('/')) or any(c.isspace() for c in server)):
        raise ValueError('PULSE_SERVER must be a local Unix socket')
    if not server:
        if args.pulse_source and args.pulse_source != 'OpenSL_ES_source':
            raise ValueError('Set PULSE_SERVER to the local server hosting the requested PulseAudio source')
        if not shutil.which('pulseaudio'):
            raise ValueError('pulseaudio is required to start an OpenSL ES source')
        temp = tempfile.TemporaryDirectory(prefix='moss-audio-')
        socket = f'{temp.name}/native'
        cookie = f'{temp.name}/cookie'
        env.update(PULSE_RUNTIME_PATH=temp.name, PULSE_STATE_PATH=temp.name,
                   PULSE_SERVER=f'unix:{socket}', PULSE_COOKIE=cookie)
        try:
            process = subprocess.Popen(
                ['pulseaudio', '-n', '--daemonize=no', '--use-pid-file=no', '--exit-idle-time=-1',
                 f'--load=module-native-protocol-unix socket={socket} auth-cookie={cookie}',
                 '--load=module-sles-source'],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log,
                env=env, start_new_session=True)
        except OSError:
            temp.cleanup()
            raise

        def owner():
            try:
                stop_process(process)
            finally:
                temp.cleanup()

        deadline = time.monotonic() + 3
        while not Path(socket).exists():
            if process.poll() is not None or time.monotonic() >= deadline:
                owner()
                raise ValueError('Private PulseAudio server failed to start')
            time.sleep(0.04)
    try:
        sources = pulse_sources(env)
        source = args.pulse_source or next(iter(sources), None)
        if source not in sources:
            raise ValueError('No PulseAudio microphone source available; playback monitors are excluded')
        if sox:
            command = [client, '-q', '--buffer', '2048', '-t', 'pulseaudio', source,
                       '-t', 'raw', '-e', 'signed-integer', '-b', '16', '-L',
                       '-r', str(SAMPLE_RATE), '-c', '1', '-']
        else:
            command = [client, '--raw', f'--device={source}', '--format=s16le',
                       f'--rate={SAMPLE_RATE}', '--channels=1', '--latency-msec=60']
    except (OSError, ValueError, subprocess.TimeoutExpired):
        if owner:
            owner()
        raise
    return launch_pcm('sox' if sox else 'pulse', command, log, env, owner)


class APISource(PCMSource):
    """Feed a single growing Ogg stream to FFmpeg without restarting the mic."""

    def __init__(self, folder, log):
        self.encoded = folder / 'capture-fallback.ogg'
        self.log = log
        self.finish = threading.Event()
        self.abort = threading.Event()
        self.closed_recording = False
        self.error = None
        if not shutil.which('ffmpeg') or not shutil.which('termux-microphone-record'):
            raise ValueError('Termux:API app, termux-api and FFmpeg are required')
        info = self.info()
        if info.get('isRecording') is not False:
            raise ValueError('Termux:API already has a recording or did not report its state')
        # A failed/ambiguous start is bounded by the service's recording limit.
        try:
            response = self.api('-f', str(self.encoded), '-l', '900', '-e', 'opus',
                                '-r', '48000', '-c', '1')
            if 'Recording started:' not in response:
                raise ValueError(response.strip() or 'Termux:API recording did not start')
            process = subprocess.Popen(
                ['ffmpeg', '-nostdin', '-v', 'error', '-f', 'ogg', '-i', 'pipe:0',
                 '-f', 's16le', '-ac', '1', '-ar', str(SAMPLE_RATE), 'pipe:1'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=0,
                env=ffmpeg_environment(), start_new_session=True)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            self.stop_owned_recording()
            raise
        super().__init__('termux-api', process)
        self.tail_thread = threading.Thread(target=self.tail, name='ogg-tail', daemon=True)
        self.tail_thread.start()

    @staticmethod
    def api(*args):
        result = run_termux_api(['termux-microphone-record', *args], timeout=4)
        if result.returncode:
            raise ValueError((result.stderr or result.stdout).strip() or 'Termux:API command failed')
        return result.stdout

    def info(self):
        try:
            info = json.loads(self.api('-i'))
        except json.JSONDecodeError as error:
            raise ValueError('Termux:API did not return recording status') from error
        if not isinstance(info, dict):
            raise ValueError('Termux:API returned an invalid recording status')
        return info

    def stop_owned_recording(self):
        try:
            info = self.info()
            if info.get('isRecording') is False:
                self.closed_recording = True
            elif info.get('outputFile') == str(self.encoded):
                self.closed_recording = 'Recording finished:' in self.api('-q')
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            self.error = f'Termux:API recorder stop could not be verified: {error}'

    def tail(self):
        try:
            with self.process.stdin as output:
                while not self.encoded.is_file():
                    if self.abort.is_set():
                        return
                    if self.finish.is_set():
                        self.stop_owned_recording()
                        return
                    time.sleep(0.05)
                with self.encoded.open('rb') as source:
                    while not self.abort.is_set():
                        if self.finish.is_set() and not self.closed_recording:
                            self.stop_owned_recording()
                            if not self.closed_recording:
                                return
                        if data := source.read(8192):
                            output.write(data)
                        elif self.finish.is_set():
                            return
                        else:
                            self.finish.wait(0.04)
        except (BrokenPipeError, OSError) as error:
            self.error = f'Termux:API PCM decode ended: {error}'

    def stop(self):
        self.stopped = True
        self.finish.set()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.stop()
        self.tail_thread.join(timeout=9)
        self.abort.set()
        stop_process(self.process)
        self.tail_thread.join(timeout=1)
        self.pipe.close()
        if not self.closed_recording:
            self.stop_owned_recording()
        if self.closed_recording:
            self.encoded.unlink(missing_ok=True)


def open_aaudio(args, log):
    command = [str(args.build / 'moss-live-aaudio'), str(SAMPLE_RATE), '1',
               str(PRESETS[args.preset]), str(args.device_id)]
    if args.ephemeral:
        command.append('--ephemeral')
    env = os.environ | {'MTD_LIVE_PARENT_PID': str(os.getpid())}
    return launch_pcm('aaudio', command, log, env)


def open_source(args, folder, log, failures, stopper=None):
    if args.input_pcm is not None:
        pipe = sys.stdin.buffer if str(args.input_pcm) == '-' else args.input_pcm.open('rb')
        return PCMSource('input-pcm', source=pipe)
    choices = [args.capture]
    if args.capture == 'auto':
        if args.device_id or args.preset != 'recognition':
            choices = ['aaudio']
        elif args.pulse_source:
            choices = ['pulse', 'sox']
        else:
            choices = ['aaudio', 'pulse', 'sox']
            if not args.ephemeral:
                choices.append('termux-api')
    for name in choices:
        started = time.monotonic()
        source = None
        try:
            if name == 'aaudio':
                source = open_aaudio(args, log)
            elif name == 'termux-api':
                if args.ephemeral:
                    raise ValueError('Termux:API capture requires an audio file')
                source = APISource(folder, log)
            else:
                source = pulse_input(args, log, sox=name == 'sox')
            source.verify(started, stopper)
            return source
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            failures.append(f'{name} — {error}')
            if source:
                source.close()
        if stopper and stopper.is_set():
            break
    raise ValueError('Microphone capture failed. ' + '; '.join(failures))
