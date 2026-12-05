"""Run a Termux:API wrapper with ownership of the entire invocation."""

import os
import signal
import subprocess


def run_termux_api(command, timeout):
    # The wrapper shell launches the native Binder client. A timeout on the
    # shell alone can leave that client alive, waiting for the Android reply.
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
            return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
