"""Shared audio subprocess settings for Termux."""

import os
from pathlib import Path


def ffmpeg_environment():
    env = os.environ.copy()
    prefix = env.get('PREFIX')
    if env.get('TERMUX_VERSION') and prefix:
        libc = Path(prefix) / 'lib' / 'libc++_shared.so'
        if libc.is_file():
            preload = env.get('LD_PRELOAD')
            env['LD_PRELOAD'] = f'{libc}:{preload}' if preload else str(libc)
    return env
