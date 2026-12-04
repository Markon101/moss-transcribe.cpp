#!/data/data/com.termux/files/usr/bin/sh
set -eu
MOSS_FORK=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python "$MOSS_FORK/tools/termux/transcribe_live.py" "$@"
