#!/bin/sh
# paper/reproduce.sh --check in a fresh virtual environment that holds only paper/requirements.txt, so the
# rebuild depends on nothing else installed on this machine. Needs uv and Python 3.12. Run from the repository root.
set -eu
V=$(mktemp -d)
trap 'rm -rf "$V"' EXIT
uv venv -q --python "${PYTHON:-python3.12}" "$V/venv"
uv pip install -q --python "$V/venv/bin/python" -r paper/requirements.txt
"$V/venv/bin/python" -c "import sys; print('clean environment:', sys.version.split()[0])"
"$V/venv/bin/python" -m pip --version > /dev/null 2>&1 || true
uv pip list --python "$V/venv/bin/python" | tail -n +3 | awk '{print "  " $1 "==" $2}'
PY="$V/venv/bin/python" sh paper/reproduce.sh --check
