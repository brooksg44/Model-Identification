#!/bin/sh
# Run identify.py, setting up its Python environment on first use.
set -e
here="$(cd "$(dirname "$0")" && pwd)"
py="$here/.venv/bin/python"
if ! "$py" -c "import numpy" >/dev/null 2>&1; then
    echo "Setting up (first run only)..." >&2
    if command -v uv >/dev/null 2>&1; then
        [ -d "$here/.venv" ] || uv venv -q "$here/.venv"
        uv pip install -q --python "$py" "numpy>=1.24"
    else
        [ -d "$here/.venv" ] || python3 -m venv "$here/.venv"
        "$py" -m pip install -q "numpy>=1.24"
    fi
fi
exec "$py" "$here/identify.py" "$@"
