#!/bin/bash
set -o errexit

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="python3"
fi

"$PYTHON_BIN" -m flake8 .
"$PYTHON_BIN" -m pytest tests
