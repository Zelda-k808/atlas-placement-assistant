#!/bin/bash
cd "$(dirname "$0")" || exit 1

URL="http://127.0.0.1:8765"
PYTHON=".venv/bin/python"
if [ ! -x "$PYTHON" ]; then
  PYTHON="python3"
fi

if curl -sf "$URL/api/health" >/dev/null 2>&1; then
  echo "The placement assistant is already running."
  open "$URL"
  exit 0
fi

echo "Starting the Atlas Placement Cell assistant..."
echo "Your browser will open at $URL"
echo "Leave this window open. Press Ctrl+C to stop."

(
  for _ in $(seq 1 80); do
    if curl -sf "$URL/api/health" >/dev/null 2>&1; then
      open "$URL"
      exit 0
    fi
    sleep 0.5
  done
) &

exec "$PYTHON" -u webapp.py
