#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

PORT="${PORT:-8000}"
HOST="127.0.0.1"
URL="http://${HOST}:${PORT}"

echo "=== Atlas SkillTech Placement & Internship Cell Assistant ==="

# 1. Ensure Python virtual environment exists with dependencies
if [ ! -x "$ROOT/.venv/bin/python" ]; then
  echo "Creating Python virtual environment..."
  python3 -m venv "$ROOT/.venv"
  "$ROOT/.venv/bin/pip" install --upgrade pip
  "$ROOT/.venv/bin/pip" install -r "$ROOT/requirements.txt"
fi

# 2. Find Ollama binary
OLLAMA_BIN=""
if command -v ollama >/dev/null 2>&1; then
  OLLAMA_BIN="$(command -v ollama)"
elif [ -x "/Applications/Ollama.app/Contents/Resources/ollama" ]; then
  OLLAMA_BIN="/Applications/Ollama.app/Contents/Resources/ollama"
fi

# 3. Start Ollama if not already reachable
if ! curl -fsS "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1; then
  if [ -n "$OLLAMA_BIN" ]; then
    echo "Starting local Ollama server..."
    nohup "$OLLAMA_BIN" serve >/tmp/atlas_ollama.log 2>&1 &
    for _ in $(seq 1 30); do
      if curl -fsS "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1; then
        break
      fi
      sleep 0.5
    done
  else
    echo "Warning: Ollama not found. Will use API key from environment if configured."
  fi
fi

# 4. Ensure a local model is pulled if Ollama is running
if [ -n "$OLLAMA_BIN" ] && curl -fsS "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1; then
  if ! "$OLLAMA_BIN" list | grep -qE "qwen3:8b|qwen2\.5:7b"; then
    echo "Pulling qwen3:8b model (first-time setup)..."
    "$OLLAMA_BIN" pull qwen3:8b
  fi
fi

# 5. Free port if a previous server.py is already running on it
if lsof -tiTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $PORT is already in use; stopping previous listener..."
  lsof -tiTCP:"$PORT" -sTCP:LISTEN | xargs kill 2>/dev/null || true
  sleep 0.5
fi

# 6. Open browser once server health endpoint responds
if [ "${OPEN_BROWSER:-1}" = "1" ]; then
  (
    for _ in $(seq 1 40); do
      if curl -fsS "${URL}/api/health" >/dev/null 2>&1; then
        if command -v open >/dev/null 2>&1; then
          open "$URL"
        fi
        break
      fi
      sleep 0.3
    done
  ) &
fi

echo "Launching Web UI at $URL (press Ctrl+C to stop)..."
exec "$ROOT/.venv/bin/python" "$ROOT/server.py" --host "$HOST" --port "$PORT"
