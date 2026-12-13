#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "=================================================="
echo "  Autonomous FPV RC Racer - One-Click Launcher"
echo "  Warm Daylight Racing Studio (localhost:8000)"
echo "=================================================="
echo

if command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_CMD="python"
else
    echo "[ERROR] Python 3.10+ was not found. Please install Python 3."
    exit 1
fi

if [ ! -x "venv/bin/python" ]; then
    echo "[1/3] Creating local Python virtual environment..."
    "$PYTHON_CMD" -m venv venv
fi

# shellcheck disable=SC1091
source venv/bin/activate

if ! python -c "import fastapi, uvicorn, cv2, numpy, yaml, pytest" >/dev/null 2>&1; then
    echo "[2/3] Installing dependencies from requirements.txt..."
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
else
    echo "[2/3] Dependencies already installed."
fi

URL="http://localhost:8000"
echo "[3/3] Starting server on $URL ..."
echo "Press Ctrl+C to stop the server."
echo

(
    sleep 2
    if command -v open >/dev/null 2>&1; then
        open "$URL" >/dev/null 2>&1 || true
    elif command -v xdg-open >/dev/null 2>&1; then
        xdg-open "$URL" >/dev/null 2>&1 || true
    elif grep -qi microsoft /proc/version 2>/dev/null; then
        cmd.exe /c start "$URL" >/dev/null 2>&1 || true
    fi
) &

if [ -n "${AI_SERVER_URL:-}" ]; then
    python -m uvicorn src.ai_server.server:app --host 127.0.0.1 --port 8001 &
    AI_PID=$!
    trap 'kill $AI_PID 2>/dev/null || true' EXIT
fi

exec python -m uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload --reload-dir src --reload-dir config --reload-dir web
