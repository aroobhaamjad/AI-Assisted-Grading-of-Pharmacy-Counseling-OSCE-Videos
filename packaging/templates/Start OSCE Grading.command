#!/bin/bash
# OSCE Grading -- start the app. Double-click this file.
# A Terminal window opens and the app appears in your web browser.
# Keep the window open while you use the app; close it to stop the app.

DIR="$(cd "$(dirname "$0")" && pwd)"

if [ ! -x "$DIR/venv/bin/python" ]; then
  echo "The app is not installed yet. Double-click 'install.command' first."
  echo "Press Enter to close."; read -r _; exit 1
fi

cd "$DIR/app"
export OSCE_DATA_DIR="$DIR/data"

# Start the Ollama service if it is not already running.
if ! pgrep -x ollama >/dev/null 2>&1; then
  (ollama serve >/dev/null 2>&1 &) || true
  sleep 3
fi

# Open the browser once the server answers.
(
  for _ in $(seq 1 40); do
    if curl -s http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
      open "http://127.0.0.1:8000"; break
    fi
    sleep 1
  done
) &

echo "Starting OSCE Grading..."
echo "When your browser opens, the app is ready. Keep this window open."
echo "Close this window to stop the app."
echo
exec "$DIR/venv/bin/python" -m uvicorn api:app --host 127.0.0.1 --port 8000
