#!/bin/bash
# OSCE Grading -- one-time installer for macOS (Apple Silicon).
# Double-click this file. If macOS blocks it, right-click it and choose "Open",
# then click "Open" again. It installs everything the app needs; it does not need
# administrator rights unless Homebrew asks.

set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

echo "============================================================"
echo " OSCE AI-Assisted Grading -- installer"
echo "============================================================"
echo "This downloads Python libraries and the AI model (a few GB)."
echo "A good internet connection is needed. It can take 15-30 minutes"
echo "the first time. You can leave it running."
echo

# --- 1. Python 3.12 -------------------------------------------------------------
PY=""
for c in python3.12 /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12; do
  if command -v "$c" >/dev/null 2>&1; then PY="$(command -v "$c")"; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3.12 is required and was not found."
  if command -v brew >/dev/null 2>&1; then
    echo "Installing Python 3.12 with Homebrew..."
    brew install python@3.12
    PY="$(brew --prefix)/bin/python3.12"
  else
    echo
    echo "Please install ONE of these, then run this installer again:"
    echo "  * Homebrew (https://brew.sh), then:  brew install python@3.12"
    echo "  * Python 3.12 from https://www.python.org/downloads/macos/"
    echo
    echo "(The app is built for Python 3.12 and will not run on 3.11 or 3.13.)"
    exit 1
  fi
fi
echo "Using Python: $("$PY" --version)  at  $PY"
case "$("$PY" --version)" in
  *" 3.12."*) : ;;
  *) echo "ERROR: that is not Python 3.12. The app will not run. Install Python 3.12 and retry."; exit 1 ;;
esac
echo

# --- 2. Python environment + libraries -----------------------------------------
if [ ! -d venv ]; then
  echo "Creating the Python environment..."
  "$PY" -m venv venv
fi
./venv/bin/python -m pip install --upgrade pip
echo "Installing libraries (PyTorch, WhisperX, pyannote, ...). This is the long step."
./venv/bin/pip install -r requirements.txt
echo

# --- 3. Ollama + the grading model ---------------------------------------------
if ! command -v ollama >/dev/null 2>&1 && [ ! -x /Applications/Ollama.app/Contents/Resources/ollama ]; then
  echo "Installing Ollama (runs the local language model)..."
  if command -v brew >/dev/null 2>&1; then
    brew install --cask ollama || brew install ollama
  else
    echo
    echo "Please install Ollama for macOS from https://ollama.com/download ,"
    echo "open it once, then run this installer again."
    exit 1
  fi
fi
# make sure the Ollama service is up, then pull the model
(ollama serve >/dev/null 2>&1 &) || true
sleep 4
echo "Downloading the grading model llama3.1:8b (about 4.7 GB)..."
ollama pull llama3.1:8b
echo

# --- 4. Hugging Face token (speaker separation) --------------------------------
if [ ! -f app/.env ]; then
  echo "The speaker-separation step uses a free Hugging Face model that needs a token."
  echo "  1. Make a free account at https://huggingface.co"
  echo "  2. Accept the terms at https://huggingface.co/pyannote/speaker-diarization-3.1"
  echo "  3. Create a token at https://huggingface.co/settings/tokens"
  echo
  read -r -p "Paste your Hugging Face token now (or press Enter to add it later): " HF
  if [ -n "$HF" ]; then
    printf 'HF_TOKEN=%s\n' "$HF" > app/.env
    echo "Saved to app/.env"
  else
    echo "Skipped. When you have the token, create a file app/.env containing:  HF_TOKEN=your_token"
  fi
fi
echo

# --- 5. Data folders ------------------------------------------------------------
mkdir -p data/audio data/results data/reviews data/database data/raw
echo "============================================================"
echo " Install complete."
echo " Double-click 'Start OSCE Grading' to run the app."
echo "============================================================"
