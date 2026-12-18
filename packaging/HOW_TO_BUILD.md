# How to build the instructor release (you, on your Windows machine)

This produces **OSCE_Grading.zip** — the app with **no `.py` source code** — to hand to the
instructor. Your modules are shipped as Python **bytecode (`.pyc`)**, which the Mac can run
because bytecode depends on the Python *version*, not the operating system.

## One rule that matters

Build with **Python 3.12** (your `python --version` must say `3.12.x`). The instructor's Mac will
also use Python 3.12 (the installer sets that up). If you build with 3.11 or 3.13, the `.pyc`
files will not load on the Mac. The build script warns you if the version is wrong.

## Steps

From the project root (`osce_project`):

```bash
cd frontend
npm run build
cd ..
python packaging\build_release.py
```

That's it. You get:

- `release\OSCE_Grading\` — the folder, and
- `release\OSCE_Grading.zip` — the file to send.

The script compiles every `*.py` in the project to `.pyc`, copies the built frontend, seeds the
rubric, adds the macOS launchers, the install guide and the notice, and **checks that no `.py`
source leaked into the release**.

## What the instructor receives (inside the zip)

```
OSCE_Grading/
  app/                 your code as .pyc (no .py), + frontend/dist, + lexicon.json
  data/rubric/         rubric.json, partial_credit.json  (your content)
  data/glossary/       medications.json                   (if present)
  requirements.txt     the Mac pip-installs these itself
  install.command      one-time setup (double-click)
  Start OSCE Grading.command
  README - Install guide (instructor).md
  NOTICE.txt
  .env.example
```

The Mac installs the open-source libraries (PyTorch, WhisperX, …) itself with pip, so you never
ship or cross-build those — pip fetches the correct Apple-Silicon versions automatically.

## Honest limits (so you can set expectations)

- `.pyc` hides your source and stops casual copying, but a determined expert could decompile it.
  Full secrecy would mean hosting the app yourself instead of handing it over.
- The grader prompts are text, so they exist as strings inside the bytecode either way.
- Speed is unchanged: ~50 minutes to grade one recording on the CPU.
- Pair the hand-off with `NOTICE.txt` ("my software, please don't redistribute").

## If the instructor's Python version ever differs

If a future Mac can only get, say, Python 3.13, rebuild this release with Python 3.13 on your side
and hand over the new zip. The `.pyc` must match the Mac's Python minor version.
