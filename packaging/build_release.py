"""
build_release.py -- assemble a no-source-code release of the OSCE grading app.

Run this on YOUR machine (the one you develop on), with the SAME Python version the
instructor's computer will use (Python 3.12). It:

  1. compiles every one of our .py modules to Python bytecode (.pyc) -- the .py source is
     NOT included in the release;
  2. copies the already-built React frontend (frontend/dist);
  3. seeds the rubric and glossary data;
  4. adds the macOS launchers, the install guide and the "do not redistribute" notice;
  5. zips it all into  release/OSCE_Grading.zip  to hand over.

IMPORTANT
  * .pyc bytecode is tied to the Python *version*, not the operating system: bytecode built
    with Python 3.12 here runs on the instructor's Mac **only if that Mac also uses Python 3.12**.
    Build with 3.12 and the install guide pins 3.12 on the Mac. (Check: `python --version`.)
  * Build the frontend first:   cd frontend && npm run build
  * This script only COMPILES; it does not need torch/whisperx/etc. installed to run.

Usage (from the project root):
    python packaging/build_release.py
"""
from __future__ import annotations

import py_compile
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # the project root (holds api.py, grading.py, ...)
TEMPLATES = HERE / "templates"
OUT = ROOT / "release"
PKG = OUT / "OSCE_Grading"              # the folder the instructor receives
APP = PKG / "app"                       # our compiled code + the frontend

# Data files that are yours/the instructor's content (shipped as-is, not source code).
RUBRIC_FILES = ["rubric.json", "partial_credit.json"]      # -> data/rubric/
GLOSSARY_FILES = ["medications.json"]                      # -> data/glossary/ (optional)
APP_DATA_FILES = ["lexicon.json"]                          # -> app/ (optional, for WER eval)

# .py modules we never ship even as bytecode (dev/test only).
SKIP = {"build_release.py"}


def info(msg: str) -> None:
    print(f"  {msg}")


def check_python_version() -> None:
    v = sys.version_info
    print(f"Building with Python {v.major}.{v.minor}.{v.micro}")
    if (v.major, v.minor) != (3, 12):
        print(f"  WARNING: this is Python {v.major}.{v.minor}, but the release is meant for Python 3.12.")
        print("  The instructor's Mac must run the SAME minor version or the .pyc files will not load.")
        print("  Build with Python 3.12 unless you have changed the target.")
        if input("  Continue anyway? [y/N] ").strip().lower() != "y":
            sys.exit("Aborted. Re-run with Python 3.12.")


def compile_modules() -> int:
    APP.mkdir(parents=True, exist_ok=True)
    n = 0
    for src in sorted(ROOT.glob("*.py")):
        if src.name in SKIP:
            continue
        cfile = APP / (src.stem + ".pyc")
        # cfile named "<module>.pyc" (no __pycache__, no version tag) => importable as the module
        # with no .py present. doraise so a bad file fails the build loudly.
        py_compile.compile(str(src), cfile=str(cfile), doraise=True, optimize=0)
        n += 1
    info(f"compiled {n} modules to bytecode (.pyc) -> {APP}")
    return n


def copy_frontend() -> None:
    dist = ROOT / "frontend" / "dist"
    if not dist.exists():
        sys.exit("frontend/dist not found. Build the frontend first:  cd frontend && npm run build")
    dest = APP / "frontend" / "dist"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(dist, dest)
    info(f"copied built frontend -> {dest.relative_to(PKG)}")


def seed_data() -> None:
    for name in RUBRIC_FILES:
        src = ROOT / name
        if src.exists():
            dest = PKG / "data" / "rubric" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            info(f"seeded data/rubric/{name}")
        elif name == "rubric.json":
            sys.exit(f"{name} not found in {ROOT}; the app cannot run without the rubric.")
    for name in GLOSSARY_FILES:
        src = ROOT / name
        if src.exists():
            dest = PKG / "data" / "glossary" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            info(f"seeded data/glossary/{name}")
    for name in APP_DATA_FILES:
        src = ROOT / name
        if src.exists():
            shutil.copy2(src, APP / name)
            info(f"copied {name} -> app/")


def copy_support_files() -> None:
    # requirements for the Mac to pip-install the open-source libraries itself
    shutil.copy2(ROOT / "requirements.txt", PKG / "requirements.txt")
    info("copied requirements.txt")
    # templates: launchers, guide, notice, .env example
    mapping = {
        "install.command": "install.command",
        "Start OSCE Grading.command": "Start OSCE Grading.command",
        "README - Install guide (instructor).md": "README - Install guide (instructor).md",
        "NOTICE.txt": "NOTICE.txt",
        "env.example": ".env.example",
    }
    for tmpl, dest_name in mapping.items():
        src = TEMPLATES / tmpl
        if not src.exists():
            sys.exit(f"Missing template: {src}")
        dest = PKG / dest_name
        # normalise the shell scripts to Unix line endings and make them executable
        text = src.read_text(encoding="utf-8").replace("\r\n", "\n")
        dest.write_text(text, encoding="utf-8", newline="\n")
        if dest_name.endswith(".command"):
            dest.chmod(0o755)
        info(f"added {dest_name}")


def make_zip() -> Path:
    """Zip the release. .command files are forced to mode 0o755 inside the zip so they are
    executable on the Mac even when this build runs on Windows (where file modes are limited)."""
    archive = OUT / "OSCE_Grading.zip"
    if archive.exists():
        archive.unlink()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(PKG.rglob("*")):
            if path.is_dir():
                continue
            arcname = path.relative_to(OUT).as_posix()
            zi = zipfile.ZipInfo(arcname)
            mode = 0o755 if path.suffix == ".command" else 0o644
            zi.external_attr = (mode & 0o7777) << 16
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.date_time = (2026, 1, 1, 0, 0, 0)
            zf.writestr(zi, path.read_bytes())
    return archive


def main() -> None:
    check_python_version()
    if PKG.exists():
        shutil.rmtree(PKG)
    print("Assembling release...")
    compile_modules()
    copy_frontend()
    seed_data()
    copy_support_files()
    archive = make_zip()
    # sanity: no .py source anywhere in the release
    leaked = [p for p in PKG.rglob("*.py")]
    if leaked:
        sys.exit("ERROR: .py source files ended up in the release:\n  " + "\n  ".join(str(p) for p in leaked))
    print()
    print(f"Done. Folder: {PKG}")
    print(f"      Zip:    {archive}")
    print("No .py source is included. Hand over the zip; the instructor follows")
    print("'README - Install guide (instructor).md' inside it.")


if __name__ == "__main__":
    main()
