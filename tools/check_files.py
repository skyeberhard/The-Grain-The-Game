"""Fail if a tracked file is close to GitHub's limits (warns at 50 MB, refuses 100 MB). Run: python3 tools/check_files.py"""
import subprocess
import sys
from pathlib import Path

LIMIT_MB = 50


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


root = Path(git("rev-parse", "--show-toplevel").strip())
bad = []
for name in git("-C", str(root), "ls-files", "-z").split("\0"):
    path = root / name
    if not name or not path.is_file():
        continue
    size = path.stat().st_size / 1_000_000
    if size > LIMIT_MB:
        bad.append(f"{name}: {size:.1f} MB")

print("\n".join(bad) or f"OK: nothing over {LIMIT_MB} MB")
sys.exit(bool(bad))
