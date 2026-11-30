"""Which IsaacSwim built the cached vehicle, and rebuilding it after an upgrade."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from isaacswim.assets import __version__, cache_dir

__all__ = ["BUILD_STAMP", "built_by", "ensure_built"]

BUILD_STAMP = cache_dir() / "bluerov2_build.json"
LOCK = cache_dir() / ".bluerov2_build.lock"
STALE_LOCK_S = 3 * 3600


def built_by() -> dict:
    try:
        return json.loads(BUILD_STAMP.read_text())
    except (OSError, ValueError):
        return {}


def _built() -> bool:
    from isaacswim.assets.bluerov import DEFAULT_USD, JAWS_USD

    return DEFAULT_USD.is_file() or JAWS_USD.is_file()


def _lock() -> int:
    while True:
        try:
            return os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if time.time() - LOCK.stat().st_mtime > STALE_LOCK_S:
                    LOCK.unlink()
                    continue
            except FileNotFoundError:
                continue
            time.sleep(2.0)


def ensure_built() -> None:
    if not _built() or built_by().get("isaacswim") == __version__:
        return
    fd = _lock()
    try:
        info = built_by()
        if info.get("isaacswim") == __version__:
            return
        old = info.get("isaacswim", "an older version")
        print(f"[IsaacSwim] the vehicle in {cache_dir()} was built by IsaacSwim {old}; "
              f"rebuilding it for {__version__}", flush=True)
        cmd = [sys.executable, "-m", "isaacswim.assets.bluerov.build", *info.get("args", [])]
        if subprocess.run(cmd).returncode or built_by().get("isaacswim") != __version__:
            raise RuntimeError(
                "rebuilding the vehicle failed; rebuild it by hand with "
                "isaaclab.sh -p -m isaacswim.assets.bluerov.build")
    finally:
        os.close(fd)
        LOCK.unlink(missing_ok=True)
