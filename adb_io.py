"""Android Debug Bridge (ADB) capture and input helpers for background emulator control."""

from __future__ import annotations

import io
import os
import random
import shutil
import subprocess
from PIL import Image

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

CANDIDATE_ADB_PATHS = (
    r"C:\Users\Bernardo\.gemini\antigravity\scratch\projetor-controle\scrcpy-win64-v5.0.1\adb.exe",
    r"C:\Program Files\Google\Play Games\current\emulator\adb.exe",
    r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe",
    r"C:\LDPlayer\LDPlayer9\adb.exe",
    r"C:\Program Files\Netease\MuMuPlayerGlobal-12.0\shell\adb.exe",
)

SCANCODE_TO_ANDROID_KEYCODE = {
    0x03: "9",  # 2 (skill)
    0x04: "10",  # 3 (MP)
    0x05: "11",  # 4 (HP)
}

LOCAL_EMULATOR_PORTS = (5555, 5554, 7555, 16384)
_CACHED_ADB: str | None = None


def find_adb_binary() -> str | None:
    """Return the first existing adb.exe path from PATH or known emulator installs."""
    global _CACHED_ADB
    if _CACHED_ADB is not None and os.path.isfile(_CACHED_ADB):
        return _CACHED_ADB
    which_adb = shutil.which("adb")
    candidates = ([which_adb] if which_adb else []) + list(CANDIDATE_ADB_PATHS)
    for path in candidates:
        if path and os.path.isfile(path):
            _CACHED_ADB = path
            return path
    _CACHED_ADB = None
    return None


def parse_adb_devices(output: str) -> list[str]:
    """Parse `adb devices` stdout and return serials with state == 'device'."""
    serials: list[str] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("*") or line.lower().startswith("list of devices"):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            serials.append(parts[0])
    return serials


def _run_adb(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[bytes] | None:
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout,
            creationflags=CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def try_connect_local_emulators(adb_path: str | None = None) -> list[str]:
    """Probe common local emulator ADB ports and return any connected device serials."""
    adb = adb_path or find_adb_binary()
    if not adb:
        return []
    for port in LOCAL_EMULATOR_PORTS:
        _run_adb([adb, "connect", f"127.0.0.1:{port}"], timeout=0.8)
    return list_adb_devices(adb_path=adb, connect_local=False)


def list_adb_devices(adb_path: str | None = None, connect_local: bool = False) -> list[str]:
    """Return connected ADB device serials, or [] if adb is missing or fails."""
    adb = adb_path or find_adb_binary()
    if not adb:
        return []
    res = _run_adb([adb, "devices"], timeout=2.5)
    if res is None or res.returncode != 0:
        return []
    devices = parse_adb_devices(res.stdout.decode("utf-8", errors="replace"))
    if not devices and connect_local:
        return try_connect_local_emulators(adb_path=adb)
    return devices


def capture_adb(serial: str, adb_path: str | None = None) -> Image.Image | None:
    """Capture the Android screen via `adb exec-out screencap -p` as RGB Image."""
    adb = adb_path or find_adb_binary()
    if not adb or not serial:
        return None
    res = _run_adb([adb, "-s", serial, "exec-out", "screencap", "-p"], timeout=3.0)
    if res is None or res.returncode != 0 or not res.stdout.startswith(b"\x89PNG"):
        return None
    raw = res.stdout.replace(b"\r\n", b"\n") if res.stdout.startswith(b"\x89PNG\r\r\n") else res.stdout
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        return im.convert("RGB")
    except (OSError, ValueError):
        return None


def adb_tap(serial: str, x: int, y: int, jitter_px: int = 0, adb_path: str | None = None) -> bool:
    """Send a tap event to Android via `adb shell input tap` with optional jitter."""
    adb = adb_path or find_adb_binary()
    if not adb or not serial:
        return False
    tx = max(0, int(x) + (random.randint(-jitter_px, jitter_px) if jitter_px > 0 else 0))
    ty = max(0, int(y) + (random.randint(-jitter_px, jitter_px) if jitter_px > 0 else 0))
    res = _run_adb([adb, "-s", serial, "shell", "input", "tap", str(tx), str(ty)], timeout=2.0)
    return bool(res is not None and res.returncode == 0)


def adb_key(serial: str, scancode: int, adb_path: str | None = None) -> bool:
    """Send a mapped keyevent to Android via `adb shell input keyevent`."""
    keycode = SCANCODE_TO_ANDROID_KEYCODE.get(scancode)
    adb = adb_path or find_adb_binary()
    if not adb or not serial or not keycode:
        return False
    res = _run_adb([adb, "-s", serial, "shell", "input", "keyevent", keycode], timeout=2.0)
    return bool(res is not None and res.returncode == 0)
