"""Lightweight decision/state/error logging for macro debugging."""

from __future__ import annotations

from collections import deque
from datetime import datetime
import json
import os
import threading
import time
from typing import Any

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEBUG_DIR = os.path.join(BASE_DIR, "debug")
CAPTURES_DIR = os.path.join(DEBUG_DIR, "capturas")
LOGS_DIR = os.path.join(DEBUG_DIR, "logs")
LIVE_STATE_PATH = os.path.join(LOGS_DIR, "live_state.json")
DECISIONS_LOG_PATH = os.path.join(LOGS_DIR, "decisions.jsonl")
ERRORS_LOG_PATH = os.path.join(LOGS_DIR, "errors.jsonl")

MAX_LOG_BYTES = 5 * 1024 * 1024
MAX_RECENT_ERRORS = 10


def ensure_debug_dirs() -> None:
    os.makedirs(CAPTURES_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)


def iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def atomic_write_json(path: str, data: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def read_json_safe(path: str) -> dict[str, Any] | None:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            obj = json.load(fh)
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def _rotate_if_needed(path: str, max_bytes: int = MAX_LOG_BYTES) -> None:
    try:
        if os.path.exists(path) and os.path.getsize(path) >= max_bytes:
            prev = f"{path}.1"
            if os.path.exists(prev):
                os.remove(prev)
            os.replace(path, prev)
    except OSError:
        pass


def append_jsonl(path: str, record: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _rotate_if_needed(path)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class MacroDebugRecorder:
    """Thread-safe ring buffer + JSONL logger for TrainerApp decisions and errors."""

    def __init__(self, logs_dir: str = LOGS_DIR) -> None:
        self.logs_dir = logs_dir
        self.live_state_path = os.path.join(logs_dir, "live_state.json")
        self.decisions_path = os.path.join(logs_dir, "decisions.jsonl")
        self.errors_path = os.path.join(logs_dir, "errors.jsonl")
        self._lock = threading.Lock()
        self._recent_errors: deque[dict[str, Any]] = deque(maxlen=MAX_RECENT_ERRORS)
        self._last_decision_sig: tuple[Any, ...] | None = None
        self._last_decision_log_ts: float = -1e9
        self._last_live_flush_ts: float = -1e9
        self._last_error_sig: str = ""
        self._last_error_ts: float = -1e9
        self._repeat_sig: tuple[Any, ...] | None = None
        self._repeat_count: int = 0
        self._last_action: dict[str, Any] | None = None
        self._last_state: dict[str, Any] = {"running": False}

    def record_error(self, message: str, *, traceback_str: str = "", source: str = "macro") -> None:
        now_mono = time.monotonic()
        sig = f"{source}:{message}"
        with self._lock:
            if sig == self._last_error_sig and (now_mono - self._last_error_ts) < 5.0:
                return
            self._last_error_sig = sig
            self._last_error_ts = now_mono
            entry = {
                "timestamp": iso_now(),
                "source": source,
                "message": message,
                "traceback": traceback_str[-2000:] if traceback_str else "",
            }
            self._recent_errors.append(entry)
            try:
                append_jsonl(self.errors_path, entry)
                self._flush_live_locked(now_mono, force=True)
            except OSError:
                pass

    def record_status(self, *, running: bool, reason: str = "", state: dict[str, Any] | None = None) -> None:
        now_mono = time.monotonic()
        with self._lock:
            if state:
                self._last_state = dict(state)
            self._last_state["running"] = bool(running)
            if reason:
                self._last_state["status_reason"] = reason
            try:
                append_jsonl(
                    self.decisions_path,
                    {
                        "timestamp": iso_now(),
                        "event": "macro_state",
                        "running": bool(running),
                        "reason": reason,
                        "state": self._last_state,
                    },
                )
                self._flush_live_locked(now_mono, force=True)
            except OSError:
                pass

    def record_step(
        self,
        *,
        action_kind: str,
        x: int,
        y: int,
        scancode: int,
        reason: str,
        alert: bool,
        state: dict[str, Any],
    ) -> None:
        now_mono = time.monotonic()
        action_dict = {
            "timestamp": iso_now(),
            "kind": action_kind,
            "x": int(x),
            "y": int(y),
            "scancode": int(scancode),
            "reason": reason,
            "alert": bool(alert),
        }
        with self._lock:
            self._last_state = dict(state)
            if action_kind != "none":
                self._last_action = action_dict
                repeat_sig = (action_kind, reason, x // 32, y // 32, scancode)
                if repeat_sig == self._repeat_sig:
                    self._repeat_count += 1
                else:
                    self._repeat_sig = repeat_sig
                    self._repeat_count = 1

            decision_sig = (action_kind, reason, state.get("action_lock", ""), state.get("walk_status", ""))
            should_log = (
                action_kind != "none"
                or decision_sig != self._last_decision_sig
                or (now_mono - self._last_decision_log_ts) >= 2.0
            )
            if should_log:
                self._last_decision_sig = decision_sig
                self._last_decision_log_ts = now_mono
                try:
                    append_jsonl(
                        self.decisions_path,
                        {
                            "timestamp": action_dict["timestamp"],
                            "event": "step",
                            "action": action_dict,
                            "repeat_count": self._repeat_count,
                            "state": self._last_state,
                        },
                    )
                except OSError:
                    pass

            try:
                self._flush_live_locked(now_mono, force=(action_kind != "none"))
            except OSError:
                pass

    def _flush_live_locked(self, now_mono: float, force: bool = False) -> None:
        if not force and (now_mono - self._last_live_flush_ts) < 1.0:
            return
        self._last_live_flush_ts = now_mono
        payload = {
            "updated_at": iso_now(),
            "updated_epoch": time.time(),
            "last_action": self._last_action,
            "action_repeat_count": self._repeat_count,
            "action_repeat_sig": list(self._repeat_sig) if self._repeat_sig else None,
            "internal_state": self._last_state,
            "recent_errors": list(self._recent_errors),
        }
        atomic_write_json(self.live_state_path, payload)
