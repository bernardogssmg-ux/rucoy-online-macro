"""Lightweight local game-window monitor for AI-assisted macro debugging."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime
import os
import signal
import sys
import time
from typing import Any
import numpy as np
from PIL import Image

import adb_io
from debug_log import (
    CAPTURES_DIR,
    LIVE_STATE_PATH,
    atomic_write_json,
    ensure_debug_dirs,
    iso_now,
    read_json_safe,
)
import win32_io


@dataclass
class MonitorConfig:
    interval_sec: float = 5.0
    stuck_sec: float = 30.0
    loop_count: int = 8
    diff_mad_threshold: float = 4.0
    diff_pct_threshold: float = 0.025
    window_query: str = ""
    always_detect_stuck: bool = False
    max_width: int = 1280
    only_on_error: bool = True
    anomaly_cooldown_sec: float = 30.0
    wall_loop_ticks: int = 3
    target_stuck_sec: float = 435.0
    target_transition_grace_sec: float = 10.0


@dataclass
class MonitorState:
    last_saved_thumb: np.ndarray | None = None
    last_seen_thumb: np.ndarray | None = None
    last_change_ts: float = field(default_factory=time.monotonic)
    last_stuck_save_ts: float = -1e9
    last_error_ts_seen: str = ""
    last_loop_sig_saved: tuple[Any, ...] | None = None
    last_loop_count_saved: int = 0
    wall_avoid_streak: int = 0
    no_walk_streak: int = 0
    last_anomaly_save_ts: dict[str, float] = field(default_factory=dict)
    last_normal_training_ts: float = -1e9
    saved_count: int = 0


def frame_thumbnail(img: Image.Image, size: tuple[int, int] = (128, 72)) -> np.ndarray:
    """Return a compact grayscale float32 thumbnail for fast screen-diff checks."""
    gray = img.convert("L").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.float32)


def compute_frame_diff(prev_thumb: np.ndarray | None, cur_thumb: np.ndarray) -> tuple[float, float]:
    """Return (mean_abs_diff, changed_pixel_fraction) against the previous thumbnail."""
    if prev_thumb is None or prev_thumb.shape != cur_thumb.shape:
        return 255.0, 1.0
    delta = np.abs(cur_thumb - prev_thumb)
    mad = float(delta.mean())
    changed_pct = float((delta >= 12.0).mean())
    return mad, changed_pct


def evaluate_capture_triggers(
    *,
    now_mono: float,
    cur_thumb: np.ndarray,
    state: MonitorState,
    cfg: MonitorConfig,
    live_data: dict[str, Any] | None,
) -> tuple[list[str], dict[str, float | int]]:
    """Decide whether to save this frame and return (trigger_reasons, metrics)."""
    ref_thumb = state.last_seen_thumb if state.last_seen_thumb is not None else state.last_saved_thumb
    mad, changed_pct = compute_frame_diff(ref_thumb, cur_thumb)
    screen_changed = (
        ref_thumb is None
        or mad >= cfg.diff_mad_threshold
        or changed_pct >= cfg.diff_pct_threshold
    )

    if screen_changed:
        state.last_seen_thumb = cur_thumb
        state.last_change_ts = now_mono

    unchanged_sec = 0.0 if screen_changed else max(0.0, now_mono - state.last_change_ts)

    internal_state = (live_data or {}).get("internal_state") or {}
    last_action = (live_data or {}).get("last_action") or {}
    macro_running = bool(internal_state.get("running", False))
    has_target = bool(internal_state.get("has_target", False))
    target_age = float(internal_state.get("target_age_sec") or 0.0)
    walk_status = str(internal_state.get("walk_status") or "")
    action_lock = str(internal_state.get("action_lock") or "")
    last_reason = str(last_action.get("reason") or "")
    hud_present = internal_state.get("hud_present", True)
    player_hp = float(internal_state.get("player_hp") if internal_state.get("player_hp") is not None else 1.0)
    danger_pk = bool(internal_state.get("danger_pk", False))
    action_alert = bool(last_action.get("alert", False))

    recent_errors = (live_data or {}).get("recent_errors") or []
    latest_err_ts = str(recent_errors[-1].get("timestamp", "")) if recent_errors else ""
    has_new_error = bool(latest_err_ts and latest_err_ts != state.last_error_ts_seen)

    repeat_count = int((live_data or {}).get("action_repeat_count") or 0)
    raw_sig = (live_data or {}).get("action_repeat_sig")
    repeat_sig = tuple(raw_sig) if isinstance(raw_sig, list) else None
    has_loop = False
    if macro_running and repeat_count >= cfg.loop_count and repeat_sig is not None:
        if repeat_sig != state.last_loop_sig_saved or repeat_count >= state.last_loop_count_saved + cfg.loop_count:
            has_loop = True

    normal_training = has_target and target_age < cfg.target_stuck_sec and not walk_status and not action_lock
    if normal_training:
        state.last_normal_training_ts = now_mono
    in_target_transition = (
        not normal_training
        and target_age < cfg.target_stuck_sec
        and (now_mono - state.last_normal_training_ts) <= cfg.target_transition_grace_sec
    )
    stuck_triggered = (
        not screen_changed
        and (macro_running or cfg.always_detect_stuck)
        and not normal_training
        and not in_target_transition
        and unchanged_sec >= cfg.stuck_sec
        and (now_mono - state.last_stuck_save_ts) >= cfg.stuck_sec
    )

    def _cooldown_ok(name: str) -> bool:
        return (now_mono - state.last_anomaly_save_ts.get(name, -1e9)) >= cfg.anomaly_cooldown_sec

    triggers: list[str] = []
    if not cfg.only_on_error:
        if state.last_saved_thumb is None:
            triggers.append("initial_capture")
        elif screen_changed:
            triggers.append("screen_changed")
    if has_new_error:
        triggers.append("macro_exception")
    if stuck_triggered:
        triggers.append("stuck_timeout")
    if has_loop:
        triggers.append("action_loop")

    wants_walk = action_lock in ("walk", "migrate") or "Procurando chão livre" in last_reason
    no_walk_now = (
        macro_running
        and not has_target
        and wants_walk
        and (
            ("walk_points" in internal_state and len(internal_state.get("walk_points") or []) == 0)
            or "Procurando chão livre" in last_reason
        )
    )
    if no_walk_now:
        state.no_walk_streak += 1
    else:
        state.no_walk_streak = 0
    if state.no_walk_streak >= 2 and _cooldown_ok("no_walk_path"):
        triggers.append("no_walk_path")

    wall_tokens = ("Parede ->", "Sem saída", "Procurando chão livre")
    wall_avoid_now = (
        macro_running
        and not normal_training
        and action_lock != "breakout"
        and (
            any(tok in walk_status for tok in wall_tokens if not (has_target and tok == "Sem saída"))
            or (not has_target and any(tok in last_reason for tok in wall_tokens))
        )
    )
    if wall_avoid_now:
        state.wall_avoid_streak += 1
    else:
        state.wall_avoid_streak = 0
    if state.wall_avoid_streak >= cfg.wall_loop_ticks and _cooldown_ok("wall_avoid_loop"):
        triggers.append("wall_avoid_loop")

    if macro_running and hud_present is False and _cooldown_ok("hud_missing"):
        triggers.append("hud_missing")

    if macro_running and (action_alert or danger_pk or player_hp <= 0.45) and _cooldown_ok("critical_alert"):
        triggers.append("critical_alert")

    metrics: dict[str, float | int] = {
        "mad_vs_last_saved": round(mad, 3),
        "changed_pct_vs_last_saved": round(changed_pct, 4),
        "unchanged_sec": round(unchanged_sec, 2),
        "repeated_action_count": repeat_count,
    }
    return triggers, metrics


def _resolve_game_target(
    cfg: MonitorConfig,
    live_data: dict[str, Any] | None,
) -> tuple[str, int, str, str, tuple[int, int, int, int] | None]:
    """Return (capture_mode, hwnd, title, adb_serial, exclude_rect) for the game window ONLY."""
    internal = (live_data or {}).get("internal_state") or {}
    updated_epoch = float((live_data or {}).get("updated_epoch") or 0.0)
    live_fresh = (time.time() - updated_epoch) <= 20.0

    exclude_raw = internal.get("exclude_rect")
    exclude_rect: tuple[int, int, int, int] | None = None
    if isinstance(exclude_raw, list) and len(exclude_raw) == 4:
        exclude_rect = (int(exclude_raw[0]), int(exclude_raw[1]), int(exclude_raw[2]), int(exclude_raw[3]))

    if live_fresh:
        bg_mode = str(internal.get("bg_mode") or "")
        adb_serial = str(internal.get("adb_serial") or "")
        if bg_mode == "adb" and adb_serial:
            return ("adb", 0, f"ADB ({adb_serial})", adb_serial, None)
        hwnd = int(internal.get("hwnd") or 0)
        if hwnd and win32_io.is_window_valid(hwnd) and not cfg.window_query:
            title = win32_io._get_window_title(hwnd)
            cls = win32_io._get_class_name(hwnd)
            if win32_io._is_game_window(title, cls):
                return ("win32", hwnd, title, "", exclude_rect)

    if cfg.window_query:
        q = cfg.window_query.lower()
        for w in win32_io.list_windows():
            if q in w.title.lower() or q in w.class_name.lower():
                return ("win32", w.hwnd, w.title, "", exclude_rect)
        return ("none", 0, "", "", None)

    best = win32_io.find_best_game_window()
    if best is not None:
        return ("win32", best.hwnd, best.title, "", exclude_rect)
    return ("none", 0, "", "", None)


def _capture_only_game_window(
    mode: str,
    hwnd: int,
    adb_serial: str,
    exclude_rect: tuple[int, int, int, int] | None,
) -> tuple[Image.Image | None, str]:
    """Capture ONLY the game window; never fall back to capturing other windows."""
    if mode == "adb":
        img = adb_io.capture_adb(adb_serial)
        if img is None:
            return None, "adb_capture_failed"
        return img, "ok"

    if mode != "win32" or not hwnd or not win32_io.is_window_valid(hwnd):
        return None, "game_window_not_found"

    # Try PrintWindow first so covered windows never leak other windows' pixels.
    cap = win32_io.capture_window(hwnd, exclude_rect=exclude_rect, background_only=True)
    if cap is not None:
        img, _rect = cap
        if not win32_io._is_black_image(img):
            return img, "ok"

    # Only allow foreground BitBlt/ImageGrab when the game window itself is focused.
    if win32_io.is_window_focused(hwnd):
        cap_fg = win32_io.capture_window(hwnd, exclude_rect=exclude_rect, background_only=False)
        if cap_fg is not None:
            img_fg, _rect = cap_fg
            if not win32_io._is_black_image(img_fg):
                return img_fg, "ok"
        return None, "foreground_black_frame"

    return None, "background_unreadable_skipped"


def _save_capture_pair(
    *,
    img: Image.Image,
    triggers: list[str],
    metrics: dict[str, float | int],
    window_info: dict[str, Any],
    live_data: dict[str, Any] | None,
    max_width: int,
    captures_dir: str = CAPTURES_DIR,
) -> tuple[str, str]:
    os.makedirs(captures_dir, exist_ok=True)
    dt = datetime.now().astimezone()
    stem = dt.strftime("%Y%m%d_%H%M%S_") + f"{dt.microsecond // 1000:03d}"
    img_name = f"{stem}.png"
    json_name = f"{stem}.json"
    img_path = os.path.join(captures_dir, img_name)
    json_path = os.path.join(captures_dir, json_name)

    save_img = img
    if max_width > 0 and img.width > max_width:
        new_h = max(1, int(round(img.height * (max_width / img.width))))
        save_img = img.resize((max_width, new_h), Image.Resampling.BILINEAR)
    save_img.save(img_path, format="PNG", optimize=True)

    payload = {
        "timestamp": dt.isoformat(timespec="milliseconds"),
        "image_file": img_name,
        "trigger_reasons": triggers,
        "window": window_info,
        "last_action": (live_data or {}).get("last_action"),
        "internal_state": (live_data or {}).get("internal_state") or {"running": False},
        "recent_errors": (live_data or {}).get("recent_errors") or [],
        "metrics": metrics,
    }
    atomic_write_json(json_path, payload)
    return img_path, json_path


def run_monitor_step(
    cfg: MonitorConfig,
    state: MonitorState,
    *,
    live_state_path: str = LIVE_STATE_PATH,
    captures_dir: str = CAPTURES_DIR,
) -> str:
    """Run one capture-and-check cycle and return a short status line."""
    live_data = read_json_safe(live_state_path)
    mode, hwnd, title, adb_serial, exclude_rect = _resolve_game_target(cfg, live_data)
    if mode == "none":
        return "Aguardando janela do jogo..."

    img, cap_status = _capture_only_game_window(mode, hwnd, adb_serial, exclude_rect)
    if img is None:
        return f"Captura ignorada ({cap_status}) — janela: {title or mode}"

    now_mono = time.monotonic()
    thumb = frame_thumbnail(img)
    triggers, metrics = evaluate_capture_triggers(
        now_mono=now_mono,
        cur_thumb=thumb,
        state=state,
        cfg=cfg,
        live_data=live_data,
    )
    if not triggers:
        return (
            f"Normal — sem erros (MAD={metrics['mad_vs_last_saved']}, "
            f"parado={metrics['unchanged_sec']}s)"
        )

    img_path, _json_path = _save_capture_pair(
        img=img,
        triggers=triggers,
        metrics=metrics,
        window_info={"mode": mode, "hwnd": hwnd, "title": title, "width": img.width, "height": img.height},
        live_data=live_data,
        max_width=cfg.max_width,
        captures_dir=captures_dir,
    )

    state.last_seen_thumb = thumb
    state.last_saved_thumb = thumb
    state.saved_count += 1
    if "stuck_timeout" in triggers:
        state.last_stuck_save_ts = now_mono
    if "macro_exception" in triggers:
        recent = (live_data or {}).get("recent_errors") or []
        if recent:
            state.last_error_ts_seen = str(recent[-1].get("timestamp", ""))
    if "action_loop" in triggers:
        raw_sig = (live_data or {}).get("action_repeat_sig")
        state.last_loop_sig_saved = tuple(raw_sig) if isinstance(raw_sig, list) else None
        state.last_loop_count_saved = int((live_data or {}).get("action_repeat_count") or 0)
    for t in ("no_walk_path", "wall_avoid_loop", "hud_missing", "critical_alert"):
        if t in triggers:
            state.last_anomaly_save_ts[t] = now_mono

    return f"Salvo [{', '.join(triggers)}] -> {os.path.basename(img_path)}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Monitor leve da janela do jogo para depuração do macro")
    parser.add_argument("--interval", type=float, default=5.0, help="Intervalo de captura em segundos (padrão: 5.0)")
    parser.add_argument("--stuck-sec", type=float, default=30.0, help="Segundos de tela parada para salvar (padrão: 30.0)")
    parser.add_argument("--loop-count", type=int, default=8, help="Repetições da mesma ação para detectar loop (padrão: 8)")
    parser.add_argument("--diff-mad", type=float, default=4.0, help="MAD mínimo para considerar mudança de tela (padrão: 4.0)")
    parser.add_argument("--diff-pct", type=float, default=0.025, help="Fração de pixels alterados (padrão: 0.025)")
    parser.add_argument("--window", default="", help="Filtro opcional de título/classe da janela do jogo")
    parser.add_argument("--always-stuck", action="store_true", help="Detecta travamento mesmo se o macro não estiver rodando")
    parser.add_argument("--all-changes", action="store_true", help="Salva também toda mudança de tela (modo antigo)")
    parser.add_argument("--once", action="store_true", help="Executa apenas 1 ciclo e sai")
    args = parser.parse_args(argv)

    ensure_debug_dirs()
    cfg = MonitorConfig(
        interval_sec=max(0.5, args.interval),
        stuck_sec=max(5.0, args.stuck_sec),
        loop_count=max(2, args.loop_count),
        diff_mad_threshold=max(0.1, args.diff_mad),
        diff_pct_threshold=max(0.001, args.diff_pct),
        window_query=args.window,
        always_detect_stuck=bool(args.always_stuck),
        only_on_error=not args.all_changes,
    )
    state = MonitorState()
    init_live = read_json_safe(LIVE_STATE_PATH)
    init_errors = (init_live or {}).get("recent_errors") or []
    if init_errors:
        state.last_error_ts_seen = str(init_errors[-1].get("timestamp", ""))

    stop_requested = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)

    print(
        f"[{iso_now()}] Monitor iniciado (modo={'somente_erros' if cfg.only_on_error else 'todas_mudancas'}, "
        f"intervalo={cfg.interval_sec}s, travamento={cfg.stuck_sec}s, loop={cfg.loop_count}x, pasta={CAPTURES_DIR})"
    )

    while not stop_requested:
        t0 = time.monotonic()
        msg = run_monitor_step(cfg, state)
        print(f"[{iso_now()}] {msg}")
        if args.once:
            break
        elapsed = time.monotonic() - t0
        sleep_for = max(0.2, cfg.interval_sec - elapsed)
        deadline = time.monotonic() + sleep_for
        while not stop_requested and time.monotonic() < deadline:
            time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))

    print(f"[{iso_now()}] Monitor encerrado. Capturas salvas: {state.saved_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
