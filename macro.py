"""Rucoy Stat Trainer — Dark Always-On-Top GUI & CLI vision test."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
import traceback
from PIL import Image, ImageDraw, ImageTk

try:
    import winsound
except ImportError:
    winsound = None

from debug_log import MacroDebugRecorder
from engine import Action, MacroConfig, TrainerEngine
from vision import FrameAnalysis, PLAYER_DEADZONE_TILES, SAFE_WALK_BOUNDS, analyze_frame, is_safe_game_point
import adb_io
import win32_io

BG = "#0f141c"
CARD_BG = "#171d27"
INPUT_BG = "#0d1117"
CTRL_BG = "#252e3d"
CTRL_HOVER = "#323d50"
BORDER = "#2a3444"
FG = "#e6edf3"
MUTED = "#8b949e"
GREEN = "#2ea043"
GREEN_BRIGHT = "#3fb950"
RED = "#da3633"
RED_BRIGHT = "#f85149"
AMBER = "#d29922"
AMBER_BRIGHT = "#e3b341"
BLUE = "#2f81f7"
CYAN = "#39c5cf"
WARN_BG = "#352115"

PREVIEW_W = 352
PREVIEW_H = 198
HOTKEY_POLL_MS = 35
PAUSED_TICK_MS = 240
UI_REFRESH_MS = 75
ALERT_COOLDOWN_SEC = 4.0
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")

TARGET_PRIORITY_CHOICES = (
    ("Menor HP (limpar)", "min_hp"),
    ("Maior HP (Defesa 3-4 mobs)", "max_hp"),
)
NAV_MODE_CHOICES = (
    ("Corredores Livres", "explore"),
    ("Circuito Ida/Volta", "circuit"),
    ("Fixo no Spot", "spot"),
)
UNSTICK_CHOICES = (
    ("Pulso Skill Q", "skill_q"),
    ("Trocar Mob", "switch_mob"),
    ("Off", "off"),
)

TARGET_LABEL_TO_VAL = dict(TARGET_PRIORITY_CHOICES)
TARGET_VAL_TO_LABEL = {v: k for k, v in TARGET_PRIORITY_CHOICES}
NAV_LABEL_TO_VAL = dict(NAV_MODE_CHOICES)
NAV_VAL_TO_LABEL = {v: k for k, v in NAV_MODE_CHOICES}
UNSTICK_LABEL_TO_VAL = dict(UNSTICK_CHOICES)
UNSTICK_VAL_TO_LABEL = {v: k for k, v in UNSTICK_CHOICES}


def _clamp_int(var: tk.StringVar | tk.IntVar, default: int, lo: int, hi: int) -> int:
    try:
        val = int(var.get())
    except (ValueError, tk.TclError):
        return default
    return max(lo, min(hi, val))


def _clamp_raw_int(val: object, default: int, lo: int, hi: int) -> int:
    try:
        num = int(val)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return default
    return max(lo, min(hi, num))


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "--%"
    return f"{max(0, min(100, int(round(val * 100))))}%"


def _fmt_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _draw_outlined_text(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, fill: str) -> None:
    x, y = xy
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        draw.text((x + dx, y + dy), text, fill="#0d1117")
    draw.text((x, y), text, fill=fill)


def _draw_preview(
    img: Image.Image,
    frame: FrameAnalysis,
    mode: str,
    last_click: tuple[int, int] | None,
    show_pk_alert: bool = True,
) -> Image.Image:
    preview = img.convert("RGB").resize((PREVIEW_W, PREVIEW_H), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(preview)

    fw = max(1, frame.width)
    fh = max(1, frame.height)
    sx = PREVIEW_W / fw
    sy = PREVIEW_H / fh

    # Safe walk zone boundary (protects potions, weapons, top HUD, and bottom edge)
    sx1, sy1, sx2, sy2 = SAFE_WALK_BOUNDS
    draw.rectangle(
        [sx1 * PREVIEW_W, sy1 * PREVIEW_H, sx2 * PREVIEW_W, sy2 * PREVIEW_H],
        outline="#26354a",
        width=1,
    )

    # Range ring around player center
    cx, cy = PREVIEW_W / 2.0, PREVIEW_H / 2.0
    range_tiles = 1.85 if mode == "melee" else 4.6
    rx = range_tiles * frame.tile_px * sx
    ry = range_tiles * frame.tile_px * sy
    if rx > 4 and ry > 4:
        bbox = [cx - rx, cy - ry, cx + rx, cy + ry]
        for deg in range(0, 360, 12):
            draw.arc(bbox, start=deg, end=deg + 6, fill="#00e5ff", width=1)

    # Player no-click deadzone
    dz_x = PLAYER_DEADZONE_TILES * frame.tile_px * sx
    dz_y = PLAYER_DEADZONE_TILES * frame.tile_px * sy
    draw.rectangle([cx - dz_x, cy - dz_y, cx + dz_x, cy + dz_y], outline="#ff6b6b", width=1)

    # Verified open walk points
    for pt in getattr(frame, "walk_points", ()):
        wx, wy = pt[-2], pt[-1]
        px, py = wx * sx, wy * sy
        draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill="#2ea043")

    # Blocked tiles (non-floor / obstacles / void)
    for bx, by in getattr(frame, "blocked_points", ()):
        px, py = bx * sx, by * sy
        draw.line([px - 3, py - 3, px + 3, py + 3], fill="#f85149", width=1)
        draw.line([px - 3, py + 3, px + 3, py - 3], fill="#f85149", width=1)

    # Detected staircases (strict no-click hazard)
    for stx, sty in getattr(frame, "stair_points", ()):
        px, py = stx * sx, sty * sy
        draw.rectangle([px - 7, py - 7, px + 7, py + 7], outline="#ffd700", width=2)

    # BFS detour paths to reachable mobs behind obstacles
    for e in getattr(frame, "enemies", ()):
        dxy = getattr(e, "approach_xy", None)
        if dxy is not None:
            dx_p, dy_p = dxy[0] * sx, dxy[1] * sy
            ex_p, ey_p = e.x * sx, e.y * sy
            draw.line([cx, cy, dx_p, dy_p, ex_p, ey_p], fill="#00e5ff", width=1)
            draw.ellipse([dx_p - 3, dy_p - 3, dx_p + 3, dy_p + 3], fill="#00e5ff")

    # Detected HUD loot hand button
    loot_btn = getattr(frame, "loot_button", None)
    if loot_btn is not None:
        lx, ly = loot_btn[0] * sx, loot_btn[1] * sy
        draw.rectangle([lx - 8, ly - 10, lx + 8, ly + 10], outline="#f8993f", width=2)
        draw.line([lx - 5, ly, lx + 5, ly], fill="#f8993f", width=1)
        draw.line([lx, ly - 5, lx, ly + 5], fill="#f8993f", width=1)

    # Detected Disconnected -> Reconnect button
    rec_btn = getattr(frame, "reconnect_button", None)
    if rec_btn is not None:
        rx_p, ry_p = rec_btn[0] * sx, rec_btn[1] * sy
        draw.rectangle([rx_p - 18, ry_p - 8, rx_p + 18, ry_p + 8], outline="#00e5ff", width=2)

    # Detected dimmed overlay -> top-right back arrow button
    back_btn = getattr(frame, "back_button", None)
    if back_btn is not None:
        bx_p, by_p = back_btn[0] * sx, back_btn[1] * sy
        draw.rectangle([bx_p - 10, by_p - 10, bx_p + 10, by_p + 10], outline="#00e5ff", width=2)

    # Active green walk destination tile
    wbox = getattr(frame, "walk_box", None)
    if wbox is not None:
        wx1, wy1, wx2, wy2 = wbox
        draw.rectangle(
            [wx1 * sx, wy1 * sy, wx2 * sx, wy2 * sy],
            outline="#2ea043",
            width=2,
        )

    # Active target box
    if frame.has_target and frame.target_box is not None:
        bx1, by1, bx2, by2 = frame.target_box
        draw.rectangle(
            [bx1 * sx, by1 * sy, bx2 * sx, by2 * sy],
            outline="#ff5522",
            width=2,
        )

    # Detected enemies
    for enemy in frame.enemies:
        ex = enemy.x * sx
        ey = enemy.y * sy
        blocked = bool(getattr(enemy, "line_blocked", False))
        ecolor = "#8b949e" if blocked else "#3fb950"
        draw.line([ex - 5, ey, ex + 5, ey], fill=ecolor, width=1)
        draw.line([ex, ey - 5, ex, ey + 5], fill=ecolor, width=1)
        if blocked:
            draw.line([ex - 3, ey - 3, ex + 3, ey + 3], fill="#f85149", width=1)
        pct = max(0, min(100, int(round(enemy.hp_pct * 100))))
        hp_label = f"{pct}%"
        _draw_outlined_text(draw, (ex + 6, max(1.0, ey - 9)), hp_label, ecolor)

    # Last clicked point and direction line
    if last_click is not None:
        lx = last_click[0] * sx
        ly = last_click[1] * sy
        draw.line([cx, cy, lx, ly], fill="#ffd700", width=1)
        draw.ellipse([lx - 5, ly - 5, lx + 5, ly + 5], outline="#ffd700", width=2)

    # Status alert banners inside preview
    banner_y = 0
    if show_pk_alert and getattr(frame, "danger_pk", False):
        draw.rectangle([0, banner_y, PREVIEW_W, banner_y + 16], fill="#da3633")
        draw.text((PREVIEW_W // 2 - 32, banner_y + 2), "ALERTA PK!", fill="#ffffff")
        banner_y += 16
    if getattr(frame, "is_exhausted_msg", False):
        draw.rectangle([0, banner_y, PREVIEW_W, banner_y + 16], fill="#b65a12")
        draw.text((PREVIEW_W // 2 - 52, banner_y + 2), "EXHAUST DETECTADO", fill="#ffffff")
        banner_y += 16
    if not getattr(frame, "hud_present", True) and not getattr(frame, "is_black_frame", False):
        draw.rectangle([0, PREVIEW_H - 16, PREVIEW_W, PREVIEW_H], fill="#9e6a03")
        draw.text((PREVIEW_W // 2 - 54, PREVIEW_H - 14), "HUD DO JOGO OCULTA", fill="#ffffff")

    return preview


def _capture_and_analyze(
    bg_mode: str,
    hwnd: int,
    adb_serial: str,
    exclude_rect: tuple[int, int, int, int] | None,
    detect_pk: bool = True,
) -> tuple[str, Image.Image | None, tuple[int, int, int, int] | None, FrameAnalysis | None, float, float]:
    """Run screen capture and vision analysis off the Tk UI thread."""
    t0 = time.monotonic()
    if bg_mode == "adb":
        adb_img = adb_io.capture_adb(adb_serial)
        cap_ts = time.monotonic()
        if adb_img is None:
            return ("adb_fail", None, None, None, cap_ts, (cap_ts - t0) * 1000.0)
        rect = (0, 0, adb_img.width, adb_img.height)
        frame = analyze_frame(adb_img, detect_pk=detect_pk)
        return ("ok", adb_img, rect, frame, cap_ts, (time.monotonic() - t0) * 1000.0)

    cap = win32_io.capture_window(
        hwnd,
        exclude_rect=exclude_rect,
        background_only=(bg_mode == "win32_bg"),
    )
    cap_ts = time.monotonic()
    if cap is None:
        return ("win_fail", None, None, None, cap_ts, (cap_ts - t0) * 1000.0)
    img, rect = cap
    frame = analyze_frame(img, detect_pk=detect_pk)
    return ("ok", img, rect, frame, cap_ts, (time.monotonic() - t0) * 1000.0)


class TrainerApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Rucoy Stat Trainer")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        self.running = False
        self._windows: list[win32_io.WindowInfo] = []
        self._selected_hwnd: int = 0
        self._adb_devices: list[str] = []
        self._selected_adb_serial: str = ""
        self._last_click_xy: tuple[int, int] | None = None
        self._preview_photo: ImageTk.PhotoImage | None = None
        self._f8_was_down = False
        self._f9_was_down = False
        self._tick_job: str | None = None
        self._closing = False
        self._engine_lock = threading.Lock()
        self._wake_event = threading.Event()
        self._rt_snapshot: tuple[bool, int, str, int, str, tuple[int, int, int, int] | None, bool, MacroConfig] | None = None
        self._latest_ui_payload: tuple[int, str, Image.Image | None, FrameAnalysis | None, str | None, bool, float] | None = None
        self._capture_gen: int = 0
        self._run_started_at: float | None = None
        self._last_alert_ts: float = 0.0
        self._last_preview_ts: float = 0.0
        self._last_analyze_ms: float = 0.0
        self._debug_recorder = MacroDebugRecorder()
        self._monitor_proc: subprocess.Popen[bytes] | None = None
        self._monitor_log_fh: object | None = None

        self.engine = TrainerEngine(MacroConfig())

        # Tk Variables
        self.topmost_var = tk.BooleanVar(value=True)
        self.compact_mode_var = tk.BooleanVar(value=False)
        self.window_var = tk.StringVar()
        self.bg_mode_var = tk.StringVar(value="focus")

        self.mode_var = tk.StringVar(value="melee")
        self.target_label_var = tk.StringVar(value=TARGET_PRIORITY_CHOICES[0][0])
        self.nav_label_var = tk.StringVar(value=NAV_MODE_CHOICES[0][0])
        self.circuit_steps_var = tk.IntVar(value=8)
        self.unstick_label_var = tk.StringVar(value=UNSTICK_CHOICES[0][0])

        self.auto_hp_var = tk.BooleanVar(value=True)
        self.hp_thresh_var = tk.IntVar(value=45)
        self.auto_mp_var = tk.BooleanVar(value=False)
        self.mp_thresh_var = tk.IntVar(value=30)
        self.anti_exhaust_var = tk.BooleanVar(value=True)
        self.exhaust_sec_var = tk.IntVar(value=300)

        self.ptrain_var = tk.BooleanVar(value=False)
        self.strong_sword_var = tk.BooleanVar(value=False)
        self.farm_mode_var = tk.BooleanVar(value=False)
        self.auto_loot_var = tk.BooleanVar(value=False)
        self.migrate_exhaust_var = tk.BooleanVar(value=True)
        self.alert_pk_var = tk.BooleanVar(value=True)
        self.restore_cursor_var = tk.BooleanVar(value=False)
        self.debug_capture_var = tk.BooleanVar(value=False)

        self.preview_meta_var = tk.StringVar(value="Aguardando captura")
        self.win_state_var = tk.StringVar(value="○ Selecione a janela")
        self.telemetry_var = tk.StringVar(value="Tempo: 00:00  |  Kills: 0 (0/h)  |  Pots: 0  |  Alvo: 0s")
        self.badge_text_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Pronto. Selecione a janela ou aperte F8 no jogo.")

        self._load_config()
        self._setup_styles()
        self._build_ui()
        self._sync_control_states()
        self._apply_compact_mode()
        self._apply_topmost()
        self._refresh_windows(auto_select=True)
        self._sync_rt_snapshot()
        self._worker_thread = threading.Thread(target=self._realtime_worker_loop, name="trainer-rt", daemon=True)
        self._worker_thread.start()
        self._wake_event.set()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(HOTKEY_POLL_MS, self._poll_hotkeys)
        self._schedule_tick(80)

    def _setup_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=INPUT_BG,
            background=CTRL_BG,
            foreground=FG,
            arrowcolor=FG,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
            selectbackground=INPUT_BG,
            selectforeground=FG,
            padding=(6, 3),
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", "focus", INPUT_BG), ("readonly", INPUT_BG), ("disabled", CARD_BG)],
            background=[("active", CTRL_HOVER), ("readonly", CTRL_BG)],
            foreground=[("readonly", "focus", FG), ("readonly", FG), ("disabled", MUTED)],
            selectbackground=[("readonly", "focus", INPUT_BG), ("readonly", INPUT_BG)],
            selectforeground=[("readonly", "focus", FG), ("readonly", FG)],
            arrowcolor=[("disabled", MUTED), ("readonly", FG)],
        )
        self.root.option_add("*TCombobox*Listbox.background", INPUT_BG)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)
        self.root.option_add("*TCombobox*Listbox.selectBackground", GREEN)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

    def _card(self, parent: tk.Widget, title: str | None = None, right_var: tk.StringVar | None = None) -> tk.Frame:
        outer = tk.Frame(parent, bg=CARD_BG, highlightbackground=BORDER, highlightthickness=1)
        outer.pack(fill="x", padx=10, pady=(0, 6))
        if title or right_var is not None:
            hdr = tk.Frame(outer, bg=CARD_BG)
            hdr.pack(fill="x", padx=8, pady=(5, 2))
            if title:
                tk.Label(
                    hdr,
                    text=title,
                    bg=CARD_BG,
                    fg=MUTED,
                    font=("Segoe UI", 8, "bold"),
                    anchor="w",
                ).pack(side="left")
            if right_var is not None:
                tk.Label(
                    hdr,
                    textvariable=right_var,
                    bg=CARD_BG,
                    fg=CYAN,
                    font=("Consolas", 8),
                    anchor="e",
                ).pack(side="right")
        return outer

    def _check(self, parent: tk.Widget, text: str, var: tk.BooleanVar, cmd=None, font_size: int = 8) -> tk.Checkbutton:
        return tk.Checkbutton(
            parent,
            text=text,
            variable=var,
            command=cmd,
            bg=CARD_BG,
            fg=FG,
            activebackground=CARD_BG,
            activeforeground=FG,
            disabledforeground=MUTED,
            selectcolor=INPUT_BG,
            font=("Segoe UI", font_size),
            anchor="w",
            highlightthickness=0,
            bd=0,
        )

    def _spin(self, parent: tk.Widget, var: tk.IntVar, lo: int, hi: int, step: int, width: int = 3) -> tk.Spinbox:
        return tk.Spinbox(
            parent,
            from_=lo,
            to=hi,
            increment=step,
            textvariable=var,
            width=width,
            bg=INPUT_BG,
            fg=FG,
            insertbackground=FG,
            disabledbackground=CARD_BG,
            disabledforeground=MUTED,
            buttonbackground=CTRL_BG,
            highlightthickness=1,
            highlightbackground=BORDER,
            highlightcolor=BLUE,
            relief="flat",
            font=("Segoe UI", 8),
        )

    def _combobox(
        self,
        parent: tk.Widget,
        var: tk.StringVar,
        values: list[str] | None = None,
        width: int = 24,
        on_select=None,
    ) -> ttk.Combobox:
        cb = ttk.Combobox(
            parent,
            textvariable=var,
            values=values or [],
            state="readonly",
            style="Dark.TCombobox",
            width=width,
        )

        def _handle_select(event: tk.Event) -> None:
            cb.selection_clear()
            if on_select is not None:
                on_select(event)

        cb.bind("<<ComboboxSelected>>", _handle_select)
        return cb

    def _build_ui(self) -> None:
        # Admin Warning Banner
        if not win32_io.is_admin():
            banner = tk.Frame(self.root, bg=WARN_BG, highlightbackground=AMBER, highlightthickness=1)
            banner.pack(fill="x", padx=10, pady=(8, 2))
            tk.Label(
                banner,
                text="Sem Admin: emuladores podem bloquear cliques",
                bg=WARN_BG,
                fg="#ffd166",
                font=("Segoe UI", 8, "bold"),
                justify="left",
            ).pack(side="left", padx=8, pady=5)
            tk.Button(
                banner,
                text="Reabrir Admin",
                command=self._relaunch_admin,
                bg=AMBER,
                fg="#141820",
                activebackground="#e0a82e",
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                padx=8,
                pady=3,
                cursor="hand2",
            ).pack(side="right", padx=8, pady=4)

        # Header row
        hdr = tk.Frame(self.root, bg=BG)
        hdr.pack(fill="x", padx=10, pady=(7, 5))
        tk.Label(
            hdr,
            text="Rucoy Stat Trainer",
            bg=BG,
            fg=FG,
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left")

        self._pill_label = tk.Label(
            hdr,
            text="● PARADO",
            bg="#212834",
            fg=MUTED,
            font=("Segoe UI", 7, "bold"),
            padx=6,
            pady=1,
        )
        self._pill_label.pack(side="left", padx=(8, 0))

        tk.Checkbutton(
            hdr,
            text="Topo",
            variable=self.topmost_var,
            command=self._apply_topmost,
            bg=BG,
            fg=MUTED,
            activebackground=BG,
            activeforeground=FG,
            selectcolor=CARD_BG,
            font=("Segoe UI", 8),
            highlightthickness=0,
        ).pack(side="right")

        self._compact_btn = tk.Button(
            hdr,
            text="Mini",
            command=self._toggle_compact_mode,
            bg=CTRL_BG,
            fg=FG,
            activebackground=CTRL_HOVER,
            activeforeground=FG,
            relief="flat",
            font=("Segoe UI", 7, "bold"),
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self._compact_btn.pack(side="right", padx=(0, 6))

        # Target Window Card
        self._win_card = self._card(self.root, "JANELA ALVO", right_var=self.win_state_var)
        row_win = tk.Frame(self._win_card, bg=CARD_BG)
        row_win.pack(fill="x", padx=8, pady=(0, 4))
        self.combo = self._combobox(row_win, self.window_var, width=36, on_select=self._on_window_selected)
        self.combo.pack(side="left", fill="x", expand=True)
        tk.Button(
            row_win,
            text="Atualizar",
            command=lambda: self._refresh_windows(auto_select=False, include_adb=True, connect_local=True),
            bg=CTRL_BG,
            fg=FG,
            activebackground=CTRL_HOVER,
            activeforeground=FG,
            relief="flat",
            font=("Segoe UI", 8),
            padx=8,
            pady=3,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))

        row_bg = tk.Frame(self._win_card, bg=CARD_BG)
        row_bg.pack(fill="x", padx=8, pady=(0, 5))
        tk.Label(
            row_bg,
            text="Modo:",
            bg=CARD_BG,
            fg=MUTED,
            font=("Segoe UI", 8),
        ).pack(side="left", padx=(0, 4))
        for label, val in (
            ("Foco (Mouse)", "focus"),
            ("2º Plano (Win32)", "win32_bg"),
            ("2º Plano (ADB)", "adb"),
        ):
            tk.Radiobutton(
                row_bg,
                text=label,
                variable=self.bg_mode_var,
                value=val,
                command=self._on_bg_mode_changed,
                bg=CARD_BG,
                fg=FG,
                activebackground=CARD_BG,
                activeforeground=FG,
                selectcolor=INPUT_BG,
                font=("Segoe UI", 8),
                highlightthickness=0,
            ).pack(side="left", padx=(0, 4))

        # Live Vision Preview Card
        self._prev_card = self._card(self.root, "PREVIEW DE VISÃO", right_var=self.preview_meta_var)
        self.preview_canvas = tk.Canvas(
            self._prev_card,
            width=PREVIEW_W,
            height=PREVIEW_H,
            bg=INPUT_BG,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        self.preview_canvas.pack(padx=8, pady=(0, 3))
        self.preview_canvas.create_text(
            PREVIEW_W // 2,
            PREVIEW_H // 2,
            text="Sem captura ainda",
            fill=MUTED,
            font=("Segoe UI", 9),
        )

        legend = tk.Frame(self._prev_card, bg=CARD_BG)
        legend.pack(fill="x", padx=8, pady=(0, 5))
        for ltxt, lcolor in (
            ("● Livre", "#3fb950"),
            ("✕ Bloq", "#f85149"),
            ("◆ Escada", "#bc8cff"),
            ("◎ Alvo", "#ff5522"),
            ("● Clique", "#ffd700"),
            ("▭ Loot", "#f8993f"),
        ):
            tk.Label(
                legend,
                text=ltxt,
                bg=CARD_BG,
                fg=lcolor,
                font=("Segoe UI", 7),
            ).pack(side="left", expand=True)

        # Configuration Card
        self._cfg_card = self._card(self.root, "CONFIGURAÇÃO")

        mode_row = tk.Frame(self._cfg_card, bg=CARD_BG)
        mode_row.pack(fill="x", padx=8, pady=(0, 3))
        for label, val in (("Melee (1.6 tiles)", "melee"), ("Dist / Mage (4.6 tiles)", "ranged")):
            tk.Radiobutton(
                mode_row,
                text=label,
                variable=self.mode_var,
                value=val,
                bg=CARD_BG,
                fg=FG,
                activebackground=CARD_BG,
                activeforeground=FG,
                selectcolor=INPUT_BG,
                font=("Segoe UI", 8),
                highlightthickness=0,
            ).pack(side="left", padx=(0, 12))

        alvo_row = tk.Frame(self._cfg_card, bg=CARD_BG)
        alvo_row.pack(fill="x", padx=8, pady=2)
        tk.Label(alvo_row, text="Alvo:", bg=CARD_BG, fg=MUTED, font=("Segoe UI", 8), width=11, anchor="w").pack(side="left")
        self._combobox(
            alvo_row,
            self.target_label_var,
            [label for label, _ in TARGET_PRIORITY_CHOICES],
            width=26,
        ).pack(side="left", fill="x", expand=True)

        nav_row = tk.Frame(self._cfg_card, bg=CARD_BG)
        nav_row.pack(fill="x", padx=8, pady=2)
        tk.Label(nav_row, text="Andar:", bg=CARD_BG, fg=MUTED, font=("Segoe UI", 8), width=11, anchor="w").pack(side="left")
        self._combobox(
            nav_row,
            self.nav_label_var,
            [label for label, _ in NAV_MODE_CHOICES],
            width=18,
            on_select=lambda _e: self._sync_control_states(),
        ).pack(side="left", fill="x", expand=True)
        self.circuit_spin = self._spin(nav_row, self.circuit_steps_var, 4, 20, 1, width=3)
        self.circuit_spin.pack(side="right", padx=(4, 0))
        tk.Label(nav_row, text="passos", bg=CARD_BG, fg=MUTED, font=("Segoe UI", 7)).pack(side="right", padx=(4, 0))

        unstick_row = tk.Frame(self._cfg_card, bg=CARD_BG)
        unstick_row.pack(fill="x", padx=8, pady=2)
        tk.Label(unstick_row, text="10-Hits (12s):", bg=CARD_BG, fg=MUTED, font=("Segoe UI", 8), width=11, anchor="w").pack(side="left")
        self._combobox(
            unstick_row,
            self.unstick_label_var,
            [label for label, _ in UNSTICK_CHOICES],
            width=26,
        ).pack(side="left", fill="x", expand=True)

        # HP, MP & Anti-Exhaust row
        pot_row = tk.Frame(self._cfg_card, bg=CARD_BG)
        pot_row.pack(fill="x", padx=8, pady=(4, 2))
        pot_row.columnconfigure(0, weight=1)
        pot_row.columnconfigure(1, weight=1)

        hp_cell = tk.Frame(pot_row, bg=CARD_BG)
        hp_cell.grid(row=0, column=0, sticky="w")
        self._check(hp_cell, "HP (E)", self.auto_hp_var, cmd=self._sync_control_states).pack(side="left")
        self._hp_spin = self._spin(hp_cell, self.hp_thresh_var, 15, 85, 5, width=3)
        self._hp_spin.pack(side="left", padx=(4, 2))
        tk.Label(hp_cell, text="%", bg=CARD_BG, fg=MUTED, font=("Segoe UI", 8)).pack(side="left")

        mp_cell = tk.Frame(pot_row, bg=CARD_BG)
        mp_cell.grid(row=0, column=1, sticky="e")
        self._check(mp_cell, "MP (W)", self.auto_mp_var, cmd=self._sync_control_states).pack(side="left")
        self._mp_spin = self._spin(mp_cell, self.mp_thresh_var, 10, 85, 5, width=3)
        self._mp_spin.pack(side="left", padx=(4, 2))
        tk.Label(mp_cell, text="%", bg=CARD_BG, fg=MUTED, font=("Segoe UI", 8)).pack(side="left")

        ex_row = tk.Frame(self._cfg_card, bg=CARD_BG)
        ex_row.pack(fill="x", padx=8, pady=1)
        self._check(ex_row, "Anti-Exhaust (tempo máx):", self.anti_exhaust_var, cmd=self._sync_control_states).pack(side="left")
        tk.Label(ex_row, text="s", bg=CARD_BG, fg=MUTED, font=("Segoe UI", 8)).pack(side="right")
        self._exhaust_spin = self._spin(ex_row, self.exhaust_sec_var, 30, 420, 30, width=4)
        self._exhaust_spin.pack(side="right", padx=(4, 2))

        # Compact 2-column toggles
        grid_toggles = tk.Frame(self._cfg_card, bg=CARD_BG)
        grid_toggles.pack(fill="x", padx=8, pady=(2, 6))
        grid_toggles.columnconfigure(0, weight=1)
        grid_toggles.columnconfigure(1, weight=1)

        self._check(grid_toggles, "pTrain (Lure 3+ Skill)", self.ptrain_var).grid(row=0, column=0, sticky="w")
        self._check(grid_toggles, "Espada amarela", self.strong_sword_var).grid(row=0, column=1, sticky="w")
        self._check(grid_toggles, "Auto-Loot (mão)", self.auto_loot_var).grid(row=1, column=0, sticky="w")
        self._check(grid_toggles, "Migrar no Exhaust", self.migrate_exhaust_var).grid(row=1, column=1, sticky="w")
        self._check(grid_toggles, "Alerta PK / Pânico", self.alert_pk_var, cmd=self._on_alert_pk_toggled).grid(row=2, column=0, sticky="w")
        self._restore_cursor_chk = self._check(grid_toggles, "Devolver mouse", self.restore_cursor_var)
        self._restore_cursor_chk.grid(row=2, column=1, sticky="w")
        self._check(
            grid_toggles,
            "Capturar prints (só erro)",
            self.debug_capture_var,
            cmd=self._on_debug_capture_toggled,
        ).grid(row=3, column=0, sticky="w")
        self._check(grid_toggles, "Modo Farm (só matar)", self.farm_mode_var).grid(row=3, column=1, sticky="w")

        # Telemetry & Status Card
        self._tel_card = self._card(self.root)
        bars_row = tk.Frame(self._tel_card, bg=CARD_BG)
        bars_row.pack(fill="x", padx=8, pady=(6, 4))
        bars_row.columnconfigure(0, weight=1)
        bars_row.columnconfigure(1, weight=1)

        self._hp_bar_canvas = tk.Canvas(
            bars_row, width=164, height=15, bg=INPUT_BG, highlightthickness=1, highlightbackground=BORDER
        )
        self._hp_bar_canvas.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self._mp_bar_canvas = tk.Canvas(
            bars_row, width=164, height=15, bg=INPUT_BG, highlightthickness=1, highlightbackground=BORDER
        )
        self._mp_bar_canvas.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self._draw_bar(self._hp_bar_canvas, None, "HP", GREEN, None)
        self._draw_bar(self._mp_bar_canvas, None, "MP", BLUE, None)

        tk.Label(
            self._tel_card,
            textvariable=self.telemetry_var,
            bg=CARD_BG,
            fg=FG,
            font=("Consolas", 8, "bold"),
            anchor="w",
        ).pack(fill="x", padx=8, pady=(0, 2))

        status_row = tk.Frame(self._tel_card, bg=CARD_BG)
        status_row.pack(fill="x", padx=8, pady=(0, 6))
        self._status_label = tk.Label(
            status_row,
            textvariable=self.status_var,
            bg=CARD_BG,
            fg=MUTED,
            font=("Segoe UI", 8),
            anchor="w",
            wraplength=255,
            justify="left",
        )
        self._status_label.pack(side="left", fill="x", expand=True)
        self._badge_label = tk.Label(
            status_row,
            textvariable=self.badge_text_var,
            bg=CARD_BG,
            fg=AMBER_BRIGHT,
            font=("Segoe UI", 7, "bold"),
            anchor="e",
        )
        self._badge_label.pack(side="right", padx=(4, 0))

        self._btn_row = tk.Frame(self.root, bg=BG)
        self._btn_row.pack(fill="x", padx=10, pady=(0, 9))
        self.start_btn = tk.Button(
            self._btn_row,
            text="F8: INICIAR",
            command=self.toggle_running,
            bg=GREEN,
            fg="#ffffff",
            activebackground=GREEN_BRIGHT,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        )
        self.start_btn.pack(side="left", fill="x", expand=True)

        tk.Button(
            self._btn_row,
            text="F9: PARAR",
            command=lambda: self.stop_macro("Parado pelo usuário"),
            bg=RED,
            fg="#ffffff",
            activebackground=RED_BRIGHT,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
        ).pack(side="left", padx=(6, 0))

        tk.Button(
            self._btn_row,
            text="Fechar",
            command=self._on_close,
            bg=CTRL_BG,
            fg=FG,
            activebackground=CTRL_HOVER,
            activeforeground=FG,
            relief="flat",
            font=("Segoe UI", 9),
            padx=10,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))

    def _apply_topmost(self) -> None:
        self.root.attributes("-topmost", bool(self.topmost_var.get()))

    def _toggle_compact_mode(self) -> None:
        self.compact_mode_var.set(not bool(self.compact_mode_var.get()))
        self._apply_compact_mode()
        self._save_config()

    def _apply_compact_mode(self) -> None:
        compact = bool(self.compact_mode_var.get())
        if compact:
            self._win_card.pack_forget()
            self._cfg_card.pack_forget()
            self._compact_btn.configure(text="Expandir", bg=BLUE, fg="#ffffff")
        else:
            self._win_card.pack(before=self._prev_card, fill="x", padx=10, pady=(0, 6))
            self._cfg_card.pack(before=self._tel_card, fill="x", padx=10, pady=(0, 6))
            self._compact_btn.configure(text="Mini", bg=CTRL_BG, fg=FG)
        self.root.update_idletasks()

    def _sync_control_states(self) -> None:
        nav_mode = NAV_LABEL_TO_VAL.get(self.nav_label_var.get(), "explore")
        self.circuit_spin.configure(state="normal" if nav_mode == "circuit" else "disabled")
        self._hp_spin.configure(state="normal" if self.auto_hp_var.get() else "disabled")
        self._mp_spin.configure(state="normal" if self.auto_mp_var.get() else "disabled")
        self._exhaust_spin.configure(state="normal" if self.anti_exhaust_var.get() else "disabled")
        self._restore_cursor_chk.configure(state="normal" if self.bg_mode_var.get() == "focus" else "disabled")

    def _sync_circuit_spin_state(self) -> None:
        self._sync_control_states()

    def _load_config(self) -> None:
        if not os.path.isfile(CONFIG_PATH):
            return
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError, ValueError):
            return
        if not isinstance(data, dict):
            return

        if isinstance(data.get("topmost"), bool):
            self.topmost_var.set(data["topmost"])
        if isinstance(data.get("compact_mode"), bool):
            self.compact_mode_var.set(data["compact_mode"])
        if data.get("bg_mode") in ("focus", "win32_bg", "adb"):
            self.bg_mode_var.set(data["bg_mode"])
        if data.get("mode") in ("melee", "ranged"):
            self.mode_var.set(data["mode"])
        if data.get("target_priority") in TARGET_VAL_TO_LABEL:
            self.target_label_var.set(TARGET_VAL_TO_LABEL[data["target_priority"]])
        if data.get("nav_mode") in NAV_VAL_TO_LABEL:
            self.nav_label_var.set(NAV_VAL_TO_LABEL[data["nav_mode"]])
        if "circuit_steps" in data:
            self.circuit_steps_var.set(_clamp_raw_int(data["circuit_steps"], 8, 4, 20))
        if data.get("unstick_10hit") in UNSTICK_VAL_TO_LABEL:
            self.unstick_label_var.set(UNSTICK_VAL_TO_LABEL[data["unstick_10hit"]])

        if isinstance(data.get("auto_hp"), bool):
            self.auto_hp_var.set(data["auto_hp"])
        if "hp_thresh" in data:
            self.hp_thresh_var.set(_clamp_raw_int(data["hp_thresh"], 45, 15, 85))
        if isinstance(data.get("auto_mp"), bool):
            self.auto_mp_var.set(data["auto_mp"])
        if "mp_thresh" in data:
            self.mp_thresh_var.set(_clamp_raw_int(data["mp_thresh"], 30, 10, 85))
        if isinstance(data.get("anti_exhaust"), bool):
            self.anti_exhaust_var.set(data["anti_exhaust"])
        if "exhaust_sec" in data:
            self.exhaust_sec_var.set(_clamp_raw_int(data["exhaust_sec"], 300, 30, 420))

        for key, var in (
            ("ptrain_mode", self.ptrain_var),
            ("strong_sword", self.strong_sword_var),
            ("farm_mode", self.farm_mode_var),
            ("auto_loot", self.auto_loot_var),
            ("migrate_exhaust", self.migrate_exhaust_var),
            ("alert_pk", self.alert_pk_var),
            ("restore_cursor", self.restore_cursor_var),
            ("debug_capture", self.debug_capture_var),
        ):
            if isinstance(data.get(key), bool):
                var.set(data[key])

    def _save_config(self) -> None:
        payload = {
            "topmost": bool(self.topmost_var.get()),
            "compact_mode": bool(self.compact_mode_var.get()),
            "bg_mode": self.bg_mode_var.get(),
            "mode": self.mode_var.get(),
            "target_priority": TARGET_LABEL_TO_VAL.get(self.target_label_var.get(), "min_hp"),
            "nav_mode": NAV_LABEL_TO_VAL.get(self.nav_label_var.get(), "explore"),
            "circuit_steps": _clamp_int(self.circuit_steps_var, 8, 4, 20),
            "unstick_10hit": UNSTICK_LABEL_TO_VAL.get(self.unstick_label_var.get(), "skill_q"),
            "auto_hp": bool(self.auto_hp_var.get()),
            "hp_thresh": _clamp_int(self.hp_thresh_var, 45, 15, 85),
            "auto_mp": bool(self.auto_mp_var.get()),
            "mp_thresh": _clamp_int(self.mp_thresh_var, 30, 10, 85),
            "anti_exhaust": bool(self.anti_exhaust_var.get()),
            "exhaust_sec": _clamp_int(self.exhaust_sec_var, 300, 30, 420),
            "ptrain_mode": bool(self.ptrain_var.get()),
            "strong_sword": bool(self.strong_sword_var.get()),
            "farm_mode": bool(self.farm_mode_var.get()),
            "auto_loot": bool(self.auto_loot_var.get()),
            "migrate_exhaust": bool(self.migrate_exhaust_var.get()),
            "alert_pk": bool(self.alert_pk_var.get()),
            "restore_cursor": bool(self.restore_cursor_var.get()),
            "debug_capture": bool(self.debug_capture_var.get()),
        }
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
        except OSError:
            pass

    def _on_alert_pk_toggled(self) -> None:
        self._save_config()
        self._sync_rt_snapshot()
        self._wake_event.set()
        if self.running and not self.alert_pk_var.get():
            self._pill_label.configure(text="● ATIVO", bg="#173822", fg=GREEN_BRIGHT)
        self._schedule_tick(30)

    def _on_debug_capture_toggled(self) -> None:
        self._save_config()
        if self.running:
            if self.debug_capture_var.get():
                self._start_monitor()
            else:
                self._stop_monitor()

    def _start_monitor(self) -> None:
        if not bool(self.debug_capture_var.get()):
            return
        if self._monitor_proc is not None and self._monitor_proc.poll() is None:
            return
        monitor_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "monitor.py")
        if not os.path.isfile(monitor_script):
            return
        try:
            os.makedirs(self._debug_recorder.logs_dir, exist_ok=True)
            log_path = os.path.join(self._debug_recorder.logs_dir, "monitor.log")
            self._monitor_log_fh = open(log_path, "a", encoding="utf-8")
            self._monitor_proc = subprocess.Popen(
                [sys.executable, monitor_script],
                stdout=self._monitor_log_fh,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
            )
        except OSError:
            self._monitor_proc = None

    def _stop_monitor(self) -> None:
        proc = self._monitor_proc
        self._monitor_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except (OSError, subprocess.SubprocessError):
                try:
                    proc.kill()
                except OSError:
                    pass
        if self._monitor_log_fh is not None:
            try:
                self._monitor_log_fh.close()  # type: ignore[attr-defined]
            except OSError:
                pass
            self._monitor_log_fh = None

    def _on_close(self) -> None:
        self._closing = True
        self.running = False
        self._stop_monitor()
        self._debug_recorder.record_status(running=False, reason="closed")
        self._wake_event.set()
        self._save_config()
        if self._tick_job is not None:
            try:
                self.root.after_cancel(self._tick_job)
            except tk.TclError:
                pass
            self._tick_job = None
        self.root.destroy()

    def _relaunch_admin(self) -> None:
        if win32_io.relaunch_as_admin(os.path.abspath(__file__)):
            self._on_close()
        else:
            self.status_var.set("Elevação cancelada ou falhou.")

    def _own_root_hwnd(self) -> int:
        try:
            return win32_io.get_root_hwnd(self.root.winfo_id())
        except tk.TclError:
            return 0

    def _refresh_windows(
        self,
        auto_select: bool = False,
        include_adb: bool = False,
        connect_local: bool = False,
    ) -> None:
        own_hwnd = self._own_root_hwnd()
        self._windows = [w for w in win32_io.list_windows() if win32_io.get_root_hwnd(w.hwnd) != own_hwnd]
        if include_adb or self.bg_mode_var.get() == "adb":
            self._adb_devices = adb_io.list_adb_devices(connect_local=connect_local)

        labels = [f"{w.title} [{w.hwnd:#x}]" for w in self._windows]
        labels.extend(f"[ADB] {serial}" for serial in self._adb_devices)
        self.combo["values"] = labels

        if auto_select:
            if self.bg_mode_var.get() == "adb":
                if self._adb_devices:
                    self.combo.current(len(self._windows))
                    self._selected_adb_serial = self._adb_devices[0]
                    self._selected_hwnd = 0
                    return
            else:
                best = win32_io.find_best_game_window()
                if best and win32_io.get_root_hwnd(best.hwnd) != own_hwnd:
                    self._select_hwnd(best.hwnd)
                    return

        if self._selected_adb_serial and self._selected_adb_serial in self._adb_devices:
            if self.bg_mode_var.get() == "adb" or not self._selected_hwnd:
                idx = len(self._windows) + self._adb_devices.index(self._selected_adb_serial)
                self.combo.current(idx)
                return

        if self._selected_hwnd:
            for idx, w in enumerate(self._windows):
                if w.hwnd == self._selected_hwnd:
                    self.combo.current(idx)
                    self._selected_adb_serial = ""
                    return

        if self._windows and not self._selected_hwnd:
            self.combo.current(0)
            self._selected_hwnd = self._windows[0].hwnd
            self._selected_adb_serial = ""
        elif self._adb_devices and not self._selected_adb_serial:
            self.combo.current(len(self._windows))
            self._selected_adb_serial = self._adb_devices[0]
            self._selected_hwnd = 0
        elif not labels:
            self.window_var.set("")
            self._selected_hwnd = 0
            self._selected_adb_serial = ""

    def _on_bg_mode_changed(self) -> None:
        self._capture_gen += 1
        self._sync_control_states()
        if self.bg_mode_var.get() == "adb":
            self._refresh_windows(auto_select=True, include_adb=True, connect_local=True)
            if not self._adb_devices:
                self._set_status("Nenhum dispositivo ADB conectado", color=AMBER_BRIGHT)
        elif not self._selected_hwnd:
            self._refresh_windows(auto_select=True)
        self._sync_rt_snapshot()
        self._wake_event.set()
        self._schedule_tick(30)

    def _select_hwnd(self, hwnd: int) -> None:
        root_hwnd = win32_io.get_root_hwnd(hwnd)
        for idx, w in enumerate(self._windows):
            if win32_io.get_root_hwnd(w.hwnd) == root_hwnd:
                self.combo.current(idx)
                self._selected_hwnd = w.hwnd
                self._selected_adb_serial = ""
                return
        # Refresh once in case the window just opened
        self._refresh_windows(auto_select=False)
        for idx, w in enumerate(self._windows):
            if win32_io.get_root_hwnd(w.hwnd) == root_hwnd:
                self.combo.current(idx)
                self._selected_hwnd = w.hwnd
                self._selected_adb_serial = ""
                return
        self._selected_hwnd = root_hwnd
        self._selected_adb_serial = ""

    def _on_window_selected(self, _event=None) -> None:
        idx = self.combo.current()
        if 0 <= idx < len(self._windows):
            self._selected_hwnd = self._windows[idx].hwnd
            self._selected_adb_serial = ""
            if self.bg_mode_var.get() == "adb":
                self.bg_mode_var.set("focus")
                self._sync_control_states()
            self._last_click_xy = None
            self._capture_gen += 1
            self._sync_rt_snapshot()
            self._wake_event.set()
            self._schedule_tick(30)
        elif len(self._windows) <= idx < len(self._windows) + len(self._adb_devices):
            self._selected_adb_serial = self._adb_devices[idx - len(self._windows)]
            self._selected_hwnd = 0
            if self.bg_mode_var.get() != "adb":
                self.bg_mode_var.set("adb")
                self._sync_control_states()
            self._last_click_xy = None
            self._capture_gen += 1
            self._sync_rt_snapshot()
            self._wake_event.set()
            self._schedule_tick(30)

    def _read_config(self) -> MacroConfig:
        nav_mode = NAV_LABEL_TO_VAL.get(self.nav_label_var.get(), "explore")
        target_priority = TARGET_LABEL_TO_VAL.get(self.target_label_var.get(), "min_hp")
        unstick_10hit = UNSTICK_LABEL_TO_VAL.get(self.unstick_label_var.get(), "skill_q")
        alert_pk = bool(self.alert_pk_var.get())
        ex_sec = float(_clamp_int(self.exhaust_sec_var, 300, 30, 420))
        return MacroConfig(
            mode=self.mode_var.get(),
            target_priority=target_priority,
            nav_mode=nav_mode,
            circuit_steps=_clamp_int(self.circuit_steps_var, 8, 4, 20),
            unstick_10hit=unstick_10hit,
            no_damage_sec=12.0,
            auto_hp=bool(self.auto_hp_var.get()),
            hp_threshold=_clamp_int(self.hp_thresh_var, 45, 15, 85) / 100.0,
            auto_mp=bool(self.auto_mp_var.get()),
            mp_threshold=_clamp_int(self.mp_thresh_var, 30, 10, 85) / 100.0,
            anti_exhaust_sec=ex_sec if self.anti_exhaust_var.get() else 0.0,
            strong_sword_sec=ex_sec if self.anti_exhaust_var.get() else 420.0,
            migrate_on_exhaust=bool(self.migrate_exhaust_var.get()),
            idle_patrol=(nav_mode != "spot"),
            ptrain_mode=bool(self.ptrain_var.get()),
            strong_sword=bool(self.strong_sword_var.get()),
            farm_mode=bool(self.farm_mode_var.get()),
            ptrain_interval_sec=1.5,
            auto_loot=bool(self.auto_loot_var.get()),
            panic_hp=0.22 if alert_pk else 0.0,
            alert_on_pk=alert_pk,
        )

    def _own_screen_rect(self) -> tuple[int, int, int, int] | None:
        try:
            x = self.root.winfo_rootx()
            y = self.root.winfo_rooty()
            w = self.root.winfo_width()
            h = self.root.winfo_height()
            return (x, y, x + w, y + h) if w > 20 and h > 20 else None
        except tk.TclError:
            return None

    def toggle_running(self, from_hotkey: bool = False) -> None:
        if self.running:
            self.stop_macro("Pausado (F8)" if from_hotkey else "Pausado")
            return

        bg_mode = self.bg_mode_var.get()
        if bg_mode == "adb":
            if not self._selected_adb_serial:
                self._set_status("Nenhum dispositivo ADB conectado.", color=AMBER_BRIGHT)
                return
        elif bg_mode == "win32_bg":
            if not self._selected_hwnd or not win32_io.is_window_valid(self._selected_hwnd):
                self._set_status("Nenhuma janela válida selecionada.", color=AMBER_BRIGHT)
                return
        else:
            fg = win32_io.get_foreground_hwnd()
            fg_root = win32_io.get_root_hwnd(fg)
            own_root = self._own_root_hwnd()
            if fg_root and fg_root != own_root and win32_io.is_window_valid(fg_root):
                if not self._selected_hwnd or from_hotkey:
                    self._select_hwnd(fg_root)

            if not self._selected_hwnd or not win32_io.is_window_valid(self._selected_hwnd):
                self._set_status("Nenhuma janela válida selecionada.", color=AMBER_BRIGHT)
                return

            if not from_hotkey:
                win32_io.focus_window(self._selected_hwnd)

        self._save_config()
        with self._engine_lock:
            self.engine.reset()
        self._last_click_xy = None
        self._capture_gen += 1
        self._run_started_at = time.monotonic()
        self.running = True
        self.start_btn.configure(text="F8: PAUSAR", bg=AMBER, activebackground=AMBER_BRIGHT)
        self._pill_label.configure(text="● ATIVO", bg="#173822", fg=GREEN_BRIGHT)
        self._set_status("Ativo — analisando tela...", color=CYAN)
        own_rect = self._own_screen_rect()
        self._debug_recorder.record_status(
            running=True,
            reason="started",
            state={
                "hwnd": self._selected_hwnd,
                "bg_mode": bg_mode,
                "adb_serial": self._selected_adb_serial,
                "exclude_rect": list(own_rect) if own_rect else None,
            },
        )
        self._sync_rt_snapshot()
        self._start_monitor()
        self._wake_event.set()
        self._schedule_tick(UI_REFRESH_MS)

    def stop_macro(self, reason: str = "Parado") -> None:
        self.running = False
        self._stop_monitor()
        self._debug_recorder.record_status(running=False, reason=reason)
        self._sync_rt_snapshot()
        self._wake_event.set()
        self.start_btn.configure(text="F8: INICIAR", bg=GREEN, activebackground=GREEN_BRIGHT)
        is_paused = "Pausado" in reason
        self._pill_label.configure(
            text="⏸ PAUSADO" if is_paused else "● PARADO",
            bg="#352a14" if is_paused else "#212834",
            fg=AMBER_BRIGHT if is_paused else MUTED,
        )
        self.badge_text_var.set("")
        self._set_status(reason, color=AMBER_BRIGHT if is_paused else MUTED)

    def _poll_hotkeys(self) -> None:
        f8_down = win32_io.is_key_down(win32_io.VK_F8)
        f9_down = win32_io.is_key_down(win32_io.VK_F9)

        if f9_down and not self._f9_was_down and self.running:
            self.stop_macro("Parado via F9")
        elif f8_down and not self._f8_was_down:
            self.toggle_running(from_hotkey=True)

        self._f8_was_down = f8_down
        self._f9_was_down = f9_down
        self.root.after(HOTKEY_POLL_MS, self._poll_hotkeys)

    def _schedule_tick(self, delay_ms: int) -> None:
        if self._tick_job is not None:
            try:
                self.root.after_cancel(self._tick_job)
            except tk.TclError:
                pass
        self._tick_job = self.root.after(delay_ms, self._tick)

    def _play_alert_beep(self) -> None:
        if winsound is None:
            return
        now = time.monotonic()
        if now - self._last_alert_ts < ALERT_COOLDOWN_SEC:
            return
        self._last_alert_ts = now

        def _beep() -> None:
            try:
                winsound.Beep(980, 220)
            except Exception:
                pass

        threading.Thread(target=_beep, daemon=True).start()

    def _draw_bar(
        self,
        canvas: tk.Canvas,
        pct: float | None,
        label: str,
        fill_color: str,
        threshold: float | None,
    ) -> None:
        w = max(120, canvas.winfo_width() if canvas.winfo_width() > 20 else 164)
        h = max(14, canvas.winfo_height() if canvas.winfo_height() > 6 else 15)
        canvas.delete("all")
        if pct is not None:
            clamped = max(0.0, min(1.0, pct))
            fill_w = int(round(clamped * w))
            if fill_w > 0:
                canvas.create_rectangle(0, 0, fill_w, h, fill=fill_color, outline="")
        if threshold is not None and 0.0 < threshold < 1.0:
            tx = int(round(threshold * w))
            canvas.create_line(tx, 1, tx, h - 1, fill="#ffffff", dash=(2, 2))
        text = f"{label} {_fmt_pct(pct)}"
        canvas.create_text(w // 2 + 1, h // 2 + 1, text=text, fill="#0d1117", font=("Consolas", 8, "bold"))
        canvas.create_text(w // 2, h // 2, text=text, fill="#ffffff", font=("Consolas", 8, "bold"))

    def _set_status(self, text: str, *, color: str | None = None, alert: bool = False) -> None:
        self.status_var.set(text)
        if color is None:
            low = text.lower()
            if alert or "pk" in low or "pânico" in low or "erro" in low or "falha" in low:
                color = RED_BRIGHT
            elif "preto" in low or "aguardando" in low or "bloqueado" in low or "pausado" in low or "migra" in low:
                color = AMBER_BRIGHT
            elif self.running:
                color = GREEN_BRIGHT if "atac" in low or "skill" in low or "alvo" in low else FG
            else:
                color = MUTED
        self._status_label.configure(fg=color)

    def _render_preview(self, img: Image.Image, frame: FrameAnalysis) -> None:
        preview_img = _draw_preview(
            img,
            frame,
            self.mode_var.get(),
            self._last_click_xy,
            show_pk_alert=bool(self.alert_pk_var.get()),
        )
        self._preview_photo = ImageTk.PhotoImage(preview_img)
        self.preview_canvas.delete("all")
        self.preview_canvas.create_image(0, 0, anchor="nw", image=self._preview_photo)

    def _update_telemetry(self, frame: FrameAnalysis | None) -> None:
        hp_val = frame.player_hp if frame and not frame.is_black_frame else None
        mp_val = frame.player_mp if frame and not frame.is_black_frame else None

        hp_color = GREEN
        if hp_val is not None:
            if hp_val <= 0.25:
                hp_color = RED
            elif hp_val <= 0.50:
                hp_color = AMBER
        hp_thr = (_clamp_int(self.hp_thresh_var, 45, 15, 85) / 100.0) if self.auto_hp_var.get() else None
        mp_thr = (_clamp_int(self.mp_thresh_var, 30, 10, 85) / 100.0) if self.auto_mp_var.get() else None
        self._draw_bar(self._hp_bar_canvas, hp_val, "HP", hp_color, hp_thr)
        self._draw_bar(self._mp_bar_canvas, mp_val, "MP", BLUE, mp_thr)

        age = int(getattr(self.engine, "target_age_sec", 0))
        kills = getattr(self.engine, "kills_estimate", 0)
        pots = getattr(self.engine, "potions_used", 0)
        migs = getattr(self.engine, "exhaust_migrations", 0)
        elapsed_sec = (time.monotonic() - self._run_started_at) if self._run_started_at is not None else 0.0
        if self._run_started_at is not None and kills > 0:
            kph = int(round(kills * 3600.0 / max(10.0, elapsed_sec)))
        else:
            kph = 0

        mig_part = f" | Mig: {migs}" if migs > 0 else ""
        self.telemetry_var.set(
            f"Tempo: {_fmt_duration(elapsed_sec)} | Kills: {kills} ({kph}/h) | Pots: {pots}{mig_part} | Alvo: {age}s"
        )

        if frame is not None:
            n_mobs = len(frame.enemies)
            mob_lbl = "mob" if n_mobs == 1 else "mobs"
            ms_str = f"{int(round(self._last_analyze_ms))}ms" if self._last_analyze_ms > 0 else "--ms"
            self.preview_meta_var.set(f"{n_mobs} {mob_lbl} · {ms_str}")

            if frame.is_black_frame:
                self.win_state_var.set("● Tela preta")
            elif self.bg_mode_var.get() == "focus" and self._selected_hwnd and not win32_io.is_window_focused(self._selected_hwnd):
                self.win_state_var.set("○ Sem foco")
            else:
                self.win_state_var.set("● Captura OK")

        badges: list[str] = []
        if getattr(self.engine, "ptrain_farm_fallback", False):
            badges.append("pTrain→Farm (Sem MP)")
        elif self.farm_mode_var.get():
            badges.append("Modo Farm")
        elif getattr(self.engine, "_sword_strong", False):
            badges.append("Espada Amarela")
        lock = getattr(self.engine, "action_lock", "")
        lock_labels = {
            "pk_flee": "Fuga PK",
            "breakout": "Breakout",
            "migrate": "Migrando",
            "escape_unreachable": "Escapando",
            "sword_swap": "Trocando Arma",
        }
        if lock in lock_labels:
            badges.append(lock_labels[lock])
        elif self.running and self.ptrain_var.get():
            pt_state = getattr(self.engine, "ptrain_state", "")
            if pt_state == "kill":
                badges.append("pTrain (Skill)")
            elif pt_state == "lure":
                badges.append("pTrain (Lure)")
            elif not getattr(self.engine, "ptrain_farm_fallback", False):
                badges.append("pTrain")
        self.badge_text_var.set(" · ".join(badges))

        if self.running:
            if frame is not None and self.alert_pk_var.get() and getattr(frame, "danger_pk", False):
                self._pill_label.configure(text="⚠ ALERTA PK", bg="#4a1618", fg=RED_BRIGHT)
            else:
                self._pill_label.configure(text="● ATIVO", bg="#173822", fg=GREEN_BRIGHT)

    def _sync_rt_snapshot(self) -> None:
        self._rt_snapshot = (
            self.running,
            self._capture_gen,
            self.bg_mode_var.get(),
            self._selected_hwnd,
            self._selected_adb_serial,
            self._own_screen_rect(),
            bool(self.restore_cursor_var.get()),
            self._read_config(),
        )

    def _realtime_worker_loop(self) -> None:
        """Dedicated real-time capture -> vision -> click loop decoupled from Tkinter UI jitter."""
        while not self._closing:
            snap = self._rt_snapshot
            if snap is None:
                self._wake_event.wait(0.05)
                self._wake_event.clear()
                continue

            running, gen, bg_mode, hwnd, adb_serial, exclude_rect, restore_cursor, config = snap
            if bg_mode == "adb":
                if not adb_serial:
                    if running:
                        self._latest_ui_payload = (gen, "stop", None, None, "Nenhum dispositivo ADB conectado.", False, 0.0)
                    self._wake_event.wait(0.10)
                    self._wake_event.clear()
                    continue
            elif not hwnd or not win32_io.is_window_valid(hwnd):
                if running:
                    self._latest_ui_payload = (gen, "stop", None, None, "Janela alvo fechada ou inválida.", False, 0.0)
                self._wake_event.wait(0.10)
                self._wake_event.clear()
                continue

            try:
                status, img, rect, frame, cap_ts, analyze_ms = _capture_and_analyze(
                    bg_mode, hwnd, adb_serial, exclude_rect, detect_pk=config.alert_on_pk
                )
            except Exception as exc:
                self._debug_recorder.record_error(
                    f"capture_analyze_exception: {exc}",
                    traceback_str=traceback.format_exc(),
                    source="worker_loop",
                )
                if running:
                    self._latest_ui_payload = (
                        gen,
                        "ok",
                        None,
                        None,
                        "Erro na captura/visão; tentando novamente...",
                        False,
                        0.0,
                    )
                self._wake_event.wait(0.06)
                self._wake_event.clear()
                continue

            if self._closing:
                break
            cur = self._rt_snapshot
            if cur is None or cur[1] != gen:
                continue
            still_running = cur[0]

            if status == "adb_fail" or img is None or rect is None or frame is None:
                if still_running:
                    msg = (
                        "Falha captura ADB (dispositivo desconectado?)"
                        if bg_mode == "adb"
                        else "Não foi possível capturar a janela (minimizada?)."
                    )
                    self._debug_recorder.record_error(msg, source="capture")
                    self._latest_ui_payload = (gen, "ok", None, None, msg, False, analyze_ms)
                self._wake_event.wait(0.08)
                self._wake_event.clear()
                continue

            if not still_running:
                self._latest_ui_payload = (gen, "ok", img, frame, None, False, analyze_ms)
                self._wake_event.wait(PAUSED_TICK_MS / 1000.0)
                self._wake_event.clear()
                continue

            if frame.is_black_frame:
                msg = (
                    "PrintWindow preto (não minimize o jogo; ou use ADB)"
                    if bg_mode == "win32_bg"
                    else "Tela preta detectada — verifique foco / Admin."
                )
                self._debug_recorder.record_error(msg, source="vision")
                self._latest_ui_payload = (gen, "ok", img, frame, msg, False, analyze_ms)
                self._wake_event.wait(0.06)
                self._wake_event.clear()
                continue

            if bg_mode == "focus" and not win32_io.is_window_focused(hwnd):
                self._latest_ui_payload = (gen, "ok", img, frame, "Aguardando foco na janela do jogo...", False, analyze_ms)
                self._wake_event.wait(0.05)
                self._wake_event.clear()
                continue

            try:
                with self._engine_lock:
                    self.engine.config = cur[7]
                    action = self.engine.step(frame, cap_ts, real_now=time.monotonic())
                    walk_st = getattr(self.engine, "walk_status", "")
                    engine_state = {
                        "running": True,
                        "bg_mode": bg_mode,
                        "hwnd": hwnd,
                        "adb_serial": adb_serial,
                        "exclude_rect": list(exclude_rect) if exclude_rect else None,
                        "action_lock": getattr(self.engine, "action_lock", ""),
                        "walk_status": walk_st,
                        "target_age_sec": round(float(getattr(self.engine, "target_age_sec", 0.0)), 2),
                        "kills": int(getattr(self.engine, "kills_estimate", 0)),
                        "potions_used": int(getattr(self.engine, "potions_used", 0)),
                        "exhaust_migrations": int(getattr(self.engine, "exhaust_migrations", 0)),
                        "sword_strong": bool(getattr(self.engine, "sword_strong", False)),
                        "training_sword": frame.training_sword_equipped,
                        "farm_mode": bool(getattr(self.engine, "effective_farm_mode", cur[7].farm_mode)),
                        "ptrain_state": getattr(self.engine, "ptrain_state", ""),
                        "has_target": bool(frame.has_target),
                        "enemies_count": len(frame.enemies),
                        "player_hp": frame.player_hp,
                        "player_mp": frame.player_mp,
                        "hud_present": bool(getattr(frame, "hud_present", True)),
                        "is_exhausted_msg": bool(getattr(frame, "is_exhausted_msg", False)),
                        "danger_pk": bool(cur[7].alert_on_pk and getattr(frame, "danger_pk", False)),
                        "mode": cur[7].mode,
                        "nav_mode": cur[7].nav_mode,
                        "frame_size": [frame.width, frame.height],
                        "walk_points": [[d, x, y] for d, x, y in getattr(frame, "walk_points", ())],
                        "blocked_points": [[x, y] for x, y in getattr(frame, "blocked_points", ())[:64]],
                        "target_box": list(frame.target_box) if getattr(frame, "target_box", None) else None,
                        "last_click_xy": list(self._last_click_xy) if self._last_click_xy else None,
                    }
            except Exception as exc:
                self._debug_recorder.record_error(
                    f"engine_step_exception: {exc}",
                    traceback_str=traceback.format_exc(),
                    source="engine_step",
                )
                self._latest_ui_payload = (gen, "ok", img, frame, f"Erro no engine: {exc}", False, analyze_ms)
                self._wake_event.wait(0.08)
                self._wake_event.clear()
                continue

            self._debug_recorder.record_step(
                action_kind=action.kind,
                x=action.x,
                y=action.y,
                scancode=action.scancode,
                reason=action.reason,
                alert=bool(getattr(action, "alert", False)),
                state=engine_state,
            )

            cur2 = self._rt_snapshot
            if cur2 is None or not cur2[0] or cur2[1] != gen:
                continue

            status_text: str | None = None
            alert = bool(getattr(action, "alert", False))

            if action.kind in ("click", "hud_click"):
                if action.kind == "hud_click" or is_safe_game_point(
                    action.x, action.y, frame.width, frame.height, frame.tile_px, for_walk=False
                ):
                    if bg_mode == "adb":
                        adb_io.adb_tap(adb_serial, action.x, action.y)
                    elif bg_mode == "win32_bg":
                        win32_io.post_click(hwnd, rect[0] + action.x, rect[1] + action.y)
                    else:
                        win32_io.send_click(
                            rect[0] + action.x,
                            rect[1] + action.y,
                            restore_cursor=cur2[6],
                        )
                    self._last_click_xy = (action.x, action.y)
                    if action.kind == "click":
                        with self._engine_lock:
                            self.engine.note_click_completed(time.monotonic())
                else:
                    status_text = "Clique bloqueado (zona segura/personagem/HUD)"
            elif action.kind == "key":
                if bg_mode == "adb":
                    adb_io.adb_key(adb_serial, action.scancode)
                elif bg_mode == "win32_bg":
                    win32_io.post_scancode(hwnd, action.scancode)
                else:
                    win32_io.send_scancode(action.scancode)

            if status_text is None:
                status_text = action.reason or "Monitorando..."
                if walk_st and action.kind == "none" and not frame.has_target:
                    status_text = f"{status_text} | {walk_st}"

            self._latest_ui_payload = (gen, "ok", img, frame, status_text, alert, analyze_ms)

    def _tick(self) -> None:
        self._tick_job = None
        next_ms = UI_REFRESH_MS if self.running else PAUSED_TICK_MS

        try:
            self._sync_rt_snapshot()
            payload = self._latest_ui_payload
            self._latest_ui_payload = None
            if payload is None:
                return

            gen, kind, img, frame, status_text, alert, analyze_ms = payload
            if gen != self._capture_gen:
                return

            if kind == "stop":
                if self.running and status_text:
                    self.stop_macro(status_text)
                return

            if alert:
                self._play_alert_beep()

            if analyze_ms > 0:
                self._last_analyze_ms = analyze_ms

            if img is not None and frame is not None:
                now_ts = time.monotonic()
                if not self.running or (now_ts - self._last_preview_ts) >= 0.15:
                    self._last_preview_ts = now_ts
                    self._render_preview(img, frame)
                self._update_telemetry(frame)

            if status_text is not None:
                self._set_status(status_text, alert=alert)
        finally:
            if not self._closing:
                self._schedule_tick(next_ms)


def _run_cli_test(image_path: str) -> int:
    im = Image.open(image_path)
    frame = analyze_frame(im)
    action = TrainerEngine().step(frame, 100.0)
    print(
        f"has_target={frame.has_target}, "
        f"enemies={len(frame.enemies)}, "
        f"player_hp={frame.player_hp}, "
        f"player_mp={frame.player_mp}, "
        f"exhausted_msg={frame.is_exhausted_msg}, "
        f"action={action}"
    )
    assert not frame.is_black_frame, "Frame detected as black"
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Rucoy Stat Trainer")
    parser.add_argument("--test", metavar="IMAGE_PATH", help="Analyze a screenshot and exit")
    args = parser.parse_args()

    if args.test:
        return _run_cli_test(args.test)

    root = tk.Tk()
    TrainerApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
