"""Win32 capture and SendInput helpers for 64-bit Windows and Android emulators."""

from __future__ import annotations

import ctypes
import os
import random
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageGrab

try:
    ctypes.windll.winmm.timeBeginPeriod(1)
except Exception:
    pass

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
shell32 = ctypes.WinDLL("shell32", use_last_error=True)

VK_F8 = 0x77
VK_F9 = 0x78

GA_ROOT = 2
PW_RENDERFULLCONTENT = 2

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
MK_LBUTTON = 0x0001
CWP_SKIPINVISIBLE_DISABLED = 0x0003
MAPVK_VSC_TO_VK = 1

DIB_RGB_COLORS = 0
BI_RGB = 0
SRCCOPY = 0x00CC0020

_dib_tls = threading.local()

GAME_KEYWORDS = (
    "rucoy",
    "google play",
    "play games",
    "crosvm",
    "bluestacks",
    "ldplayer",
    "mumu",
    "nox",
    "scrcpy",
)

WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
ULONG_PTR = ctypes.c_size_t


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_U(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUT_U),
    ]


assert ctypes.sizeof(INPUT) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28), (
    f"Unexpected INPUT size: {ctypes.sizeof(INPUT)}"
)


def _setup_win32_signatures() -> None:
    if hasattr(user32, "SetProcessDpiAwarenessContext"):
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
    user32.SetProcessDPIAware.argtypes = []
    user32.SetProcessDPIAware.restype = wintypes.BOOL

    shell32.IsUserAnAdmin.argtypes = []
    shell32.IsUserAnAdmin.restype = wintypes.BOOL
    shell32.ShellExecuteW.argtypes = [
        wintypes.HWND,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        ctypes.c_int,
    ]
    shell32.ShellExecuteW.restype = ctypes.c_void_p

    user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.EnumChildWindows.argtypes = [wintypes.HWND, WNDENUMPROC, wintypes.LPARAM]
    user32.EnumChildWindows.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL

    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int

    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetAncestor.restype = wintypes.HWND

    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL

    user32.GetWindowDC.argtypes = [wintypes.HWND]
    user32.GetWindowDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    user32.PrintWindow.restype = wintypes.BOOL

    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.BitBlt.argtypes = [
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.DWORD,
    ]
    gdi32.BitBlt.restype = wintypes.BOOL
    gdi32.GetDIBits.argtypes = [
        wintypes.HDC,
        wintypes.HBITMAP,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int

    user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    user32.GetCursorPos.restype = wintypes.BOOL
    user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
    user32.SetCursorPos.restype = wintypes.BOOL
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    user32.SendInput.restype = wintypes.UINT
    user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short

    user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.PostMessageW.restype = wintypes.BOOL
    user32.ScreenToClient.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.ScreenToClient.restype = wintypes.BOOL
    user32.ChildWindowFromPointEx.argtypes = [wintypes.HWND, wintypes.POINT, wintypes.UINT]
    user32.ChildWindowFromPointEx.restype = wintypes.HWND
    user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
    user32.MapVirtualKeyW.restype = wintypes.UINT


_setup_win32_signatures()


def set_dpi_aware() -> None:
    """Enable per-monitor DPI awareness so Win32 coordinates match screen pixels."""
    try:
        fn = getattr(user32, "SetProcessDpiAwarenessContext", None)
        if fn and fn(ctypes.c_void_p(-4)):
            return
    except OSError:
        pass
    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
        shcore.SetProcessDpiAwareness.restype = ctypes.c_long
        if shcore.SetProcessDpiAwareness(2) == 0:
            return
    except OSError:
        pass
    try:
        user32.SetProcessDPIAware()
    except OSError:
        pass


set_dpi_aware()


def is_admin() -> bool:
    try:
        return bool(shell32.IsUserAnAdmin())
    except OSError:
        return False


def relaunch_as_admin(script_path: str) -> bool:
    abs_path = os.path.abspath(script_path)
    work_dir = os.path.dirname(abs_path) or None
    res = shell32.ShellExecuteW(
        None,
        "runas",
        sys.executable,
        f'"{abs_path}"',
        work_dir,
        1,
    )
    return int(res or 0) > 32


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    class_name: str
    rect: tuple[int, int, int, int]


def _get_window_title(hwnd: int) -> str:
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    copied = user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value[:copied].strip()


def _get_class_name(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    copied = user32.GetClassNameW(hwnd, buf, 256)
    return buf.value[:copied].strip()


def _is_game_window(title: str, class_name: str) -> bool:
    hay = f"{title} {class_name}".lower()
    return any(kw in hay for kw in GAME_KEYWORDS)


def get_foreground_hwnd() -> int:
    return int(user32.GetForegroundWindow() or 0)


def get_root_hwnd(hwnd: int) -> int:
    if not hwnd:
        return 0
    return int(user32.GetAncestor(hwnd, GA_ROOT) or hwnd)


def is_window_valid(hwnd: int) -> bool:
    return bool(hwnd) and bool(user32.IsWindow(hwnd))


def is_window_focused(hwnd: int) -> bool:
    fg = get_foreground_hwnd()
    if not fg or not hwnd:
        return False
    return get_root_hwnd(fg) == get_root_hwnd(hwnd)


def focus_window(hwnd: int) -> None:
    if hwnd and is_window_valid(hwnd):
        try:
            user32.SetForegroundWindow(get_root_hwnd(hwnd))
        except OSError:
            pass


def _client_screen_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    if not hwnd or not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
        return None
    crect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(crect)):
        return None
    w = crect.right - crect.left
    h = crect.bottom - crect.top
    if w < 200 or h < 150:
        return None
    tl = wintypes.POINT(crect.left, crect.top)
    br = wintypes.POINT(crect.right, crect.bottom)
    if not user32.ClientToScreen(hwnd, ctypes.byref(tl)):
        return None
    if not user32.ClientToScreen(hwnd, ctypes.byref(br)):
        return None
    if tl.x <= -32000 or tl.y <= -32000:
        return None
    if br.x - tl.x < 200 or br.y - tl.y < 150:
        return None
    return (int(tl.x), int(tl.y), int(br.x), int(br.y))


def _resolve_viewport(hwnd: int) -> tuple[int, tuple[int, int, int, int]] | None:
    parent_rect = _client_screen_rect(hwnd)
    if parent_rect is None:
        return None
    parent_area = (parent_rect[2] - parent_rect[0]) * (parent_rect[3] - parent_rect[1])

    best_child_hwnd = hwnd
    best_child_rect = parent_rect
    best_child_area = 0

    @WNDENUMPROC
    def _enum_child(child_hwnd: int, _lparam: int) -> bool:
        nonlocal best_child_hwnd, best_child_rect, best_child_area
        crect = _client_screen_rect(child_hwnd)
        if crect is not None:
            area = (crect[2] - crect[0]) * (crect[3] - crect[1])
            if area >= parent_area * 0.65 and area > best_child_area:
                best_child_area = area
                best_child_hwnd = int(child_hwnd)
                best_child_rect = crect
        return True

    user32.EnumChildWindows(hwnd, _enum_child, 0)
    if best_child_area > 0:
        return best_child_hwnd, best_child_rect
    return hwnd, parent_rect


def get_viewport_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    resolved = _resolve_viewport(hwnd)
    return resolved[1] if resolved is not None else None


def list_windows() -> list[WindowInfo]:
    windows: list[WindowInfo] = []

    @WNDENUMPROC
    def _enum_top(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        title = _get_window_title(hwnd)
        if not title:
            return True
        rect = get_viewport_rect(int(hwnd))
        if rect is None:
            return True
        if (rect[2] - rect[0]) < 250 or (rect[3] - rect[1]) < 200:
            return True
        cls = _get_class_name(hwnd)
        windows.append(WindowInfo(hwnd=int(hwnd), title=title, class_name=cls, rect=rect))
        return True

    user32.EnumWindows(_enum_top, 0)

    def _sort_key(w: WindowInfo) -> tuple[int, str]:
        hay = f"{w.title} {w.class_name}".lower()
        if "rucoy" in hay:
            rank = 0
        elif _is_game_window(w.title, w.class_name):
            rank = 1
        else:
            rank = 2
        return (rank, w.title.lower())

    windows.sort(key=_sort_key)
    return windows


def find_best_game_window() -> WindowInfo | None:
    for w in list_windows():
        if _is_game_window(w.title, w.class_name):
            return w
    return None


def _get_dib_buffer(nbytes: int) -> ctypes.Array[ctypes.c_char]:
    buf = getattr(_dib_tls, "buf", None)
    if buf is None or len(buf) < nbytes:
        buf = ctypes.create_string_buffer(nbytes)
        _dib_tls.buf = buf
    return buf


def _dib_crop_to_image(
    buf: ctypes.Array[ctypes.c_char],
    win_w: int,
    win_h: int,
    cx0: int,
    cy0: int,
    cx1: int,
    cy1: int,
) -> Image.Image:
    bgrx = np.frombuffer(buf, dtype=np.uint8, count=win_w * win_h * 4).reshape((win_h, win_w, 4))
    rgb_arr = np.ascontiguousarray(bgrx[cy0:cy1, cx0:cx1, 2::-1])
    img = Image.fromarray(rgb_arr, "RGB")
    img._rgb_arr = rgb_arr  # type: ignore[attr-defined]
    return img


def _is_black_image(img: Image.Image) -> bool:
    arr = getattr(img, "_rgb_arr", None)
    if arr is not None:
        if int(arr[::16, ::16].max()) > 4:
            return False
        return int(arr.max()) <= 4
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    return all(hi <= 4 for _, hi in rgb.getextrema())


def _bitblt_screen_image(rect: tuple[int, int, int, int]) -> Image.Image | None:
    w = rect[2] - rect[0]
    h = rect[3] - rect[1]
    if w < 200 or h < 150:
        return None
    screen_dc = user32.GetWindowDC(None)
    if not screen_dc:
        return None
    mem_dc = None
    hbitmap = None
    old_obj = None
    try:
        mem_dc = gdi32.CreateCompatibleDC(screen_dc)
        if not mem_dc:
            return None
        hbitmap = gdi32.CreateCompatibleBitmap(screen_dc, w, h)
        if not hbitmap:
            return None
        old_obj = gdi32.SelectObject(mem_dc, hbitmap)
        if not gdi32.BitBlt(mem_dc, 0, 0, w, h, screen_dc, rect[0], rect[1], SRCCOPY):
            return None

        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = w
        bmi.biHeight = -h
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = BI_RGB

        buf = _get_dib_buffer(w * h * 4)
        rows = gdi32.GetDIBits(mem_dc, hbitmap, 0, h, buf, ctypes.byref(bmi), DIB_RGB_COLORS)
        if rows == 0:
            return None
        return _dib_crop_to_image(buf, w, h, 0, 0, w, h)
    finally:
        if mem_dc and old_obj:
            gdi32.SelectObject(mem_dc, old_obj)
        if hbitmap:
            gdi32.DeleteObject(hbitmap)
        if mem_dc:
            gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(None, screen_dc)


def _print_window_image(target_hwnd: int, crop_rect: tuple[int, int, int, int]) -> Image.Image | None:
    wrect = wintypes.RECT()
    if not user32.GetWindowRect(target_hwnd, ctypes.byref(wrect)):
        return None
    win_w = wrect.right - wrect.left
    win_h = wrect.bottom - wrect.top
    if win_w <= 0 or win_h <= 0:
        return None

    cx0 = max(0, crop_rect[0] - wrect.left)
    cy0 = max(0, crop_rect[1] - wrect.top)
    cx1 = min(win_w, crop_rect[2] - wrect.left)
    cy1 = min(win_h, crop_rect[3] - wrect.top)
    if cx1 - cx0 < 200 or cy1 - cy0 < 150:
        return None

    hwnd_dc = user32.GetWindowDC(target_hwnd)
    if not hwnd_dc:
        return None
    mem_dc = None
    hbitmap = None
    old_obj = None
    try:
        mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
        if not mem_dc:
            return None
        hbitmap = gdi32.CreateCompatibleBitmap(hwnd_dc, win_w, win_h)
        if not hbitmap:
            return None
        old_obj = gdi32.SelectObject(mem_dc, hbitmap)
        if not user32.PrintWindow(target_hwnd, mem_dc, PW_RENDERFULLCONTENT):
            return None

        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = win_w
        bmi.biHeight = -win_h  # negative = top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = BI_RGB

        buf = _get_dib_buffer(win_w * win_h * 4)
        rows = gdi32.GetDIBits(mem_dc, hbitmap, 0, win_h, buf, ctypes.byref(bmi), DIB_RGB_COLORS)
        if rows == 0:
            return None

        return _dib_crop_to_image(buf, win_w, win_h, cx0, cy0, cx1, cy1)
    finally:
        if mem_dc and old_obj:
            gdi32.SelectObject(mem_dc, old_obj)
        if hbitmap:
            gdi32.DeleteObject(hbitmap)
        if mem_dc:
            gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(target_hwnd, hwnd_dc)


def _mask_rect(
    img: Image.Image,
    capture_rect: tuple[int, int, int, int],
    exclude_rect: tuple[int, int, int, int] | None,
) -> Image.Image:
    if not exclude_rect:
        return img
    ix0 = max(0, exclude_rect[0] - capture_rect[0])
    iy0 = max(0, exclude_rect[1] - capture_rect[1])
    ix1 = min(img.width, exclude_rect[2] - capture_rect[0])
    iy1 = min(img.height, exclude_rect[3] - capture_rect[1])
    if ix1 > ix0 and iy1 > iy0:
        src_arr = getattr(img, "_rgb_arr", None)
        if src_arr is not None:
            masked = src_arr.copy()
            masked[iy0:iy1, ix0:ix1] = 35
            out = Image.fromarray(masked, "RGB")
            out._rgb_arr = masked  # type: ignore[attr-defined]
            return out
        out = img.copy()
        out.paste((35, 35, 35), (ix0, iy0, ix1, iy1))
        return out
    return img


_pw_hwnd_cache: dict[int, int] = {}


def capture_window(
    hwnd: int,
    exclude_rect: tuple[int, int, int, int] | None = None,
    background_only: bool = False,
) -> tuple[Image.Image, tuple[int, int, int, int]] | None:
    resolved = _resolve_viewport(hwnd)
    if resolved is None:
        return None
    target_hwnd, rect = resolved

    try:
        if not background_only and is_window_focused(hwnd):
            grabbed = _bitblt_screen_image(rect) or ImageGrab.grab(bbox=rect, all_screens=True)
            if not _is_black_image(grabbed):
                return _mask_rect(grabbed, rect, exclude_rect), rect

        # Background or black ImageGrab (e.g. hardware-accelerated overlay): try PrintWindow.
        # Put the last-working HWND first so we don't waste ~50ms on a black child HWND every frame.
        base_candidates = (target_hwnd, hwnd) if target_hwnd != hwnd else (hwnd,)
        cached = _pw_hwnd_cache.get(hwnd)
        candidates = (
            (cached, *(c for c in base_candidates if c != cached))
            if cached in base_candidates
            else base_candidates
        )
        for candidate in candidates:
            pw_img = _print_window_image(candidate, rect)
            if pw_img is not None and not _is_black_image(pw_img):
                _pw_hwnd_cache[hwnd] = candidate
                return pw_img, rect

        if background_only:
            # Never fall back to ImageGrab in background mode so covered windows don't read foreground pixels.
            return Image.new("RGB", (rect[2] - rect[0], rect[3] - rect[1]), (0, 0, 0)), rect

        fallback = _bitblt_screen_image(rect) or ImageGrab.grab(bbox=rect, all_screens=True)
        return _mask_rect(fallback, rect, exclude_rect), rect
    except OSError:
        return None


def _send_mouse_abs(screen_x: int, screen_y: int, flags: int = MOUSEEVENTF_MOVE) -> None:
    vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
    vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
    vw = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
    vh = user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)

    abs_x = max(0, min(65535, int((screen_x - vx) * 65535 / max(1, vw - 1))))
    abs_y = max(0, min(65535, int((screen_y - vy) * 65535 / max(1, vh - 1))))

    inp = INPUT(type=INPUT_MOUSE)
    inp.mi = MOUSEINPUT(
        dx=abs_x,
        dy=abs_y,
        mouseData=0,
        dwFlags=flags | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        time=0,
        dwExtraInfo=0,
    )
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def _send_mouse_flags(flags: int) -> None:
    inp = INPUT(type=INPUT_MOUSE)
    inp.mi = MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0)
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def _gauss_jitter(jitter_px: int) -> int:
    """Return center-weighted Gaussian pixel jitter clamped to [-jitter_px, jitter_px]."""
    if jitter_px <= 0:
        return 0
    val = int(round(random.gauss(0, jitter_px * 0.45)))
    return max(-jitter_px, min(jitter_px, val))


def send_click(screen_x: int, screen_y: int, restore_cursor: bool = False, jitter_px: int = 0) -> None:
    tx = int(screen_x) + _gauss_jitter(jitter_px)
    ty = int(screen_y) + _gauss_jitter(jitter_px)

    prev = wintypes.POINT()
    has_prev = bool(user32.GetCursorPos(ctypes.byref(prev))) if restore_cursor else False

    user32.SetCursorPos(tx, ty)
    _send_mouse_abs(tx, ty, MOUSEEVENTF_MOVE | MOUSEEVENTF_LEFTDOWN)
    time.sleep(0.001)
    _send_mouse_flags(MOUSEEVENTF_LEFTUP)

    if restore_cursor and has_prev:
        time.sleep(0.001)
        user32.SetCursorPos(prev.x, prev.y)
        _send_mouse_abs(prev.x, prev.y, MOUSEEVENTF_MOVE)


def send_scancode(scancode: int, hold_sec: float = 0.002) -> None:
    down = INPUT(type=INPUT_KEYBOARD)
    down.ki = KEYBDINPUT(wVk=0, wScan=scancode, dwFlags=KEYEVENTF_SCANCODE, time=0, dwExtraInfo=0)
    user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(INPUT))

    if hold_sec > 0:
        time.sleep(hold_sec)

    up = INPUT(type=INPUT_KEYBOARD)
    up.ki = KEYBDINPUT(
        wVk=0,
        wScan=scancode,
        dwFlags=KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP,
        time=0,
        dwExtraInfo=0,
    )
    user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT))


def is_key_down(vk: int) -> bool:
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


def make_lparam(x: int, y: int) -> int:
    """Pack signed 16-bit client coordinates into a Win32 LPARAM."""
    return ((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF)


def post_click(hwnd: int, screen_x: int, screen_y: int, jitter_px: int = 0) -> bool:
    """Send an instant background mouse click via PostMessageW using client coordinates."""
    resolved = _resolve_viewport(hwnd)
    target = resolved[0] if resolved else hwnd
    if not target:
        return False

    tx = int(screen_x) + _gauss_jitter(jitter_px)
    ty = int(screen_y) + _gauss_jitter(jitter_px)

    pt = wintypes.POINT(tx, ty)
    if not user32.ScreenToClient(target, ctypes.byref(pt)):
        return False

    # Descend through nested emulator child surfaces (e.g. HwndWrapper -> CROSVM_1 -> subWin).
    for _ in range(4):
        deep = user32.ChildWindowFromPointEx(target, pt, CWP_SKIPINVISIBLE_DISABLED)
        if not deep or int(deep) == target:
            break
        deep_pt = wintypes.POINT(tx, ty)
        if not user32.ScreenToClient(deep, ctypes.byref(deep_pt)):
            break
        target = int(deep)
        pt = deep_pt

    lp = make_lparam(pt.x, pt.y)
    user32.PostMessageW(target, WM_MOUSEMOVE, 0, lp)
    user32.PostMessageW(target, WM_LBUTTONDOWN, MK_LBUTTON, lp)
    time.sleep(0.001)
    return bool(user32.PostMessageW(target, WM_LBUTTONUP, 0, lp))


def post_scancode(hwnd: int, scancode: int, hold_sec: float = 0.002) -> bool:
    """Send an instant background key press/release via PostMessageW."""
    resolved = _resolve_viewport(hwnd)
    target = resolved[0] if resolved else hwnd
    if not target:
        return False

    vk = int(user32.MapVirtualKeyW(scancode, MAPVK_VSC_TO_VK)) or {
        0x03: 0x32,
        0x04: 0x33,
        0x05: 0x34,
    }.get(scancode, 0)
    lp_down = 1 | ((scancode & 0xFF) << 16)
    lp_up = (lp_down | (1 << 30) | (1 << 31)) - (1 << 32)

    targets = (target, hwnd) if target != hwnd else (target,)
    for t in targets:
        user32.PostMessageW(t, WM_KEYDOWN, vk, lp_down)
    if hold_sec > 0:
        time.sleep(hold_sec)
    for t in targets:
        user32.PostMessageW(t, WM_KEYUP, vk, lp_up)
    return True
