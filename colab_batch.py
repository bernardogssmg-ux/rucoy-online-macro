"""Package unanalyzed captures, macro logs, and relevant code snippets for Colab analysis."""

from __future__ import annotations

import ast
import base64
import glob
import io
import json
import os
import re
from typing import Any
import zlib
from PIL import Image, ImageDraw

from debug_log import (
    BASE_DIR,
    CAPTURES_DIR,
    DEBUG_DIR,
    DECISIONS_LOG_PATH,
    ERRORS_LOG_PATH,
    atomic_write_json,
    read_json_safe,
)

ANALYZED_INDEX_PATH = os.path.join(DEBUG_DIR, "analyzed.json")

# Compact targeted symbols of macro code relevant to common failure modes (resolved via AST so line numbers never drift).
CODE_SYMBOL_SPECS: list[tuple[str, str, str, int]] = [
    ("engine.py:MacroConfig", "engine.py", "MacroConfig", 60),
    ("engine.py:_check_walk_state", "engine.py", "_check_walk_state", 80),
    ("engine.py:_try_loot_hand", "engine.py", "_try_loot_hand", 40),
    ("engine.py:_emit_safe_walk", "engine.py", "_emit_safe_walk", 150),
    ("engine.py:_approach_distant_mob", "engine.py", "_approach_distant_mob", 90),
    ("vision.py:_sample_floor_palette", "vision.py", "_sample_floor_palette", 100),
    ("vision.py:_is_obstacle_patch", "vision.py", "_is_obstacle_patch", 60),
    ("vision.py:_is_ray_blocked", "vision.py", "_is_ray_blocked", 70),
    ("vision.py:_find_walk_points", "vision.py", "_find_walk_points", 90),
    ("macro.py:_realtime_worker_loop", "macro.py", "_realtime_worker_loop", 120),
]


def load_analyzed_set(index_path: str = ANALYZED_INDEX_PATH) -> set[str]:
    data = read_json_safe(index_path) or {}
    items = data.get("analyzed_files") or []
    return {str(x) for x in items}


def mark_analyzed(filenames: list[str], index_path: str = ANALYZED_INDEX_PATH) -> None:
    existing = load_analyzed_set(index_path)
    existing.update(filenames)
    atomic_write_json(index_path, {"analyzed_files": sorted(existing)})


def _draw_debug_overlay(rgb: Image.Image, meta: dict[str, Any] | None) -> None:
    """Draw vision points and last click onto the Colab image copy without altering the saved PNG."""
    if not meta:
        return
    st = meta.get("internal_state") or {}
    walk_pts = st.get("walk_points") or []
    blocked_pts = st.get("blocked_points") or []
    target_box = st.get("target_box")
    last_click = st.get("last_click_xy")
    if not last_click:
        la = meta.get("last_action") or {}
        if la.get("kind") in ("click", "hud_click"):
            last_click = [la.get("x"), la.get("y")]
    if not (walk_pts or blocked_pts or target_box or last_click):
        return

    draw = ImageDraw.Draw(rgb)
    w, h = rgb.size
    fsize = st.get("frame_size")
    sx = (w / float(fsize[0])) if (isinstance(fsize, (list, tuple)) and len(fsize) == 2 and fsize[0]) else 1.0
    sy = (h / float(fsize[1])) if (isinstance(fsize, (list, tuple)) and len(fsize) == 2 and fsize[1]) else 1.0
    cx, cy = w / 2.0, h / 2.0
    r = max(4, round(min(w, h) * 0.009))
    for pt in walk_pts:
        if len(pt) >= 3:
            px, py = int(round(pt[1] * sx)), int(round(pt[2] * sy))
            draw.ellipse([px - r, py - r, px + r, py + r], fill="#2ea043", outline="#0d1117", width=1)
    for pt in blocked_pts:
        if len(pt) >= 2:
            px, py = int(round(pt[0] * sx)), int(round(pt[1] * sy))
            draw.line([px - r, py - r, px + r, py + r], fill="#f85149", width=2)
            draw.line([px - r, py + r, px + r, py - r], fill="#f85149", width=2)
    if isinstance(target_box, (list, tuple)) and len(target_box) == 4:
        draw.rectangle(
            [int(round(target_box[0] * sx)), int(round(target_box[1] * sy)), int(round(target_box[2] * sx)), int(round(target_box[3] * sy))],
            outline="#ff4444",
            width=2,
        )
    if isinstance(last_click, (list, tuple)) and len(last_click) >= 2 and last_click[0] is not None:
        lx, ly = int(round(last_click[0] * sx)), int(round(last_click[1] * sy))
        draw.line([cx, cy, lx, ly], fill="#ffd700", width=2)
        cr = r + 4
        draw.ellipse([lx - cr, ly - cr, lx + cr, ly + cr], outline="#ffd700", width=2)


def _compact_internal_state(state: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(state, dict):
        return state
    compact = {
        k: v
        for k, v in state.items()
        if k not in ("walk_points", "blocked_points", "stair_points", "frame_size")
    }
    if "walk_points" in state:
        compact["walk_dirs"] = [pt[0] for pt in (state.get("walk_points") or []) if len(pt) >= 1]
    if "blocked_points" in state:
        compact["blocked_count"] = len(state.get("blocked_points") or [])
    return compact


def _encode_image_jpeg_b64(
    img_path: str,
    meta: dict[str, Any] | None = None,
    max_width: int = 1024,
    quality: int = 85,
) -> str:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        _draw_debug_overlay(rgb, meta)
        if max_width > 0 and rgb.width > max_width:
            new_h = max(1, int(round(rgb.height * (max_width / rgb.width))))
            rgb = rgb.resize((max_width, new_h), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _tail_jsonl(path: str, limit: int = 40) -> list[dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.readlines()[-limit:]
        out: list[dict[str, Any]] = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    out.append(obj)
            except ValueError:
                pass
        return out
    except OSError:
        return []


def _read_code_snippets(base_dir: str = BASE_DIR) -> dict[str, str]:
    snippets: dict[str, str] = {}
    parsed_cache: dict[str, tuple[list[str], dict[str, tuple[int, int]]]] = {}
    for key, rel_path, symbol_name, max_lines in CODE_SYMBOL_SPECS:
        full_path = os.path.join(base_dir, rel_path)
        if not os.path.isfile(full_path):
            continue
        if rel_path not in parsed_cache:
            with open(full_path, "r", encoding="utf-8-sig") as fh:
                src = fh.read()
            lines = src.splitlines(keepends=True)
            sym_ranges: dict[str, tuple[int, int]] = {}
            try:
                tree = ast.parse(src)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        end_ln = getattr(node, "end_lineno", None) or node.lineno
                        sym_ranges.setdefault(node.name, (node.lineno, end_ln))
            except SyntaxError:
                pass
            parsed_cache[rel_path] = (lines, sym_ranges)
        lines, sym_ranges = parsed_cache[rel_path]
        span = sym_ranges.get(symbol_name)
        if not span:
            continue
        lo = max(1, span[0])
        hi = min(len(lines), span[1], lo + max_lines - 1)
        numbered = [f"{i}: {lines[i - 1]}" for i in range(lo, hi + 1)]
        snippets[key] = "".join(numbered)
    return snippets


def build_pending_batch(
    *,
    captures_dir: str = CAPTURES_DIR,
    index_path: str = ANALYZED_INDEX_PATH,
    decisions_path: str = DECISIONS_LOG_PATH,
    errors_path: str = ERRORS_LOG_PATH,
    max_items: int = 8,
    include_non_error: bool = True,
) -> dict[str, Any]:
    """Collect unanalyzed captures + logs + code slices into a compact JSON-serializable batch."""
    analyzed = load_analyzed_set(index_path)
    json_files = sorted(glob.glob(os.path.join(captures_dir, "*.json")))

    eligible: list[tuple[int, dict[str, Any], str, bool]] = []
    for idx, json_path in enumerate(json_files):
        meta = read_json_safe(json_path)
        if not meta:
            continue
        img_name = str(meta.get("image_file") or "")
        if not img_name or img_name in analyzed:
            continue
        img_path = os.path.join(captures_dir, img_name)
        if not os.path.isfile(img_path):
            continue
        triggers = meta.get("trigger_reasons") or []
        is_priority = any(t in ("macro_exception", "stuck_timeout", "action_loop") for t in triggers)
        if not include_non_error and not is_priority:
            continue
        eligible.append((idx, meta, img_path, is_priority))

    def _evenly_sample(pool: list[tuple[int, dict[str, Any], str, bool]], count: int) -> list[tuple[int, dict[str, Any], str, bool]]:
        n = len(pool)
        if count <= 0 or n == 0:
            return []
        if count >= n:
            return list(pool)
        if count == 1:
            return [pool[n // 2]]
        return [pool[round(i * (n - 1) / (count - 1))] for i in range(count)]

    if len(eligible) > max_items:
        prio = [row for row in eligible if row[3]]
        other = [row for row in eligible if not row[3]]
        prio_quota = min(len(prio), max(1, int(max_items * 0.65))) if prio else 0
        chosen_prio = _evenly_sample(prio, prio_quota)
        chosen_other = _evenly_sample(other, max_items - len(chosen_prio))
        if len(chosen_prio) + len(chosen_other) < max_items and len(prio) > len(chosen_prio):
            used = {r[0] for r in chosen_prio}
            rem_prio = [r for r in prio if r[0] not in used]
            chosen_prio.extend(_evenly_sample(rem_prio, max_items - len(chosen_prio) - len(chosen_other)))
        selected = sorted(chosen_prio + chosen_other, key=lambda r: r[0])
    else:
        selected = eligible

    items: list[dict[str, Any]] = []
    for _, meta, img_path, _ in selected:
        items.append(
            {
                "image_file": str(meta.get("image_file") or ""),
                "timestamp": meta.get("timestamp"),
                "trigger_reasons": meta.get("trigger_reasons") or [],
                "window": meta.get("window"),
                "last_action": meta.get("last_action"),
                "internal_state": _compact_internal_state(meta.get("internal_state")),
                "recent_errors": meta.get("recent_errors"),
                "metrics": meta.get("metrics"),
                "image_b64": _encode_image_jpeg_b64(img_path, meta=meta),
            }
        )

    return {
        "items": items,
        "recent_decisions": _tail_jsonl(decisions_path, limit=40),
        "recent_error_log": _tail_jsonl(errors_path, limit=20),
        "code_snippets": _read_code_snippets(),
    }


def encode_batch_zlib_b64(batch_payload: dict[str, Any]) -> str:
    raw = json.dumps(batch_payload, ensure_ascii=False).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=6)).decode("ascii")


def extract_report_from_output(stdout_text: str) -> list[dict[str, Any]] | None:
    """Parse the JSON array emitted between markers in Colab cell stdout."""
    m = re.search(r"===JSON_REPORT_START===\s*(.*?)\s*===JSON_REPORT_END===", stdout_text, re.DOTALL)
    if not m:
        return None
    obj = json.loads(m.group(1))
    return obj if isinstance(obj, list) else None


def export_pending_batch_file(out_path: str | None = None, max_items: int = 8) -> tuple[str, int]:
    """Export unanalyzed captures + logs + code snippets to a single JSON file for Colab upload."""
    target = out_path or os.path.join(DEBUG_DIR, "colab_batch.json")
    batch = build_pending_batch(max_items=max_items)
    atomic_write_json(target, batch)
    return target, len(batch["items"])


if __name__ == "__main__":
    path, count = export_pending_batch_file()
    print(f"Lote exportado para {path} ({count} captura(s)).")

