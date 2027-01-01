from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, pi, sin
import os
import numpy as np
from PIL import Image


PLAYER_DEADZONE_TILES = 0.58
MAX_VISION_H = 1080
# (x_min, y_min, x_max, y_max) normalized safe area clear of HUD buttons/icons
SAFE_WALK_BOUNDS = (0.110, 0.120, 0.905, 0.920)
SAFE_CLICK_BOUNDS = (0.105, 0.120, 0.915, 0.950)


def is_player_deadzone(x: float, y: float, w: int, h: int, tile_px: float) -> bool:
    return (
        abs(x - w / 2.0) < PLAYER_DEADZONE_TILES * tile_px
        and abs(y - h / 2.0) < PLAYER_DEADZONE_TILES * tile_px
    )


def _is_hud_point(x: float, y: float, w: int, h: int) -> bool:
    if x < w * 0.33 and y < h * 0.086:  # Top-left HP/MP/XP HUD bars
        return True
    if x < w * 0.135 and y < h * 0.135:  # Top-left stamina timer & icon below XP bar
        return True
    if x > w * 0.55 and y < h * 0.13:  # Top-right menu icons (incl. blue '!' notification button)
        return True
    if x < w * 0.11 and y > h * 0.30:  # Left Q/W/E skill & potion buttons
        return True
    if x > w * 0.91 and y > h * 0.58:  # Right weapon switch buttons
        return True
    return False


def is_safe_game_point(
    x: float, y: float, w: int, h: int, tile_px: float, for_walk: bool = False
) -> bool:
    if is_player_deadzone(x, y, w, h, tile_px):
        return False
    if _is_hud_point(x, y, w, h):
        return False
    x_min, y_min, x_max, y_max = SAFE_WALK_BOUNDS if for_walk else SAFE_CLICK_BOUNDS
    return w * x_min <= x <= w * x_max and h * y_min <= y <= h * y_max


def terrain_motion(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return 0.0
    diffs = [abs(a - b) for a, b in zip(sig_a, sig_b) if a >= 0 and b >= 0]
    return (sum(diffs) / len(diffs)) if diffs else 0.0


def weapon_patch_diff(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    """Diferenca media absoluta (0..255) entre duas amostras de celula do HUD de arma."""
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    return sum(abs(a - b) for a, b in zip(sig_a, sig_b)) / len(sig_a)


@dataclass(frozen=True)
class Enemy:
    x: int              # click X relative to captured frame
    y: int              # click Y relative to captured frame
    dist_tiles: float   # Euclidean distance from frame center in tiles
    hp_pct: float       # 0.0..1.0 estimated monster HP
    bar_bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    line_blocked: bool = False
    approach_xy: tuple[int, int] | None = None
    path_steps: int | None = None


@dataclass(frozen=True)
class FrameAnalysis:
    width: int
    height: int
    tile_px: float
    has_target: bool
    target_box: tuple[int, int, int, int] | None
    target_dist: float | None
    target_hp_pct: float | None
    enemies: list[Enemy]
    player_hp: float
    player_mp: float
    is_black_frame: bool
    terrain_sig: tuple[int, ...] = ()
    walk_points: tuple[tuple[int, int, int], ...] = ()
    is_exhausted_msg: bool = False
    hud_present: bool = True
    danger_pk: bool = False
    blocked_points: tuple[tuple[int, int], ...] = ()
    loot_button: tuple[int, int] | None = None
    reconnect_button: tuple[int, int] | None = None
    back_button: tuple[int, int] | None = None
    walk_box: tuple[int, int, int, int] | None = None
    weapon_slot_sig: tuple[int, ...] = ()
    weapon_cell_sig: tuple[int, ...] = ()
    training_sword_equipped: bool | None = None
    training_sword_popup_pos: tuple[int, int] | None = None
    player_menu_open: bool = False
    player_points: tuple[tuple[int, int], ...] = ()
    stair_points: tuple[tuple[int, int], ...] = ()
    walk_openness: tuple[tuple[int, int], ...] = ()
    skill2_active: bool | None = None
    is_dead_screen: bool = False


_TILE_LIBRARY = None
_TILE_LIBRARY_LOADED = False


def _get_tile_library():
    global _TILE_LIBRARY, _TILE_LIBRARY_LOADED
    if not _TILE_LIBRARY_LOADED:
        _TILE_LIBRARY_LOADED = True
        try:
            from tile_templates import TileLibrary

            tpl_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
            _TILE_LIBRARY = TileLibrary.load(tpl_dir)
        except ImportError:
            _TILE_LIBRARY = None
    return _TILE_LIBRARY


def reload_tile_library(templates_dir: str | None = None):
    global _TILE_LIBRARY, _TILE_LIBRARY_LOADED
    _TILE_LIBRARY_LOADED = True
    try:
        from tile_templates import TileLibrary

        tpl_dir = (
            templates_dir
            if templates_dir is not None
            else os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
        )
        _TILE_LIBRARY = TileLibrary.load(tpl_dir)
    except ImportError:
        _TILE_LIBRARY = None
    return _TILE_LIBRARY


def _tile_obstacle_override(tile_grid, x: int, y: int, *, for_walk: bool) -> bool | None:
    if tile_grid is None:
        return None
    if tile_grid.is_near_stair(x, y, radius_tiles=0.68 if for_walk else 0.58):
        return True
    m = tile_grid.lookup(x, y)
    if m is None or m.category == "desconhecido":
        return None
    if m.category in ("barreira", "escada", "portal"):
        return True
    if m.category == "chao":
        return False
    return None


def _is_red(r: int, g: int, b: int) -> bool:
    # Exclui capa vermelha pura/sombra de sprite (255,0,0 / 186,26,26) e mantem o carmesim da moldura de alvo
    return r > 175 and 32 <= g < 85 and 32 <= b < 85 and (r - g) > 95 and (g - b) < 40


def _is_bar_green(r: int, g: int, b: int) -> bool:
    return g >= 155 and (g - r) >= 85 and (g - b) >= 82


def _is_rail_green(r: int, g: int, b: int) -> bool:
    return g >= 120 and (g - r) >= 78 and (g - b) >= 58 and (b - r) >= 12


def _is_walk_rail(r: int, g: int, b: int) -> bool:
    return g >= 175 and r <= 45 and 58 <= b <= 98 and (g - r) >= 135 and (g - b) >= 95


def _is_bar_yellow(r: int, g: int, b: int) -> bool:
    return (
        (r >= 175 and g >= 145 and b <= 105 and (r - b) >= 95 and abs(r - g) <= 90)
        or (r >= 75 and g >= 155 and b <= 100 and (g - b) >= 85 and abs(r - g) <= 105)
        or (r >= 175 and 80 <= g <= 155 and b <= 85 and (r - b) >= 110)
    )


def _is_gy(r: int, g: int, b: int) -> bool:
    return _is_bar_green(r, g, b) or _is_bar_yellow(r, g, b)


def _is_low_red(r: int, g: int, b: int) -> bool:
    return r >= 150 and g <= 90 and b <= 90 and (r - g) >= 75


def _is_strict_bar_gray(r: int, g: int, b: int) -> bool:
    return (
        78 <= r <= 135
        and 78 <= g <= 135
        and 76 <= b <= 135
        and (max(r, g, b) - min(r, g, b)) <= 14
    )


def _is_dark_border(r: int, g: int, b: int) -> bool:
    return r < 78 and g < 78 and b < 78


def _is_gray_track(r: int, g: int, b: int) -> bool:
    return (
        79 <= r <= 142
        and 79 <= g <= 142
        and 75 <= b <= 142
        and (max(r, g, b) - min(r, g, b)) <= 24
    )


def _empty_black_frame(w: int, h: int) -> FrameAnalysis:
    return FrameAnalysis(
        width=w,
        height=h,
        tile_px=h / 9.0,
        has_target=False,
        target_box=None,
        target_dist=None,
        target_hp_pct=None,
        enemies=[],
        player_hp=1.0,
        player_mp=1.0,
        is_black_frame=True,
    )


def _analyze_hud_bars(px, w: int, h: int) -> tuple[float, float, bool]:
    x_start = max(1, int(w * 0.005))
    x_end = min(w - 1, max(x_start + 10, int(w * 0.310)))
    span = max(1, x_end - x_start)

    hp_rows = sorted({min(h - 1, max(0, int(h * r))) for r in (0.008, 0.016, 0.026, 0.041, 0.050)})
    max_hp_x = -1
    for x in range(x_end, x_start - 1, -1):
        for y in hp_rows:
            r, g, b = px[x, y]
            if r > 160 and g < 85 and b < 85:
                max_hp_x = x
                break
        if max_hp_x >= 0:
            break

    if max_hp_x >= 0:
        player_hp = min(1.0, max(0.01, (max_hp_x - x_start) / span))
        if player_hp >= 0.97:
            player_hp = 1.0
    else:
        # Sem nenhum pixel vermelho na barra (menu aberto, morto ou HUD cortada): nao spamma pocao
        player_hp = 1.0

    mp_rows = sorted({min(h - 1, max(0, int(h * r))) for r in (0.062, 0.066)})
    max_mp_x = -1
    for x in range(x_end, x_start - 1, -1):
        for y in mp_rows:
            r, g, b = px[x, y]
            if b > 180 and g > 120 and r < 110:
                max_mp_x = x
                break
        if max_mp_x >= 0:
            break

    if max_mp_x >= 0:
        player_mp = min(1.0, max(0.01, (max_mp_x - x_start) / span))
        if player_mp >= 0.97:
            player_mp = 1.0
    else:
        player_mp = 1.0

    hud_present = max_hp_x >= 0 or max_mp_x >= 0
    return player_hp, player_mp, hud_present


def _find_target_box(
    px,
    arr: np.ndarray,
    w: int,
    h: int,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    tile_px: float,
    cx: float,
    cy: float,
    enemies: list[Enemy],
) -> tuple[int, int, int, int] | None:
    gap = max(6, int(tile_px * 0.14))
    bar_pad_y = max(3, int(tile_px * 0.045))
    bar_rects = [
        (e.bar_bbox[0] - 4, e.bar_bbox[1] - bar_pad_y, e.bar_bbox[2] + 4, e.bar_bbox[3] + bar_pad_y)
        for e in enemies
        if e.hp_pct < 0.40
    ]
    boxes: list[list[int]] = []
    t_step = max(2, int(tile_px * 0.03))

    sub = arr[y0:y1:t_step, x0:x1:t_step]
    r = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    b = sub[:, :, 2].astype(np.int16)
    red_mask = (r > 175) & (g >= 32) & (g < 85) & (b >= 32) & (b < 85) & ((r - g) > 95) & ((g - b) < 40)
    ry_idx, rx_idx = np.nonzero(red_mask)

    for iy, ix in zip(ry_idx.tolist(), rx_idx.tolist()):
        y = y0 + iy * t_step
        x = x0 + ix * t_step
        if _is_hud_point(x, y, w, h):
            continue
        if bar_rects and any(rx1 <= x <= rx2 and ry1 <= y <= ry2 for rx1, ry1, rx2, ry2 in bar_rects):
            continue
        matched = False
        for box in boxes:
            if (
                box[0] - gap <= x <= box[2] + gap
                and box[1] - gap <= y <= box[3] + gap
            ):
                if x < box[0]:
                    box[0] = x
                if y < box[1]:
                    box[1] = y
                if x > box[2]:
                    box[2] = x
                if y > box[3]:
                    box[3] = y
                box[4] += 1
                matched = True
                break
        if not matched:
            boxes.append([x, y, x, y, 1])

    # Second merge pass so split corners of the same box merge cleanly.
    merged = True
    while merged and len(boxes) > 1:
        merged = False
        out: list[list[int]] = []
        used = [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            cur = boxes[i][:]
            used[i] = True
            changed = True
            while changed:
                changed = False
                for j in range(i + 1, len(boxes)):
                    if used[j]:
                        continue
                    other = boxes[j]
                    if (
                        cur[0] - gap <= other[2]
                        and other[0] - gap <= cur[2]
                        and cur[1] - gap <= other[3]
                        and other[1] - gap <= cur[3]
                    ):
                        cur[0] = min(cur[0], other[0])
                        cur[1] = min(cur[1], other[1])
                        cur[2] = max(cur[2], other[2])
                        cur[3] = max(cur[3], other[3])
                        cur[4] += other[4]
                        used[j] = True
                        changed = True
                        merged = True
            out.append(cur)
        boxes = out

    min_dim = tile_px * 0.65
    max_dim = tile_px * 1.38
    align_tol = max(6, int(tile_px * 0.16))
    paired_boxes: list[list[int]] = []
    for i in range(len(boxes)):
        ax1, ay1, ax2, ay2, ac = boxes[i]
        aw, ah = ax2 - ax1, ay2 - ay1
        for j in range(i + 1, len(boxes)):
            bx1, by1, bx2, by2, bc = boxes[j]
            bw, bh = bx2 - bx1, by2 - by1
            cx1, cy1 = min(ax1, bx1), min(ay1, by1)
            cx2, cy2 = max(ax2, bx2), max(ay2, by2)
            if not (min_dim <= (cx2 - cx1) <= max_dim and min_dim <= (cy2 - cy1) <= max_dim):
                continue
            horiz_ok = min_dim <= max(ah, bh) <= max_dim and (
                abs(ay1 - by1) <= align_tol or abs(ay2 - by2) <= align_tol
            )
            vert_ok = min_dim <= max(aw, bw) <= max_dim and (
                abs(ax1 - bx1) <= align_tol or abs(ax2 - bx2) <= align_tol
            )
            if horiz_ok or vert_ok:
                paired_boxes.append([cx1, cy1, cx2, cy2, ac + bc])
    boxes.extend(paired_boxes)

    min_cnt = max(20, int(35 * (2.0 / t_step)))
    edge_clip_tol = t_step * 2
    min_edge_dim = tile_px * 0.50
    best_box: tuple[int, int, int, int] | None = None
    best_dist = float("inf")

    max_protrude_dim = tile_px * 1.95
    trim_band = max(4, int(tile_px * 0.065))
    max_trim = int(tile_px * 0.45)

    for bx1, by1, bx2, by2, cnt in boxes:
        bw = bx2 - bx1
        bh = by2 - by1
        mid_bx = (bx1 + bx2) / 2.0
        bottom_occluded = (
            tile_px * 0.72 <= bw <= tile_px * 1.25
            and (
                (abs(mid_bx - cx) <= tile_px * 0.75 and (cy - tile_px * 1.12) <= by2 <= (cy - tile_px * 0.42))
                or any(
                    abs(mid_bx - e2.x) <= tile_px * 0.85
                    and (e2.bar_bbox[1] - tile_px * 0.40) <= by2 <= (e2.bar_bbox[3] + tile_px * 0.16)
                    for e2 in enemies
                )
            )
        )
        clipped_x = bx1 <= x0 + edge_clip_tol or bx2 >= x1 - edge_clip_tol
        clipped_y = by1 <= y0 + edge_clip_tol or by2 >= y1 - edge_clip_tol
        w_min = min_edge_dim if clipped_x else min_dim
        h_min = (tile_px * 0.46) if (clipped_y or bottom_occluded) else min_dim
        req_cnt = int(min_cnt * 0.72) if (clipped_x or clipped_y or bottom_occluded) else min_cnt
        if not (w_min <= bw <= max_protrude_dim and h_min <= bh <= max_protrude_dim and cnt >= req_cnt):
            continue
        tbx1, tby1, tbx2, tby2 = max(0, bx1), max(0, by1), min(w - 1, bx2), min(h - 1, by2)
        tsub = arr[tby1 : tby2 + 1, tbx1 : tbx2 + 1]
        tr, tg, tb = tsub[:, :, 0].astype(np.int16), tsub[:, :, 1].astype(np.int16), tsub[:, :, 2].astype(np.int16)
        trm = (tr > 175) & (tg >= 32) & (tg < 85) & (tb >= 32) & (tb < 85) & ((tr - tg) > 95) & ((tg - tb) < 40)
        if bar_rects:
            for rx1, ry1, rx2, ry2 in bar_rects:
                ix1, iy1 = max(0, rx1 - tbx1), max(0, ry1 - tby1)
                ix2, iy2 = min(trm.shape[1], rx2 - tbx1 + 1), min(trm.shape[0], ry2 - tby1 + 1)
                if ix2 > ix1 and iy2 > iy1:
                    trm[iy1:iy2, ix1:ix2] = False
        th_c, tw_c = trm.shape
        if th_c > trim_band * 2 and tw_c > trim_band * 2:
            t_ok = float(trm[: trim_band + 1, :].any(axis=0).mean()) >= 0.50
            b_ok = float(trm[th_c - trim_band - 1 :, :].any(axis=0).mean()) >= 0.50
            l_ok = float(trm[:, : trim_band + 1].any(axis=1).mean()) >= 0.45
            r_ok = float(trm[:, tw_c - trim_band - 1 :].any(axis=1).mean()) >= 0.45
            if (int(t_ok) + int(b_ok) + int(l_ok) + int(r_ok)) >= 2:
                if not t_ok:
                    for dy in range(1, min(max_trim, th_c - int(h_min)) + 1):
                        if float(trm[dy : dy + trim_band + 1, :].any(axis=0).mean()) >= 0.50:
                            by1 = tby1 + dy
                            trm = trm[dy:, :]
                            tby1 = by1
                            th_c = trm.shape[0]
                            break
                if not b_ok and th_c > trim_band * 2:
                    for dy in range(1, min(max_trim, th_c - int(h_min)) + 1):
                        end_i = th_c - dy
                        if float(trm[max(0, end_i - trim_band - 1) : end_i, :].any(axis=0).mean()) >= 0.50:
                            by2 = tby1 + end_i - 1
                            trm = trm[:end_i, :]
                            th_c = trm.shape[0]
                            break
                if not l_ok and tw_c > trim_band * 2:
                    for dx in range(1, min(max_trim, tw_c - int(w_min)) + 1):
                        if float(trm[:, dx : dx + trim_band + 1].any(axis=1).mean()) >= 0.50:
                            bx1 = tbx1 + dx
                            trm = trm[:, dx:]
                            tbx1 = bx1
                            tw_c = trm.shape[1]
                            break
                if not r_ok and tw_c > trim_band * 2:
                    for dx in range(1, min(max_trim, tw_c - int(w_min)) + 1):
                        end_i = tw_c - dx
                        if float(trm[:, max(0, end_i - trim_band - 1) : end_i].any(axis=1).mean()) >= 0.50:
                            bx2 = tbx1 + end_i - 1
                            break
        bw = bx2 - bx1
        bh = by2 - by1
        mid_bx = (bx1 + bx2) / 2.0
        bottom_occluded = (
            tile_px * 0.72 <= bw <= tile_px * 1.25
            and (
                (abs(mid_bx - cx) <= tile_px * 0.75 and (cy - tile_px * 1.12) <= by2 <= (cy - tile_px * 0.42))
                or any(
                    abs(mid_bx - e2.x) <= tile_px * 0.85
                    and (e2.bar_bbox[1] - tile_px * 0.40) <= by2 <= (e2.bar_bbox[3] + tile_px * 0.16)
                    for e2 in enemies
                )
            )
        )
        clipped_x = bx1 <= x0 + edge_clip_tol or bx2 >= x1 - edge_clip_tol
        clipped_y = by1 <= y0 + edge_clip_tol or by2 >= y1 - edge_clip_tol
        w_min = min_edge_dim if clipped_x else min_dim
        h_min = (tile_px * 0.46) if (clipped_y or bottom_occluded) else min_dim
        if not (w_min <= bw <= max_dim and h_min <= bh <= max_dim):
            continue

        # Hollow perimeter check across the 4 edge bands.
        band = max(5, int(tile_px * 0.10))
        edges_ok = 0

        top_y_end = min(h - 1, by1 + band)
        top_cols = range(max(0, bx1), min(w, bx2 + 1))
        if top_cols:
            hits = sum(
                1
                for x in top_cols
                if any(_is_red(*px[x, y]) for y in range(max(0, by1), top_y_end + 1))
            )
            if hits / len(top_cols) >= 0.24:
                edges_ok += 1

        bot_y_start = max(0, by2 - band)
        bot_cols = range(max(0, bx1), min(w, bx2 + 1))
        if bot_cols:
            hits = sum(
                1
                for x in bot_cols
                if any(_is_red(*px[x, y]) for y in range(bot_y_start, min(h, by2 + 1)))
            )
            if hits / len(bot_cols) >= 0.24:
                edges_ok += 1

        left_x_end = min(w - 1, bx1 + band)
        left_rows = range(max(0, by1), min(h, by2 + 1))
        if left_rows:
            hits = sum(
                1
                for y in left_rows
                if any(_is_red(*px[x, y]) for x in range(max(0, bx1), left_x_end + 1))
            )
            if hits / len(left_rows) >= 0.28:
                edges_ok += 1

        right_x_start = max(0, bx2 - band)
        right_rows = range(max(0, by1), min(h, by2 + 1))
        if right_rows:
            hits = sum(
                1
                for y in right_rows
                if any(_is_red(*px[x, y]) for x in range(right_x_start, min(w, bx2 + 1)))
            )
            if hits / len(right_rows) >= 0.28:
                edges_ok += 1

        if edges_ok < 3:
            continue

        outer_band = max(4, int(tile_px * 0.065))
        strong_edges = 0
        if top_cols:
            t_out_end = min(h - 1, by1 + outer_band)
            t_hits = sum(1 for x in top_cols if any(_is_red(*px[x, y]) for y in range(max(0, by1), t_out_end + 1)))
            if t_hits / len(top_cols) >= 0.50:
                strong_edges += 1
        if bot_cols:
            b_out_start = max(0, by2 - outer_band)
            b_hits = sum(1 for x in bot_cols if any(_is_red(*px[x, y]) for y in range(b_out_start, min(h, by2 + 1))))
            if b_hits / len(bot_cols) >= 0.50:
                strong_edges += 1
        if left_rows:
            l_out_end = min(w - 1, bx1 + outer_band)
            l_hits = sum(1 for y in left_rows if any(_is_red(*px[x, y]) for x in range(max(0, bx1), l_out_end + 1)))
            if l_hits / len(left_rows) >= 0.50:
                strong_edges += 1
        if right_rows:
            r_out_start = max(0, bx2 - outer_band)
            r_hits = sum(1 for y in right_rows if any(_is_red(*px[x, y]) for x in range(r_out_start, min(w, bx2 + 1))))
            if r_hits / len(right_rows) >= 0.50:
                strong_edges += 1
        if strong_edges < 2:
            continue

        # Square corner check rejects circular rings/fire halos.
        csz = max(4, int(min(bw, bh) * 0.12))
        c_need = max(6, int(csz * 1.5))
        corners_ok = 0
        for cx0, cx1, cy0, cy1 in (
            (max(0, bx1 - t_step), min(w, bx1 + csz), max(0, by1 - t_step), min(h, by1 + csz)),
            (max(0, bx2 - csz + 1), min(w, bx2 + t_step + 1), max(0, by1 - t_step), min(h, by1 + csz)),
            (max(0, bx1 - t_step), min(w, bx1 + csz), max(0, by2 - csz + 1), min(h, by2 + t_step + 1)),
            (max(0, bx2 - csz + 1), min(w, bx2 + t_step + 1), max(0, by2 - csz + 1), min(h, by2 + t_step + 1)),
        ):
            c_hits = 0
            for y in range(cy0, cy1):
                for x in range(cx0, cx1):
                    if _is_red(*px[x, y]):
                        c_hits += 1
            if c_hits >= c_need:
                corners_ok += 1
        if corners_ok < 2:
            continue

        # Inner core check rejects solid red blobs.
        ix1 = max(0, bx1 + int(bw * 0.28))
        ix2 = min(w - 1, bx2 - int(bw * 0.28))
        iy1 = max(0, by1 + int(bh * 0.28))
        iy2 = min(h - 1, by2 - int(bh * 0.28))
        core_total = 0
        core_red = 0
        for y in range(iy1, iy2 + 1, 2):
            for x in range(ix1, ix2 + 1, 2):
                core_total += 1
                if _is_red(*px[x, y]):
                    core_red += 1
        if core_total > 0 and (core_red / core_total) >= 0.42:
            continue

        out_by2 = min(h - 1, by1 + bw) if (bottom_occluded and not clipped_y and bh < min_dim) else by2
        dist = hypot((bx1 + bx2) / 2.0 - cx, (by1 + out_by2) / 2.0 - cy)
        if dist < best_dist:
            best_dist = dist
            best_box = (bx1, by1, bx2, out_by2)

    return best_box


def _find_walk_box(
    px,
    arr: np.ndarray,
    w: int,
    h: int,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    tile_px: float,
    enemies: list[Enemy],
) -> tuple[int, int, int, int] | None:
    gap = max(6, int(tile_px * 0.14))
    t_step = max(2, int(tile_px * 0.03))
    sub = arr[y0:y1:t_step, x0:x1:t_step]
    r = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    b = sub[:, :, 2].astype(np.int16)
    mask = (g >= 175) & (r <= 45) & (b >= 58) & (b <= 98) & ((g - r) >= 135) & ((g - b) >= 95)
    ry_idx, rx_idx = np.nonzero(mask)
    if len(ry_idx) == 0:
        return None

    boxes: list[list[int]] = []
    for iy, ix in zip(ry_idx.tolist(), rx_idx.tolist()):
        y = y0 + iy * t_step
        x = x0 + ix * t_step
        if _is_hud_point(x, y, w, h):
            continue
        matched = False
        for box in boxes:
            if box[0] - gap <= x <= box[2] + gap and box[1] - gap <= y <= box[3] + gap:
                if x < box[0]:
                    box[0] = x
                if y < box[1]:
                    box[1] = y
                if x > box[2]:
                    box[2] = x
                if y > box[3]:
                    box[3] = y
                box[4] += 1
                matched = True
                break
        if not matched:
            boxes.append([x, y, x, y, 1])

    merged = True
    while merged and len(boxes) > 1:
        merged = False
        out: list[list[int]] = []
        used = [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            cur = boxes[i][:]
            used[i] = True
            changed = True
            while changed:
                changed = False
                for j in range(i + 1, len(boxes)):
                    if used[j]:
                        continue
                    other = boxes[j]
                    if (
                        cur[0] - gap <= other[2]
                        and other[0] - gap <= cur[2]
                        and cur[1] - gap <= other[3]
                        and other[1] - gap <= cur[3]
                    ):
                        cur[0] = min(cur[0], other[0])
                        cur[1] = min(cur[1], other[1])
                        cur[2] = max(cur[2], other[2])
                        cur[3] = max(cur[3], other[3])
                        cur[4] += other[4]
                        used[j] = True
                        changed = True
                        merged = True
            out.append(cur)
        boxes = out

    min_dim = tile_px * 0.78
    max_dim = tile_px * 1.20
    max_aspect_diff = tile_px * 0.18
    band = max(5, int(tile_px * 0.10))
    cx, cy = w / 2.0, h / 2.0
    best_box: tuple[int, int, int, int] | None = None
    best_score = (-1, float("inf"))

    for bx1, by1, bx2, by2, cnt in boxes:
        bw = bx2 - bx1
        bh = by2 - by1
        if not (min_dim <= bw <= max_dim and min_dim <= bh <= max_dim and abs(bw - bh) <= max_aspect_diff):
            continue
        if any(bx1 <= e.x <= bx2 and by1 <= e.y <= by2 for e in enemies):
            continue

        cols = range(max(0, bx1), min(w, bx2 + 1))
        rows = range(max(0, by1), min(h, by2 + 1))
        if not cols or not rows:
            continue

        edges_ok = 0
        if sum(1 for x in cols if any(_is_walk_rail(*px[x, y]) for y in range(max(0, by1), min(h, by1 + band + 1)))) / len(cols) >= 0.60:
            edges_ok += 1
        if sum(1 for x in cols if any(_is_walk_rail(*px[x, y]) for y in range(max(0, by2 - band), min(h, by2 + 1)))) / len(cols) >= 0.60:
            edges_ok += 1
        if sum(1 for y in rows if any(_is_walk_rail(*px[x, y]) for x in range(max(0, bx1), min(w, bx1 + band + 1)))) / len(rows) >= 0.60:
            edges_ok += 1
        if sum(1 for y in rows if any(_is_walk_rail(*px[x, y]) for x in range(max(0, bx2 - band), min(w, bx2 + 1)))) / len(rows) >= 0.60:
            edges_ok += 1
        if edges_ok < 3:
            continue

        ix1 = max(0, bx1 + int(bw * 0.25))
        ix2 = min(w - 1, bx2 - int(bw * 0.25))
        iy1 = max(0, by1 + int(bh * 0.25))
        iy2 = min(h - 1, by2 - int(bh * 0.25))
        core_total = 0
        core_green = 0
        for y in range(iy1, iy2 + 1, 2):
            for x in range(ix1, ix2 + 1, 2):
                core_total += 1
                if _is_walk_rail(*px[x, y]):
                    core_green += 1
        if core_total > 0 and (core_green / core_total) >= 0.20:
            continue

        dist = hypot((bx1 + bx2) / 2.0 - cx, (by1 + by2) / 2.0 - cy)
        score = (cnt, -dist)
        if score[0] > best_score[0] or (score[0] == best_score[0] and score[1] < best_score[1]):
            best_score = score
            best_box = (bx1, by1, bx2, by2)

    return best_box


def _find_enemies(
    px,
    arr: np.ndarray,
    w: int,
    h: int,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    tile_px: float,
    cx: float,
    cy: float,
) -> tuple[list[Enemy], bool, tuple[tuple[int, int], ...]]:
    segments: list[tuple[int, int, int, int, bool]] = []
    min_gy_w = max(8, int(tile_px * 0.14))
    max_gy_w = int(tile_px * 1.22)
    max_gy_total = int(tile_px * 1.28)
    min_low_gray_w = int(tile_px * 0.32)
    min_low_total = int(tile_px * 0.50)
    max_low_total = int(tile_px * 1.25)
    max_split_gap = max(8, int(tile_px * 0.22))

    # Bars at <=900p can be only 3-4px tall; scan every row up to tile_px < 105 and step=2 at 1080p.
    y_step = 1 if tile_px < 105.0 else 2
    min_gray_bar_w = int(tile_px * 0.55)
    max_gray_bar_w = int(tile_px * 1.20)
    gray_border_reach = max(8, int(tile_px * 0.14))

    esub = arr[y0:y1:y_step, max(0, x0 - 1) : x1]
    has_left = x0 >= 1
    u_cur = esub[:, 1:] if has_left else esub
    ur, ug, ub = u_cur[:, :, 0], u_cur[:, :, 1], u_cur[:, :, 2]
    cand = ((ug >= 155) | (ur >= 150)) & (ub <= 173)
    hud_pad_x = int(tile_px * 0.65)
    tl_y = max(0, int(h * 0.086) - 4 - y0) // y_step
    tl_x = max(0, int(w * 0.33) - hud_pad_x - x0)
    if tl_y > 0 and tl_x > 0:
        cand[:tl_y, :tl_x] = False
    l_y = max(0, (int(h * 0.30) + 4 - y0 + y_step - 1) // y_step)
    l_x = max(0, int(w * 0.11) - hud_pad_x - x0)
    if l_x > 0 and l_y < cand.shape[0]:
        cand[l_y:, :l_x] = False
    r_y = max(0, (int(h * 0.58) + 4 - y0 + y_step - 1) // y_step)
    r_x = max(0, int(w * 0.91) + hud_pad_x - x0)
    if r_x < cand.shape[1] and r_y < cand.shape[0]:
        cand[r_y:, r_x:] = False
    pb_y0 = max(0, (int(cy - tile_px * 0.63) - y0 + y_step - 1) // y_step)
    pb_y1 = max(0, (int(cy - tile_px * 0.49) - y0) // y_step) + 1
    pb_x0 = max(0, int(cx - tile_px * 0.46) - x0)
    pb_x1 = min(cand.shape[1], max(0, int(cx + tile_px * 0.46) - x0 + 1))
    if pb_y1 > pb_y0 and pb_x1 > pb_x0:
        cand[pb_y0:pb_y1, pb_x0:pb_x1] = False
    if has_left:
        # Pre-filter 0%-HP framed gray bars on Red transition first (< 50 hits), then verify G/B & borders.
        mid_off = max(4, min_gray_bar_w // 2)
        end_off = max(mid_off + 1, min_gray_bar_w - 1)
        if end_off < ur.shape[1]:
            u_prev = esub[:, :-1]
            r_in = (ur - np.uint8(78)) <= np.uint8(57)
            sg_r = (
                (u_prev[:, :-end_off, 0] < 78)
                & r_in[:, :-end_off]
                & r_in[:, mid_off : ur.shape[1] - (end_off - mid_off)]
                & r_in[:, end_off:]
            )
            sg_r[:, 0] = False
            if tl_y > 0 and tl_x > 0:
                sg_r[:tl_y, :min(sg_r.shape[1], tl_x)] = False
            sgy, sgx = np.nonzero(sg_r)
            if len(sgy) > 0:
                pv = u_prev[sgy, sgx]
                c0 = u_cur[sgy, sgx]
                cm = u_cur[sgy, sgx + mid_off]
                ce = u_cur[sgy, sgx + end_off]
                gb_ok = (
                    (pv[:, 1] < 78)
                    & (pv[:, 2] < 78)
                    & ((c0[:, 1] - np.uint8(78)) <= np.uint8(57))
                    & ((c0[:, 2] - np.uint8(76)) <= np.uint8(59))
                    & ((cm[:, 1] - np.uint8(78)) <= np.uint8(57))
                    & ((cm[:, 2] - np.uint8(76)) <= np.uint8(59))
                    & ((ce[:, 1] - np.uint8(78)) <= np.uint8(57))
                    & ((ce[:, 2] - np.uint8(76)) <= np.uint8(59))
                )
                sgy = sgy[gb_ok]
                sgx = sgx[gb_ok]
                if len(sgy) > 0:
                    ys = y0 + sgy * y_step
                    mxs = x0 + sgx + mid_off
                    top_ok = np.zeros(len(sgy), dtype=bool)
                    bot_ok = np.zeros(len(sgy), dtype=bool)
                    for dy in range(1, gray_border_reach):
                        ty = np.maximum(0, ys - dy)
                        tp = arr[ty, mxs]
                        top_ok |= (ys >= dy) & (tp[:, 0] < 78) & (tp[:, 1] < 78) & (tp[:, 2] < 78)
                        by = np.minimum(h - 1, ys + dy)
                        bp = arr[by, mxs]
                        bot_ok |= (ys + dy < h) & (bp[:, 0] < 78) & (bp[:, 1] < 78) & (bp[:, 2] < 78)
                    valid_sg = top_ok & bot_ok
                    if valid_sg.any():
                        cand[sgy[valid_sg], sgx[valid_sg]] = True
    c_rys, c_rxs = np.nonzero(cand)

    if len(c_rys) > 0:
        pts = u_cur[c_rys, c_rxs].astype(np.int16)
        er, eg, eb = pts[:, 0], pts[:, 1], pts[:, 2]
        is_gy_m = (
            ((eg >= 155) & ((eg - er) >= 85) & ((eg - eb) >= 82))
            | ((er >= 175) & (eg >= 145) & (eb <= 105) & ((er - eb) >= 95) & (np.abs(er - eg) <= 90))
            | ((er >= 75) & (eg >= 155) & (eb <= 100) & ((eg - eb) >= 85) & (np.abs(er - eg) <= 105))
            | ((er >= 175) & (eg >= 80) & (eg <= 155) & (eb <= 85) & ((er - eb) >= 110))
        )
        is_lr_m = (~is_gy_m) & (er >= 150) & (eg <= 90) & (eb <= 90) & ((er - eg) >= 75)
        if has_left:
            prev = esub[c_rys, c_rxs]
            pdark = (prev[:, 0] < 78) & (prev[:, 1] < 78) & (prev[:, 2] < 78) & (c_rxs > 0)
            emx = np.maximum(np.maximum(er, eg), eb)
            emn = np.minimum(np.minimum(er, eg), eb)
            is_sg_m = (
                (~is_gy_m)
                & (~is_lr_m)
                & (er >= 78)
                & (er <= 135)
                & (eg >= 78)
                & (eg <= 135)
                & (eb >= 76)
                & (eb <= 135)
                & ((emx - emn) <= 14)
                & pdark
            )
            keep = is_gy_m | is_lr_m | is_sg_m
        else:
            keep = is_gy_m | is_lr_m

        k_rys = c_rys[keep]
        k_rxs = c_rxs[keep]
        if len(k_rys) > 1:
            k_col = (is_gy_m | is_lr_m)[keep]
            starts = np.empty(len(k_rys), dtype=bool)
            starts[0] = True
            starts[1:] = (k_rys[1:] != k_rys[:-1]) | (k_rxs[1:] != k_rxs[:-1] + 1) | (~k_col[:-1])
            k_rys = k_rys[starts]
            k_rxs = k_rxs[starts]
        s_rys = k_rys.tolist()
        s_rxs = k_rxs.tolist()
        cur_ri = -1
        skip_until_x = -1
        # Buffer raw colored runs on the current row so damage numbers splitting a bar merge before validation.
        row_runs: list[list[int]] = []  # [c_start, c_end, g_end, green_c, yellow_c, red_c, colored_px, orange_c, splits]

        def _flush_row(row_y: int) -> None:
            if not row_runs:
                return
            min_half_w = max(5, int(tile_px * 0.08))
            merged_runs: list[list[int]] = [row_runs[0]]
            for run in row_runs[1:]:
                prev_r = merged_runs[-1]
                gap = run[0] - prev_r[1]
                comb_end = max(prev_r[2], run[2])
                prev_warm = (prev_r[5] + prev_r[7]) > prev_r[3]
                cur_warm = (run[5] + run[7]) > run[3]
                if (
                    prev_r[8] == 0
                    and prev_r[2] <= prev_r[1] + 3
                    and 0 < gap <= max_split_gap
                    and (comb_end - prev_r[0] + 1) <= int(tile_px * 1.04)
                    and (
                        not cur_warm
                        or prev_r[5] <= prev_r[3] + prev_r[4]
                        or (run[1] - prev_r[0] + 1) <= int(tile_px * 0.48)
                    )
                    and prev_warm == cur_warm
                    and (prev_r[1] - prev_r[0] + 1) >= min_half_w
                    and (run[1] - run[0] + 1) >= min_half_w
                ):
                    prev_r[1] = run[1]
                    prev_r[2] = comb_end
                    prev_r[3] += run[3]
                    prev_r[4] += run[4]
                    prev_r[5] += run[5]
                    prev_r[6] += run[6]
                    prev_r[7] += run[7]
                    prev_r[8] += 1
                else:
                    merged_runs.append(run)
            for c_s, c_e, g_e, g_cnt, y_cnt, r_cnt, c_px, o_cnt, splits in merged_runs:
                colored_w = c_e - c_s + 1
                gray_w = max(0, g_e - c_e)
                total_w = colored_w + gray_w
                gy_cnt = g_cnt + y_cnt
                valid = False
                if gy_cnt >= r_cnt:
                    # Yellow/orange HP bars only exist on damaged mobs, so they carry a gray track (rejects coins/fire/bellies).
                    min_track = max(6, int(tile_px * 0.18)) if o_cnt > g_cnt else max(4, int(tile_px * 0.08))
                    yellow_ok = (y_cnt <= g_cnt) or (gray_w >= min_track)
                    # Reject sparse foliage/feet speckles merged across gaps (real HP bars are solid strips).
                    min_density = 0.65 if splits > 0 else 0.82
                    dense_ok = c_px >= max(1, int(colored_w * min_density))
                    if yellow_ok and dense_ok and min_gy_w <= colored_w <= max_gy_w and total_w <= max_gy_total:
                        valid = True
                else:
                    if (
                        colored_w >= 1
                        and gray_w >= min_low_gray_w
                        and min_low_total <= total_w <= max_low_total
                    ):
                        valid = True
                if valid:
                    segments.append((c_s, max(c_e, g_e), row_y, colored_w, gray_w >= 4))
            row_runs.clear()

        for ri, ci in zip(s_rys, s_rxs):
            if ri != cur_ri:
                if cur_ri >= 0:
                    _flush_row(y0 + cur_ri * y_step)
                cur_ri = ri
                skip_until_x = -1
            x = x0 + ci
            if x < skip_until_x:
                continue
            y = y0 + ri * y_step

            r, g, b = px[x, y]
            is_g = _is_bar_green(r, g, b)
            is_y = False if is_g else _is_bar_yellow(r, g, b)
            is_gy = is_g or is_y
            is_lr = False if is_gy else _is_low_red(r, g, b)
            if not (is_gy or is_lr):
                g_start = x
                g_end = x
                gx = x + 1
                g_lim = min(x1, g_start + max_gray_bar_w + 2)
                while gx < g_lim and _is_strict_bar_gray(*px[gx, y]):
                    g_end = gx
                    gx += 1
                gw = g_end - g_start + 1
                if (
                    min_gray_bar_w <= gw <= max_gray_bar_w
                    and g_end + 1 < w
                    and _is_dark_border(*px[g_end + 1, y])
                ):
                    mx = (g_start + g_end) // 2
                    has_top = any(
                        _is_dark_border(*px[mx, y - dy])
                        for dy in range(1, min(gray_border_reach, y + 1))
                    )
                    has_bot = any(
                        _is_dark_border(*px[mx, y + dy])
                        for dy in range(1, min(gray_border_reach, h - y))
                    )
                    if has_top and has_bot:
                        segments.append((g_start, g_end, y, 1, True))
                skip_until_x = g_end + 1
                continue

            c_start = x
            c_end = x
            green_count = 1 if is_g else 0
            yellow_count = 1 if is_y else 0
            orange_count = 1 if (is_y and r > g + 15) else 0
            red_count = 1 if is_lr else 0
            cx_pos = x + 1

            def _same_bar_hue(p_g: bool, p_y: bool, p_lr: bool, pr: int, pg: int) -> bool:
                p_warm = p_lr or (p_y and pr > pg + 15)
                if green_count > 0 and p_warm:
                    return False
                if (red_count > 0 or orange_count > 0) and p_g:
                    return False
                return p_g or p_y or p_lr

            while cx_pos < x1:
                pr, pg, pb = px[cx_pos, y]
                p_g = _is_bar_green(pr, pg, pb)
                p_y = False if p_g else _is_bar_yellow(pr, pg, pb)
                p_lr = False if (p_g or p_y) else _is_low_red(pr, pg, pb)
                if _same_bar_hue(p_g, p_y, p_lr, pr, pg):
                    c_end = cx_pos
                    if p_g:
                        green_count += 1
                    elif p_y:
                        yellow_count += 1
                        if pr > pg + 15:
                            orange_count += 1
                    else:
                        red_count += 1
                    cx_pos += 1
                elif cx_pos + 1 < x1:
                    nr, ng, nb = px[cx_pos + 1, y]
                    n_g = _is_bar_green(nr, ng, nb)
                    n_y = False if n_g else _is_bar_yellow(nr, ng, nb)
                    n_lr = False if (n_g or n_y) else _is_low_red(nr, ng, nb)
                    if _same_bar_hue(n_g, n_y, n_lr, nr, ng):
                        c_end = cx_pos + 1
                        if n_g:
                            green_count += 1
                        elif n_y:
                            yellow_count += 1
                            if nr > ng + 15:
                                orange_count += 1
                        else:
                            red_count += 1
                        cx_pos += 2
                    else:
                        break
                else:
                    break

            # Measure contiguous gray track after c_end without crossing the HP bar's dark outer frame.
            gx = c_end + 1
            g_end = c_end
            border_used = 0
            max_border = max(2, int(tile_px * 0.04))
            saw_gray = False
            gray_limit = min(x1, c_start + max_gy_total + 4)
            allow_transition = (c_end - c_start + 1) < tile_px * 0.88
            while gx < gray_limit:
                gr, gg, gb = px[gx, y]
                if _is_gray_track(gr, gg, gb):
                    saw_gray = True
                    g_end = gx
                    gx += 1
                elif _is_dark_border(gr, gg, gb):
                    break
                elif not saw_gray and allow_transition and border_used < max_border:
                    border_used += 1
                    gx += 1
                elif saw_gray and gx + 1 < gray_limit and _is_gray_track(*px[gx + 1, y]):
                    g_end = gx + 1
                    gx += 2
                else:
                    break
            # Full green bar directly on a borderless gray dungeon floor: don't let floor overflow reject the mob.
            if (
                saw_gray
                and (g_end - c_start + 1) > max_gy_total
                and green_count >= yellow_count
                and green_count >= red_count
                and (c_end - c_start + 1) >= tile_px * 0.45
            ):
                g_end = c_end

            row_runs.append([
                c_start,
                c_end,
                max(c_end, g_end),
                green_count,
                yellow_count,
                red_count,
                green_count + yellow_count + red_count,
                orange_count,
                0,
            ])
            skip_until_x = max(c_end, g_end) + 1

        if cur_ri >= 0:
            _flush_row(y0 + cur_ri * y_step)

    # Group segments vertically into HP bars:
    # [bar_x1, bar_y1, bar_y2, rows, sum_colored_w, sum_seg_x2, had_gray]
    bars: list[list] = []
    max_y_gap = max(4, y_step + 2)
    max_x_diff = max(5, int(tile_px * 0.08))
    for seg_x1, seg_x2, seg_y, seg_cw, seg_had_gray in segments:
        placed = False
        for bar in bars:
            bar_avg_x2 = bar[5] / bar[3]
            same_x1 = abs(seg_x1 - bar[0]) <= max_x_diff
            # Descender letters ('p' in Vampire) can clip the left start of the top 1-2 rows while seg_x2 matches.
            descender_clipped = (
                seg_had_gray
                and bar[6]
                and abs(seg_x2 - bar_avg_x2) <= max_x_diff
                and abs(seg_x1 - bar[0]) <= max(10, int(tile_px * 0.20))
            )
            if (same_x1 or descender_clipped) and 0 < (seg_y - bar[2]) <= max_y_gap:
                if seg_x1 < bar[0]:
                    bar[0] = seg_x1
                bar[2] = seg_y
                bar[3] += 1
                bar[4] += seg_cw
                bar[5] += seg_x2
                bar[6] = bar[6] or seg_had_gray
                placed = True
                break
        if not placed:
            bars.append([seg_x1, seg_y, seg_y, 1, seg_cw, seg_x2, seg_had_gray])

    full_w = tile_px * 0.90
    max_bar_h = max(9, int(tile_px * 0.135))
    enemies: list[Enemy] = []
    player_pts: list[tuple[int, int]] = []
    danger_pk = False
    min_cyan = max(5, int(((tile_px / 64.0) ** 2) * 5))
    min_pk = max(20, int(((tile_px / 64.0) ** 2) * 20))

    for bar_x1, bar_y1, bar_y2, rows, sum_cw, sum_x2, had_gray in bars:
        if rows < 2 or (bar_y2 - bar_y1 + 1) > max_bar_h:
            continue
        avg_cw = sum_cw / rows
        avg_x2 = sum_x2 / rows
        # Without a gray empty track, a real green HP bar is near full width; with a gray track, total width is still full.
        if not had_gray and avg_cw < tile_px * 0.50:
            continue
        if had_gray and (avg_x2 - bar_x1 + 1) < tile_px * 0.48:
            continue

        # A real HP bar is a thin isolated strip: pixels right outside its top/bottom border are NOT bar-colored sprite rows.
        if avg_cw >= 3:
            sample_xs = (
                min(w - 1, int(bar_x1 + avg_cw * 0.25)),
                min(w - 1, int(bar_x1 + avg_cw * 0.50)),
                min(w - 1, int(bar_x1 + avg_cw * 0.75)),
            )
            # Non-integer window scale or a single text descender can leave an edge row partially split: absorb if >=2/3 match.
            for _ in range(2):
                if (
                    bar_y1 > 0
                    and sum((_is_gy(*px[sx, bar_y1 - 1]) or _is_low_red(*px[sx, bar_y1 - 1])) for sx in sample_xs) >= 2
                ):
                    bar_y1 -= 1
                if (
                    bar_y2 < h - 1
                    and sum((_is_gy(*px[sx, bar_y2 + 1]) or _is_low_red(*px[sx, bar_y2 + 1])) for sx in sample_xs) >= 2
                ):
                    bar_y2 += 1
            if (bar_y2 - bar_y1 + 1) > max_bar_h:
                continue
            iso_span = max(avg_cw, (avg_x2 - bar_x1 + 1) if had_gray else avg_cw)
            iso_xs = (
                min(w - 1, int(bar_x1 + iso_span * 0.15)),
                min(w - 1, int(bar_x1 + iso_span * 0.38)),
                min(w - 1, int(bar_x1 + iso_span * 0.62)),
                min(w - 1, int(bar_x1 + iso_span * 0.85)),
            )
            isolated_pts = 0
            for sx in iso_xs:
                top_rng = range(y_step, min(y_step + 2, bar_y1 + 1))
                bot_rng = range(y_step, min(y_step + 2, h - bar_y2))
                top_clear = bool(top_rng) and all(
                    not (_is_gy(*px[sx, bar_y1 - dy]) or _is_low_red(*px[sx, bar_y1 - dy]))
                    for dy in top_rng
                )
                bot_clear = bool(bot_rng) and all(
                    not (_is_gy(*px[sx, bar_y2 + dy]) or _is_low_red(*px[sx, bar_y2 + dy]))
                    for dy in bot_rng
                )
                if top_clear and bot_clear:
                    isolated_pts += 1
            if isolated_pts < (2 if had_gray else 3):
                continue

        # Reject hollow green walk-destination square (skip if bar carries an explicit dark outline on non-dark floor).
        mid_y = (bar_y1 + bar_y2) // 2
        mid_bx = min(w - 1, int(bar_x1 + avg_cw * 0.50))
        framed_on_bright_floor = (
            any(_is_dark_border(*px[mid_bx, max(0, bar_y1 - d)]) for d in (1, 2))
            and any(_is_dark_border(*px[mid_bx, min(h - 1, bar_y2 + d)]) for d in (1, 2))
            and any(
                not _is_dark_border(*px[bx_bg, by_bg])
                for bx_bg, by_bg in ((max(0, bar_x1 - 5), mid_y), (mid_bx, max(0, bar_y1 - 5)))
            )
        )
        if (
            not framed_on_bright_floor
            and avg_cw >= tile_px * 0.30
            and any(
                _is_rail_green(*px[min(w - 1, int(bar_x1 + avg_cw * f)), mid_y])
                for f in (0.20, 0.50, 0.80)
            )
        ):
            bx2_i = min(w - 1, int(round(bar_x1 + avg_cw - 1)))
            rail_pad = max(6, int(tile_px * 0.12))
            lx0, lx1 = max(0, bar_x1 - rail_pad), min(w, bar_x1 + rail_pad + 1)
            rx0, rx1 = max(0, bx2_i - rail_pad), min(w, bx2_i + rail_pad + 1)
            lx_out = bar_x1 - rail_pad - 2
            rx_out = bx2_i + rail_pad + 2
            mid_xs = (
                min(w - 1, int(bar_x1 + avg_cw * 0.35)),
                min(w - 1, int(bar_x1 + avg_cw * 0.50)),
                min(w - 1, int(bar_x1 + avg_cw * 0.65)),
            )
            both_dn = both_up = 0
            l_thin_dn = r_thin_dn = l_thin_up = r_thin_up = 0
            for frac in (0.08, 0.16, 0.24, 0.32, 0.42, 0.52, 0.64, 0.78):
                off = max(2, int(tile_px * frac))
                dy_dn = bar_y2 + off
                if dy_dn < h and sum(not _is_rail_green(*px[mx, dy_dn]) for mx in mid_xs) >= 2:
                    l_hit = any(_is_rail_green(*px[rx, dy_dn]) for rx in range(lx0, lx1))
                    r_hit = any(_is_rail_green(*px[rx, dy_dn]) for rx in range(rx0, rx1))
                    if l_hit and r_hit:
                        both_dn += 1
                    if l_hit and (lx_out < 0 or not _is_rail_green(*px[lx_out, dy_dn])):
                        if any(_is_bar_green(*px[rx, dy_dn]) for rx in range(lx0, lx1)):
                            l_thin_dn += 1
                    if r_hit and (rx_out >= w or not _is_rail_green(*px[rx_out, dy_dn])):
                        if any(_is_bar_green(*px[rx, dy_dn]) for rx in range(rx0, rx1)):
                            r_thin_dn += 1
                dy_up = bar_y1 - off
                if dy_up >= 0 and sum(not _is_rail_green(*px[mx, dy_up]) for mx in mid_xs) >= 2:
                    l_hit = any(_is_rail_green(*px[rx, dy_up]) for rx in range(lx0, lx1))
                    r_hit = any(_is_rail_green(*px[rx, dy_up]) for rx in range(rx0, rx1))
                    if l_hit and r_hit:
                        both_up += 1
                    if l_hit and (lx_out < 0 or not _is_rail_green(*px[lx_out, dy_up])):
                        if any(_is_bar_green(*px[rx, dy_up]) for rx in range(lx0, lx1)):
                            l_thin_up += 1
                    if r_hit and (rx_out >= w or not _is_rail_green(*px[rx_out, dy_up])):
                        if any(_is_bar_green(*px[rx, dy_up]) for rx in range(rx0, rx1)):
                            r_thin_up += 1
            if (
                both_dn >= 2
                or both_up >= 2
                or l_thin_dn >= 4
                or r_thin_dn >= 4
                or l_thin_up >= 4
                or r_thin_up >= 4
            ):
                continue

        hp_pct = min(1.0, max(0.01, avg_cw / full_w))

        if had_gray and tile_px * 0.48 <= (avg_x2 - bar_x1 + 1) <= tile_px * 1.25:
            click_x = int((bar_x1 + avg_x2) * 0.5)
        elif not had_gray and avg_cw >= tile_px * 0.48:
            click_x = int(bar_x1 + avg_cw * 0.5)
        else:
            if (
                abs((bar_y2 + tile_px * 0.55) - cy) < tile_px * 0.65
                and abs(bar_x1 - cx) < tile_px * 0.75
            ):
                continue
            click_x = int(bar_x1 + full_w * 0.50)

        click_y = int(bar_y2 + tile_px * 0.55)

        # Reject player blue/cyan/green/gold names and PK orange/red skull names on the immediate text line above HP bar;
        # keep white and purple/lilac monster names.
        ny_start = max(0, bar_y1 - int(tile_px * 0.27))
        ny_end = max(0, bar_y1 - 2)
        nx_start = max(0, int(click_x - full_w * 0.25))
        nx_end = min(w - 1, int(click_x + full_w * 0.25))
        player_name_hits = 0
        outer_player_hits = 0
        white_hits = 0
        pk_hits = 0
        for ny in range(ny_start, ny_end + 1, 2):
            for nx in range(nx_start, nx_end + 1, 2):
                if _is_hud_point(nx, ny, w, h):
                    continue
                pr, pg, pb = px[nx, ny]
                if (
                    (pb > 175 and pg > 130 and (pb - pr) > 50)
                    or (pb >= 195 and pg >= 105 and pr <= 115 and (pb - pr) >= 90)
                    or (pg >= 205 and pr <= 28 and 45 <= pb <= 115 and (pg - pr) >= 180 and (pg - pb) >= 120)
                    or (pg >= 195 and pr >= 185 and pb <= 50 and abs(pr - pg) <= 55 and (min(pr, pg) - pb) >= 145)
                ):
                    player_name_hits += 1
                    if (nx >= click_x) if click_x >= cx else (nx <= click_x):
                        outer_player_hits += 1
                elif pr > 210 and 60 <= pg < 140 and pb < 40 and (pr - pb) > 140:  # pg>=60 skips pure-red mob names
                    pk_hits += 1
                elif (
                    (pr > 185 and pg > 185 and pb > 180 and abs(pr - pb) <= 25)
                    or (pr >= 160 and pb >= 175 and pg <= 168 and (pb - pg) >= 40 and (pr - pg) >= 35)
                ):
                    white_hits += 1
        if pk_hits >= min_pk and pk_hits > white_hits:
            danger_pk = True
            if not is_player_deadzone(click_x, click_y, w, h, tile_px):
                player_pts.append((click_x, click_y))
            continue
        if (
            player_name_hits >= min_cyan
            and player_name_hits > white_hits
            and (hypot(click_x - cx, click_y - cy) > tile_px * 1.45 or outer_player_hits >= 2)
        ):
            if not is_player_deadzone(click_x, click_y, w, h, tile_px):
                player_pts.append((click_x, click_y))
            continue

        if is_player_deadzone(click_x, click_y, w, h, tile_px):
            # Adjacent mob mid-step (~0.46..0.58t from center): push click point to outer half of mob instead of dropping it.
            if hypot(click_x - cx, click_y - cy) < tile_px * 0.46:
                continue
            dz_pad = int(tile_px * (PLAYER_DEADZONE_TILES + 0.03)) + 1
            if abs(click_x - cx) >= abs(click_y - cy):
                click_x = int(cx + dz_pad) if click_x >= cx else int(cx - dz_pad)
            else:
                click_y = int(cy + dz_pad) if click_y >= cy else int(cy - dz_pad)

        if (
            is_player_deadzone(click_x, click_y, w, h, tile_px)
            or _is_hud_point(click_x, click_y, w, h)
            or _is_hud_point(click_x, bar_y1, w, h)
        ):
            continue

        dist_tiles = hypot(click_x - cx, click_y - cy) / tile_px
        enemies.append(
            Enemy(
                x=click_x,
                y=click_y,
                dist_tiles=dist_tiles,
                hp_pct=hp_pct,
                bar_bbox=(bar_x1, bar_y1, int(bar_x1 + full_w), bar_y2),
            )
        )

    enemies.sort(key=lambda e: e.dist_tiles)
    deduped: list[Enemy] = []
    min_sep = tile_px * 0.48
    for e in enemies:
        merged_idx = -1
        for idx, kept in enumerate(deduped):
            if hypot(e.x - kept.x, e.y - kept.y) < min_sep:
                merged_idx = idx
                break
        if merged_idx < 0:
            deduped.append(e)
        else:
            kept = deduped[merged_idx]
            if (e.hp_pct, -e.dist_tiles) > (kept.hp_pct, -kept.dist_tiles):
                deduped[merged_idx] = e
    deduped.sort(key=lambda e: e.dist_tiles)
    return deduped, danger_pk, tuple(player_pts)


_COMPASS_DIRS = (
    (1.0, 0.0),
    (0.75, -0.75),
    (0.0, -1.0),
    (-0.75, -0.75),
    (-1.0, 0.0),
    (-0.75, 0.75),
    (0.0, 1.0),
    (0.75, 0.75),
)


def _medoid_cluster(
    samples: list[tuple[int, int, int]],
    tol: int = 18,
) -> tuple[tuple[tuple[int, int, int], int] | None, list[tuple[int, int, int]]]:
    if len(samples) < 4:
        return None, []
    arr_s = np.array(samples, dtype=np.int16)
    diffs = np.abs(arr_s[:, None, :] - arr_s[None, :, :]).sum(axis=2)
    inliers = diffs <= tol
    best_i = int(np.argmax(inliers.sum(axis=1)))
    mask = inliers[best_i]
    cl = arr_s[mask]
    med = (int(np.median(cl[:, 0])), int(np.median(cl[:, 1])), int(np.median(cl[:, 2])))
    rest = [tuple(int(v) for v in row) for row in arr_s[~mask]]
    return (med, int(mask.sum())), rest


def _medoid_rgb(samples: list[tuple[int, int, int]]) -> tuple[int, int, int] | None:
    info, _ = _medoid_cluster(samples, tol=24)
    return info[0] if info is not None else None


def _sample_floor_palette(
    px,
    w: int,
    h: int,
    tile_px: float,
    enemies: list[Enemy] | tuple[Enemy, ...] = (),
    player_points: tuple[tuple[int, int], ...] = (),
) -> tuple[tuple[int, int, int], ...]:
    """Amostra a paleta RGB do chao sob o personagem (e corrobora no anel imediato)."""
    cx, cy = w / 2.0, h / 2.0
    mob_r = tile_px * 0.58
    name_pad = int(tile_px * 0.35)
    name_xpad = int(tile_px * 0.35)

    def _ok_pixel(sx: int, sy: int) -> tuple[int, int, int] | None:
        if not (0 <= sx < w and 0 <= sy < h):
            return None
        if enemies and any(
            hypot(sx - e.x, sy - e.y) < mob_r
            or (
                e.bar_bbox[0] - name_xpad <= sx <= e.bar_bbox[2] + name_xpad
                and e.bar_bbox[1] - name_pad <= sy <= e.bar_bbox[3] + 6
            )
            for e in enemies
        ):
            return None
        if player_points and any(hypot(sx - px_p, sy - py_p) < mob_r for px_p, py_p in player_points):
            return None
        r, g, b = px[sx, sy]
        mx, mn = max(r, g, b), min(r, g, b)
        sat = mx - mn
        if mx < 22 or mx > 232 or (mn >= 215 and sat <= 18):
            return None
        if (r > 165 and g < 85 and b < 85) or (g >= 150 and (g - r) >= 75 and (g - b) >= 70):
            return None
        return (r, g, b)

    own_samples: list[tuple[int, int, int]] = []
    own_all: list[tuple[int, int, int]] = []
    for ox in (-0.44, -0.38, -0.33, 0.33, 0.38, 0.44):
        for oy in (-0.36, -0.22, -0.06, 0.10, 0.24, 0.36, 0.42):
            rgb = _ok_pixel(int(cx + ox * tile_px), int(cy + oy * tile_px))
            if rgb is None:
                continue
            own_all.append(rgb)
            if not (max(rgb) <= 44 and (max(rgb) - min(rgb)) <= 10):
                own_samples.append(rgb)
    for ox in (-0.22, -0.10, 0.10, 0.22):
        rgb = _ok_pixel(int(cx + ox * tile_px), int(cy + 0.42 * tile_px))
        if rgb is None:
            continue
        own_all.append(rgb)
        if not (max(rgb) <= 44 and (max(rgb) - min(rgb)) <= 10):
            own_samples.append(rgb)

    ring_samples: list[tuple[tuple[int, int, int], int]] = []
    ring_all: list[tuple[int, int, int]] = []
    for ring_mult in (0.85, 1.25, 1.75):
        rad = ring_mult * tile_px
        n_ang = 16
        for k in range(n_ang):
            ang = 2.0 * pi * k / n_ang
            sx = int(cx + cos(ang) * rad)
            sy = int(cy + sin(ang) * rad)
            if not is_safe_game_point(sx, sy, w, h, tile_px, for_walk=False):
                continue
            rgb = _ok_pixel(sx, sy)
            if rgb is None:
                continue
            ring_all.append(rgb)
            if not (max(rgb) <= 44 and (max(rgb) - min(rgb)) <= 10):
                quad = (1 if sx >= cx else 0) + (2 if sy >= cy else 0)
                ring_samples.append((rgb, quad))

    c1_info, own_rest = _medoid_cluster(own_samples, tol=18)
    use_own = False
    if c1_info is not None and c1_info[1] >= 6:
        c1 = c1_info[0]
        if len(ring_samples) < 6:
            use_own = True
        else:
            ring_c1 = sum(
                1
                for p, _ in ring_samples
                if abs(p[0] - c1[0]) + abs(p[1] - c1[1]) + abs(p[2] - c1[2]) <= 22
            )
            use_own = ring_c1 >= 3

    if use_own and c1_info is not None:
        palette = [c1_info[0]]
        c2_info, _ = _medoid_cluster(own_rest, tol=18)
        if c2_info is not None and c2_info[1] >= 4 and c2_info[1] >= 0.18 * len(own_samples):
            c2 = c2_info[0]
            ring_c2 = sum(
                1
                for p, _ in ring_samples
                if abs(p[0] - c2[0]) + abs(p[1] - c2[1]) + abs(p[2] - c2[2]) <= 20
            )
            if ring_samples and (ring_c2 / len(ring_samples)) >= 0.15:
                palette.append(c2)
        return tuple(palette)

    ring_rgbs = [p for p, _ in ring_samples]
    r1_info, ring_rest = _medoid_cluster(ring_rgbs, tol=18)
    if r1_info is None:
        r1_info, _ = _medoid_cluster(own_all, tol=18)
    if r1_info is None:
        r1_info, _ = _medoid_cluster(ring_all, tol=18)
    if r1_info is None:
        return ()
    palette = [r1_info[0]]
    r2_info, _ = _medoid_cluster(ring_rest, tol=18)
    if r2_info is not None and r2_info[1] >= 6 and r2_info[1] >= 0.22 * len(ring_samples):
        r2 = r2_info[0]
        quads = {
            q
            for p, q in ring_samples
            if abs(p[0] - r2[0]) + abs(p[1] - r2[1]) + abs(p[2] - r2[2]) <= 20
        }
        if len(quads) >= 3:
            palette.append(r2)
    return tuple(palette)


def _sample_local_floor_near(
    px,
    w: int,
    h: int,
    cx_p: float,
    cy_p: float,
    tile_px: float,
    enemies: list[Enemy] | tuple[Enemy, ...] = (),
) -> tuple[int, int, int] | None:
    samples: list[tuple[int, int, int]] = []
    mob_r = tile_px * 0.52
    name_pad = int(tile_px * 0.28)
    for rad_m in (0.72, 1.05):
        rad = rad_m * tile_px
        for k in range(12):
            ang = 2.0 * pi * k / 12.0
            sx = int(cx_p + cos(ang) * rad)
            sy = int(cy_p + sin(ang) * rad)
            if not (0 <= sx < w and 0 <= sy < h) or _is_hud_point(sx, sy, w, h):
                continue
            if enemies and any(
                hypot(sx - e.x, sy - e.y) < mob_r
                or (
                    e.bar_bbox[0] - 4 <= sx <= e.bar_bbox[2] + 4
                    and e.bar_bbox[1] - name_pad <= sy <= e.bar_bbox[3] + 4
                )
                for e in enemies
            ):
                continue
            r, g, b = px[sx, sy]
            mx, mn = max(r, g, b), min(r, g, b)
            if mx < 24 or mx > 185 or (mx <= 44 and (mx - mn) <= 10):
                continue
            samples.append((r, g, b))
    return _medoid_rgb(samples)


def _is_blue_spell_patch(
    px, w: int, h: int, wx: int, wy: int, tile_px: float
) -> bool:
    """Detect passable white-core cyan/blue monster energy blasts (e.g., Djinn/Dead Eyes)."""
    step = max(3, int(round(tile_px * 0.11)))
    offs = (-2 * step, -step, 0, step, 2 * step)
    white_core = 0
    vivid_blue = 0
    for ox in offs:
        sx = min(w - 1, max(0, wx + ox))
        for oy in offs:
            sy = min(h - 1, max(0, wy + oy))
            r, g, b = px[sx, sy]
            if r >= 230 and g >= 230 and b >= 230:
                white_core += 1
                if white_core >= 2 and vivid_blue >= 4:
                    return True
            elif b >= 185 and r <= 85 and (b - r) >= 115:
                vivid_blue += 1
                if white_core >= 2 and vivid_blue >= 4:
                    return True
    return False


def _is_obstacle_patch(
    px,
    w: int,
    h: int,
    wx: int,
    wy: int,
    tile_px: float,
    floor_palette: tuple[tuple[int, int, int], ...],
    *,
    for_walk: bool = False,
    alt_floor_rgb: tuple[int, int, int] | None = None,
) -> bool:
    if _is_blue_spell_patch(px, w, h, wx, wy, tile_px):
        return False
    step = max(3, int(round(tile_px * 0.085)))
    offs = (-2 * step, -step, 0, step, 2 * step)
    allowed = floor_palette + ((alt_floor_rgb,) if alt_floor_rgb is not None else ())
    has_floor = bool(allowed)
    floor_is_dark_neutral = any(max(c) <= 46 and (max(c) - min(c)) <= 12 for c in allowed)

    bright_sum = 0
    pit_cnt = 0
    non_grout_cnt = 0
    match_cnt = 0
    count = 0
    l1_tol = 21 if for_walk else 24
    ch_tol = 13 if for_walk else 15

    for ox in offs:
        sx = min(w - 1, max(0, wx + ox))
        for oy in offs:
            sy = min(h - 1, max(0, wy + oy))
            r, g, b = px[sx, sy]
            mx = max(r, g, b)
            mn = min(r, g, b)
            sat = mx - mn
            bright_sum += mx
            count += 1
            if mx < 24:
                pit_cnt += 1
            if not floor_is_dark_neutral and 24 <= mx <= 44 and sat <= 10:
                continue
            non_grout_cnt += 1
            if has_floor:
                for fr, fg, fb in allowed:
                    dr = abs(r - fr)
                    dg = abs(g - fg)
                    db = abs(b - fb)
                    if (dr + dg + db) <= l1_tol and max(dr, dg, db) <= ch_tol:
                        match_cnt += 1
                        break

    if (bright_sum / count) < 22:
        return True
    if non_grout_cnt < 6:
        return (pit_cnt / count) >= 0.40
    if has_floor and (match_cnt / non_grout_cnt) < (0.56 if for_walk else 0.46):
        if pit_cnt == 0:
            r_ring = max(4, int(round(tile_px * 0.34)))
            h_ring = r_ring // 2
            ring_offs = (
                (-r_ring, -r_ring), (-h_ring, -r_ring), (0, -r_ring), (h_ring, -r_ring), (r_ring, -r_ring),
                (-r_ring, r_ring), (-h_ring, r_ring), (0, r_ring), (h_ring, r_ring), (r_ring, r_ring),
                (-r_ring, -h_ring), (-r_ring, 0), (-r_ring, h_ring),
                (r_ring, -h_ring), (r_ring, 0), (r_ring, h_ring),
            )
            ring_pits = 0
            ring_ng = 0
            ring_matches = 0
            for ox, oy in ring_offs:
                sx = min(w - 1, max(0, wx + ox))
                sy = min(h - 1, max(0, wy + oy))
                r, g, b = px[sx, sy]
                mx = max(r, g, b)
                mn = min(r, g, b)
                sat = mx - mn
                if mx < 24:
                    ring_pits += 1
                    break
                if not floor_is_dark_neutral and 24 <= mx <= 44 and sat <= 10:
                    continue
                ring_ng += 1
                for fr, fg, fb in allowed:
                    dr = abs(r - fr)
                    dg = abs(g - fg)
                    db = abs(b - fb)
                    if (dr + dg + db) <= l1_tol and max(dr, dg, db) <= ch_tol:
                        ring_matches += 1
                        break
            if ring_pits == 0 and ring_ng >= 10 and (ring_matches / ring_ng) >= 0.85:
                return False
        return True
    return False


def _is_ray_blocked(
    px,
    w: int,
    h: int,
    cx: float,
    cy: float,
    ex: float,
    ey: float,
    tile_px: float,
    floor_palette: tuple[tuple[int, int, int], ...],
    enemies: list[Enemy],
    tile_grid=None,
) -> bool:
    """Raycast direto personagem -> mob para detectar qualquer tile diferente do chao."""
    vx, vy = ex - cx, ey - cy
    dist = hypot(vx, vy)
    if dist <= tile_px * 1.75:
        return False
    start_d = tile_px * 0.85
    end_d = dist - tile_px * 0.72
    if end_d <= start_d:
        return False

    alt_floor = _sample_local_floor_near(px, w, h, ex, ey, tile_px, enemies)
    if alt_floor is not None and max(alt_floor) > 135:
        alt_floor = None
    ux, uy = vx / dist, vy / dist
    steps = max(2, int((end_d - start_d) / max(1.0, tile_px * 0.34)) + 1)
    name_pad = int(tile_px * 0.30)

    for k in range(steps + 1):
        d = start_d + (end_d - start_d) * (k / steps)
        sx_c = min(w - 1, max(0, int(cx + ux * d)))
        sy_c = min(h - 1, max(0, int(cy + uy * d)))
        if any(
            hypot(sx_c - e2.x, sy_c - e2.y) < tile_px * 0.65
            or (
                e2.bar_bbox[0] - 6 <= sx_c <= e2.bar_bbox[2] + 6
                and e2.bar_bbox[1] - name_pad <= sy_c <= e2.bar_bbox[3] + 6
            )
            for e2 in enemies
        ):
            continue

        ov = _tile_obstacle_override(tile_grid, sx_c, sy_c, for_walk=False)
        if ov is True:
            return True
        if ov is False:
            continue

        if _is_obstacle_patch(
            px, w, h, sx_c, sy_c, tile_px, floor_palette,
            for_walk=False, alt_floor_rgb=alt_floor,
        ):
            return True

    return False


def _find_walk_points(
    px,
    w: int,
    h: int,
    tile_px: float,
    floor_palette: tuple[tuple[int, int, int], ...] | None = None,
    enemies: list[Enemy] | tuple[Enemy, ...] = (),
    player_points: tuple[tuple[int, int], ...] = (),
    tile_grid=None,
) -> tuple[tuple[tuple[int, int, int], ...], tuple[tuple[int, int], ...]]:
    """Classifica chao caminavel vs bloqueado pela paleta de cor do chao sob o personagem."""
    cx, cy = w / 2.0, h / 2.0
    if floor_palette is None:
        floor_palette = _sample_floor_palette(
            px, w, h, tile_px, enemies=enemies, player_points=player_points
        )

    out: list[tuple[int, int, int]] = []
    blocked: list[tuple[int, int]] = []
    mob_rad = tile_px * 0.65
    name_pad = int(tile_px * 0.35)
    name_xpad = int(tile_px * 0.35)

    def _is_entity_or_name(x: int, y: int) -> bool:
        if abs(x - cx) < tile_px * 0.75 and (cy - tile_px * 0.85) <= y <= (cy - tile_px * 0.45):
            return True
        if enemies and any(
            hypot(x - e.x, y - e.y) < mob_rad
            or (
                e.bar_bbox[0] - name_xpad <= x <= e.bar_bbox[2] + name_xpad
                and e.bar_bbox[1] - name_pad <= y <= e.bar_bbox[3] + 6
            )
            for e in enemies
        ):
            return True
        if player_points and any(
            hypot(x - px_p, y - py_p) < mob_rad for px_p, py_p in player_points
        ):
            return True
        return False

    for dir_idx, (dx, dy) in enumerate(_COMPASS_DIRS):
        chosen_pts: list[tuple[int, int]] = []
        hit_obstacle = False
        for dist_mult in (1.05, 1.45, 1.85, 2.25, 2.65, 3.05, 3.50, 3.95, 4.45, 5.00, 5.55, 6.00):
            wx = int(cx + dx * dist_mult * tile_px)
            wy = int(cy + dy * dist_mult * tile_px)
            if dist_mult < 1.5:
                if not (0 <= wx < w and 0 <= wy < h):
                    break
            elif not is_safe_game_point(wx, wy, w, h, tile_px, for_walk=True):
                break
            if _is_entity_or_name(wx, wy):
                continue
            ov = _tile_obstacle_override(tile_grid, wx, wy, for_walk=True)
            is_obs = (
                ov
                if ov is not None
                else _is_obstacle_patch(px, w, h, wx, wy, tile_px, floor_palette, for_walk=True)
            )
            if is_obs:
                blocked.append((wx, wy))
                hit_obstacle = True
                break

            if dist_mult >= 1.5:
                chosen_pts.append((wx, wy))
        if chosen_pts and tile_grid is not None and tile_grid.stair_points:
            stair_rad = tile_px * 0.72
            chosen_pts = [
                pt
                for pt in chosen_pts
                if not any(hypot(pt[0] - sx, pt[1] - sy) < stair_rad for sx, sy in tile_grid.stair_points)
            ]
        if chosen_pts:
            # Recua 1 passo quando o raio bate em obstaculo logo apos o ultimo ponto livre (evita quina/parede)
            chosen = chosen_pts[-2] if (hit_obstacle and len(chosen_pts) >= 2) else chosen_pts[-1]
            out.append((dir_idx, chosen[0], chosen[1]))

    grid_blocked: list[tuple[int, int]] = []
    min_dup_r = tile_px * 0.55
    if tile_grid is not None and tile_grid.stair_points:
        for sx, sy in tile_grid.stair_points:
            if 0 <= sx < w and 0 <= sy < h and not any(
                hypot(sx - bx, sy - by) < min_dup_r for bx, by in blocked
            ):
                blocked.append((sx, sy))
    for gx in range(-6, 7):
        for gy in range(-4, 5):
            if gx == 0 and gy == 0:
                continue
            tx = int(round(cx + gx * tile_px))
            ty = int(round(cy + gy * tile_px))
            if not is_safe_game_point(tx, ty, w, h, tile_px, for_walk=True):
                continue
            if _is_entity_or_name(tx, ty):
                continue
            if any(hypot(tx - bx, ty - by) < min_dup_r for bx, by in blocked):
                continue
            ov = _tile_obstacle_override(tile_grid, tx, ty, for_walk=True)
            is_obs = (
                ov
                if ov is not None
                else _is_obstacle_patch(px, w, h, tx, ty, tile_px, floor_palette, for_walk=True)
            )
            if is_obs:
                grid_blocked.append((tx, ty))
    grid_blocked.sort(key=lambda pt: hypot(pt[0] - cx, pt[1] - cy))
    blocked.extend(grid_blocked)

    return tuple(out), tuple(blocked[:96])


def _find_loot_button(
    px,
    w: int,
    h: int,
    tile_px: float,
    enemies: list[Enemy] | tuple[Enemy, ...] = (),
) -> tuple[int, int] | None:
    """Detecta o botao laranja de mao no HUD direito quando ha loot proximo."""
    x0 = max(0, int(w - tile_px * 1.25))
    x1 = w - 1
    y0 = max(0, int(h * 0.13))
    y1 = min(h - 1, int(h * 0.48))
    if x1 <= x0 or y1 <= y0:
        return None

    step = max(2, int(tile_px * 0.035))
    gap = max(6, int(tile_px * 0.15))

    # Clusters: [min_x, min_y, max_x, max_y, count]
    clusters: list[list[int]] = []
    for y in range(y0, y1 + 1, step):
        for x in range(x0, x1 + 1, step):
            r, g, b = px[x, y]
            if not (r >= 200 and 110 <= g <= 190 and b <= 95 and (r - g) >= 55 and (g - b) >= 45):
                continue
            matched = False
            for cl in clusters:
                if cl[0] - gap <= x <= cl[2] + gap and cl[1] - gap <= y <= cl[3] + gap:
                    if x < cl[0]:
                        cl[0] = x
                    if y < cl[1]:
                        cl[1] = y
                    if x > cl[2]:
                        cl[2] = x
                    if y > cl[3]:
                        cl[3] = y
                    cl[4] += 1
                    matched = True
                    break
            if not matched:
                clusters.append([x, y, x, y, 1])

    min_cnt = max(8, int(0.12 * (tile_px / step) ** 2))
    pad = max(4, int(tile_px * 0.08))
    best_cnt = 0
    best_center: tuple[int, int] | None = None

    for bx1, by1, bx2, by2, cnt in clusters:
        bw = bx2 - bx1 + 1
        bh = by2 - by1 + 1
        if not (tile_px * 0.30 <= bw <= tile_px * 1.15):
            continue
        if not (tile_px * 0.45 <= bh <= tile_px * 1.70):
            continue
        if bh < bw * 0.9:
            continue
        if cnt < min_cnt:
            continue

        mx = (bx1 + bx2) // 2
        my = (by1 + by2) // 2
        if mx < w - tile_px * 0.95:
            continue
        if enemies and any(
            abs(mx - e.x) < tile_px * 0.65
            and (e.bar_bbox[1] - tile_px * 0.25) <= my <= (e.y + tile_px * 0.55)
            for e in enemies
        ):
            continue
        check_pts = (
            (max(0, bx1 - pad), my),
            (min(w - 1, bx2 + pad), my),
            (mx, max(0, by1 - pad)),
            (mx, min(h - 1, by2 + pad)),
        )
        dark_hits = 0
        for cx_pt, cy_pt in check_pts:
            dr, dg, db = px[cx_pt, cy_pt]
            if dr < 68 and dg < 68 and db < 68 and db <= dr + 20:
                dark_hits += 1
        if dark_hits < 3:
            continue

        if cnt > best_cnt:
            best_cnt = cnt
            best_center = (mx, my)

    return best_center


def _find_reconnect_button(arr: np.ndarray, w: int, h: int) -> tuple[int, int] | None:
    """Detecta a tela preta 'Disconnected' com botoes 'Reconnect' e 'Change character' e retorna o centro de Reconnect."""
    sub = arr[::4, ::4]
    mx = sub.max(axis=2)
    mn = sub.min(axis=2)
    if float((mx < 20).mean()) < 0.82 or float(((mx.astype(np.int16) - mn.astype(np.int16)) > 45).mean()) >= 0.015:
        return None

    title = arr[int(h * 0.14) : int(h * 0.36), int(w * 0.25) : int(w * 0.75)]
    if title.size == 0:
        return None
    title_white = (title[:, :, 0] > 190) & (title[:, :, 1] > 190) & (title[:, :, 2] > 190)
    if float(title_white.mean()) < 0.015:
        return None

    y0, y1 = int(h * 0.50), int(h * 0.84)
    min_bw = max(30, int(w * 0.18))
    min_bh = max(14, int(h * 0.05))
    max_bh = max(min_bh + 4, int(h * 0.22))

    def _white_box(x_start: int, x_end: int) -> tuple[int, int, int, int] | None:
        area = arr[y0:y1, x_start:x_end]
        if area.size == 0:
            return None
        wm = (area[:, :, 0] > 190) & (area[:, :, 1] > 190) & (area[:, :, 2] > 190)
        border_rows = np.nonzero(wm.sum(axis=1) >= min_bw)[0]
        if len(border_rows) < 2:
            return None
        ry1, ry2 = int(border_rows[0]), int(border_rows[-1])
        bh = ry2 - ry1 + 1
        if not (min_bh <= bh <= max_bh):
            return None
        # Longest contiguous white horizontal run on the top border (ignores left keybind numbers).
        xs = np.nonzero(wm[ry1])[0]
        if len(xs) < min_bw:
            return None
        splits = np.where(np.diff(xs) > 3)[0] + 1
        runs = np.split(xs, splits)
        best = max(runs, key=lambda r: int(r[-1] - r[0] + 1))
        bx1, bx2 = int(best[0]), int(best[-1])
        if (bx2 - bx1 + 1) < min_bw:
            return None
        pad_y = max(3, bh // 6)
        pad_x = max(4, (bx2 - bx1) // 16)
        inner = wm[ry1 + pad_y : ry2 - pad_y + 1, bx1 + pad_x : bx2 - pad_x + 1]
        if inner.size == 0 or int(inner.sum()) < 20:
            return None
        return (x_start + bx1, y0 + ry1, x_start + bx2, y0 + ry2)

    left_box = _white_box(int(w * 0.05), int(w * 0.50))
    right_box = _white_box(int(w * 0.50), int(w * 0.95))
    if left_box is None or right_box is None:
        return None
    y_tol = max(6, int(h * 0.02))
    if abs(left_box[1] - right_box[1]) > y_tol or abs(left_box[3] - right_box[3]) > y_tol:
        return None
    return ((left_box[0] + left_box[2]) // 2, (left_box[1] + left_box[3]) // 2)


def _find_back_button(
    arr: np.ndarray, w: int, h: int, tile_px: float
) -> tuple[tuple[int, int] | None, bool]:
    """Detecta a tela escurecida 'Character disconnected or is far away' ou o menu de player e retorna (seta_voltar, player_menu_open)."""
    x0 = max(0, w - int(round(tile_px * 1.60)))
    y1 = min(h, int(round(tile_px * 1.25)))
    roi = arr[0:y1, x0:w]
    primary_ok = roi.size > 0
    btn_xy: tuple[int, int] | None = None
    if primary_ok:
        mx = roi.max(axis=2).astype(np.int16)
        mn = roi.min(axis=2).astype(np.int16)
        luma = (roi[:, :, 0].astype(np.int16) + roi[:, :, 1].astype(np.int16) + roi[:, :, 2].astype(np.int16)) // 3
        mask = (luma >= 135) & ((mx - mn) <= 28)
        min_run = max(2, int(tile_px * 0.04))
        xs = np.nonzero(mask.sum(axis=0) >= min_run)[0]
        ys = np.nonzero(mask.sum(axis=1) >= min_run)[0]
        if len(xs) == 0 or len(ys) == 0:
            primary_ok = False
        else:
            bx1, bx2 = int(xs[0]), int(xs[-1])
            by1, by2 = int(ys[0]), int(ys[-1])
            bw, bh = bx2 - bx1 + 1, by2 - by1 + 1
            sub_mask = mask[by1:by2 + 1, bx1:bx2 + 1]
            non_arrow = ~mask
            if (
                not (tile_px * 0.40 <= bw <= tile_px * 1.40 and tile_px * 0.30 <= bh <= tile_px * 1.15)
                or not (0.20 <= float(sub_mask.mean()) <= 0.78)
                or int(np.percentile(luma[by1:by2 + 1, bx1:bx2 + 1][sub_mask], 75)) < 175
                or not non_arrow.any()
                or float(luma[non_arrow].mean()) >= 95.0
            ):
                primary_ok = False
            else:
                lx0 = max(0, w - int(round(tile_px * 3.8)))
                if x0 > lx0:
                    left = arr[0:min(h, int(round(tile_px * 1.10))), lx0:x0]
                    lmx = left.max(axis=2).astype(np.int16)
                    lmn = left.min(axis=2).astype(np.int16)
                    lluma = (left[:, :, 0].astype(np.int16) + left[:, :, 1].astype(np.int16) + left[:, :, 2].astype(np.int16)) // 3
                    if float(((lluma >= 150) & ((lmx - lmn) <= 28)).mean()) >= 0.015:
                        primary_ok = False
                if primary_ok:
                    btn_xy = (x0 + (bx1 + bx2) // 2, (by1 + by2) // 2)

    if primary_ok and btn_xy is not None:
        bx0 = max(0, int(w / 2.0 + 0.30 * tile_px))
        bx_end = min(w, int(w / 2.0 + 7.0 * tile_px))
        btns = arr[int(h * 0.25) : int(h * 0.78) : 2, bx0:bx_end:2].astype(np.int16)
        if btns.size > 0:
            br, bg, bb = btns[:, :, 0], btns[:, :, 1], btns[:, :, 2]
            pink = float(((br >= 180) & (bb >= 180) & (bg >= 75) & (bg <= 170) & ((br - bg) >= 40) & ((bb - bg) >= 40)).mean())
            green_b = float(((bg >= 145) & (br <= 55) & (bb <= 95) & ((bg - br) >= 100) & ((bg - bb) >= 65)).mean())
            cyan_b = float(((bb >= 190) & (bg >= 140) & (br <= 105) & ((bb - br) >= 100)).mean())
            yellow_b = float(((br >= 190) & (bg >= 190) & (bb <= 80) & ((br - bb) >= 120)).mean())
            if green_b >= 0.06 and (int(pink >= 0.018) + int(cyan_b >= 0.018) + int(yellow_b >= 0.025)) >= 2:
                return btn_xy, True

        mx0, mx1 = int(w * 0.08), int(w * 0.92)
        my0, my1 = int(h * 0.40), int(h * 0.60)
        step = 2 if h >= 500 else 1
        mid = arr[my0:my1:step, mx0:mx1:step]
        if mid.size > 0:
            mmx = mid.max(axis=2).astype(np.int16)
            mmn = mid.min(axis=2).astype(np.int16)
            white = (mmn >= 200) & ((mmx - mmn) <= 28)
            min_span = int(w * 0.22)
            text_rows = 0
            for ri in np.nonzero(white.sum(axis=1) >= 8)[0].tolist():
                row = white[ri]
                nz = np.nonzero(row)[0]
                span_cols = int(nz[-1] - nz[0]) + 1
                span_px = (span_cols - 1) * step
                if span_px < min_span:
                    continue
                rfill = float(nz.size) / float(span_cols)
                if not (0.12 <= rfill <= 0.78):
                    continue
                runs = int(np.count_nonzero(row[1:] & ~row[:-1])) + int(row[0])
                if runs < 8:
                    continue
                center_x = mx0 + ((int(nz[0]) + int(nz[-1])) / 2.0) * step
                if abs(center_x - w / 2.0) > w * 0.14:
                    continue
                text_rows += 1
                if text_rows >= 2:
                    return btn_xy, False
        # Fallback para modais curtos (ex.: "New Title") com botao "Close" branco no canto inferior direito
        cx0, cx1 = int(w * 0.78), int(w * 0.96)
        cy0, cy1 = int(h * 0.70), int(h * 0.86)
        c_roi = arr[cy0:cy1, cx0:cx1]
        if c_roi.size > 0:
            cmn = c_roi.min(axis=2).astype(np.int16)
            cmx = c_roi.max(axis=2).astype(np.int16)
            c_white = (cmn >= 200) & ((cmx - cmn) <= 28)
            c_rows = np.nonzero(c_white.sum(axis=1) >= int(w * 0.08))[0]
            if c_rows.size >= 2 and (int(c_rows[-1]) - int(c_rows[0])) >= int(h * 0.04):
                return btn_xy, False

    # Detector secundario com ROI apertada e teto de luminancia p/ overlays (Minimap, Settings/Stats, Session, Chat, Item Use/Drop)
    tx0 = max(0, w - int(round(tile_px * 1.18)))
    ty1 = min(h, int(round(tile_px * 1.05)))
    troi = arr[0:ty1, tx0:w]
    if troi.size > 0:
        tmx = troi.max(axis=2).astype(np.int16)
        tmn = troi.min(axis=2).astype(np.int16)
        tluma = (troi[:, :, 0].astype(np.int16) + troi[:, :, 1].astype(np.int16) + troi[:, :, 2].astype(np.int16)) // 3
        tmask = (tluma >= 135) & (tluma <= 236) & ((tmx - tmn) <= 28)
        tmin_run = max(2, int(tile_px * 0.04))
        txs = np.nonzero(tmask.sum(axis=0) >= tmin_run)[0]
        tys = np.nonzero(tmask.sum(axis=1) >= tmin_run)[0]
        if len(txs) > 0 and len(tys) > 0:
            tbx1, tbx2 = int(txs[0]), int(txs[-1])
            tby1, tby2 = int(tys[0]), int(tys[-1])
            tbw, tbh = tbx2 - tbx1 + 1, tby2 - tby1 + 1
            tsub = tmask[tby1 : tby2 + 1, tbx1 : tbx2 + 1]
            tnon = ~tmask & (tmx < 240)
            if (
                tile_px * 0.45 <= tbw <= tile_px * 1.05
                and tile_px * 0.35 <= tbh <= tile_px * 0.92
                and 0.20 <= float(tsub.mean()) <= 0.68
                and int(np.percentile(tluma[tby1 : tby2 + 1, tbx1 : tbx2 + 1][tsub], 75)) >= 170
                and tnon.any()
                and float(tluma[tnon].mean()) < 110.0
            ):
                tight_btn_xy = (tx0 + (tbx1 + tbx2) // 2, (tby1 + tby2) // 2)
                topb = arr[0 : int(h * 0.24) : 2, int(w * 0.05) : int(w * 0.90) : 2]
                if topb.size > 0:
                    top_white_frac = float(((topb[:, :, 0] >= 235) & (topb[:, :, 1] >= 235) & (topb[:, :, 2] >= 235)).mean())
                    if top_white_frac >= 0.05:
                        if top_white_frac >= 0.07:
                            return tight_btn_xy, False
                        pf = arr[int(h * 0.12) : int(h * 0.90) : 2, int(w * 0.10) : int(w * 0.90) : 2]
                        if pf.size > 0:
                            pf_white = float(((pf[:, :, 0] >= 235) & (pf[:, :, 1] >= 235) & (pf[:, :, 2] >= 235)).mean())
                            pf_dark = float((pf.max(axis=2) < 25).mean())
                            if pf_white >= 0.05 and pf_dark >= 0.12:
                                return tight_btn_xy, False
                use_r = arr[int(h * 0.62) : int(h * 0.80) : 2, int(w * 0.25) : int(w * 0.48) : 2].astype(np.int16)
                drp_r = arr[int(h * 0.62) : int(h * 0.80) : 2, int(w * 0.51) : int(w * 0.75) : 2].astype(np.int16)
                if use_r.size > 0 and drp_r.size > 0:
                    use_g = float(((use_r[:, :, 1] >= 140) & (use_r[:, :, 0] <= 70) & (use_r[:, :, 2] <= 90) & ((use_r[:, :, 1] - use_r[:, :, 0]) >= 90)).mean())
                    drp_red = float(((drp_r[:, :, 0] >= 170) & (drp_r[:, :, 1] <= 105) & (drp_r[:, :, 2] <= 95) & ((drp_r[:, :, 0] - drp_r[:, :, 1]) >= 80)).mean())
                    if use_g >= 0.15 and drp_red >= 0.15:
                        return tight_btn_xy, False
    return None, False


def _detect_death_screen(arr: np.ndarray, w: int, h: int) -> bool:
    """Detecta a tela 'You are dead' com botao verde 'Respawn' centralizado."""
    rsp_r = arr[int(h * 0.58) : int(h * 0.75) : 2, int(w * 0.38) : int(w * 0.62) : 2].astype(np.int16)
    ttl_r = arr[int(h * 0.25) : int(h * 0.44) : 2, int(w * 0.28) : int(w * 0.72) : 2]
    rgt_r = arr[int(h * 0.58) : int(h * 0.75) : 2, int(w * 0.55) : int(w * 0.78) : 2].astype(np.int16)
    if rsp_r.size == 0 or ttl_r.size == 0 or rgt_r.size == 0:
        return False
    rsp_g = float(((rsp_r[:, :, 1] >= 140) & (rsp_r[:, :, 0] <= 70) & (rsp_r[:, :, 2] <= 90) & ((rsp_r[:, :, 1] - rsp_r[:, :, 0]) >= 90)).mean())
    if rsp_g < 0.18:
        return False
    ttl_w = float(((ttl_r[:, :, 0] >= 210) & (ttl_r[:, :, 1] >= 210) & (ttl_r[:, :, 2] >= 210)).mean())
    if ttl_w < 0.04:
        return False
    drp_red = float(((rgt_r[:, :, 0] >= 170) & (rgt_r[:, :, 1] <= 105) & (rgt_r[:, :, 2] <= 95) & ((rgt_r[:, :, 0] - rgt_r[:, :, 1]) >= 80)).mean())
    return drp_red < 0.08


def _detect_exhausted_banner(arr: np.ndarray, w: int, h: int) -> bool:
    """Detecta 'This monster is exhausted...': texto vermelho (255,61,61) centralizado em ~0.71h, sem fundo."""
    # Calibrado em print real 1024x576: texto em y 400-418 (0.695-0.725h), x 226-797 (centralizado).
    x_min, x_max = int(w * 0.10), int(w * 0.90)
    y_min, y_max = int(h * 0.60), int(h * 0.82)
    bucket_w = max(8, int(w * 0.02))
    min_span = int(w * 0.35)

    # Por linha: o banner e uma unica linha larga de letras (255,61,61) com lacunas entre si;
    # tapetes/pisos vermelhos (r~207 ou preenchimento solido) e dano/caixa de alvo nao passam.
    sub = arr[y_min:y_max:2, x_min:x_max:2]
    if sub.size == 0 or not (sub[:, :, 0] >= 235).any():
        return False
    r = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    b = sub[:, :, 2].astype(np.int16)
    hit = (r >= 235) & ((r - np.maximum(g, b)) >= 160) & (np.abs(g - b) < 30)
    for ri in np.nonzero(hit.sum(axis=1) >= 10)[0].tolist():
        row = hit[ri]
        nz = np.nonzero(row)[0]
        span_cols = int(nz[-1] - nz[0]) + 1
        if (span_cols - 1) * 2 < min_span:
            continue
        if nz.size > span_cols * 0.65:
            continue
        runs = int(np.count_nonzero(row[1:] & ~row[:-1])) + int(row[0])
        if runs < 8:
            continue
        xs = x_min + nz * 2
        if len({int((x - x_min) // bucket_w) for x in xs.tolist()}) >= 10:
            return True
    return False


def _compute_terrain_sig(px, w: int, h: int, tile_px: float) -> tuple[int, ...]:
    sig: list[int] = []
    for j in range(10):
        gy = min(h - 2, max(0, int(h * (0.17 + 0.57 * (j + 0.5) / 10.0))))
        for i in range(16):
            gx = min(w - 2, max(0, int(w * (0.17 + 0.68 * (i + 0.5) / 16.0))))
            if is_player_deadzone(gx, gy, w, h, tile_px * 1.15):
                sig.append(-1)
                continue
            luma_sum = 0
            for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                r, g, b = px[gx + dx, gy + dy]
                luma_sum += (r + g + b) // 3
            sig.append(luma_sum // 4)
    # Dense sub-tile edge strips detect camera motion on uniform tiled dungeon floors.
    d = max(2, int(tile_px * 0.04))
    for ry in (0.27, 0.66):
        y = min(h - 1, max(0, int(h * ry)))
        for i in range(48):
            x = min(w - 1 - d, max(d, int(w * (0.16 + 0.68 * (i + 0.5) / 48.0))))
            vals = [
                (px[x + ox, y][0] + px[x + ox, y][1] + px[x + ox, y][2]) // 3
                for ox in (-d, 0, d)
            ]
            sig.append(max(0, min(vals) * 2 - max(vals)))
    for rx in (0.27, 0.73):
        x = min(w - 1, max(0, int(w * rx)))
        for j in range(36):
            y = min(h - 1 - d, max(d, int(h * (0.16 + 0.58 * (j + 0.5) / 36.0))))
            vals = [
                (px[x, y + oy][0] + px[x, y + oy][1] + px[x, y + oy][2]) // 3
                for oy in (-d, 0, d)
            ]
            sig.append(max(0, min(vals) * 2 - max(vals)))
    return tuple(sig)


def _sample_weapon_hud_sigs(
    arr: np.ndarray,
    w: int,
    h: int,
    tile_px: float,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Amostra grade 6x6 RGB do slot melee e da celula a esquerda (apenas por posicao, sem heuristica de cor)."""
    c0 = w - 0.54 * tile_px
    cy = h - 2.72 * tile_px
    c1 = c0 - 1.03 * tile_px
    r = 0.34 * tile_px
    if c1 - r < 0 or c0 + r >= w or cy - r < 0 or cy + r >= h:
        return (), ()

    def _sig(cx: float) -> tuple[int, ...]:
        xs = np.linspace(cx - r, cx + r, 6).round().astype(int)
        ys = np.linspace(cy - r, cy + r, 6).round().astype(int)
        return tuple(int(v) for v in arr[np.ix_(ys, xs)].reshape(-1))

    return _sig(c0), _sig(c1)


def _detect_training_sword_patch(
    arr: np.ndarray,
    cx: float,
    cy: float,
    tile_px: float,
) -> bool | None:
    """Detecta exclusivamente o icone da espada de treino (lamina cinza fina + guarda bronze/dourada + cabo marrom em slot escuro).

    Retorna None quando a area nao parece um slot de arma do HUD (ex.: chao vazio ou frame de teste sintetico).
    """
    h, w = arr.shape[:2]
    r = int(round(0.42 * tile_px))
    x0, x1 = int(round(cx - r)), int(round(cx + r)) + 1
    y0, y1 = int(round(cy - r)), int(round(cy + r)) + 1
    if r < 4 or x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    patch = arr[y0:y1, x0:x1].astype(np.int16)
    if patch.size == 0:
        return None
    rr, gg, bb = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    mx = np.maximum(np.maximum(rr, gg), bb)
    mn = np.minimum(np.minimum(rr, gg), bb)
    sat = mx - mn
    luma = (rr + gg + bb) // 3
    dark_frac = float((mx <= 45).mean())
    weapon_frac = float(((luma >= 70) | (sat >= 55)).mean())
    if dark_frac < 0.25 or weapon_frac < 0.06:
        return None
    brown_grip = (
        (rr >= 80) & (rr <= 135)
        & (gg >= 48) & (gg <= 95)
        & (bb >= 20) & (bb <= 68)
        & ((rr - gg) >= 18) & ((gg - bb) >= 12)
    )
    brass_guard = (
        (rr >= 115) & (rr <= 205)
        & (gg >= 90) & (gg <= 170)
        & (bb <= 25)
        & ((rr - gg) >= 10) & ((rr - gg) <= 50)
    )
    silver_blade = (luma >= 95) & (luma <= 220) & (sat <= 24)
    lime_hilt = (gg >= 140) & ((gg - rr) >= 12) & (bb <= 75)
    return bool(
        float(brown_grip.mean()) >= 0.012
        and float(brass_guard.mean()) >= 0.012
        and 0.045 <= float(silver_blade.mean()) <= 0.16
        and float(lime_hilt.mean()) < 0.015
    )


def _detect_training_sword_hud(
    arr: np.ndarray,
    w: int,
    h: int,
    tile_px: float,
) -> tuple[bool | None, tuple[int, int] | None]:
    """Verifica se a espada de treino esta equipada no slot melee e localiza-a no popup a esquerda se aberto."""
    c0 = w - 0.54 * tile_px
    cy = h - 2.72 * tile_px
    equipped = _detect_training_sword_patch(arr, c0, cy, tile_px)
    popup_pos: tuple[int, int] | None = None
    if equipped is not True:
        r = 0.42 * tile_px
        for k in (1, 2, 3, 4):
            ck = c0 - k * 1.03 * tile_px
            if ck - r < 0:
                break
            if _detect_training_sword_patch(arr, ck, cy, tile_px) is True:
                popup_pos = (int(round(ck)), int(round(cy)))
                break
    return equipped, popup_pos


def _detect_pvp_timer_icon(
    arr: np.ndarray,
    w: int,
    h: int,
    tile_px: float,
) -> bool:
    """Detecta o icone vermelho do timer de PvP (circulo cortado abaixo da barra de MP)."""
    x0, x1 = int(w * 0.050), int(w * 0.125)
    y0, y1 = int(h * 0.080), int(h * 0.145)
    roi = arr[y0:y1, x0:x1]
    if roi.size == 0:
        return False
    rh, rw = roi.shape[:2]
    r = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    b = roi[:, :, 2].astype(np.int16)
    mask = (r >= 180) & (g <= 55) & (b <= 55) & ((r - g) >= 140)
    ys, xs = np.nonzero(mask)
    cnt = int(ys.size)
    min_px = max(35, int((tile_px * 0.16) ** 2))
    if cnt < min_px:
        return False
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    if x_min <= 0 or x_max >= rw - 1 or y_min <= 0 or y_max >= rh - 1:
        return False
    bw = x_max - x_min + 1
    bh = y_max - y_min + 1
    if not (tile_px * 0.22 <= bw <= tile_px * 0.56 and tile_px * 0.22 <= bh <= tile_px * 0.56):
        return False
    aspect = bw / float(bh)
    if not (0.72 <= aspect <= 1.38):
        return False
    fill = cnt / float(bw * bh)
    if not (0.24 <= fill <= 0.72):
        return False
    sub = mask[y_min : y_max + 1, x_min : x_max + 1]
    band_x = max(1, bw // 4)
    band_y = max(1, bh // 4)
    mid_x0, mid_x1 = bw // 4, bw - bw // 4
    mid_y0, mid_y1 = bh // 4, bh - bh // 4
    if not (
        bool(sub[:band_y, mid_x0:mid_x1].any())
        and bool(sub[bh - band_y :, mid_x0:mid_x1].any())
        and bool(sub[mid_y0:mid_y1, :band_x].any())
        and bool(sub[mid_y0:mid_y1, bw - band_x :].any())
    ):
        return False
    c_w = max(1, bw // 6)
    c_h = max(1, bh // 6)
    corners_red = (
        int(sub[:c_h, :c_w].sum())
        + int(sub[:c_h, bw - c_w :].sum())
        + int(sub[bh - c_h :, :c_w].sum())
        + int(sub[bh - c_h :, bw - c_w :].sum())
    )
    if corners_red / float(4 * c_w * c_h) > 0.35:
        return False
    in_x0, in_x1 = max(1, int(bw * 0.22)), min(bw - 1, int(bw * 0.78))
    in_y0, in_y1 = max(1, int(bh * 0.22)), min(bh - 1, int(bh * 0.78))
    inner = sub[in_y0:in_y1, in_x0:in_x1]
    if inner.size > 0 and float(inner.mean()) > 0.68:
        return False
    return True


def _detect_skill2_active(arr: np.ndarray, w: int, h: int) -> bool | None:
    """Detect whether left-HUD Skill 2 (key '2') is toggled ON via its bright cyan border.

    Returns ``True`` when the 4-sided cyan border is lit, ``False`` when normal/off,
    and ``None`` when indeterminate (e.g., grey cooldown flash or tiny frame).
    """
    x0, x1 = 0, max(4, int(w * 0.095))
    y0, y1 = int(h * 0.502), min(h, int(h * 0.667))
    if (y1 - y0) < 16 or (x1 - x0) < 8:
        return None
    sub = arr[y0:y1, x0:x1]
    cyan = (sub[:, :, 2] >= 195) & (sub[:, :, 1] >= 135) & (sub[:, :, 0] <= 95)
    if float(cyan.mean()) < 0.025:
        return None
    bw = max(2, int(round(w * 0.009)))
    bh = max(2, int(round(h * 0.014)))
    if 2 * bw >= (x1 - x0) or 2 * bh >= (y1 - y0):
        return None
    top_f = float(cyan[: bh * 2, bw:-bw].any(axis=0).mean())
    bot_f = float(cyan[-bh * 2 :, bw:-bw].any(axis=0).mean())
    lft_f = float(cyan[bh:-bh, : bw * 2].any(axis=1).mean())
    rgt_f = float(cyan[bh:-bh, -bw * 2 :].any(axis=1).mean())
    return sum(f >= 0.70 for f in (top_f, bot_f, lft_f, rgt_f)) >= 3


def analyze_frame(img: Image.Image, detect_pk: bool = True) -> FrameAnalysis:
    if img.mode != "RGB":
        img = img.convert("RGB")
    orig_w, orig_h = img.size
    if orig_w < 100 or orig_h < 100:
        return _empty_black_frame(orig_w, orig_h)

    work = img
    if orig_h > MAX_VISION_H:
        sw = max(100, round(orig_w * (MAX_VISION_H / orig_h)))
        work = img.resize((sw, MAX_VISION_H), Image.Resampling.NEAREST)

    w, h = work.size
    tile_px = h / 9.0
    cx = w / 2.0
    cy = h / 2.0
    px = work.load()
    cached_arr = getattr(work, "_rgb_arr", None)
    arr = cached_arr if (cached_arr is not None and cached_arr.shape[:2] == (h, w)) else np.asarray(work)

    if int(arr[::16, ::16].max()) < 15 and int(arr.max()) < 15:
        return _empty_black_frame(orig_w, orig_h)

    player_hp, player_mp, hud_present = _analyze_hud_bars(px, w, h)
    if not hud_present:
        reconnect_btn = _find_reconnect_button(arr, w, h)
        if reconnect_btn is not None:
            if orig_w != w or orig_h != h:
                reconnect_btn = (round(reconnect_btn[0] * (orig_w / w)), round(reconnect_btn[1] * (orig_h / h)))
            return FrameAnalysis(
                width=orig_w,
                height=orig_h,
                tile_px=orig_h / 9.0,
                has_target=False,
                target_box=None,
                target_dist=None,
                target_hp_pct=None,
                enemies=[],
                player_hp=1.0,
                player_mp=1.0,
                is_black_frame=False,
                hud_present=False,
                reconnect_button=reconnect_btn,
            )
        back_btn, player_menu = _find_back_button(arr, w, h, tile_px)
        if back_btn is not None:
            if orig_w != w or orig_h != h:
                back_btn = (round(back_btn[0] * (orig_w / w)), round(back_btn[1] * (orig_h / h)))
            return FrameAnalysis(
                width=orig_w,
                height=orig_h,
                tile_px=orig_h / 9.0,
                has_target=False,
                target_box=None,
                target_dist=None,
                target_hp_pct=None,
                enemies=[],
                player_hp=1.0,
                player_mp=1.0,
                is_black_frame=False,
                hud_present=False,
                back_button=back_btn,
                player_menu_open=player_menu,
            )
        if _detect_death_screen(arr, w, h):
            return FrameAnalysis(
                width=orig_w,
                height=orig_h,
                tile_px=orig_h / 9.0,
                has_target=False,
                target_box=None,
                target_dist=None,
                target_hp_pct=None,
                enemies=[],
                player_hp=0.0,
                player_mp=0.0,
                is_black_frame=False,
                hud_present=False,
                is_dead_screen=True,
            )

    ex0, ex1 = int(w * 0.02), int(w * 0.99)
    ey0, ey1 = int(h * 0.03), int(h * 0.94)
    ty1 = min(h - 1, int(h * 0.99))

    enemies, danger_pk, player_points = _find_enemies(px, arr, w, h, ex0, ex1, ey0, ey1, tile_px, cx, cy)
    if not detect_pk:
        danger_pk = False
    elif hud_present and not danger_pk and _detect_pvp_timer_icon(arr, w, h, tile_px):
        danger_pk = True
    walk_box = _find_walk_box(px, arr, w, h, ex0, ex1, ey0, ty1, tile_px, enemies)
    if walk_box is not None and enemies:
        enemies = [
            e
            for e in enemies
            if not (
                abs(e.bar_bbox[0] - walk_box[0]) <= tile_px * 0.18
                and abs(e.bar_bbox[1] - walk_box[1]) <= tile_px * 0.12
            )
        ]
    target_box = _find_target_box(px, arr, w, h, ex0, ex1, ey0, ty1, tile_px, cx, cy, enemies)
    has_target = target_box is not None
    target_dist = (
        hypot((target_box[0] + target_box[2]) / 2.0 - cx, (target_box[1] + target_box[3]) / 2.0 - cy)
        / tile_px
        if target_box is not None
        else None
    )

    target_hp_pct: float | None = None
    if target_box is not None:
        tx = (target_box[0] + target_box[2]) / 2.0
        ty = (target_box[1] + target_box[3]) / 2.0
        best_match_dist = tile_px * 0.55
        for e in enemies:
            d = hypot(e.x - tx, e.y - ty)
            if d <= best_match_dist:
                best_match_dist = d
                target_hp_pct = e.hp_pct

    tile_lib = _get_tile_library()
    tile_grid = tile_lib.build_grid(arr, tile_px) if (tile_lib is not None and len(tile_lib) > 0) else None
    stair_points = tile_grid.stair_points if tile_grid is not None else ()

    from nav_grid import build_nav_grid

    floor_palette = _sample_floor_palette(
        px, w, h, tile_px, enemies=enemies, player_points=player_points
    )
    if tile_grid is not None and tile_grid.biome_floor_rgbs:
        merged = list(floor_palette)
        for rgb in tile_grid.biome_floor_rgbs:
            if all(
                abs(rgb[0] - c[0]) + abs(rgb[1] - c[1]) + abs(rgb[2] - c[2]) > 12
                for c in merged
            ):
                merged.append(rgb)
        floor_palette = tuple(merged)
    nav_grid = build_nav_grid(
        px,
        w,
        h,
        tile_px,
        floor_palette=floor_palette,
        enemies=enemies,
        player_points=player_points,
        tile_grid=tile_grid,
        obstacle_patch_fn=_is_obstacle_patch,
        obstacle_override_fn=_tile_obstacle_override,
    )
    if enemies:
        enriched: list[Enemy] = []
        for e in enemies:
            if e.dist_tiles <= 1.75:
                l_blk = False
                app_xy: tuple[int, int] | None = None
                p_steps: int | None = 1
            else:
                ray_blk = _is_ray_blocked(
                    px, w, h, cx, cy, e.x, e.y, tile_px, floor_palette, enemies,
                    tile_grid=tile_grid,
                )
                reachable, p_steps_q, detour_xy = nav_grid.find_mob_route(
                    e.x, e.y, is_safe_game_point
                )
                if not reachable:
                    l_blk = True
                    app_xy = None
                    p_steps = None
                elif ray_blk:
                    # Keep straight-line flag honest; engine checks approach_xy for BFS detours
                    l_blk = True
                    app_xy = detour_xy
                    p_steps = p_steps_q if detour_xy is not None else None
                else:
                    l_blk = False
                    app_xy = None
                    p_steps = p_steps_q
            enriched.append(
                Enemy(
                    x=e.x,
                    y=e.y,
                    dist_tiles=e.dist_tiles,
                    hp_pct=e.hp_pct,
                    bar_bbox=e.bar_bbox,
                    line_blocked=l_blk,
                    approach_xy=app_xy,
                    path_steps=p_steps,
                )
            )
        enemies = enriched

    terrain_sig = _compute_terrain_sig(px, w, h, tile_px)
    walk_points, walk_openness, blocked_points = nav_grid.extract_walk_directions(
        _COMPASS_DIRS, is_safe_game_point
    )
    loot_button = _find_loot_button(px, w, h, tile_px, enemies=enemies)
    is_exhausted_msg = _detect_exhausted_banner(arr, w, h)
    weapon_slot_sig, weapon_cell_sig = _sample_weapon_hud_sigs(arr, w, h, tile_px)
    training_sword_equipped, training_sword_popup_pos = _detect_training_sword_hud(arr, w, h, tile_px)
    skill2_active = _detect_skill2_active(arr, w, h) if hud_present else None

    if orig_w != w or orig_h != h:
        inv_x = orig_w / w
        inv_y = orig_h / h
        orig_tile_px = orig_h / 9.0
        orig_cx = orig_w / 2.0
        orig_cy = orig_h / 2.0
        enemies = [
            Enemy(
                x=round(e.x * inv_x),
                y=round(e.y * inv_y),
                dist_tiles=hypot(e.x * inv_x - orig_cx, e.y * inv_y - orig_cy) / orig_tile_px,
                hp_pct=e.hp_pct,
                bar_bbox=(
                    round(e.bar_bbox[0] * inv_x),
                    round(e.bar_bbox[1] * inv_y),
                    round(e.bar_bbox[2] * inv_x),
                    round(e.bar_bbox[3] * inv_y),
                ),
                line_blocked=e.line_blocked,
                approach_xy=(
                    (round(e.approach_xy[0] * inv_x), round(e.approach_xy[1] * inv_y))
                    if e.approach_xy is not None
                    else None
                ),
                path_steps=e.path_steps,
            )
            for e in enemies
        ]
        if target_box is not None:
            target_box = (
                round(target_box[0] * inv_x),
                round(target_box[1] * inv_y),
                round(target_box[2] * inv_x),
                round(target_box[3] * inv_y),
            )
            target_dist = (
                hypot(
                    (target_box[0] + target_box[2]) / 2.0 - orig_cx,
                    (target_box[1] + target_box[3]) / 2.0 - orig_cy,
                )
                / orig_tile_px
            )
        if walk_box is not None:
            walk_box = (
                round(walk_box[0] * inv_x),
                round(walk_box[1] * inv_y),
                round(walk_box[2] * inv_x),
                round(walk_box[3] * inv_y),
            )
        walk_points = tuple((d, round(wx * inv_x), round(wy * inv_y)) for d, wx, wy in walk_points)
        blocked_points = tuple((round(bx * inv_x), round(by * inv_y)) for bx, by in blocked_points)
        stair_points = tuple((round(sx * inv_x), round(sy * inv_y)) for sx, sy in stair_points)
        player_points = tuple((round(px_p * inv_x), round(py_p * inv_y)) for px_p, py_p in player_points)
        if loot_button is not None:
            loot_button = (round(loot_button[0] * inv_x), round(loot_button[1] * inv_y))
        if training_sword_popup_pos is not None:
            training_sword_popup_pos = (
                round(training_sword_popup_pos[0] * inv_x),
                round(training_sword_popup_pos[1] * inv_y),
            )
        w, h, tile_px = orig_w, orig_h, orig_tile_px

    return FrameAnalysis(
        width=w,
        height=h,
        tile_px=tile_px,
        has_target=has_target,
        target_box=target_box,
        target_dist=target_dist,
        target_hp_pct=target_hp_pct,
        enemies=enemies,
        player_hp=player_hp,
        player_mp=player_mp,
        is_black_frame=False,
        terrain_sig=terrain_sig,
        walk_points=walk_points,
        is_exhausted_msg=is_exhausted_msg,
        hud_present=hud_present,
        danger_pk=danger_pk,
        blocked_points=blocked_points,
        loot_button=loot_button,
        walk_box=walk_box,
        weapon_slot_sig=weapon_slot_sig,
        weapon_cell_sig=weapon_cell_sig,
        training_sword_equipped=training_sword_equipped,
        training_sword_popup_pos=training_sword_popup_pos,
        player_points=player_points,
        stair_points=stair_points,
        walk_openness=walk_openness,
        skill2_active=skill2_active,
    )
