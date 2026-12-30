"""Resolution-independent 1-tile template matcher (pure NumPy + PIL)."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, hypot
import os
import numpy as np
from PIL import Image


VALID_CATEGORIES = ("chao", "barreira", "escada", "portal")
TEMPLATE_SIZE = 16
VEC_DIM = TEMPLATE_SIZE * TEMPLATE_SIZE * 3


@dataclass(frozen=True)
class TileTemplate:
    category: str
    name: str
    biome: str
    path: str
    vec: np.ndarray  # shape (16, 16, 3), float32


@dataclass(frozen=True)
class TileMatch:
    gx: int
    gy: int
    cx: int
    cy: int
    x0: int
    y0: int
    x1: int
    y1: int
    category: str
    template_name: str
    mad: float


@dataclass(frozen=True)
class TileGrid:
    dx: float
    dy: float
    tile_px: float
    tile_sz: int
    matches: tuple[TileMatch, ...]
    _by_cell: dict[tuple[int, int], TileMatch]
    stair_points: tuple[tuple[int, int], ...]
    barrier_points: tuple[tuple[int, int], ...]
    dominant_biome: str = ""
    biome_floor_rgbs: tuple[tuple[int, int, int], ...] = ()

    def lookup(self, x: float, y: float) -> TileMatch | None:
        if self.tile_px <= 0:
            return None
        gx = int(floor((x - self.dx) / self.tile_px))
        gy = int(floor((y - self.dy) / self.tile_px))
        m = self._by_cell.get((gx, gy))
        if m is not None and m.x0 <= x < m.x1 and m.y0 <= y < m.y1:
            return m
        return None

    def is_near_stair(self, x: float, y: float, radius_tiles: float = 0.68) -> bool:
        if not self.stair_points:
            return False
        rad = radius_tiles * self.tile_px
        return any(hypot(x - sx, y - sy) <= rad for sx, sy in self.stair_points)


def _is_hud_tile(tx: float, ty: float, w: int, h: int) -> bool:
    if tx < w * 0.345 and ty < h * 0.165:  # top-left HP/MP/timer
        return True
    if tx > w * 0.545 and ty < h * 0.155:  # top-right icons
        return True
    if tx < w * 0.115 and ty > h * 0.29:   # left skills/potions
        return True
    if tx > w * 0.905 and ty > h * 0.57:   # right weapon buttons
        return True
    return False


def _bin_bounds(size: int, bins: int = TEMPLATE_SIZE) -> list[tuple[int, int]]:
    return [((i * size) // bins, max(((i * size) // bins) + 1, ((i + 1) * size) // bins)) for i in range(bins)]


def _patch_to_vec(patch: np.ndarray) -> np.ndarray:
    h, w = patch.shape[:2]
    if h == TEMPLATE_SIZE and w == TEMPLATE_SIZE:
        return patch.astype(np.float32)
    # Fast exact box/area average (16x16 bins) — anti-aliased and resolution-independent
    if h == w and h % TEMPLATE_SIZE == 0:
        s = h // TEMPLATE_SIZE
        return patch.reshape(TEMPLATE_SIZE, s, TEMPLATE_SIZE, s, 3).mean(axis=(1, 3), dtype=np.float32)
    p = patch.astype(np.float32)
    yb = _bin_bounds(h)
    xb = _bin_bounds(w)
    out = np.empty((TEMPLATE_SIZE, TEMPLATE_SIZE, 3), dtype=np.float32)
    # Use PIL-free numpy area average via cumsum (O(h*w), fast and exact)
    h_buf = np.empty((TEMPLATE_SIZE, w, 3), dtype=np.float32)
    for iy, (y0, y1) in enumerate(yb):
        h_buf[iy] = p[y0:y1].mean(axis=0)
    for ix, (x0, x1) in enumerate(xb):
        out[:, ix] = h_buf[:, x0:x1].mean(axis=1)
    return out


def _fast_grid_vecs(arr_u8: np.ndarray, tile_sz: int, boxes: list[tuple[int, int]]) -> np.ndarray:
    """Fast vectorized 16x16 area-average downsample for all (x0, y0) tiles in one frame."""
    yb = _bin_bounds(tile_sz)
    xb = _bin_bounds(tile_sz)
    out = np.empty((len(boxes), VEC_DIM), dtype=np.float32)
    h_buf = np.empty((TEMPLATE_SIZE, tile_sz, 3), dtype=np.float32)
    tile_out = np.empty((TEMPLATE_SIZE, TEMPLATE_SIZE, 3), dtype=np.float32)
    # Precompute integer bin starts/lengths for fast np.add.reduceat
    y_starts = np.array([b[0] for b in yb], dtype=np.intp)
    y_lens = np.array([b[1] - b[0] for b in yb], dtype=np.float32)[:, None, None]
    x_starts = np.array([b[0] for b in xb], dtype=np.intp)
    x_lens = np.array([b[1] - b[0] for b in xb], dtype=np.float32)[None, :, None]

    if tile_sz % TEMPLATE_SIZE == 0:
        s = tile_sz // TEMPLATE_SIZE
        for k, (x0, y0) in enumerate(boxes):
            p = arr_u8[y0 : y0 + tile_sz, x0 : x0 + tile_sz]
            out[k] = p.reshape(TEMPLATE_SIZE, s, TEMPLATE_SIZE, s, 3).mean(axis=(1, 3), dtype=np.float32).reshape(VEC_DIM)
        return out

    # Use reduceat on the whole stacked batch (single C call vs Python loop)
    y_max = yb[-1][1]
    x_max = xb[-1][1]
    patches = np.stack(
        [arr_u8[y0 : y0 + y_max, x0 : x0 + x_max] for x0, y0 in boxes], axis=0
    )
    h_sum = np.add.reduceat(patches, y_starts, axis=1, dtype=np.uint32)
    h_avg = h_sum.astype(np.float32)
    h_avg /= y_lens[None, :, :, :]
    t_sum = np.add.reduceat(h_avg, x_starts, axis=2, dtype=np.float32)
    t_sum /= x_lens[None, :, :, :]
    return t_sum.reshape(len(boxes), VEC_DIM)


class TileLibrary:
    def __init__(self, templates: list[TileTemplate]) -> None:
        self.templates: tuple[TileTemplate, ...] = tuple(templates)
        if templates:
            self._matrix = np.stack(
                [t.vec.reshape(VEC_DIM) for t in templates], axis=0
            ).astype(np.float32)
            self._categories = tuple(t.category for t in templates)
            self._names = tuple(t.name for t in templates)
            self._biomes = tuple(t.biome for t in templates)
            self._is_stair = np.array(
                [t.category == "escada" for t in templates], dtype=bool
            )
            self._is_chao = np.array(
                [t.category == "chao" for t in templates], dtype=bool
            )
            self._mean_rgb = self._matrix.reshape(
                -1, TEMPLATE_SIZE * TEMPLATE_SIZE, 3
            ).mean(axis=1)
            biome_rgbs: dict[str, list[tuple[int, int, int]]] = {}
            for idx, t in enumerate(templates):
                if t.category != "chao":
                    continue
                if float(t.vec.std(axis=(0, 1)).max()) >= 12.0:
                    continue
                rgb = tuple(int(round(float(v))) for v in self._mean_rgb[idx])
                cur = biome_rgbs.setdefault(t.biome, [])
                if all(abs(rgb[0] - e[0]) + abs(rgb[1] - e[1]) + abs(rgb[2] - e[2]) > 12 for e in cur):
                    cur.append(rgb)
            self._biome_floor_rgbs: dict[str, tuple[tuple[int, int, int], ...]] = {
                b: tuple(vals) for b, vals in biome_rgbs.items()
            }
        else:
            self._matrix = np.zeros((0, VEC_DIM), dtype=np.float32)
            self._categories = ()
            self._names = ()
            self._biomes = ()
            self._is_stair = np.zeros(0, dtype=bool)
            self._is_chao = np.zeros(0, dtype=bool)
            self._mean_rgb = np.zeros((0, 3), dtype=np.float32)
            self._biome_floor_rgbs = {}

    def __len__(self) -> int:
        return len(self.templates)

    def counts_by_category(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for t in self.templates:
            counts[t.category] = counts.get(t.category, 0) + 1
        return counts

    @classmethod
    def load(
        cls,
        templates_dir: str,
        biomes: list[str] | tuple[str, ...] | None = None,
    ) -> TileLibrary:
        if not os.path.isdir(templates_dir):
            return cls([])

        if biomes is None:
            biome_names = sorted(
                d
                for d in os.listdir(templates_dir)
                if os.path.isdir(os.path.join(templates_dir, d))
            )
        else:
            biome_names = list(biomes)

        loaded: list[TileTemplate] = []
        for biome in biome_names:
            biome_dir = os.path.join(templates_dir, biome)
            if not os.path.isdir(biome_dir):
                continue
            for cat in VALID_CATEGORIES:
                cat_dir = os.path.join(biome_dir, cat)
                if not os.path.isdir(cat_dir):
                    continue
                for fname in sorted(os.listdir(cat_dir)):
                    if not fname.lower().endswith(".png"):
                        continue
                    path = os.path.join(cat_dir, fname)
                    im = Image.open(path).convert("RGB")
                    vec = _patch_to_vec(np.asarray(im, dtype=np.uint8))
                    loaded.append(
                        TileTemplate(
                            category=cat,
                            name=os.path.splitext(fname)[0],
                            biome=biome,
                            path=path,
                            vec=vec,
                        )
                    )
        return cls(loaded)

    @staticmethod
    def estimate_grid_phase(arr: np.ndarray, tile_px: float) -> tuple[float, float]:
        """Estimate grout-centered (dx, dy) in [0, tile_px) using a thin dark-trough detector.

        Unlike a 20th-percentile luminance profile, a trough score
        ``max(0, min(lum[i-g], lum[i+g]) - lum[i])`` ignores flat black voids and
        checkerboard squares (both score 0) and locks tightly onto thin tile grout.
        Falls back to periodic edge alignment (period tile_px/4) for pure checkerboards.
        """
        h, w = arr.shape[:2]
        y0, y1 = int(h * 0.14), int(h * 0.85)
        x0, x1 = int(w * 0.14), int(w * 0.87)
        g = max(3, int(round(tile_px * 0.075)))
        step = max(2, int(round(tile_px)))

        sc = arr[y0:y1:4, x0:x1]
        lum_c = (
            sc[:, :, 0].astype(np.int16)
            + sc[:, :, 1].astype(np.int16)
            + sc[:, :, 2].astype(np.int16)
        )
        trough_x = np.maximum(
            0, np.minimum(lum_c[:, :-2 * g], lum_c[:, 2 * g:]) - lum_c[:, g:-g]
        )
        col_score = trough_x.mean(axis=0)

        sr = arr[y0:y1, x0:x1:4]
        lum_r = (
            sr[:, :, 0].astype(np.int16)
            + sr[:, :, 1].astype(np.int16)
            + sr[:, :, 2].astype(np.int16)
        )
        trough_y = np.maximum(
            0, np.minimum(lum_r[:-2 * g, :], lum_r[2 * g:, :]) - lum_r[g:-g, :]
        )
        row_score = trough_y.mean(axis=1)

        def _peak_offset(
            prof: np.ndarray,
            origin: int,
            lum_full: np.ndarray,
            edge_axis: int,
            edge_origin: int,
            center: float,
        ) -> float:
            n = prof.shape[0]
            scores = np.empty(step, dtype=np.float32)
            for off in range(step):
                idxs = np.round(np.arange(off, n, tile_px)).astype(int)
                idxs = idxs[idxs < n]
                scores[off] = float(prof[idxs].mean()) if idxs.size else 0.0
            best = int(np.argmax(scores))
            peak_val = float(scores[best])
            med = float(np.median(scores))
            if peak_val - med >= 1.5:
                thr = med + (peak_val - med) * 0.70
                half = min(4, step // 4)
                contig = [0]
                for d in range(-1, -half - 1, -1):
                    if scores[(best + d) % step] >= thr:
                        contig.append(d)
                    else:
                        break
                for d in range(1, half + 1):
                    if scores[(best + d) % step] >= thr:
                        contig.append(d)
                    else:
                        break
                rel = (best + float(np.mean(contig))) % tile_px
                return (origin + rel) % tile_px

            # Pure-checkerboard / groutless fallback: align to periodic quarter-tile edges
            edge_prof = np.abs(np.diff(lum_full, axis=edge_axis)).mean(
                axis=1 - edge_axis
            )
            q = tile_px / 4.0
            q_step = max(2, int(round(q)))
            en = edge_prof.shape[0]
            e_scores = np.empty(q_step, dtype=np.float32)
            for off in range(q_step):
                idxs = np.round(np.arange(off, en, q)).astype(int)
                idxs = idxs[idxs < en]
                e_scores[off] = float(edge_prof[idxs].mean()) if idxs.size else 0.0
            e_best = int(np.argmax(e_scores))
            if float(e_scores[e_best]) - float(np.median(e_scores)) >= 3.0:
                return (edge_origin + e_best) % tile_px
            return (center - 0.5 * tile_px) % tile_px

        dx = _peak_offset(col_score, x0 + g, lum_c, 1, x0, w / 2.0)
        dy = _peak_offset(row_score, y0 + g, lum_r, 0, y0, h / 2.0)
        return dx, dy

    def _score_phase(
        self,
        arr_u8: np.ndarray,
        tile_px: float,
        dx: float,
        dy: float,
        max_mad: float,
        stair_max_mad: float,
        chao_max_mad: float,
        chao_max_ch_diff: float,
    ) -> tuple[int, float]:
        """Quickly score a candidate grid phase using ~18 subsampled interior tiles."""
        h, w = arr_u8.shape[:2]
        tile_sz = max(8, int(round(tile_px)))
        cx_scr, cy_scr = w / 2.0, h / 2.0
        boxes: list[tuple[int, int]] = []
        n_cols = int(ceil(w / tile_px)) + 1
        n_rows = int(ceil(h / tile_px)) + 1
        for gy in range(-1, n_rows):
            if gy % 2 != 0:
                continue
            y0 = int(round(dy + gy * tile_px))
            if y0 < 0 or y0 + tile_sz > h:
                continue
            for gx in range(-1, n_cols):
                if gx % 2 != 0:
                    continue
                x0 = int(round(dx + gx * tile_px))
                if x0 < 0 or x0 + tile_sz > w:
                    continue
                tx = x0 + tile_sz * 0.5
                ty = y0 + tile_sz * 0.5
                if _is_hud_tile(tx, ty, w, h):
                    continue
                if abs(tx - cx_scr) < tile_px * 0.55 and abs(ty - cy_scr) < tile_px * 0.55:
                    continue
                boxes.append((x0, y0))
                if len(boxes) >= 20:
                    break
            if len(boxes) >= 20:
                break
        if not boxes:
            return (0, -999.0)
        batch = _fast_grid_vecs(arr_u8, tile_sz, boxes)
        batch_mean_rgb = batch.reshape(-1, TEMPLATE_SIZE * TEMPLATE_SIZE, 3).mean(axis=1)
        n_tpl = self._matrix.shape[0]
        dists = np.empty((batch.shape[0], n_tpl), dtype=np.float32)
        for j in range(n_tpl):
            dists[:, j] = np.abs(batch - self._matrix[j]).mean(axis=1)
        best_idxs = np.argmin(dists, axis=1)
        best_mads = dists[np.arange(dists.shape[0]), best_idxs]
        matched = 0
        mad_sum = 0.0
        for i in range(len(boxes)):
            bi = int(best_idxs[i])
            mad = float(best_mads[i])
            if self._is_stair[bi]:
                ok = mad <= stair_max_mad
            elif self._is_chao[bi]:
                ch_diff = float(np.abs(batch_mean_rgb[i] - self._mean_rgb[bi]).max())
                ok = (mad <= chao_max_mad) and (ch_diff <= chao_max_ch_diff)
            else:
                ok = mad <= max_mad
            if ok:
                matched += 1
                mad_sum += mad
        if matched == 0:
            return (0, -999.0)
        return (matched, -(mad_sum / matched))

    def build_grid(
        self,
        arr: np.ndarray,
        tile_px: float,
        max_mad: float = 16.0,
        stair_max_mad: float = 13.0,
        chao_max_mad: float = 11.5,
        chao_max_ch_diff: float = 10.0,
        skip_hud: bool = True,
        skip_player_center: bool = True,
    ) -> TileGrid:
        tile_sz = max(8, int(round(tile_px)))
        if not self.templates:
            return TileGrid(
                dx=0.0,
                dy=0.0,
                tile_px=tile_px,
                tile_sz=tile_sz,
                matches=(),
                _by_cell={},
                stair_points=(),
                barrier_points=(),
            )

        if arr.dtype != np.uint8:
            arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
        else:
            arr_u8 = arr

        h, w = arr_u8.shape[:2]
        dx, dy = self.estimate_grid_phase(arr_u8, tile_px)
        cx_ph = (w / 2.0 - 0.5 * tile_px) % tile_px
        cy_ph = (h / 2.0 - 0.5 * tile_px) % tile_px
        ddx = min(abs(dx - cx_ph), tile_px - abs(dx - cx_ph))
        ddy = min(abs(dy - cy_ph), tile_px - abs(dy - cy_ph))
        if max(ddx, ddy) > 5.0:
            s_est = self._score_phase(
                arr_u8, tile_px, dx, dy, max_mad, stair_max_mad, chao_max_mad, chao_max_ch_diff
            )
            s_cen = self._score_phase(
                arr_u8, tile_px, cx_ph, cy_ph, max_mad, stair_max_mad, chao_max_mad, chao_max_ch_diff
            )
            if s_cen > s_est:
                dx, dy = cx_ph, cy_ph
        cx_scr, cy_scr = w / 2.0, h / 2.0

        coords: list[tuple[int, int, int, int, int, int]] = []
        boxes: list[tuple[int, int]] = []

        n_cols = int(ceil(w / tile_px)) + 1
        n_rows = int(ceil(h / tile_px)) + 1
        for gy in range(-1, n_rows):
            y0 = int(round(dy + gy * tile_px))
            y1 = y0 + tile_sz
            if y0 < 0 or y1 > h:
                continue
            for gx in range(-1, n_cols):
                x0 = int(round(dx + gx * tile_px))
                x1 = x0 + tile_sz
                if x0 < 0 or x1 > w:
                    continue
                tx = (x0 + x1) * 0.5
                ty = (y0 + y1) * 0.5
                if skip_hud and _is_hud_tile(tx, ty, w, h):
                    continue
                if skip_player_center and (
                    abs(tx - cx_scr) < tile_px * 0.55
                    and abs(ty - cy_scr) < tile_px * 0.55
                ):
                    continue
                boxes.append((x0, y0))
                coords.append((gx, gy, x0, y0, x1, y1))

        if not boxes:
            return TileGrid(
                dx=dx,
                dy=dy,
                tile_px=tile_px,
                tile_sz=tile_sz,
                matches=(),
                _by_cell={},
                stair_points=(),
                barrier_points=(),
            )

        batch = _fast_grid_vecs(arr_u8, tile_sz, boxes)  # (M, 768)
        batch_mean_rgb = batch.reshape(
            -1, TEMPLATE_SIZE * TEMPLATE_SIZE, 3
        ).mean(axis=1)
        # Cache-friendly L1 / MAD matrix (avoids large (M, N, 768) temporary allocation)
        n_tpl = self._matrix.shape[0]
        dists = np.empty((batch.shape[0], n_tpl), dtype=np.float32)
        for j in range(n_tpl):
            dists[:, j] = np.abs(batch - self._matrix[j]).mean(axis=1)
        best_idxs = np.argmin(dists, axis=1)
        best_mads = dists[np.arange(dists.shape[0]), best_idxs]

        # Enforce stricter thresholds for stairs and floor (prevents cross-biome walls matching floor)
        matches: list[TileMatch] = []
        by_cell: dict[tuple[int, int], TileMatch] = {}
        stair_points: list[tuple[int, int]] = []
        barrier_points: list[tuple[int, int]] = []
        biome_hits: dict[str, int] = {}
        for i, (gx, gy, x0, y0, x1, y1) in enumerate(coords):
            bi = int(best_idxs[i])
            mad = float(best_mads[i])
            matched_idx: int | None = None
            if self._is_stair[bi]:
                accepted = mad <= stair_max_mad
            elif self._is_chao[bi]:
                ch_diff = float(np.abs(batch_mean_rgb[i] - self._mean_rgb[bi]).max())
                accepted = (mad <= chao_max_mad) and (ch_diff <= chao_max_ch_diff)
            else:
                accepted = mad <= max_mad
            if accepted:
                cat = self._categories[bi]
                tname = self._names[bi]
                matched_idx = bi
            elif self._is_stair[bi]:
                non_stair_dists = dists[i].copy()
                non_stair_dists[self._is_stair] = 1e9
                alt_i = int(np.argmin(non_stair_dists))
                alt_mad = float(non_stair_dists[alt_i])
                if self._is_chao[alt_i]:
                    ch_diff = float(np.abs(batch_mean_rgb[i] - self._mean_rgb[alt_i]).max())
                    alt_ok = (alt_mad <= chao_max_mad) and (ch_diff <= chao_max_ch_diff)
                else:
                    alt_ok = alt_mad <= max_mad
                if alt_ok:
                    cat = self._categories[alt_i]
                    tname = self._names[alt_i]
                    mad = alt_mad
                    matched_idx = alt_i
                else:
                    cat = "desconhecido"
                    tname = ""
            else:
                cat = "desconhecido"
                tname = ""
            if matched_idx is not None:
                bname = self._biomes[matched_idx]
                biome_hits[bname] = biome_hits.get(bname, 0) + 1
            m = TileMatch(
                gx=gx,
                gy=gy,
                cx=int(round((x0 + x1) * 0.5)),
                cy=int(round((y0 + y1) * 0.5)),
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                category=cat,
                template_name=tname,
                mad=mad,
            )
            matches.append(m)
            by_cell[(gx, gy)] = m
            if cat in ("escada", "portal"):
                stair_points.append((m.cx, m.cy))
            elif cat == "barreira":
                barrier_points.append((m.cx, m.cy))

        dominant_biome = ""
        biome_floor_rgbs: tuple[tuple[int, int, int], ...] = ()
        if biome_hits:
            top_biome, top_cnt = max(biome_hits.items(), key=lambda kv: kv[1])
            if top_cnt >= 4:
                dominant_biome = top_biome
                biome_floor_rgbs = self._biome_floor_rgbs.get(top_biome, ())

        return TileGrid(
            dx=dx,
            dy=dy,
            tile_px=tile_px,
            tile_sz=tile_sz,
            matches=tuple(matches),
            _by_cell=by_cell,
            stair_points=tuple(stair_points),
            barrier_points=tuple(barrier_points),
            dominant_biome=dominant_biome,
            biome_floor_rgbs=biome_floor_rgbs,
        )

    def classify_frame(
        self,
        arr: np.ndarray,
        tile_px: float,
        max_mad: float = 16.0,
        stair_max_mad: float = 13.0,
        chao_max_mad: float = 11.5,
        chao_max_ch_diff: float = 10.0,
        skip_hud: bool = True,
        skip_player_center: bool = True,
    ) -> list[TileMatch]:
        return list(
            self.build_grid(
                arr,
                tile_px,
                max_mad=max_mad,
                stair_max_mad=stair_max_mad,
                chao_max_mad=chao_max_mad,
                chao_max_ch_diff=chao_max_ch_diff,
                skip_hud=skip_hud,
                skip_player_center=skip_player_center,
            ).matches
        )

    def classify_image(
        self,
        img: Image.Image,
        max_mad: float = 16.0,
        stair_max_mad: float = 13.0,
        chao_max_mad: float = 11.5,
        chao_max_ch_diff: float = 10.0,
        skip_hud: bool = True,
        skip_player_center: bool = True,
    ) -> list[TileMatch]:
        if img.mode != "RGB":
            img = img.convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)
        tile_px = img.height / 9.0
        return self.classify_frame(
            arr,
            tile_px,
            max_mad=max_mad,
            stair_max_mad=stair_max_mad,
            chao_max_mad=chao_max_mad,
            chao_max_ch_diff=chao_max_ch_diff,
            skip_hud=skip_hud,
            skip_player_center=skip_player_center,
        )
