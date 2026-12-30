"""4-way cardinal BFS navigation grid built from TileGrid + floor-palette fallback."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import floor, hypot
from typing import Callable, Sequence


CELL_FREE = 0
CELL_BLOCKED = 1
CELL_STAIR = 2
CELL_MOB = 3

_CARDINAL_DIRS: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass(frozen=True)
class NavGrid:
    ox: float
    oy: float
    tile_px: float
    width: int
    height: int
    pgx: int
    pgy: int
    cells: dict[tuple[int, int], int]
    centers: dict[tuple[int, int], tuple[int, int]]
    dist: dict[tuple[int, int], int]
    parent: dict[tuple[int, int], tuple[int, int] | None]
    clearance: dict[tuple[int, int], int]
    stair_points: tuple[tuple[int, int], ...]

    def pixel_to_cell(self, x: float, y: float) -> tuple[int, int]:
        return (
            int(floor((x - self.ox) / self.tile_px)),
            int(floor((y - self.oy) / self.tile_px)),
        )

    def _near_stair(self, x: float, y: float, radius_tiles: float) -> bool:
        if not self.stair_points:
            return False
        rad = radius_tiles * self.tile_px
        return any(hypot(x - sx, y - sy) < rad for sx, sy in self.stair_points)

    def has_clear_los(
        self,
        c0: tuple[int, int],
        c1: tuple[int, int],
        *,
        ignore_target: bool = False,
    ) -> bool:
        p0 = self.centers.get(c0)
        p1 = self.centers.get(c1)
        if p0 is None or p1 is None:
            return False
        x0, y0 = float(p0[0]), float(p0[1])
        x1, y1 = float(p1[0]), float(p1[1])
        d_total = hypot(x1 - x0, y1 - y0)
        if d_total <= 1e-6:
            return True
        step_px = max(1.0, self.tile_px * 0.25)
        steps = max(1, int(d_total / step_px) + 1)
        for k in range(1, steps + 1):
            t = k / steps
            sx = x0 + (x1 - x0) * t
            sy = y0 + (y1 - y0) * t
            if self._near_stair(sx, sy, 0.68):
                return False
            cell = self.pixel_to_cell(sx, sy)
            if cell == c0:
                continue
            if ignore_target and cell == c1:
                continue
            st = self.cells.get(cell)
            if st is None or st in (CELL_BLOCKED, CELL_STAIR):
                return False
        return True

    def reconstruct_path(self, target: tuple[int, int]) -> list[tuple[int, int]]:
        if target not in self.dist:
            return []
        path: list[tuple[int, int]] = []
        cur: tuple[int, int] | None = target
        guard = 0
        max_len = len(self.dist) + 2
        while cur is not None and guard < max_len:
            path.append(cur)
            cur = self.parent.get(cur)
            guard += 1
        path.reverse()
        return path

    def first_los_waypoint(
        self,
        path: Sequence[tuple[int, int]],
        safe_point_fn: Callable[..., bool],
    ) -> tuple[int, int] | None:
        if len(path) < 2:
            return None
        start = (self.pgx, self.pgy)
        for c in reversed(path[1:]):
            if self.cells.get(c) != CELL_FREE:
                continue
            pt = self.centers.get(c)
            if pt is None:
                continue
            cx, cy = pt
            if self._near_stair(cx, cy, 0.72):
                continue
            if not safe_point_fn(cx, cy, self.width, self.height, self.tile_px, for_walk=True):
                continue
            if self.has_clear_los(start, c):
                return (cx, cy)
        return None

    def find_mob_route(
        self,
        ex: float,
        ey: float,
        safe_point_fn: Callable[..., bool],
        max_steps: int = 14,
    ) -> tuple[bool, int | None, tuple[int, int] | None]:
        target = self.pixel_to_cell(ex, ey)
        reachable_nbs = []
        for dx, dy in _CARDINAL_DIRS:
            nb = (target[0] + dx, target[1] + dy)
            d = self.dist.get(nb)
            if d is None or d > max_steps:
                continue
            if self.cells.get(nb) == CELL_STAIR:
                continue
            reachable_nbs.append(nb)

        if not reachable_nbs:
            return (False, None, None)

        best_nb = min(
            reachable_nbs,
            key=lambda c: (self.dist[c], -self.clearance.get(c, 0)),
        )
        steps = self.dist[best_nb] + 1
        start = (self.pgx, self.pgy)
        if self.dist[best_nb] == 0:
            return (True, steps, None)

        if self.has_clear_los(start, best_nb) and self.has_clear_los(
            start, target, ignore_target=True
        ):
            return (True, steps, None)

        path = self.reconstruct_path(best_nb)
        wp = self.first_los_waypoint(path, safe_point_fn)
        return (True, steps, wp)

    def extract_walk_directions(
        self,
        compass_dirs: Sequence[tuple[float, float]],
        safe_point_fn: Callable[..., bool],
    ) -> tuple[
        tuple[tuple[int, int, int], ...],
        tuple[tuple[int, int], ...],
        tuple[tuple[int, int], ...],
    ]:
        start = (self.pgx, self.pgy)
        scr_cx = self.width / 2.0
        scr_cy = self.height / 2.0
        min_walk_px = 1.45 * self.tile_px
        ideal_reach_px = 5.2 * self.tile_px

        # Precompute unit vectors for compass directions
        dir_units: list[tuple[float, float]] = []
        for dx, dy in compass_dirs:
            ln = hypot(dx, dy) or 1.0
            dir_units.append((dx / ln, dy / ln))

        # Precompute cell -> ancestor at dist == 1..2 and sector membership for fast O(N) openness
        reachable_free = [
            c for c, d in self.dist.items() if d >= 1 and self.cells.get(c) == CELL_FREE
        ]
        # Candidate clear-LOS cells per direction (for waypoint selection & openness seeding)
        dir_candidates: list[list[tuple[tuple[int, int], int, int, float, float]]] = [
            [] for _ in compass_dirs
        ]
        dir_seed_cells: list[set[tuple[int, int]]] = [set() for _ in compass_dirs]

        # Track geometric direction of every reachable free cell from player
        cell_geom: dict[tuple[int, int], tuple[float, float, float]] = {}
        for c in reachable_free:
            pt = self.centers.get(c)
            if pt is None:
                continue
            vx = pt[0] - scr_cx
            vy = pt[1] - scr_cy
            r = hypot(vx, vy)
            if r > 1e-6:
                cell_geom[c] = (vx / r, vy / r, r)

        # Build valid clear-LOS candidates strictly along each 1-tile-wide compass ray corridor
        for c in reachable_free:
            geom = cell_geom.get(c)
            if geom is None:
                continue
            vx_u, vy_u, r = geom
            if r < min_walk_px:
                continue
            pt = self.centers[c]
            cx, cy = pt
            if self._near_stair(cx, cy, 0.72):
                continue
            if not safe_point_fn(cx, cy, self.width, self.height, self.tile_px, for_walk=True):
                continue
            if not self.has_clear_los(start, c):
                continue
            vx = cx - scr_cx
            vy = cy - scr_cy
            for d_idx, (ux, uy) in enumerate(dir_units):
                proj = vx * ux + vy * uy
                perp = abs(vx * (-uy) + vy * ux)
                if proj >= min_walk_px and perp <= 0.52 * self.tile_px:
                    cos_a = vx_u * ux + vy_u * uy
                    dir_candidates[d_idx].append((c, cx, cy, r, cos_a))
                    dir_seed_cells[d_idx].add(c)

        # Compute BFS subtree openness: walk parent chain once per reachable free cell
        openness_counts = [0] * len(compass_dirs)
        # Map cell -> best cone direction at dist <= 2 (used for cells beyond LOS)
        anc_dir_cache: dict[tuple[int, int], int] = {}
        for c in reachable_free:
            matched_dirs: set[int] = set()
            cur: tuple[int, int] | None = c
            guard = 0
            while cur is not None and cur != start and guard < 64:
                for d_idx in range(len(compass_dirs)):
                    if cur in dir_seed_cells[d_idx]:
                        matched_dirs.add(d_idx)
                d_cur = self.dist.get(cur, 0)
                if d_cur in (1, 2):
                    if cur not in anc_dir_cache:
                        g = cell_geom.get(cur)
                        if g is not None:
                            vx_u, vy_u, _ = g
                            anc_dir_cache[cur] = max(
                                range(len(compass_dirs)),
                                key=lambda di: vx_u * dir_units[di][0] + vy_u * dir_units[di][1],
                            )
                    if cur in anc_dir_cache and not matched_dirs:
                        # Only assign via dist 1..2 cone when no closer LOS seed matched
                        pass
                cur = self.parent.get(cur)
                guard += 1
            if not matched_dirs:
                # Fall back to the cell's own dist 1..2 ancestor cone if still inside BFS tree
                cur = c
                guard = 0
                while cur is not None and self.dist.get(cur, 0) > 2 and guard < 64:
                    cur = self.parent.get(cur)
                    guard += 1
                if cur is not None and cur in anc_dir_cache:
                    matched_dirs.add(anc_dir_cache[cur])
            for d_idx in matched_dirs:
                openness_counts[d_idx] += 1

        walk_points: list[tuple[int, int, int]] = []
        walk_openness: list[tuple[int, int]] = []

        for d_idx, cands in enumerate(dir_candidates):
            if not cands:
                continue
            # Prefer high reach (up to ~5.2t), good alignment, and clearance >= 3 when near max reach
            max_r = max(item[3] for item in cands)
            def _cand_key(item: tuple[tuple[int, int], int, int, float, float]) -> float:
                c, _, _, r, cos_a = item
                reach_score = min(r, ideal_reach_px) / self.tile_px
                clr = self.clearance.get(c, 0)
                clr_bonus = 0.85 if (clr >= 3 and r >= max(min_walk_px, max_r - 1.15 * self.tile_px)) else 0.15 * clr
                over_pen = 0.4 * max(0.0, (r - ideal_reach_px) / self.tile_px)
                return reach_score + 1.6 * cos_a + clr_bonus - over_pen

            _, bx, by, _, _ = max(cands, key=_cand_key)
            walk_points.append((d_idx, bx, by))
            walk_openness.append((d_idx, openness_counts[d_idx]))

        # 1-tile doorway fallback ONLY when no >= 1.45t direction exists
        if not walk_points:
            # Count BFS subtree size for every dist==1 free cell
            subtree: dict[tuple[int, int], int] = {c: 0 for c in reachable_free}
            for c in reachable_free:
                cur: tuple[int, int] | None = c
                guard = 0
                while cur is not None and cur != start and guard < 64:
                    if cur in subtree:
                        subtree[cur] += 1
                    cur = self.parent.get(cur)
                    guard += 1

            door_cands: list[tuple[int, int, int, int]] = []
            for c in reachable_free:
                if self.dist.get(c) != 1 or subtree.get(c, 0) < 2:
                    continue
                geom = cell_geom.get(c)
                if geom is None or geom[2] < 0.85 * self.tile_px:
                    continue
                cx, cy = self.centers[c]
                if self._near_stair(cx, cy, 0.72):
                    continue
                if not safe_point_fn(cx, cy, self.width, self.height, self.tile_px, for_walk=True):
                    continue
                vx_u, vy_u, _ = geom
                best_d = max(
                    range(len(compass_dirs)),
                    key=lambda di: vx_u * dir_units[di][0] + vy_u * dir_units[di][1],
                )
                door_cands.append((best_d, cx, cy, subtree[c]))

            # Deduplicate by direction keeping largest subtree
            by_dir: dict[int, tuple[int, int, int]] = {}
            for d_idx, cx, cy, sz in door_cands:
                prev = by_dir.get(d_idx)
                if prev is None or sz > prev[2]:
                    by_dir[d_idx] = (cx, cy, sz)
            for d_idx in sorted(by_dir):
                cx, cy, sz = by_dir[d_idx]
                walk_points.append((d_idx, cx, cy))
                walk_openness.append((d_idx, sz))

        # Build blocked_points: stairs FIRST so they always survive blocked[:96]
        blocked: list[tuple[int, int]] = []
        min_dup_r = self.tile_px * 0.55

        def _add_blocked(bx: int, by: int) -> None:
            if not (0 <= bx < self.width and 0 <= by < self.height):
                return
            if any(hypot(bx - ex, by - ey) < min_dup_r for ex, ey in blocked):
                return
            blocked.append((bx, by))

        for sx, sy in self.stair_points:
            _add_blocked(sx, sy)
        for c, st in self.cells.items():
            if st == CELL_STAIR:
                pt = self.centers.get(c)
                if pt is not None:
                    _add_blocked(pt[0], pt[1])

        other_blocked = [
            self.centers[c]
            for c, st in self.cells.items()
            if st == CELL_BLOCKED and c in self.centers
        ]
        other_blocked.sort(key=lambda pt: hypot(pt[0] - scr_cx, pt[1] - scr_cy))
        for bx, by in other_blocked:
            if len(blocked) >= 96:
                break
            _add_blocked(bx, by)

        return tuple(walk_points), tuple(walk_openness), tuple(blocked[:96])


def build_nav_grid(
    px,
    w: int,
    h: int,
    tile_px: float,
    *,
    floor_palette: tuple[tuple[int, int, int], ...],
    enemies: Sequence,
    player_points: tuple[tuple[int, int], ...],
    tile_grid,
    obstacle_patch_fn: Callable[..., bool],
    obstacle_override_fn: Callable[..., bool | None],
) -> NavGrid:
    cx, cy = w / 2.0, h / 2.0
    use_tile_origin = False
    if tile_grid is not None:
        known = sum(1 for m in tile_grid.matches if m.category != "desconhecido")
        use_tile_origin = known >= 4

    if use_tile_origin:
        ox, oy = float(tile_grid.dx), float(tile_grid.dy)
    else:
        ox = (cx - 0.5 * tile_px) % tile_px
        oy = (cy - 0.5 * tile_px) % tile_px

    pgx = int(floor((cx - ox) / tile_px))
    pgy = int(floor((cy - oy) / tile_px))
    stair_pts: tuple[tuple[int, int], ...] = (
        tuple(tile_grid.stair_points) if tile_grid is not None else ()
    )

    cells: dict[tuple[int, int], int] = {}
    centers: dict[tuple[int, int], tuple[int, int]] = {}
    mob_rad = tile_px * 0.45
    plr_rad = tile_px * 0.55
    name_pad = int(tile_px * 0.35)
    name_xpad = int(tile_px * 0.35)

    gx_min = int(floor(-ox / tile_px)) - 1
    gx_max = int(floor((w - ox) / tile_px)) + 1
    gy_min = int(floor(-oy / tile_px)) - 1
    gy_max = int(floor((h - oy) / tile_px)) + 1

    for gy in range(gy_min, gy_max + 1):
        ty = int(round(oy + (gy + 0.5) * tile_px))
        if not (0 <= ty < h):
            continue
        for gx in range(gx_min, gx_max + 1):
            tx = int(round(ox + (gx + 0.5) * tile_px))
            if not (0 <= tx < w):
                continue
            cell = (gx, gy)
            centers[cell] = (tx, ty)
            if cell == (pgx, pgy):
                cells[cell] = CELL_FREE
                continue
            if tile_grid is not None and tile_grid.is_near_stair(tx, ty, radius_tiles=0.68):
                cells[cell] = CELL_STAIR
                continue
            ov = obstacle_override_fn(tile_grid, tx, ty, for_walk=True)
            if ov is True:
                cells[cell] = CELL_BLOCKED
                continue
            if ov is False:
                cells[cell] = CELL_FREE
                continue
            if enemies and any(hypot(tx - e.x, ty - e.y) < mob_rad for e in enemies):
                cells[cell] = CELL_MOB
                continue
            if player_points and any(hypot(tx - px_p, ty - py_p) < plr_rad for px_p, py_p in player_points):
                cells[cell] = CELL_BLOCKED
                continue
            is_name_covered = (
                abs(tx - cx) < tile_px * 0.75
                and (cy - tile_px * 0.85) <= ty <= (cy - tile_px * 0.45)
            ) or (
                bool(enemies)
                and any(
                    e.bar_bbox[0] - name_xpad <= tx <= e.bar_bbox[2] + name_xpad
                    and e.bar_bbox[1] - name_pad <= ty <= e.bar_bbox[3] + 6
                    for e in enemies
                )
            )
            if is_name_covered:
                cells[cell] = CELL_FREE
                continue
            cells[cell] = (
                CELL_BLOCKED
                if obstacle_patch_fn(px, w, h, tx, ty, tile_px, floor_palette, for_walk=True)
                else CELL_FREE
            )

    # Ensure player cell is always registered
    start = (pgx, pgy)
    cells[start] = CELL_FREE
    centers.setdefault(start, (int(round(cx)), int(round(cy))))

    # Compute 4-way clearance (free/mob neighbors)
    clearance: dict[tuple[int, int], int] = {}
    for cell in cells:
        gx, gy = cell
        clearance[cell] = sum(
            1
            for dx, dy in _CARDINAL_DIRS
            if cells.get((gx + dx, gy + dy)) in (CELL_FREE, CELL_MOB)
        )

    # 4-way BFS over CELL_FREE expanding higher-clearance neighbors first
    dist: dict[tuple[int, int], int] = {start: 0}
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    q: deque[tuple[int, int]] = deque([start])
    while q:
        cur = q.popleft()
        cur_d = dist[cur]
        gx, gy = cur
        nbs = []
        for dx, dy in _CARDINAL_DIRS:
            nb = (gx + dx, gy + dy)
            if nb not in dist and cells.get(nb) == CELL_FREE:
                nbs.append(nb)
        if len(nbs) > 1:
            nbs.sort(key=lambda c: -clearance.get(c, 0))
        for nb in nbs:
            dist[nb] = cur_d + 1
            parent[nb] = cur
            q.append(nb)

    return NavGrid(
        ox=ox,
        oy=oy,
        tile_px=tile_px,
        width=w,
        height=h,
        pgx=pgx,
        pgy=pgy,
        cells=cells,
        centers=centers,
        dist=dist,
        parent=parent,
        clearance=clearance,
        stair_points=stair_pts,
    )
