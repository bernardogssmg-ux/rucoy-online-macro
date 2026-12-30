"""Unit & integration tests for 4-way BFS navigation grid (nav_grid.py)."""
from __future__ import annotations

from collections import deque
from math import hypot
import os
import time
import unittest
import numpy as np
from PIL import Image

from engine import MacroConfig, TrainerEngine
from nav_grid import (
    CELL_BLOCKED,
    CELL_FREE,
    CELL_MOB,
    CELL_STAIR,
    NavGrid,
    _CARDINAL_DIRS,
    build_nav_grid,
)
import vision


RB_DIR = r'E:\$RECYCLE.BIN\S-1-5-21-2499516052-22000574-2743790483-1001'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LIVE_CHECKER = os.path.join(BASE_DIR, 'debug', 'capturas', '20261229_232641_094.png')


def _make_synthetic_grid(
    w: int = 1280,
    h: int = 720,
    tile_px: float = 80.0,
    blocked: set[tuple[int, int]] | None = None,
    stairs: set[tuple[int, int]] | None = None,
    mobs: set[tuple[int, int]] | None = None,
    free_only: set[tuple[int, int]] | None = None,
) -> NavGrid:
    blocked = blocked or set()
    stairs = stairs or set()
    mobs = mobs or set()
    ox = (w / 2.0 - 0.5 * tile_px) % tile_px
    oy = (h / 2.0 - 0.5 * tile_px) % tile_px
    pgx = int((w / 2.0 - ox) // tile_px)
    pgy = int((h / 2.0 - oy) // tile_px)

    cells: dict[tuple[int, int], int] = {}
    centers: dict[tuple[int, int], tuple[int, int]] = {}
    stair_pts: list[tuple[int, int]] = []
    for gy in range(9):
        for gx in range(16):
            rel = (gx - pgx, gy - pgy)
            tx = int(round(ox + (gx + 0.5) * tile_px))
            ty = int(round(oy + (gy + 0.5) * tile_px))
            centers[(gx, gy)] = (tx, ty)
            if free_only is not None and rel not in free_only and rel != (0, 0):
                cells[(gx, gy)] = CELL_BLOCKED
            elif rel in stairs:
                cells[(gx, gy)] = CELL_STAIR
                stair_pts.append((tx, ty))
            elif rel in blocked:
                cells[(gx, gy)] = CELL_BLOCKED
            elif rel in mobs:
                cells[(gx, gy)] = CELL_MOB
            else:
                cells[(gx, gy)] = CELL_FREE

    start = (pgx, pgy)
    cells[start] = CELL_FREE
    clearance = {
        c: sum(1 for dx, dy in _CARDINAL_DIRS if cells.get((c[0] + dx, c[1] + dy)) in (CELL_FREE, CELL_MOB))
        for c in cells
    }
    dist: dict[tuple[int, int], int] = {start: 0}
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    q: deque[tuple[int, int]] = deque([start])
    while q:
        cur = q.popleft()
        for dx, dy in _CARDINAL_DIRS:
            nb = (cur[0] + dx, cur[1] + dy)
            if nb not in dist and cells.get(nb) == CELL_FREE:
                dist[nb] = dist[cur] + 1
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
        stair_points=tuple(stair_pts),
    )


class TestNavGrid(unittest.TestCase):
    def test_l_corridor_openness_beats_dead_end(self) -> None:
        # East (dir 0): short 2-tile dead end.
        # West (dir 4): 2 tiles west then L-turn north into a wide hall!
        free = {
            (0, 0),
            (1, 0), (2, 0),  # dead end east (only 2 tiles)
            (-1, 0), (-2, 0),  # west corridor entrance
            (-2, -1), (-2, -2), (-2, -3),
            (-3, -1), (-3, -2), (-3, -3),
            (-4, -1), (-4, -2), (-4, -3),
            (-5, -1), (-5, -2), (-5, -3),
        }
        ng = _make_synthetic_grid(free_only=free)
        walk_pts, walk_open, _ = ng.extract_walk_directions(
            vision._COMPASS_DIRS, vision.is_safe_game_point
        )
        omap = dict(walk_open)
        self.assertIn(0, omap)
        self.assertIn(4, omap)
        self.assertGreater(omap[4], omap[0] * 3)

        # Even if heading East, engine must prefer the huge open L-corridor West over the dead end!
        eng = TrainerEngine(MacroConfig(farm_mode=True, nav_mode='explore'))
        eng._heading_dir = 0
        frame = vision.FrameAnalysis(
            width=1280,
            height=720,
            tile_px=80.0,
            has_target=False,
            target_box=None,
            target_dist=None,
            target_hp_pct=None,
            enemies=[],
            player_hp=1.0,
            player_mp=1.0,
            is_black_frame=False,
            walk_points=walk_pts,
            walk_openness=walk_open,
            hud_present=True,
        )
        eng.step(frame, now=1.0)
        act = eng.step(frame, now=10.0)
        self.assertEqual(act.kind, 'click')
        self.assertLess(act.x, 640, f'Expected West open L-corridor, got {act}')

    def test_mob_behind_pillar_returns_detour_waypoint_and_engine_uses_it(self) -> None:
        # 1-tile coffin/pillar directly East at (1, 0); mob at (2, 0) reachable by stepping around via (0, 1)/(1, 1)/(2, 1)!
        ng = _make_synthetic_grid(blocked={(1, 0)}, mobs={(2, 0)})
        mx, my = ng.centers[(ng.pgx + 2, ng.pgy)]
        reachable, steps, wp = ng.find_mob_route(mx, my, vision.is_safe_game_point)
        self.assertTrue(reachable)
        self.assertIsNotNone(steps)
        self.assertIsNotNone(wp, 'Expected corner detour waypoint around pillar')
        # Detour waypoint must NOT sit on the pillar (1, 0) or mob (2, 0)
        px_pil, py_pil = ng.centers[(ng.pgx + 1, ng.pgy)]
        self.assertGreater(hypot(wp[0] - px_pil, wp[1] - py_pil), 0.5 * ng.tile_px)

        mob = vision.Enemy(
            x=mx,
            y=my,
            dist_tiles=2.0,
            hp_pct=1.0,
            bar_bbox=(mx - 20, my - 40, mx + 20, my - 34),
            line_blocked=True,
            approach_xy=wp,
            path_steps=steps,
        )
        frame = vision.FrameAnalysis(
            width=1280,
            height=720,
            tile_px=80.0,
            has_target=False,
            target_box=None,
            target_dist=None,
            target_hp_pct=None,
            enemies=[mob],
            player_hp=1.0,
            player_mp=1.0,
            is_black_frame=False,
            blocked_points=((px_pil, py_pil),),
            hud_present=True,
        )
        eng = TrainerEngine(MacroConfig(farm_mode=True, mode='melee'))
        act = eng.step(frame, now=10.0)
        self.assertEqual(act.kind, 'click')
        self.assertEqual((act.x, act.y), wp)
        self.assertIn('Contornando', act.reason)

    def test_mob_behind_closed_wall_is_unreachable(self) -> None:
        # Full vertical wall sealing East half of the screen at gx = pgx + 1
        wall = {(1, dy) for dy in range(-5, 6)}
        ng = _make_synthetic_grid(blocked=wall, mobs={(3, 0)})
        mx, my = ng.centers[(ng.pgx + 3, ng.pgy)]
        reachable, steps, wp = ng.find_mob_route(mx, my, vision.is_safe_game_point)
        self.assertFalse(reachable)
        self.assertIsNone(steps)
        self.assertIsNone(wp)

    def test_staircase_blocks_corridor_and_routes_around(self) -> None:
        # Corridor blocked by staircase at (1, 0); mob at (2, 0) reachable only around (0,-1)->(1,-1)->(2,-1)
        ng = _make_synthetic_grid(stairs={(1, 0)}, mobs={(2, 0)})
        sx, sy = ng.centers[(ng.pgx + 1, ng.pgy)]
        mx, my = ng.centers[(ng.pgx + 2, ng.pgy)]
        walk_pts, _, blocked_pts = ng.extract_walk_directions(
            vision._COMPASS_DIRS, vision.is_safe_game_point
        )
        for _, wx, wy in walk_pts:
            self.assertGreaterEqual(hypot(wx - sx, wy - sy), ng.tile_px * 0.72)
        self.assertTrue(any(hypot(bx - sx, by - sy) < 4 for bx, by in blocked_pts))

        reachable, _, wp = ng.find_mob_route(mx, my, vision.is_safe_game_point)
        self.assertTrue(reachable)
        self.assertIsNotNone(wp)
        self.assertGreaterEqual(hypot(wp[0] - sx, wp[1] - sy), ng.tile_px * 0.72)

    def test_real_vampire_captures_and_overhead(self) -> None:
        paths = [
            (os.path.join(RB_DIR, '$RHVQDO4.png'), 1),
            (os.path.join(RB_DIR, '$R4T11S9.png'), 1),
            (LIVE_CHECKER, 0),
        ]
        tested = 0
        for p, expected_stairs in paths:
            if not os.path.isfile(p):
                continue
            tested += 1
            im = Image.open(p).convert('RGB')
            fa = vision.analyze_frame(im)
            self.assertEqual(len(fa.stair_points), expected_stairs, f'{os.path.basename(p)}: {fa.stair_points}')
            self.assertGreaterEqual(len(fa.walk_points), 1, os.path.basename(p))
            self.assertEqual(len(fa.walk_openness), len(fa.walk_points))
            for sx, sy in fa.stair_points:
                for _, wx, wy in fa.walk_points:
                    self.assertGreaterEqual(hypot(wx - sx, wy - sy), fa.tile_px * 0.72)

        if tested == 0:
            self.skipTest('No Vampire sample frames available')

        # Benchmark pure build_nav_grid + extract_walk_directions overhead on 20261229_232641_094.png
        if os.path.isfile(LIVE_CHECKER):
            im = Image.open(LIVE_CHECKER).convert('RGB')
            w, h = im.size
            tpx = h / 9.0
            px = im.load()
            arr = np.asarray(im, dtype=np.uint8)
            tg = vision._get_tile_library().build_grid(arr, tpx)
            fp = vision._sample_floor_palette(px, w, h, tpx)
            t0 = time.perf_counter()
            for _ in range(30):
                ng = build_nav_grid(
                    px, w, h, tpx,
                    floor_palette=fp, enemies=[], player_points=(),
                    tile_grid=tg,
                    obstacle_patch_fn=vision._is_obstacle_patch,
                    obstacle_override_fn=vision._tile_obstacle_override,
                )
                ng.extract_walk_directions(vision._COMPASS_DIRS, vision.is_safe_game_point)
            ms = (time.perf_counter() - t0) * 1000.0 / 30.0
            print(f'\n[benchmark] nav_grid build+extract avg: {ms:.2f} ms/frame')
            self.assertLess(ms, 10.0)

    def test_transient_spell_flash_without_net_movement_returns_blocked(self) -> None:
        eng = TrainerEngine(MacroConfig(farm_mode=False, ptrain_mode=True))
        base_sig = tuple([50] * 160)
        flash_sig = tuple([80] * 160)

        def _frame(sig: tuple[int, ...]) -> vision.FrameAnalysis:
            return vision.FrameAnalysis(
                width=1212,
                height=682,
                tile_px=682 / 9.0,
                has_target=False,
                target_box=None,
                target_dist=None,
                target_hp_pct=None,
                enemies=[],
                player_hp=1.0,
                player_mp=1.0,
                is_black_frame=False,
                terrain_sig=sig,
                walk_box=None,
                hud_present=True,
            )

        eng._begin_walk_track(_frame(base_sig), 876, 585, now=10.0)
        # Transient blue-fireball flash briefly spikes m_frame >= min_motion_score
        self.assertEqual(eng._check_walk_state(_frame(flash_sig), now=10.2), 'walking')
        # Flash fades back to exact same terrain (no walk_box ever appeared, net motion == 0)
        self.assertEqual(eng._check_walk_state(_frame(base_sig), now=10.4), 'walking')
        self.assertEqual(eng._check_walk_state(_frame(base_sig), now=12.0), 'blocked')


if __name__ == '__main__':
    unittest.main()
