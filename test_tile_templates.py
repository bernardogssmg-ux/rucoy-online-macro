"""Unit & integration checks for tile_templates.py on Vampire Dungeon screenshots."""
from __future__ import annotations

from math import hypot
import os
import time
import unittest
import numpy as np
from PIL import Image

from engine import MacroConfig, TrainerEngine
from tile_templates import TileLibrary
import vision

RB_DIR = r'E:\$RECYCLE.BIN\S-1-5-21-2499516052-22000574-2743790483-1001'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, 'templates')
SKELETON_SAMPLE = os.path.join(BASE_DIR, 'debug', 'capturas', '20261229_222145_866.png')


def _has_rb_frame(name: str) -> bool:
    return os.path.isfile(os.path.join(RB_DIR, name))


class TestTileTemplates(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = TileLibrary.load(TEMPLATES_DIR)

    def test_library_loads_all_categories(self) -> None:
        counts = self.lib.counts_by_category()
        self.assertGreaterEqual(counts.get('chao', 0), 1)
        self.assertGreaterEqual(counts.get('barreira', 0), 10)
        self.assertGreaterEqual(counts.get('escada', 0), 2)
        self.assertEqual(len(self.lib), sum(counts.values()))

    @unittest.skipUnless(_has_rb_frame('$RHVQDO4.png'), 'Recycle Bin sample not available')
    def test_detects_escada_descendo_in_hvqdo4(self) -> None:
        im = Image.open(os.path.join(RB_DIR, '$RHVQDO4.png')).convert('RGB')
        matches = self.lib.classify_image(im)
        stairs = [m for m in matches if m.category == 'escada']
        self.assertEqual(len(stairs), 1, f'Expected 1 stair, got {stairs}')
        s = stairs[0]
        self.assertEqual(s.template_name, 'escada_descendo')
        # Expected center near (528, 113)
        self.assertLess(abs(s.cx - 528), 20)
        self.assertLess(abs(s.cy - 113), 20)
        self.assertLess(s.mad, 8.0)

        chao = [m for m in matches if m.category == 'chao']
        barreira = [m for m in matches if m.category == 'barreira']
        self.assertGreaterEqual(len(chao), 15)
        self.assertGreaterEqual(len(barreira), 10)

    @unittest.skipUnless(_has_rb_frame('$R4T11S9.png'), 'Recycle Bin sample not available')
    def test_detects_escada_subindo_in_4t11s9(self) -> None:
        im = Image.open(os.path.join(RB_DIR, '$R4T11S9.png')).convert('RGB')
        matches = self.lib.classify_image(im)
        stairs = [m for m in matches if m.category == 'escada']
        self.assertEqual(len(stairs), 1, f'Expected 1 stair, got {stairs}')
        s = stairs[0]
        self.assertEqual(s.template_name, 'escada_subindo')
        # Expected center near (910, 566)
        self.assertLess(abs(s.cx - 910), 20)
        self.assertLess(abs(s.cy - 566), 20)
        self.assertLess(s.mad, 8.0)

    @unittest.skipUnless(_has_rb_frame('$R00DKUQ.png'), 'Recycle Bin sample not available')
    def test_zero_false_stairs_on_non_stair_frames(self) -> None:
        names = ['$R00DKUQ.png', '$ROMZXB8.png', '$RWK5FWE.png', '$R07SDBD.png']
        for name in names:
            path = os.path.join(RB_DIR, name)
            if not os.path.isfile(path):
                continue
            im = Image.open(path).convert('RGB')
            matches = self.lib.classify_image(im)
            stairs = [m for m in matches if m.category == 'escada']
            self.assertEqual(stairs, [], f'False stair in {name}: {stairs}')
            chao = [m for m in matches if m.category == 'chao']
            barreira = [m for m in matches if m.category == 'barreira']
            self.assertGreaterEqual(len(chao), 15, f'Too few chao in {name}')
            self.assertGreaterEqual(len(barreira), 5, f'Too few barreira in {name}')

    @unittest.skipUnless(_has_rb_frame('$RHVQDO4.png'), 'Recycle Bin sample not available')
    def test_resolution_invariance_866x487(self) -> None:
        im_orig = Image.open(os.path.join(RB_DIR, '$RHVQDO4.png')).convert('RGB')
        im_small = im_orig.resize((866, 487), Image.Resampling.BILINEAR)
        matches = self.lib.classify_image(im_small)
        stairs = [m for m in matches if m.category == 'escada']
        self.assertEqual(len(stairs), 1, f'Expected 1 stair at 866x487, got {stairs}')
        self.assertEqual(stairs[0].template_name, 'escada_descendo')
        scale_x = 866 / 1213
        scale_y = 487 / 683
        self.assertLess(abs(stairs[0].cx - 528 * scale_x), 18)
        self.assertLess(abs(stairs[0].cy - 113 * scale_y), 18)
        chao = [m for m in matches if m.category == 'chao']
        barreira = [m for m in matches if m.category == 'barreira']
        self.assertGreaterEqual(len(chao), 15)
        self.assertGreaterEqual(len(barreira), 10)

    @unittest.skipUnless(_has_rb_frame('$R00DKUQ.png'), 'Recycle Bin sample not available')
    def test_runtime_performance(self) -> None:
        im = Image.open(os.path.join(RB_DIR, '$R00DKUQ.png')).convert('RGB')
        arr = np.asarray(im, dtype=np.uint8)
        tile_px = im.height / 9.0
        # Warm-up
        self.lib.classify_frame(arr, tile_px)
        runs = 10
        t0 = time.perf_counter()
        for _ in range(runs):
            self.lib.classify_frame(arr, tile_px)
        ms = (time.perf_counter() - t0) * 1000.0 / runs
        print(f'\n[benchmark] 1213x683 classify_frame avg: {ms:.2f} ms/frame')
        self.assertLess(ms, 50.0)

    @unittest.skipUnless(_has_rb_frame('$RHVQDO4.png'), 'Recycle Bin sample not available')
    def test_build_grid_lookup_and_is_near_stair(self) -> None:
        im = Image.open(os.path.join(RB_DIR, '$RHVQDO4.png')).convert('RGB')
        arr = np.asarray(im, dtype=np.uint8)
        grid = self.lib.build_grid(arr, im.height / 9.0)
        self.assertEqual(len(grid.stair_points), 1)
        sx, sy = grid.stair_points[0]
        hit = grid.lookup(sx, sy)
        self.assertIsNotNone(hit)
        self.assertEqual(hit.category, 'escada')
        self.assertEqual(hit.template_name, 'escada_descendo')
        self.assertTrue(grid.is_near_stair(sx + 10, sy - 10, radius_tiles=0.68))
        self.assertFalse(grid.is_near_stair(sx + 200, sy + 200, radius_tiles=0.68))
        self.assertGreaterEqual(len(grid.barrier_points), 10)

    @unittest.skipUnless(_has_rb_frame('$RHVQDO4.png') and _has_rb_frame('$R4T11S9.png'), 'Recycle Bin samples not available')
    def test_vision_analyze_frame_blocks_stairs(self) -> None:
        for name, expected_xy in (('$RHVQDO4.png', (528, 113)), ('$R4T11S9.png', (910, 566))):
            im = Image.open(os.path.join(RB_DIR, name)).convert('RGB')
            fa = vision.analyze_frame(im)
            self.assertEqual(len(fa.stair_points), 1, f'{name}: {fa.stair_points}')
            sx, sy = fa.stair_points[0]
            self.assertLess(abs(sx - expected_xy[0]), 20)
            self.assertLess(abs(sy - expected_xy[1]), 20)
            self.assertTrue(
                any(hypot(bx - sx, by - sy) < fa.tile_px * 0.6 for bx, by in fa.blocked_points),
                f'{name}: stair {fa.stair_points[0]} missing from blocked_points',
            )
            for _, wx, wy in fa.walk_points:
                self.assertGreaterEqual(
                    hypot(wx - sx, wy - sy),
                    fa.tile_px * 0.72,
                    f'{name}: walk_point {(wx, wy)} too close to stair {(sx, sy)}',
                )

    @unittest.skipUnless(os.path.isfile(SKELETON_SAMPLE), 'Skeleton capture not available')
    def test_vision_analyze_frame_uncataloged_map_fallback(self) -> None:
        im = Image.open(SKELETON_SAMPLE).convert('RGB')
        fa = vision.analyze_frame(im)
        self.assertEqual(fa.stair_points, ())
        self.assertGreaterEqual(len(fa.blocked_points), 1)

    def test_engine_never_clicks_on_stair_point(self) -> None:
        cfg = MacroConfig(farm_mode=True, nav_mode='explore')
        eng = TrainerEngine(cfg)
        w, h = 866, 487
        tile_px = h / 9.0
        cx, cy = int(w / 2), int(h / 2)
        stair_x, stair_y = int(cx + 2 * tile_px), cy  # dir 0 (East)
        # Only East is offered in walk_points; East is also blocked by stair
        frame = vision.FrameAnalysis(
            width=w,
            height=h,
            tile_px=tile_px,
            has_target=False,
            target_box=None,
            target_dist=None,
            target_hp_pct=None,
            enemies=[],
            player_hp=1.0,
            player_mp=1.0,
            is_black_frame=False,
            walk_points=((0, stair_x, stair_y),),
            blocked_points=((stair_x, stair_y),),
            stair_points=((stair_x, stair_y),),
            hud_present=True,
        )
        act = eng.step(frame, now=10.0)
        if act.kind == 'click':
            self.assertGreaterEqual(hypot(act.x - stair_x, act.y - stair_y), tile_px * 0.72)

    def test_checkered_floor_classified_as_chao(self) -> None:
        lib = TileLibrary.load(TEMPLATES_DIR)
        chao_dir = os.path.join(TEMPLATES_DIR, 'vampire', 'chao')
        for fname in ('chao_quadriculado.png', 'chao_quadriculado_inv.png'):
            path = os.path.join(chao_dir, fname)
            self.assertTrue(os.path.isfile(path), f'Missing {path}')
            tile = np.asarray(Image.open(path).convert('RGB'), dtype=np.uint8)
            # Tile 4x4 into a synthetic 304x304 frame (tile_px = 76) to verify full grid classification
            # (pure checkerboards have no grout lines, so phase alignment may shift ~2px -> allow MAD < 8.0)
            tiled = np.tile(tile, (4, 4, 1))
            grid = lib.build_grid(tiled, tile_px=76.0, skip_hud=False, skip_player_center=False)
            self.assertGreaterEqual(len(grid.matches), 4)
            for m in grid.matches:
                self.assertEqual(m.category, 'chao', f'{fname}: unexpected {m}')
                self.assertLess(m.mad, 8.0, f'{fname}: high MAD {m.mad:.2f}')

    def test_live_checkered_room_232641_recognizes_quadriculado(self) -> None:
        sample = os.path.join(BASE_DIR, 'debug', 'capturas', '20261229_232641_094.png')
        if not os.path.isfile(sample):
            self.skipTest('Live capture 20261229_232641_094.png not available')
        lib = vision.reload_tile_library()
        im = Image.open(sample).convert('RGB')
        arr = np.asarray(im, dtype=np.uint8)
        g = lib.build_grid(arr, im.height / 9.0)
        quads = [
            m for m in g.matches
            if m.category == 'chao' and 'quadriculado' in m.template_name
        ]
        self.assertGreaterEqual(len(quads), 8, f'Expected >= 8 checkered tiles, got {len(quads)}')
        fa = vision.analyze_frame(im)
        self.assertEqual(fa.stair_points, ())
        open_checker_centers = (
            (758, 341), (834, 341),
            (758, 417), (834, 417),
            (758, 493), (834, 493),
        )
        for ox, oy in open_checker_centers:
            self.assertFalse(
                any(hypot(bx - ox, by - oy) < 0.45 * fa.tile_px for bx, by in fa.blocked_points),
                f'Open checkered center {(ox, oy)} erroneously blocked in fa.blocked_points',
            )

    def test_djinn_templates_classify_earth_mud_transitions_trees_and_blue_fireballs(self) -> None:
        upl = r'C:\Users\Bernardo\.gemini\antigravity\brain\e208e764-7267-4fdf-8a63-88f25abf49e4\.user_uploaded'
        img1_p = os.path.join(upl, 'media_1798599283767_d87ccf26.jpg')
        img2_p = os.path.join(upl, 'media_1798599348660_b9655665.jpg')
        img3_p = os.path.join(upl, 'media_1798599358123_98a92b50.png')
        img4_p = os.path.join(upl, 'media_1798599374261_a9ed756f.png')
        if not all(os.path.isfile(p) for p in (img1_p, img2_p, img3_p, img4_p)):
            self.skipTest('Uploaded Djinn screenshots not available')

        lib = vision.reload_tile_library()
        djinn_chao = [t for t in lib.templates if t.biome == 'djinn' and t.category == 'chao']
        djinn_bar = [t for t in lib.templates if t.biome == 'djinn' and t.category == 'barreira']
        self.assertGreaterEqual(len(djinn_chao), 8)
        self.assertGreaterEqual(len(djinn_bar), 3)

        # 1) All 4 images produce ZERO false stairs
        for p in (img1_p, img2_p, img3_p, img4_p):
            im = Image.open(p).convert('RGB')
            g = lib.build_grid(np.asarray(im, dtype=np.uint8), 76.0, skip_hud=False, skip_player_center=False)
            self.assertEqual(g.stair_points, (), f'False stair in {os.path.basename(p)}')

        # 2) Direct tile checks on exact Djinn PNG templates (earth, mud, bones, blue fireballs = chao; trees = barreira)
        djinn_dir = os.path.join(TEMPLATES_DIR, 'djinn')
        orig_phase = lib.estimate_grid_phase
        lib.estimate_grid_phase = staticmethod(lambda _a, _t: (0.0, 0.0))
        try:
            for fn in ('chao_terra_escura.png', 'chao_lama.png', 'chao_ossos_cruzados.png', 'chao_ossos_pilha.png', 'chao_bola_azul_lama.png', 'chao_bola_azul_terra.png', 'chao_bola_azul_borda.png'):
                arr = np.asarray(Image.open(os.path.join(djinn_dir, 'chao', fn)).convert('RGB'), dtype=np.uint8)
                g = lib.build_grid(arr, 76.0, skip_hud=False, skip_player_center=False)
                self.assertEqual(len(g.matches), 1, f'{fn}: {g.matches}')
                self.assertEqual(g.matches[0].category, 'chao', f'{fn}: {g.matches}')
                self.assertLess(g.matches[0].mad, 1.0, f'{fn}: {g.matches}')

            for fn in ('arvore_morta_interior.png', 'arvore_morta_base.png', 'arvore_morta_topo.png'):
                arr = np.asarray(Image.open(os.path.join(djinn_dir, 'barreira', fn)).convert('RGB'), dtype=np.uint8)
                g = lib.build_grid(arr, 76.0, skip_hud=False, skip_player_center=False)
                self.assertEqual(len(g.matches), 1, f'{fn}: {g.matches}')
                self.assertEqual(g.matches[0].category, 'barreira', f'{fn}: {g.matches}')
                self.assertLess(g.matches[0].mad, 1.0, f'{fn}: {g.matches}')
        finally:
            lib.estimate_grid_phase = orig_phase

        # 3) All 5 blue fireballs in img4 are universally passable (even shifted off-grid!)
        im4 = Image.open(img4_p).convert('RGB')
        px4 = im4.load()
        w4, h4 = im4.size
        fb_centers = [(89, 145), (165, 67), (165, 145), (241, 145), (165, 221)]
        for fx, fy in fb_centers:
            self.assertTrue(vision._is_blue_spell_patch(px4, w4, h4, fx, fy, 76.0), f'Missed fireball at {(fx, fy)}')
            self.assertFalse(vision._is_obstacle_patch(px4, w4, h4, fx, fy, 76.0, ((77, 65, 16),), for_walk=True))
            # Shifted by +8, -6 px (mid-step sliding)
            self.assertFalse(vision._is_obstacle_patch(px4, w4, h4, fx + 8, fy - 6, 76.0, ((66, 61, 41),), for_walk=True))

        # 4) Blue lake color (56, 96, 168) is NOT misclassified as a blue fireball
        lake = Image.new('RGB', (100, 100), (56, 96, 168))
        self.assertFalse(vision._is_blue_spell_patch(lake.load(), 100, 100, 50, 50, 76.0))

    def test_djinn_dual_floor_palette_unblocks_all_earth_mud_seams(self) -> None:
        upl = r'C:\Users\Bernardo\.gemini\antigravity\brain\e208e764-7267-4fdf-8a63-88f25abf49e4\.user_uploaded'
        img1_p = os.path.join(upl, 'media_1798599283767_d87ccf26.jpg')
        if not os.path.isfile(img1_p):
            self.skipTest('Uploaded Djinn screenshot not available')

        lib = vision.reload_tile_library()
        djinn_rgbs = lib._biome_floor_rgbs.get('djinn', ())
        self.assertGreaterEqual(len(djinn_rgbs), 2, f'Expected earth+mud RGBs, got {djinn_rgbs}')
        has_earth = any(abs(r - 66) + abs(g - 61) + abs(b - 41) <= 12 for r, g, b in djinn_rgbs)
        has_mud = any(abs(r - 77) + abs(g - 65) + abs(b - 16) <= 12 for r, g, b in djinn_rgbs)
        self.assertTrue(has_earth and has_mud, f'Missing earth or mud in {djinn_rgbs}')
        # High-contrast blue fireball / bones must NOT pollute plain floor RGBs
        self.assertFalse(any(b > 120 for _, _, b in djinn_rgbs))

        im1 = Image.open(img1_p).convert('RGB')
        a1 = np.asarray(im1, dtype=np.int16)
        g = lib.build_grid(np.asarray(im1, dtype=np.uint8), 76.0, skip_hud=False, skip_player_center=False)
        self.assertEqual(g.dominant_biome, 'djinn')
        self.assertEqual(g.biome_floor_rgbs, djinn_rgbs)

        px1 = im1.load()
        w1, h1 = im1.size
        seam_pts = []
        for y in range(60, 420, 20):
            for x in range(300, 680, 20):
                sub = a1[y - 18:y + 18, x - 18:x + 18]
                has_m = ((sub[:, :, 2] < 24) & (sub[:, :, 0] > 60)).mean() > 0.15
                has_e = ((sub[:, :, 2] > 32) & (sub[:, :, 2] < 50) & (sub[:, :, 0] > 55)).mean() > 0.15
                if has_m and has_e:
                    seam_pts.append((x, y))
        self.assertGreaterEqual(len(seam_pts), 20)
        for sx, sy in seam_pts:
            self.assertFalse(
                vision._is_obstacle_patch(px1, w1, h1, sx, sy, 76.0, djinn_rgbs, for_walk=True),
                f'Seam point {(sx, sy)} falsely blocked with dual Djinn floor palette',
            )

    def test_live_djinn_002336_phase_detects_all_dead_trees_and_blocks_876_585(self) -> None:
        sample = os.path.join(BASE_DIR, 'debug', 'capturas', '20261230_002336_864.png')
        if not os.path.isfile(sample):
            self.skipTest('Live capture 20261230_002336_864.png not available')
        lib = vision.reload_tile_library()
        im = Image.open(sample).convert('RGB')
        arr = np.asarray(im, dtype=np.uint8)
        g = lib.build_grid(arr, im.height / 9.0)
        self.assertEqual(g.dominant_biome, 'djinn')
        bar_cnt = sum(1 for m in g.matches if m.category == 'barreira')
        self.assertGreaterEqual(bar_cnt, 40, f'Expected >= 40 dead-tree barriers, got {bar_cnt}')
        fa = vision.analyze_frame(im)
        for _, wx, wy in fa.walk_points:
            self.assertGreaterEqual(
                hypot(wx - 876, wy - 585),
                0.45 * fa.tile_px,
                f'walk_point {(wx, wy)} still lands on trapped dead-tree tile (876, 585)',
            )


if __name__ == '__main__':
    unittest.main()
