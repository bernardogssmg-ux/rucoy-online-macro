import io
import os
import subprocess
import unittest
from unittest.mock import MagicMock, patch
from PIL import Image, ImageDraw

from engine import MacroConfig, SC_E, SC_Q, SC_W, TrainerEngine
from vision import (
    Enemy,
    FrameAnalysis,
    _sample_floor_palette,
    analyze_frame,
    is_safe_game_point,
    terrain_motion,
)
import adb_io
import macro
import win32_io

REAL_SCREENSHOT = (
    r"C:\Users\Bernardo\.gemini\antigravity\brain"
    r"\b1bd9989-6f95-45b5-b5da-6652d4344f42\.user_uploaded"
    r"\media_1796751677464_66a29726.jpg"
)
REAL_SLIVER_CROP = (
    r"C:\Users\Bernardo\.gemini\antigravity\brain"
    r"\b1bd9989-6f95-45b5-b5da-6652d4344f42\.user_uploaded"
    r"\media_1796778441369_21e55a07.png"
)


def _blank_hud_frame(w: int = 1280, h: int = 720) -> Image.Image:
    # Background mid-gray/brown terrain so black-frame detector does not trigger
    img = Image.new("RGB", (w, h), (55, 50, 45))
    draw = ImageDraw.Draw(img)
    x_start = max(1, int(w * 0.005))
    x_end = max(x_start + 10, int(w * 0.310))
    # Full HUD HP and MP bars
    draw.rectangle([x_start, int(h * 0.008), x_end, int(h * 0.050)], fill=(210, 30, 30))
    draw.rectangle([x_start, int(h * 0.062), x_end, int(h * 0.068)], fill=(30, 150, 220))
    return img


class TestVision(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(REAL_SCREENSHOT), "External screenshot fixture unavailable")
    def test_real_screenshot(self) -> None:
        img = Image.open(REAL_SCREENSHOT)
        res = analyze_frame(img)

        self.assertFalse(res.is_black_frame)
        self.assertTrue(res.has_target)
        self.assertEqual(len(res.enemies), 4)
        self.assertGreaterEqual(res.player_hp, 0.95)
        self.assertGreaterEqual(res.player_mp, 0.95)

        # Right skeleton has a damaged yellow bar (50%..80% HP)
        right_enemies = [e for e in res.enemies if e.x > res.width / 2]
        self.assertTrue(
            any(0.50 <= e.hp_pct <= 0.80 for e in right_enemies),
            f"Expected right skeleton HP in [0.50, 0.80], got {right_enemies}",
        )

        # Player center HP bar must not be reported as an enemy
        self.assertTrue(all(e.dist_tiles >= 0.45 for e in res.enemies))

        # Red potion on ground (no gray track) must not be detected as an enemy
        for e in res.enemies:
            self.assertGreaterEqual(e.hp_pct, 0.05)

    def test_low_red_bar_vs_potion_and_solid_blob(self) -> None:
        img = _blank_hud_frame(1280, 720)
        draw = ImageDraw.Draw(img)
        tile_px = 720 / 9.0  # 80px
        full_w = int(tile_px * 0.90)  # 72px

        # 1) Synthetic <25% red HP bar + gray empty track at (400, 240)
        bx, by = 400, 240
        red_w = 12  # ~17% of 72px
        draw.rectangle([bx, by, bx + red_w - 1, by + 5], fill=(215, 30, 30))
        draw.rectangle([bx + red_w, by, bx + full_w - 1, by + 5], fill=(105, 105, 108))

        # 2) Standalone small red potion blob (15x10) with no gray track
        draw.rectangle([800, 300, 814, 309], fill=(220, 25, 25))

        # 3) Solid red 64x64 blob (must NOT trigger hollow target box)
        draw.rectangle([900, 420, 963, 483], fill=(220, 25, 25))

        res = analyze_frame(img)
        self.assertFalse(res.has_target)
        self.assertEqual(len(res.enemies), 1)
        self.assertLess(res.enemies[0].hp_pct, 0.35)
        self.assertAlmostEqual(res.enemies[0].bar_bbox[0], bx, delta=4)

    def test_rejects_half_covered_player_and_cyan_named_players(self) -> None:
        img = _blank_hud_frame(1280, 720)
        draw = ImageDraw.Draw(img)
        tile_px = 720 / 9.0  # 80px
        full_w = int(tile_px * 0.90)  # 72px

        # 1) Half-covered center player HP bar (no gray track, ~28px wide near center head)
        draw.rectangle([620, 310, 648, 314], fill=(40, 210, 40))

        # 2) Other player outside deadzone with full green bar AND cyan name (109, 181, 231) above
        px1, py1 = 300, 260
        draw.rectangle([px1, py1, px1 + full_w - 1, py1 + 5], fill=(40, 210, 40))
        # Draw cyan name stripes centered above [px1 .. px1 + full_w]
        draw.rectangle([px1 + 12, py1 - 24, px1 + full_w - 12, py1 - 12], fill=(109, 181, 231))

        # 3) Legitimate monster with white name at (900, 260)
        mx1, my1 = 900, 260
        draw.rectangle([mx1, my1, mx1 + full_w - 1, my1 + 5], fill=(40, 210, 40))
        draw.rectangle([mx1 + 12, my1 - 24, mx1 + full_w - 12, my1 - 12], fill=(240, 240, 240))

        res = analyze_frame(img)
        self.assertEqual(len(res.enemies), 1)
        self.assertAlmostEqual(res.enemies[0].bar_bbox[0], mx1, delta=4)

    def test_is_safe_game_point_rejects_hud_chat_and_deadzone(self) -> None:
        w, h = 1280, 720
        tile_px = h / 9.0

        # Rejects bottom edge, left potions, right weapons, top icons, and center deadzone
        self.assertFalse(is_safe_game_point(w * 0.50, h * 0.97, w, h, tile_px))
        self.assertFalse(is_safe_game_point(w * 0.06, h * 0.50, w, h, tile_px))
        self.assertFalse(is_safe_game_point(w * 0.94, h * 0.50, w, h, tile_px))
        self.assertFalse(is_safe_game_point(w * 0.80, h * 0.08, w, h, tile_px))
        self.assertFalse(is_safe_game_point(w / 2.0 + 15, h / 2.0 + 10, w, h, tile_px))

        # Walk margin is stricter near bottom edge / side buttons
        self.assertFalse(is_safe_game_point(w * 0.50, h * 0.93, w, h, tile_px, for_walk=True))
        self.assertFalse(is_safe_game_point(w * 0.107, h * 0.50, w, h, tile_px, for_walk=True))
        self.assertFalse(is_safe_game_point(w * 0.91, h * 0.50, w, h, tile_px, for_walk=True))

        # Accepts expanded open game area points
        self.assertTrue(is_safe_game_point(w * 0.68, h * 0.50, w, h, tile_px, for_walk=True))
        self.assertTrue(is_safe_game_point(w * 0.50, h * 0.88, w, h, tile_px, for_walk=True))
        self.assertTrue(is_safe_game_point(w * 0.12, h * 0.50, w, h, tile_px, for_walk=True))
        self.assertTrue(is_safe_game_point(w * 0.89, h * 0.50, w, h, tile_px, for_walk=True))

    @unittest.skipUnless(os.path.exists(REAL_SLIVER_CROP), "External sliver fixture unavailable")
    def test_real_tiny_red_sliver_crop_detected_and_attacked(self) -> None:
        crop = Image.open(REAL_SLIVER_CROP).convert("RGB")
        # 1760x990 => tile_px = 110.0, matching the crop's 99px skeleton HP bar
        frame = Image.new("RGB", (1760, 990), (77, 65, 15))
        draw = ImageDraw.Draw(frame)
        x_start = max(1, int(1760 * 0.005))
        x_end = max(x_start + 10, int(1760 * 0.310))
        draw.rectangle([x_start, int(990 * 0.008), x_end, int(990 * 0.050)], fill=(210, 30, 30))
        draw.rectangle([x_start, int(990 * 0.062), x_end, int(990 * 0.068)], fill=(30, 150, 220))

        paste_x, paste_y = 680, 390
        frame.paste(crop, (paste_x, paste_y))

        res = analyze_frame(frame)
        self.assertEqual(len(res.enemies), 1)
        self.assertLessEqual(res.enemies[0].hp_pct, 0.06)

        engine = TrainerEngine(MacroConfig(mode="melee"))
        act = engine.step(res, 10.0)
        self.assertEqual(act.kind, "click")
        self.assertEqual((act.x, act.y), (res.enemies[0].x, res.enemies[0].y))

        # Replace the sliver red pixels with neutral gray (0-pixel red / 1-HP framed gray bar)
        px = frame.load()
        for y in range(paste_y + 62, paste_y + 73):
            for x in range(paste_x + 58, paste_x + 63):
                r, g, b = px[x, y]
                if r > 150 and g < 90 and b < 90:
                    px[x, y] = (104, 106, 106)

        res_gray = analyze_frame(frame)
        self.assertEqual(len(res_gray.enemies), 1)
        self.assertLessEqual(res_gray.enemies[0].hp_pct, 0.06)

    @unittest.skipUnless(os.path.exists(REAL_SLIVER_CROP), "External sliver fixture unavailable")
    def test_low_red_hp_bar_above_target_box_never_reclicks_mob(self) -> None:
        crop = Image.open(REAL_SLIVER_CROP).convert("RGB")
        frame = Image.new("RGB", (1760, 990), (77, 65, 15))
        draw = ImageDraw.Draw(frame)
        x_start = max(1, int(1760 * 0.005))
        x_end = max(x_start + 10, int(1760 * 0.310))
        draw.rectangle([x_start, int(990 * 0.008), x_end, int(990 * 0.050)], fill=(210, 30, 30))
        draw.rectangle([x_start, int(990 * 0.062), x_end, int(990 * 0.068)], fill=(30, 150, 220))

        paste_x, paste_y = 680, 390
        frame.paste(crop, (paste_x, paste_y))

        # Draw a hollow 110x110 red target box 8px below the HP bar (HP bar is at y=453..461, x=739..838)
        bx1, by1, bx2, by2 = 734, 469, 844, 579
        for t in range(4):
            draw.rectangle([bx1 + t, by1 + t, bx2 - t, by2 - t], outline=(200, 40, 45))
        # Cover ~30% of the right edge with white "Skeleton" text pixels
        draw.rectangle([bx2 - 4, by1 + 30, bx2 + 1, by1 + 65], fill=(250, 250, 250))

        res = analyze_frame(frame)
        self.assertTrue(res.has_target)
        self.assertEqual(len(res.enemies), 1)

        engine = TrainerEngine(MacroConfig(mode="melee"))
        self.assertEqual(engine.step(res, 10.0).kind, "none")

        # Even if 1 single frame temporarily loses target_box (0.3s later), engine must NOT re-click!
        lost_one_frame = FrameAnalysis(
            width=res.width,
            height=res.height,
            tile_px=res.tile_px,
            has_target=False,
            target_box=None,
            target_dist=None,
            target_hp_pct=None,
            enemies=res.enemies,
            player_hp=res.player_hp,
            player_mp=res.player_mp,
            is_black_frame=False,
            terrain_sig=res.terrain_sig,
        )
        act_flicker = engine.step(lost_one_frame, 10.3)
        self.assertEqual(act_flicker.kind, "none")

    def test_chameleon_floor_blocks_stone_wall_and_stairs_on_brown_dirt(self) -> None:
        img = Image.new("RGB", (1280, 720), (77, 65, 15))
        draw = ImageDraw.Draw(img)
        x_start = max(1, int(1280 * 0.005))
        x_end = max(x_start + 10, int(1280 * 0.310))
        draw.rectangle([x_start, int(720 * 0.008), x_end, int(720 * 0.050)], fill=(210, 30, 30))
        draw.rectangle([x_start, int(720 * 0.062), x_end, int(720 * 0.068)], fill=(30, 150, 220))

        # East (dir 0): gray stone wall (115, 115, 115) covering 1.6t..3.2t
        draw.rectangle([750, 280, 960, 440], fill=(115, 115, 115))
        # West (dir 4): stair/hole pattern (alternating dark pit + gray stone strips)
        for sx in range(340, 530, 6):
            color = (10, 10, 10) if ((sx // 6) % 2 == 0) else (120, 120, 120)
            draw.rectangle([sx, 280, sx + 5, 440], fill=color)

        res = analyze_frame(img)
        open_dirs = {d for d, _, _ in res.walk_points}
        self.assertNotIn(0, open_dirs)
        self.assertNotIn(4, open_dirs)
        self.assertIn(2, open_dirs)  # North brown dirt open
        self.assertIn(6, open_dirs)  # South brown dirt open
        self.assertGreater(len(res.blocked_points), 0)

    def test_split_hp_bar_deduplicated_and_pk_skull_detected(self) -> None:
        img = _blank_hud_frame(1280, 720)
        draw = ImageDraw.Draw(img)

        # 1) Monster at (800, 260) with green HP bar split in 2 halves by "-15" damage text
        draw.rectangle([800, 260, 824, 265], fill=(40, 210, 40))
        draw.rectangle([835, 260, 859, 265], fill=(40, 210, 40))
        draw.rectangle([860, 260, 871, 265], fill=(105, 105, 108))
        draw.rectangle([812, 238, 860, 250], fill=(240, 240, 240))

        # 2) PK player at (360, 260) with orange/red PK skull/name above bar
        draw.rectangle([360, 260, 431, 265], fill=(40, 210, 40))
        draw.rectangle([370, 238, 420, 252], fill=(235, 70, 20))

        res = analyze_frame(img)
        self.assertTrue(res.danger_pk)
        self.assertEqual(len(res.enemies), 1)
        self.assertGreater(res.enemies[0].x, 750)

        engine = TrainerEngine(MacroConfig(alert_on_pk=True, auto_hp=False))
        act = engine.step(res, now=10.0)
        self.assertTrue(act.alert)
        self.assertEqual(act.kind, "click")
        self.assertGreater(abs(act.x - 395), 40)  # Walks away instead of clicking PK player

    def test_hud_loot_hand_button_detected_only_with_dark_box(self) -> None:
        w, h = 1024, 576
        img = _blank_hud_frame(w, h)
        draw = ImageDraw.Draw(img)
        # Bright dirt terrain across playfield so only the HUD button box is dark
        draw.rectangle([0, int(h * 0.12), w - 1, h - 1], fill=(115, 100, 45))

        res_empty = analyze_frame(img)
        self.assertIsNone(res_empty.loot_button)

        # Orange cluster on bright terrain WITHOUT dark button background -> ignored
        draw.rectangle([965, 112, 1008, 175], fill=(248, 153, 63))
        res_no_box = analyze_frame(img)
        self.assertIsNone(res_no_box.loot_button)

        # Dark semi-transparent HUD box with orange hand silhouette -> detected
        draw.rectangle([952, 96, 1023, 192], fill=(34, 29, 7), outline=(38, 38, 38), width=3)
        draw.rectangle([965, 112, 1008, 175], fill=(248, 153, 63))
        res_hand = analyze_frame(img)
        self.assertIsNotNone(res_hand.loot_button)
        lx, ly = res_hand.loot_button
        self.assertLessEqual(abs(lx - 986), 4)
        self.assertLessEqual(abs(ly - 143), 4)

    def test_floor_color_blocks_stairs_walls_and_off_ray_obstacles(self) -> None:
        w, h = 1024, 576
        tile = 64.0
        # 1) Stair-UP (104,131,96) ~1.8t East on dark green floor (44,56,41), plus off-ray stair at SW
        img_up = _blank_hud_frame(w, h)
        d_up = ImageDraw.Draw(img_up)
        d_up.rectangle([0, int(h * 0.12), w - 1, h - 1], fill=(44, 56, 41))
        d_up.rectangle([595, 256, 658, 319], outline=(38, 38, 38), width=2)
        for i, top_y in enumerate((278, 272, 266, 260)):
            bx = 599 + i * 15
            d_up.rectangle([bx, top_y, bx + 12, 312 - i * 3], fill=(104, 131, 96))
        # Off-ray stair tile at (cx - 2t, cy + 1t) -> ~(384, 352)
        d_up.rectangle([352, 320, 415, 383], fill=(38, 38, 38))
        for i, top_y in enumerate((328, 334, 340, 346)):
            bx = 356 + i * 15
            d_up.rectangle([bx, top_y, bx + 12, 376], fill=(104, 131, 96))
        # Mob behind East stair (~3.5t East)
        d_up.rectangle([702, 240, 770, 246], fill=(30, 186, 74))

        res_up = analyze_frame(img_up)
        open_dirs = {d for d, _, _ in res_up.walk_points}
        self.assertNotIn(0, open_dirs)  # East ray blocked by stair-UP
        self.assertTrue(
            any(abs(bx - 627) <= tile * 0.85 and abs(by - 288) <= tile * 0.85 for bx, by in res_up.blocked_points),
            f"East stair should be in blocked_points: {res_up.blocked_points}",
        )
        self.assertTrue(
            any(abs(bx - 384) <= tile * 0.75 and abs(by - 352) <= tile * 0.75 for bx, by in res_up.blocked_points),
            f"Off-ray SW stair should be in blocked_points via tile grid: {res_up.blocked_points}",
        )
        self.assertTrue(any(e.x > 680 and e.line_blocked for e in res_up.enemies))

        # 2) Stair-DOWN (75,100,123) on dark green floor (44,56,41)
        img_dn = _blank_hud_frame(w, h)
        d_dn = ImageDraw.Draw(img_dn)
        d_dn.rectangle([0, int(h * 0.12), w - 1, h - 1], fill=(44, 56, 41))
        d_dn.rectangle([595, 256, 658, 319], fill=(38, 38, 38))
        for i, top_y in enumerate((264, 270, 276, 282)):
            bx = 599 + i * 15
            d_dn.rectangle([bx, top_y, bx + 11, 310], fill=(75, 100, 123))

        res_dn = analyze_frame(img_dn)
        self.assertNotIn(0, {d for d, _, _ in res_dn.walk_points})
        self.assertTrue(
            any(abs(bx - 627) <= tile * 0.85 and abs(by - 288) <= tile * 0.85 for bx, by in res_dn.blocked_points)
        )

        # 3) Gray stair (77,77,77 + 36,36,36) on dark gray dungeon floor (61,61,61)
        img_gr = _blank_hud_frame(w, h)
        d_gr = ImageDraw.Draw(img_gr)
        d_gr.rectangle([0, int(h * 0.12), w - 1, h - 1], fill=(61, 61, 61))
        d_gr.rectangle([595, 256, 658, 319], fill=(36, 36, 36))
        for i, top_y in enumerate((262, 268, 274, 280)):
            bx = 599 + i * 15
            d_gr.rectangle([bx, top_y, bx + 11, 314], fill=(77, 77, 77))

        res_gr = analyze_frame(img_gr)
        self.assertNotIn(0, {d for d, _, _ in res_gr.walk_points})
        self.assertTrue(
            any(abs(bx - 627) <= tile * 0.85 and abs(by - 288) <= tile * 0.85 for bx, by in res_gr.blocked_points)
        )

        # 4) Engine ignores mob behind stair and walks on a safe open ray (never toward East stair/mob)
        eng = TrainerEngine(MacroConfig(mode="melee"))
        eng.step(res_up, now=0.0)
        act_walk = eng.step(res_up, now=1.2)
        self.assertEqual(act_walk.kind, "click")
        self.assertFalse(abs(act_walk.x - 627) < tile and abs(act_walk.y - 288) < tile)
        self.assertFalse(abs(act_walk.x - 736) < tile and abs(act_walk.y - 281) < tile)

    def test_player_tile_floor_sampling_and_two_tone_textured_floor(self) -> None:
        w, h = 1024, 576
        tile = 64.0
        # 1) Two-tone textured grass ((100,98,43) + (72,69,28)) with wall, tree, and dark dungeon floor
        img = _blank_hud_frame(w, h)
        d = ImageDraw.Draw(img)
        d.rectangle([0, int(h * 0.12), w - 1, h - 1], fill=(100, 98, 43))
        for gy in range(int(h * 0.12), h, 8):
            for gx in range(0, w, 12):
                d.rectangle([gx, gy, gx + 4, gy + 3], fill=(72, 69, 28))
        # South stone wall (104,128,96) + dark dungeon floor (44,56,41)
        d.rectangle([0, 380, w - 1, 430], fill=(104, 128, 96))
        d.rectangle([0, 431, w - 1, h - 1], fill=(44, 56, 41))
        # West tree (156,92,33)
        d.rectangle([280, 240, 360, 340], fill=(156, 92, 33))

        res = analyze_frame(img)
        walk_map = {d_i: (wx, wy) for d_i, wx, wy in res.walk_points}
        self.assertIn(0, walk_map)  # East grass open
        self.assertIn(2, walk_map)  # North grass open
        # West ray stops before the tree at x=360 (never crosses onto or past tree)
        self.assertTrue(4 not in walk_map or walk_map[4][0] > 360)
        self.assertNotIn(6, walk_map)  # South wall/dungeon blocked
        self.assertTrue(any(abs(bx - 320) <= tile and abs(by - 290) <= tile for bx, by in res.blocked_points))
        self.assertTrue(any(by >= 370 for _, by in res.blocked_points))

        # 2) Narrow ledge: player tile (54,72,88) surrounded by walls (75,100,123) and void (0,0,0)
        img_ledge = Image.new("RGB", (w, h), (0, 0, 0))
        dl = ImageDraw.Draw(img_ledge)
        cx, cy = w // 2, h // 2
        dl.rectangle([cx - 120, cy - 34, cx + 120, cy + 34], fill=(54, 72, 88))
        dl.rectangle([cx - 220, cy - 120, cx + 220, cy - 35], fill=(75, 100, 123))
        dl.rectangle([cx - 220, cy + 35, cx + 220, cy + 120], fill=(75, 100, 123))
        pal = _sample_floor_palette(img_ledge.load(), w, h, tile)
        self.assertTrue(pal, "Expected non-empty palette on narrow ledge")
        self.assertLessEqual(
            abs(pal[0][0] - 54) + abs(pal[0][1] - 72) + abs(pal[0][2] - 88),
            12,
            f"Expected player-tile floor (54,72,88), got {pal}",
        )

    def test_fire_brazier_and_circular_glow_never_detected_as_target(self) -> None:
        frame = _blank_hud_frame(1728, 972)  # tile_px = 108.0
        draw = ImageDraw.Draw(frame)

        # 1) Fire brazier halo matching the real sprite RGBs and dimensions
        fx, fy = 1068, 488
        draw.ellipse([fx - 42, fy - 42, fx + 42, fy + 42], fill=(179, 74, 0))
        draw.ellipse([fx - 27, fy - 27, fx + 27, fy + 27], fill=(220, 146, 0))
        draw.rectangle([fx - 8, fy - 14, fx + 8, fy + 2], fill=(255, 187, 0))
        draw.rectangle([fx - 5, fy + 4, fx + 5, fy + 44], fill=(61, 61, 61))

        # 2) Hollow pure-crimson circular ring (must fail square-corner check)
        rx, ry = 650, 488
        draw.ellipse([rx - 44, ry - 44, rx + 44, ry + 44], outline=(204, 49, 45), width=12)

        res = analyze_frame(frame)
        self.assertFalse(res.has_target)
        self.assertIsNone(res.target_box)

        # 3) Real crimson square target box on the tile immediately East of the brazier
        draw.rectangle([1122, 434, 1230, 542], outline=(204, 49, 45), width=4)
        res2 = analyze_frame(frame)
        self.assertTrue(res2.has_target)
        self.assertIsNotNone(res2.target_box)
        self.assertLessEqual(abs((res2.target_box[0] + res2.target_box[2]) / 2 - 1176), 6)

    def test_green_scenery_and_gold_coins_never_detected_as_enemies(self) -> None:
        frame = _blank_hud_frame(1280, 720)  # tile_px = 80.0
        draw = ImageDraw.Draw(frame)
        # 1) Pine tree teal bands (0, 168, 112)
        draw.rectangle([240, 200, 310, 206], fill=(0, 168, 112))
        # 2) Swamp border & slime puddle dull green (72, 152, 72) + tiny bright ripple (30, 186, 74)
        draw.rectangle([380, 220, 452, 226], fill=(72, 152, 72))
        draw.rectangle([400, 250, 412, 255], fill=(30, 186, 74))
        # 3) Tall bright-green solid bush/blob (not an isolated thin bar)
        draw.rectangle([240, 320, 312, 370], fill=(30, 186, 74))
        # 4) Yellow gold coin blob with no gray track
        draw.rectangle([380, 320, 410, 344], fill=(232, 190, 0))
        # 5) Hollow green walk-destination tile square (exact Rucoy click indicator RGB & 1-tile size)
        draw.rectangle([280, 420, 359, 499], outline=(25, 204, 79), width=6)
        # 6) Real full Rucoy green HP bar (30, 186, 74) + real damaged yellow+gray HP bar
        draw.rectangle([860, 240, 931, 245], fill=(30, 186, 74))
        draw.rectangle([860, 360, 901, 365], fill=(225, 205, 30))
        draw.rectangle([902, 360, 931, 365], fill=(105, 105, 108))

        res = analyze_frame(frame)
        self.assertEqual(len(res.enemies), 2)
        self.assertTrue(all(e.x > 800 for e in res.enemies))

    def test_rejects_walk_square_on_gray_floor_occluded_and_faded_rails(self) -> None:
        frame = _blank_hud_frame(1280, 720)  # tile_px = 80.0
        draw = ImageDraw.Draw(frame)

        # 1) Hollow green walk square touching gray stone on the right (sets had_gray=True)
        draw.rectangle([280, 180, 358, 258], outline=(25, 204, 79), width=6)
        draw.rectangle([359, 175, 375, 265], fill=(105, 105, 108))

        # 2) Hollow green walk square with right rail occluded by a dark pillar
        draw.rectangle([280, 360, 358, 438], outline=(25, 204, 79), width=6)
        draw.rectangle([342, 355, 370, 445], fill=(65, 65, 65))

        # 3) Semi-transparent/faded vertical rails (dimmer than _is_bar_green)
        draw.rectangle([480, 180, 558, 185], fill=(25, 170, 72))
        draw.rectangle([480, 253, 558, 258], fill=(25, 170, 72))
        draw.rectangle([480, 186, 485, 252], fill=(35, 128, 58))
        draw.rectangle([553, 186, 558, 252], fill=(35, 128, 58))

        # 4) Real green slime mob right below its HP bar (solid green interior must NOT be rejected)
        draw.rectangle([860, 240, 931, 245], fill=(30, 186, 74))
        draw.ellipse([862, 254, 929, 312], fill=(40, 165, 60))

        res = analyze_frame(frame)
        self.assertEqual(len(res.enemies), 1, f"Expected only the real green mob, got {res.enemies}")
        self.assertGreater(res.enemies[0].x, 800)

    def test_detects_orange_lime_thin_zoomed_and_split_full_hp_bars(self) -> None:
        frame = _blank_hud_frame(1280, 720)  # tile_px = 80.0, cx=640, cy=360
        draw = ImageDraw.Draw(frame)

        # 1) Orange 35% HP bar + gray track (previously dead zone between yellow g>155 and red g<85)
        draw.rectangle([240, 200, 266, 204], fill=(220, 115, 25))
        draw.rectangle([267, 200, 311, 204], fill=(105, 105, 108))

        # 2) Lime / yellow-green 80% HP bar + gray track (previously dead zone r=85..110)
        draw.rectangle([420, 200, 476, 204], fill=(95, 185, 50))
        draw.rectangle([477, 200, 491, 204], fill=(105, 105, 108))

        # 3) Thin 3px slightly darkened/antialiased green bar at 720p (previously dropped by y_step=2 + g>168)
        draw.rectangle([820, 200, 891, 202], fill=(28, 160, 62))

        # 4) Full-HP green bar split by floating damage text with NO gray track
        draw.rectangle([820, 340, 848, 344], fill=(30, 186, 74))
        draw.rectangle([860, 340, 891, 344], fill=(30, 186, 74))

        # 5) Slightly zoomed-out full-HP bar (0.55*tile_px = 44px) adjacent East (~0.70*tile_px from center)
        draw.rectangle([675, 312, 719, 316], fill=(30, 186, 74))

        # 6) Mob standing below another mob's crimson target box edge (must NOT be rejected as PK)
        draw.rectangle([380, 380, 451, 384], fill=(30, 186, 74))
        draw.rectangle([395, 360, 435, 376], fill=(204, 49, 45))

        res = analyze_frame(frame)
        self.assertFalse(res.danger_pk)
        self.assertEqual(len(res.enemies), 6, f"Expected 6 mobs, got {res.enemies}")

    def test_vampire_dungeon_walls_grout_blue_cape_and_top_left_mob(self) -> None:
        w, h = 1213, 683
        tile_px = h / 9.0
        img = Image.new("RGB", (w, h), (54, 72, 88))
        d = ImageDraw.Draw(img)

        # HUD HP (red), MP (blue, y=38..47), and XP gray track (y=51..54)
        x_end = int(w * 0.310)
        d.rectangle([3, 3, x_end, 34], fill=(210, 30, 30))
        d.rectangle([3, 38, x_end, 47], fill=(60, 188, 252))
        d.rectangle([3, 51, x_end, 54], fill=(105, 105, 105))

        # 4px (38,38,38) dungeon tile grout grid aligned to center
        for gx in range(34, w, 76):
            d.rectangle([gx, 76, gx + 4, h - 1], fill=(38, 38, 38))
        for gy in range(150, h, 76):
            d.rectangle([0, gy, w - 1, gy + 4], fill=(38, 38, 38))

        # North slate-blue wall cap (75,100,123) + dark recessed skull-arch face (31,41,51)
        d.rectangle([450, 76, 720, 118], fill=(75, 100, 123))
        d.rectangle([450, 119, 720, 149], fill=(31, 41, 51))
        # West solid slate-blue U-wall (no black void)
        d.rectangle([260, 225, 420, 390], fill=(75, 100, 123))
        # NE wooden coffin (105,63,0) and NW torch (179,74,0)
        d.rectangle([725, 155, 800, 225], fill=(105, 63, 0))
        d.rectangle([410, 155, 480, 225], fill=(179, 74, 0))

        # Open-floor SW Vampire (379,568) across diagonal grout intersections
        d.rectangle([344, 522, 412, 527], fill=(38, 38, 38))
        d.rectangle([345, 523, 355, 526], fill=(207, 50, 50))
        d.rectangle([356, 523, 411, 526], fill=(105, 105, 105))

        # West Vampire hidden behind solid slate-blue U-wall (center ~184, 341, clear of left HUD x<0.11w)
        d.rectangle([150, 294, 218, 299], fill=(30, 186, 74))

        # Top-left low-HP Vampire directly beneath HUD blue MP & XP bars
        d.rectangle([267, 67, 337, 73], fill=(38, 38, 38))
        d.rectangle([268, 68, 276, 72], fill=(207, 50, 50))
        d.rectangle([277, 68, 336, 72], fill=(105, 105, 105))

        res = analyze_frame(img)
        self.assertEqual(res.player_points, ())
        sw_mob = [e for e in res.enemies if abs(e.x - 379) <= 15 and abs(e.y - 568) <= 15]
        west_mob = [e for e in res.enemies if 150 <= e.x <= 220 and abs(e.y - 341) <= 15]
        tl_mob = [e for e in res.enemies if 260 <= e.x <= 345 and e.y < 140]
        self.assertEqual(len(sw_mob), 1, f"Expected SW Vampire, got {res.enemies}")
        self.assertFalse(sw_mob[0].line_blocked)
        self.assertEqual(len(west_mob), 1, f"Expected West Vampire behind wall, got {res.enemies}")
        self.assertTrue(west_mob[0].line_blocked)
        self.assertEqual(len(tl_mob), 1, f"Expected top-left Vampire below HUD, got {res.enemies}")

        walk_by_dir = {dir_i: (wx, wy) for dir_i, wx, wy in res.walk_points}
        # Diagonal SE passes right across grout crosses without getting clipped short;
        # SW has no false grout block (its further points overlap the SW Vampire itself)
        self.assertIn(5, walk_by_dir)
        self.assertTrue(all(not (bx < 500 and by > 480) for bx, by in res.blocked_points))
        self.assertIn(7, walk_by_dir)
        self.assertGreater(walk_by_dir[7][1], 560)
        # Walls, coffin, and torch are not crossed
        self.assertTrue(2 not in walk_by_dir or walk_by_dir[2][1] > 149)
        self.assertTrue(4 not in walk_by_dir or walk_by_dir[4][0] > 420)
        self.assertTrue(1 not in walk_by_dir or walk_by_dir[1][1] > 225)
        self.assertTrue(3 not in walk_by_dir or walk_by_dir[3][0] > 480 or walk_by_dir[3][1] > 225)
        self.assertTrue(any(410 <= bx <= 480 and 155 <= by <= 225 for bx, by in res.blocked_points))

        # Adjacent North blue-cape Vampire with open corridor behind it must NOT block North direction
        img_n = Image.new("RGB", (w, h), (54, 72, 88))
        dn = ImageDraw.Draw(img_n)
        dn.rectangle([3, 3, x_end, 34], fill=(210, 30, 30))
        dn.rectangle([3, 38, x_end, 47], fill=(60, 188, 252))
        for gx in range(34, w, 76):
            dn.rectangle([gx, 76, gx + 4, h - 1], fill=(38, 38, 38))
        for gy in range(150, h, 76):
            dn.rectangle([0, gy, w - 1, gy + 4], fill=(38, 38, 38))
        # North blue-cape Vampire at ~(606, 264): green bar y=218..223, blue cape y=242..295
        dn.rectangle([572, 218, 640, 223], fill=(30, 186, 74))
        dn.rectangle([586, 242, 626, 295], fill=(30, 130, 210))
        res_n = analyze_frame(img_n)
        walk_n = {dir_i: (wx, wy) for dir_i, wx, wy in res_n.walk_points}
        self.assertIn(2, walk_n)
        self.assertLess(walk_n[2][1], 190)  # Reaches open corridor beyond the North mob
        self.assertTrue(all(abs(bx - 606) > 25 or by < 200 for bx, by in res_n.blocked_points))

    def test_red_cape_vampires_never_false_target_and_real_target_box_survives(self) -> None:
        w, h = 1213, 683
        img = _blank_hud_frame(w, h)
        d = ImageDraw.Draw(img)
        # 1) Untargeted front-facing Vampire Lv.110 near bottom edge with (255,0,0) + (186,26,26) cape + red eyes
        d.rectangle([572, 598, 640, 603], fill=(30, 186, 74))
        d.rectangle([580, 626, 632, 674], fill=(255, 0, 0))
        d.rectangle([580, 626, 596, 674], fill=(186, 26, 26))
        d.rectangle([616, 626, 632, 674], fill=(186, 26, 26))
        d.rectangle([596, 616, 602, 621], fill=(255, 0, 0))
        d.rectangle([610, 616, 616, 621], fill=(255, 0, 0))

        # 3) Non-rectangular crimson (204,49,45) shape without 2 straight outer rails (>=0.50)
        d.polygon([(330, 260), (366, 250), (402, 264), (408, 300), (392, 326), (350, 328), (324, 304)], outline=(204, 49, 45), width=4)

        res_un = analyze_frame(img)
        self.assertFalse(res_un.has_target)
        self.assertIsNone(res_un.target_box)
        self.assertEqual(len(res_un.enemies), 1)

        # 2) Back-facing red-cape Vampire surrounded by real (204,49,45) target box + adjacent cape shadow <=10px away
        d.rectangle([572, 370, 640, 375], fill=(30, 186, 74))
        d.rectangle([582, 398, 630, 444], fill=(255, 0, 0))
        d.rectangle([582, 398, 596, 444], fill=(186, 26, 26))
        d.rectangle([616, 398, 630, 444], fill=(186, 26, 26))
        d.rectangle([568, 378, 644, 454], outline=(204, 49, 45), width=4)
        # Adjacent red-cape Vampire shadow 10px above-right of the target box corner
        d.rectangle([648, 360, 672, 376], fill=(186, 26, 26))

        res_tgt = analyze_frame(img)
        self.assertTrue(res_tgt.has_target)
        self.assertIsNotNone(res_tgt.target_box)
        for got, exp in zip(res_tgt.target_box, (568, 378, 644, 454)):
            self.assertLessEqual(abs(got - exp), 4)



class TestEngine(unittest.TestCase):
    def _make_frame(
        self,
        enemies: list[Enemy] | None = None,
        has_target: bool = False,
        target_box: tuple[int, int, int, int] | None = None,
        target_dist: float | None = None,
        target_hp_pct: float | None = None,
        player_hp: float = 1.0,
        terrain_sig: tuple[int, ...] = (),
    ) -> FrameAnalysis:
        return FrameAnalysis(
            width=1280,
            height=720,
            tile_px=80.0,
            has_target=has_target,
            target_box=target_box,
            target_dist=target_dist,
            target_hp_pct=target_hp_pct,
            enemies=enemies or [],
            player_hp=player_hp,
            player_mp=1.0,
            is_black_frame=False,
            terrain_sig=terrain_sig,
        )

    def test_melee_vs_ranged_distance(self) -> None:
        archer = Enemy(x=928, y=360, dist_tiles=3.6, hp_pct=1.0, bar_bbox=(892, 310, 964, 316))
        frame = self._make_frame(enemies=[archer])

        melee = TrainerEngine(MacroConfig(mode="melee"))
        act_melee = melee.step(frame, now=10.0)
        self.assertEqual(act_melee.kind, "none")

        ranged = TrainerEngine(MacroConfig(mode="ranged"))
        act_ranged = ranged.step(frame, now=10.0)
        self.assertEqual(act_ranged.kind, "click")
        self.assertEqual((act_ranged.x, act_ranged.y), (archer.x, archer.y))

    def test_auto_hp_and_cooldown(self) -> None:
        engine = TrainerEngine(MacroConfig(auto_hp=True, hp_threshold=0.45, potion_cooldown=1.6))
        low_hp = self._make_frame(player_hp=0.30)

        a1 = engine.step(low_hp, now=10.0)
        self.assertEqual(a1.kind, "key")
        self.assertEqual(a1.scancode, SC_E)

        a2 = engine.step(low_hp, now=10.8)
        self.assertEqual(a2.kind, "none")

        a3 = engine.step(low_hp, now=11.7)
        self.assertEqual(a3.kind, "key")
        self.assertEqual(a3.scancode, SC_E)

    def test_anti_exhaust_switch_and_kill_count(self) -> None:
        e1 = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=0.90, bar_bbox=(684, 310, 756, 316))
        e2 = Enemy(x=560, y=360, dist_tiles=1.0, hp_pct=1.00, bar_bbox=(524, 310, 596, 316))
        tbox1 = (680, 320, 760, 400)

        engine = TrainerEngine(MacroConfig(mode="melee", anti_exhaust_sec=420.0, stuck_timeout_sec=0.0))

        # Acquire target 1 at t=0
        a0 = engine.step(
            self._make_frame(
                enemies=[e1, e2],
                has_target=True,
                target_box=tbox1,
                target_dist=1.0,
                target_hp_pct=0.90,
            ),
            now=0.0,
        )
        self.assertEqual(a0.kind, "none")

        # Still attacking at t=421 -> anti-exhaust switches to e2
        a_switch = engine.step(
            self._make_frame(
                enemies=[e1, e2],
                has_target=True,
                target_box=tbox1,
                target_dist=1.0,
                target_hp_pct=0.50,
            ),
            now=421.0,
        )
        self.assertEqual(a_switch.kind, "click")
        self.assertEqual((a_switch.x, a_switch.y), (e2.x, e2.y))

        # Continue attacking e2 for 2 seconds, then target disappears -> kill increments
        engine.step(
            self._make_frame(
                enemies=[e2],
                has_target=True,
                target_box=(520, 320, 600, 400),
                target_dist=1.0,
                target_hp_pct=0.20,
            ),
            now=423.0,
        )
        engine.step(self._make_frame(enemies=[]), now=423.3)
        engine.step(self._make_frame(enemies=[]), now=423.5)
        self.assertEqual(engine.kills_estimate, 1)

    @unittest.skipUnless(os.path.exists(REAL_SCREENSHOT), "External screenshot fixture unavailable")
    def test_hud_mask_and_preview_no_hall_of_mirrors(self) -> None:
        img = Image.open(REAL_SCREENSHOT)
        # Simulate Always-On-Top HUD covering bottom-right skeleton archer (650..1024, 340..574)
        masked = win32_io._mask_rect(img, (0, 0, img.width, img.height), (650, 340, 1024, 574))
        res = analyze_frame(masked)
        self.assertEqual(len(res.enemies), 3)  # Archer under HUD masked out, 3 melee skeletons remain
        prev = macro._draw_preview(masked, res, "melee", (448, 289))
        self.assertEqual(prev.size, (macro.PREVIEW_W, macro.PREVIEW_H))

    def test_idle_walk_confirmed_by_terrain_motion(self) -> None:
        img1 = _blank_hud_frame(1280, 720)
        d1 = ImageDraw.Draw(img1)
        # Draw textured floor blocks so terrain_sig varies across tiles
        for rx in range(240, 1040, 120):
            d1.rectangle([rx, 180, rx + 50, 500], fill=(95, 90, 85))
        f1 = analyze_frame(img1)

        img2 = _blank_hud_frame(1280, 720)
        d2 = ImageDraw.Draw(img2)
        for rx in range(180, 1040, 120):  # Shifted floor blocks by 60px
            d2.rectangle([rx, 180, rx + 50, 500], fill=(95, 90, 85))
        f2 = analyze_frame(img2)

        self.assertGreaterEqual(terrain_motion(f1.terrain_sig, f2.terrain_sig), 3.2)

        engine = TrainerEngine(MacroConfig(mode="melee"))
        # Initialize _last_combat at t=0.0
        a0 = engine.step(f1, now=0.0)
        self.assertEqual(a0.kind, "none")

        # After idle_patrol_sec (1.0s), engine emits a safe ground click
        a_walk = engine.step(f1, now=1.1)
        self.assertEqual(a_walk.kind, "click")
        self.assertTrue(
            is_safe_game_point(a_walk.x, a_walk.y, f1.width, f1.height, f1.tile_px, for_walk=True)
        )

        # While terrain just moved, waits for walk to finish (settle) before clicking again
        self.assertEqual(engine.step(f2, now=2.1).kind, "none")
        # Once terrain settles for walk_settle_sec, confirms movement AND clicks ground again
        a_verify = engine.step(f2, now=2.5)
        self.assertEqual(a_verify.kind, "click")
        self.assertIn("Andando OK", engine.walk_status)
        self.assertTrue(
            is_safe_game_point(a_verify.x, a_verify.y, f2.width, f2.height, f2.tile_px, for_walk=True)
        )

    def test_static_terrain_rotates_ground_clicks_and_skips_black_void(self) -> None:
        img = _blank_hud_frame(1280, 720)
        draw = ImageDraw.Draw(img)
        # Paint East side (x > 720) as black dungeon void so walk_points skips dir 0 (East)
        draw.rectangle([720, 120, 1280, 720], fill=(0, 0, 0))
        static_frame = analyze_frame(img)
        self.assertTrue(all(d != 0 for d, _, _ in static_frame.walk_points))

        engine = TrainerEngine(MacroConfig(mode="melee"))
        engine.step(static_frame, now=0.0)

        w1 = engine.step(static_frame, now=1.1)
        self.assertEqual(w1.kind, "click")
        self.assertLess(w1.x, 720)  # Skipped black void on East!

        # Static terrain -> rotates direction & immediately issues a new ground click (never WASD/ESC)
        w2 = engine.step(static_frame, now=2.1)
        self.assertEqual(w2.kind, "click")
        self.assertNotEqual((w2.x, w2.y), (w1.x, w1.y))
        self.assertIn("Parede", engine.walk_status)

    def test_distant_mob_behind_wall_detours_instead_of_freezing(self) -> None:
        sig = tuple([50] * 160)
        archer = Enemy(x=900, y=360, dist_tiles=3.2, hp_pct=1.0, bar_bbox=(864, 310, 936, 316))
        engine = TrainerEngine(MacroConfig(mode="melee"))

        # No melee mobs at t=0 -> after 2.3s clicks distant archer to approach
        f_no_target = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[archer], player_hp=1.0, player_mp=1.0, is_black_frame=False, terrain_sig=sig,
        )
        engine.step(f_no_target, now=0.0)
        a_app = engine.step(f_no_target, now=2.3)
        self.assertEqual(a_app.kind, "click")
        self.assertEqual((a_app.x, a_app.y), (archer.x, archer.y))

        # Game draws red target box on distant archer, but wall blocks movement (same sig)
        f_blocked = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=True,
            target_box=(860, 320, 940, 400), target_dist=3.2, target_hp_pct=1.0,
            enemies=[archer], player_hp=1.0, player_mp=1.0, is_black_frame=False, terrain_sig=sig,
        )
        self.assertEqual(engine.step(f_blocked, now=2.8).kind, "none")
        # After 2.2s without terrain motion, blacklists archer and walks away safely!
        a_detour = engine.step(f_blocked, now=5.1)
        self.assertEqual(a_detour.kind, "click")
        self.assertNotEqual((a_detour.x, a_detour.y), (archer.x, archer.y))
        self.assertTrue(is_safe_game_point(a_detour.x, a_detour.y, 1280, 720, 80.0, for_walk=True))
        # Jogo segue com a caixa vermelha no mob inalcancavel: nao volta a "Aproximando", continua andando
        a_next = engine.step(f_blocked, now=6.0)
        self.assertEqual(a_next.kind, "click")
        self.assertNotEqual((a_next.x, a_next.y), (archer.x, archer.y))
        self.assertNotIn("Atacando", engine.step(f_blocked, now=6.3).reason)

    def test_auto_loot_hand_button_cooldown_pause_and_guards(self) -> None:
        enemy = Enemy(x=700, y=360, dist_tiles=1.0, hp_pct=0.8, bar_bbox=(680, 320, 720, 325))
        f_loot = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=True,
            target_box=(600, 320, 680, 400), target_dist=1.0, target_hp_pct=0.8,
            enemies=[enemy], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            loot_button=(980, 145),
        )
        f_no_loot = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=True,
            target_box=(600, 320, 680, 400), target_dist=1.0, target_hp_pct=0.8,
            enemies=[enemy], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            loot_button=None,
        )

        # auto_loot=False never emits hud_click for loot
        eng_off = TrainerEngine(MacroConfig(auto_loot=False))
        self.assertNotEqual(eng_off.step(f_loot, now=10.0).kind, "hud_click")

        # Low HP prioritizes Auto-HP potion over loot
        eng_hp = TrainerEngine(MacroConfig(auto_loot=True, auto_hp=True, hp_threshold=0.45))
        f_low_hp = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=True,
            target_box=(600, 320, 680, 400), target_dist=1.0, target_hp_pct=0.8,
            enemies=[enemy], player_hp=0.30, player_mp=1.0, is_black_frame=False,
            loot_button=(980, 145),
        )
        act_hp = eng_hp.step(f_low_hp, now=10.0)
        self.assertEqual((act_hp.kind, act_hp.scancode), ("key", SC_E))

        # auto_loot=True clicks hand even while attacking, enforces 0.55s cooldown, pauses 8s after 6 clicks
        eng = TrainerEngine(MacroConfig(auto_loot=True, auto_hp=True, hp_threshold=0.45))
        a1 = eng.step(f_loot, now=10.0)
        self.assertEqual((a1.kind, a1.x, a1.y), ("hud_click", 980, 145))
        self.assertEqual(eng.step(f_loot, now=10.3).kind, "none")

        for t in (10.6, 11.2, 11.8, 12.4, 13.0):
            act = eng.step(f_loot, now=t)
            self.assertEqual((act.kind, act.x, act.y), ("hud_click", 980, 145))

        # 6th click at 13.0 triggers 8s pause while loot_button stays visible
        self.assertEqual(eng.step(f_loot, now=13.6).kind, "none")
        self.assertEqual(eng.step(f_loot, now=20.5).kind, "none")

        # After 8s pause expires, resumes clicking
        a_after_pause = eng.step(f_loot, now=21.1)
        self.assertEqual((a_after_pause.kind, a_after_pause.x, a_after_pause.y), ("hud_click", 980, 145))

        # Trigger pause again, then loot_button disappears and reappears -> resumes immediately
        for t in (21.7, 22.3, 22.9, 23.5, 24.1):
            self.assertEqual(eng.step(f_loot, now=t).kind, "hud_click")
        self.assertEqual(eng.step(f_loot, now=24.7).kind, "none")
        self.assertEqual(eng.step(f_no_loot, now=25.0).kind, "none")
        a_reappear = eng.step(f_loot, now=25.3)
        self.assertEqual((a_reappear.kind, a_reappear.x, a_reappear.y), ("hud_click", 980, 145))

        # Exhaust banner + loot_button present -> triggers migration instead of swallowing banner
        eng_mig = TrainerEngine(MacroConfig(auto_loot=True, migrate_on_exhaust=True, migrate_steps=3))
        f_exhaust = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=True,
            target_box=(600, 320, 680, 400), target_dist=1.0, target_hp_pct=0.8,
            enemies=[enemy], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            is_exhausted_msg=True, loot_button=(980, 145), terrain_sig=tuple([40] * 160),
        )
        act_mig = eng_mig.step(f_exhaust, now=10.0)
        self.assertEqual(act_mig.kind, "click")
        self.assertEqual(eng_mig.exhaust_migrations, 1)

        # While migrating or waiting for walk verification (_pending_walk_sig), loot_button is ignored
        f_mig_walk = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            loot_button=(980, 145), terrain_sig=tuple([40] * 160),
        )
        self.assertNotEqual(eng_mig.step(f_mig_walk, now=10.2).kind, "hud_click")

        f_walk_no_loot = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            loot_button=None, terrain_sig=tuple([40] * 160),
        )
        eng_walk = TrainerEngine(MacroConfig(auto_loot=True))
        eng_walk.step(f_walk_no_loot, now=0.0)
        act_step = eng_walk.step(f_walk_no_loot, now=1.2)  # starts ground walk -> _pending_walk_sig set
        self.assertEqual(act_step.kind, "click")
        self.assertEqual(eng_walk.step(f_mig_walk, now=1.6).kind, "none")

        # After killing a mob in spot mode: loots via hand button, never walks off spot on cooldown
        eng_spot = TrainerEngine(MacroConfig(auto_loot=True, nav_mode="spot"))
        eng_spot.step(f_no_loot, now=10.0)
        eng_spot.step(f_no_loot, now=11.5)
        f_dead_loot = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            loot_button=(980, 145),
        )
        self.assertEqual(eng_spot.step(f_dead_loot, now=11.8).kind, "none")  # frame 1 death confirm
        act_spot_loot = eng_spot.step(f_dead_loot, now=12.2)
        self.assertEqual(eng_spot.kills_estimate, 1)
        self.assertEqual((act_spot_loot.kind, act_spot_loot.x, act_spot_loot.y), ("hud_click", 980, 145))
        self.assertEqual(eng_spot.step(f_dead_loot, now=12.4).kind, "none")

    def test_high_fps_anti_flicker_hud_watchdog_and_4k_downscale(self) -> None:
        # 1) 8 FPS (dt=0.125s): 2 lost frames < 0.36s must NOT re-click mob; 3rd frame >= 0.36s confirms death
        mob = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=0.8, bar_bbox=(684, 310, 756, 316))
        f_hit = self._make_frame(
            enemies=[mob], has_target=True, target_box=(680, 320, 760, 400),
            target_dist=1.0, target_hp_pct=0.8,
        )
        f_flicker = self._make_frame(enemies=[mob], has_target=False)
        f_dead = self._make_frame(enemies=[], has_target=False)

        eng = TrainerEngine(MacroConfig(mode="melee"))
        eng.step(f_hit, now=8.5)
        eng.step(f_hit, now=10.0)
        self.assertEqual(eng.step(f_flicker, now=10.125).kind, "none")
        self.assertEqual(eng.step(f_flicker, now=10.250).kind, "none")
        self.assertEqual(eng.kills_estimate, 0)
        eng.step(f_dead, now=10.375)
        self.assertEqual(eng.kills_estimate, 1)

        # 2) 8 FPS: 12 frames (1.5s < 3.0s) without HUD must NOT raise alert; >= 3.0s raises alert
        f_no_hud = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            hud_present=False,
        )
        eng_hud = TrainerEngine(MacroConfig())
        for i in range(13):  # t = 0.0 .. 1.5s
            self.assertFalse(eng_hud.step(f_no_hud, now=i * 0.125).alert)
        self.assertTrue(eng_hud.step(f_no_hud, now=3.1).alert)

        # 3) >1080p (2560x1440) downscale keeps accurate full-res target_box and enemy coordinates
        hi = _blank_hud_frame(2560, 1440)
        dr = ImageDraw.Draw(hi)
        # Tile = 160px; full green HP bar 144px centered at x=1800, y=626..632 -> click center (1800, 720)
        dr.rectangle([1728, 626, 1871, 633], fill=(40, 210, 40))
        dr.rectangle([1756, 592, 1844, 610], fill=(240, 240, 240))
        # Hollow crimson square target box centered at x=1440, y=680..840
        dr.rectangle([1360, 680, 1520, 840], outline=(204, 49, 45), width=6)

        res_hi = analyze_frame(hi)
        self.assertEqual((res_hi.width, res_hi.height), (2560, 1440))
        self.assertTrue(res_hi.has_target)
        self.assertIsNotNone(res_hi.target_box)
        self.assertLessEqual(abs((res_hi.target_box[0] + res_hi.target_box[2]) / 2.0 - 1440.0), 8.0)
        self.assertGreaterEqual(len(res_hi.enemies), 1)
        self.assertLessEqual(abs(res_hi.enemies[0].x - 1800), 8)

    def test_player_modal_escape_green_names_breakout_and_no_exit_fallback(self) -> None:
        # 1) Vision: synthetic player interaction modal (with Walk box near top-right) + high-res scaling
        def _make_player_modal(w: int, h: int) -> Image.Image:
            im = Image.new("RGB", (w, h), (22, 20, 12))
            dr = ImageDraw.Draw(im)
            sx, sy = w / 1024.0, h / 573.0
            pts = [
                (round(966 * sx), round(20 * sy)),
                (round(990 * sx), round(2 * sy)),
                (round(990 * sx), round(12 * sy)),
                (round(1018 * sx), round(16 * sy)),
                (round(1018 * sx), round(32 * sy)),
                (round(1006 * sx), round(32 * sy)),
                (round(1004 * sx), round(26 * sy)),
                (round(990 * sx), round(26 * sy)),
                (round(990 * sx), round(38 * sy)),
            ]
            dr.polygon(pts, fill=(205, 205, 205))
            # White Walk header border overlapping old 5*tile strip (x~706..738)
            dr.rectangle([round(612 * sx), round(32 * sy), round(736 * sx), round(92 * sy)], outline=(245, 245, 245), width=max(2, round(3 * sx)))
            # Action buttons: Message (pink), Follow/Trade/Add friend (green), Gift (cyan), Invite (yellow)
            dr.rectangle([round(549 * sx), round(168 * sy), round(736 * sx), round(228 * sy)], fill=(230, 119, 249))
            dr.rectangle([round(742 * sx), round(168 * sy), round(928 * sx), round(228 * sy)], fill=(0, 184, 64))
            dr.rectangle([round(549 * sx), round(235 * sy), round(736 * sx), round(292 * sy)], fill=(0, 186, 61))
            dr.rectangle([round(742 * sx), round(235 * sy), round(927 * sx), round(292 * sy)], fill=(60, 188, 253))
            dr.rectangle([round(549 * sx), round(301 * sy), round(928 * sx), round(360 * sy)], fill=(234, 255, 0))
            dr.rectangle([round(549 * sx), round(368 * sy), round(928 * sx), round(426 * sy)], fill=(0, 186, 61))
            return im

        res_pm = analyze_frame(_make_player_modal(1024, 573))
        self.assertFalse(res_pm.hud_present)
        self.assertTrue(res_pm.player_menu_open)
        self.assertIsNotNone(res_pm.back_button)
        self.assertLessEqual(abs(res_pm.back_button[0] - 992), 6)
        self.assertLessEqual(abs(res_pm.back_button[1] - 19), 6)

        res_pm_hi = analyze_frame(_make_player_modal(1920, 1080))
        self.assertTrue(res_pm_hi.player_menu_open)
        self.assertIsNotNone(res_pm_hi.back_button)
        self.assertLessEqual(abs(res_pm_hi.back_button[0] - round(992 * 1920 / 1024)), 10)
        self.assertLessEqual(abs(res_pm_hi.back_button[1] - round(19 * 1080 / 573)), 10)

        real_modal = (
            r"C:\Users\Bernardo\.gemini\antigravity\brain"
            r"\d3c8625a-5f4a-43aa-83d0-a454f67470c1\.user_uploaded"
            r"\media_1797886870332_791ca3f9.jpg"
        )
        if os.path.exists(real_modal):
            res_rm = analyze_frame(Image.open(real_modal))
            self.assertFalse(res_rm.hud_present)
            self.assertTrue(res_rm.player_menu_open)
            self.assertIsNotNone(res_rm.back_button)
            self.assertLessEqual(abs(res_rm.back_button[0] - 992), 6)
            self.assertLessEqual(abs(res_rm.back_button[1] - 19), 6)

        # 2) Vision: green/gold/blue player names filtered into player_points while white/purple monsters remain
        im_gn = _blank_hud_frame(1213, 682)
        dg = ImageDraw.Draw(im_gn)
        # Green-named player West
        dg.rectangle([200, 242, 268, 247], fill=(30, 186, 74))
        dg.rectangle([206, 224, 262, 236], fill=(0, 234, 78))
        # Golden-named player upper-left
        dg.rectangle([340, 242, 408, 247], fill=(30, 186, 74))
        dg.rectangle([346, 224, 402, 236], fill=(234, 255, 0))
        # Deeper blue-named player upper-right
        dg.rectangle([900, 242, 968, 247], fill=(30, 186, 74))
        dg.rectangle([906, 224, 962, 236], fill=(60, 140, 250))
        # Purple-named monster East
        dg.rectangle([820, 402, 888, 407], fill=(30, 186, 74))
        dg.rectangle([826, 384, 882, 396], fill=(233, 119, 252))
        # White-named monster ~1.0 tile East of center with own golden name bleeding onto its inner-left edge
        dg.rectangle([648, 302, 716, 307], fill=(30, 186, 74))
        dg.rectangle([648, 284, 678, 296], fill=(234, 255, 0))
        res_gn = analyze_frame(im_gn)
        self.assertEqual(len(res_gn.enemies), 2)
        self.assertEqual(len(res_gn.player_points), 3)
        self.assertTrue(any(e.x > 800 and e.y > 400 for e in res_gn.enemies))
        self.assertTrue(any(650 <= e.x <= 720 and 300 <= e.y <= 380 for e in res_gn.enemies))

        base_up = (
            r"C:\Users\Bernardo\.gemini\antigravity\brain"
            r"\d3c8625a-5f4a-43aa-83d0-a454f67470c1\.user_uploaded"
        )
        real_green = os.path.join(base_up, "media_1797887069826_c1c354a4.png")
        if os.path.exists(real_green):
            canvas = _blank_hud_frame(1213, 682)
            canvas.paste(Image.open(real_green).convert("RGB"), (350, 220))
            res_rg = analyze_frame(canvas)
            self.assertEqual(res_rg.enemies, [])
            self.assertEqual(len(res_rg.player_points), 1)

        def _paste_name_crop(path: str) -> FrameAnalysis:
            import numpy as np
            crop = Image.open(path).convert("RGB")
            canvas = _blank_hud_frame(1213, 682)
            arr_c = np.asarray(canvas).copy()
            crop_arr = np.asarray(crop)
            arr_c[220 : 220 + crop.height, 350 : 350 + crop.width] = crop_arr
            for dy in range(1, 5):
                arr_c[220 + crop.height - 1 + dy, 350 : 350 + crop.width] = crop_arr[-1]
            return analyze_frame(Image.fromarray(arr_c))

        real_gold = os.path.join(base_up, "media_1797888318450_983cd023.png")
        if os.path.exists(real_gold):
            res_go = _paste_name_crop(real_gold)
            self.assertEqual(res_go.enemies, [])
            self.assertEqual(len(res_go.player_points), 1)

        real_green2 = os.path.join(base_up, "media_1797888360244_f534366d.png")
        if os.path.exists(real_green2):
            res_g2 = _paste_name_crop(real_green2)
            self.assertEqual(res_g2.enemies, [])
            self.assertEqual(len(res_g2.player_points), 1)

        real_purple = os.path.join(base_up, "media_1797888462451_aaeb5763.png")
        if os.path.exists(real_purple):
            res_pu = _paste_name_crop(real_purple)
            self.assertEqual(len(res_pu.enemies), 1)
            self.assertEqual(res_pu.player_points, ())

        # 3) Engine: closes player modal, blacklists clicked player, reverses heading, migrates avoiding player_points
        walk_pts = analyze_frame(_blank_hud_frame(1024, 576)).walk_points
        sig_a = tuple([50] * 160)
        eng = TrainerEngine(MacroConfig(mode="melee", nav_mode="spot", migrate_steps=3))
        mob_east = Enemy(x=576, y=288, dist_tiles=1.0, hp_pct=0.9, bar_bbox=(546, 240, 606, 246))
        a_click = eng.step(
            FrameAnalysis(
                width=1024, height=576, tile_px=64.0, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[mob_east], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_a, walk_points=walk_pts,
            ),
            now=1.0,
        )
        self.assertEqual((a_click.kind, a_click.x, a_click.y), ("click", 576, 288))
        modal_f = FrameAnalysis(
            width=1024, height=576, tile_px=64.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            hud_present=False, back_button=(992, 19), player_menu_open=True,
        )
        a_close = eng.step(modal_f, now=1.5)
        self.assertEqual((a_close.kind, a_close.x, a_close.y), ("hud_click", 992, 19))
        self.assertEqual(eng._heading_dir, 4)  # Reversed West away from clicked East tile
        self.assertIn((1, 0), eng._blacklist)
        # Cooldown frame preserves migration state
        a_cd = eng.step(modal_f, now=2.0)
        self.assertEqual(a_cd.kind, "none")
        self.assertEqual(eng._migrate_steps_left, 3)
        # Walk resumes avoiding player_points
        a_walk = eng.step(
            FrameAnalysis(
                width=1024, height=576, tile_px=64.0, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_a, walk_points=((4, 240, 288), (2, 512, 120)),
                player_points=((240, 288),),
            ),
            now=3.0,
        )
        self.assertEqual(a_walk.kind, "click")
        self.assertNotEqual((a_walk.x, a_walk.y), (240, 288))

        # 4) Engine: trapped with active diagonal target_box enters breakout after 2 blocked walks & switches to cardinal mob
        eng_bo = TrainerEngine(MacroConfig(mode="melee", strong_sword=True, migrate_steps=4))
        diag_mob = Enemy(x=576, y=352, dist_tiles=1.41, hp_pct=0.9, bar_bbox=(546, 304, 606, 310))
        card_mob = Enemy(x=512, y=224, dist_tiles=1.0, hp_pct=0.8, bar_bbox=(482, 176, 542, 182))
        eng_bo._player_evading = True
        eng_bo._migrate_steps_left = 4
        f_trapped = FrameAnalysis(
            width=1024, height=576, tile_px=64.0, has_target=True,
            target_box=(546, 320, 606, 384), target_dist=1.41, target_hp_pct=0.9,
            enemies=[diag_mob, card_mob], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        t = 10.0
        eng_bo.step(f_trapped, now=t)
        t += 1.0
        eng_bo.step(f_trapped, now=t)  # 1st blocked walk
        t += 1.0
        a_bo = eng_bo.step(f_trapped, now=t)  # 2nd blocked walk -> breakout
        self.assertIn("Preso entre mobs", a_bo.reason)
        self.assertTrue(eng_bo._breakout)
        # Equips strong sword (2-step fallback) then clicks cardinal mob despite diagonal target_box
        t += 1.0
        self.assertEqual(eng_bo.step(f_trapped, now=t).kind, "hud_click")
        t += 1.0
        self.assertEqual(eng_bo.step(f_trapped, now=t).kind, "hud_click")
        t += 1.5
        a_hit = eng_bo.step(f_trapped, now=t)
        self.assertEqual((a_hit.kind, a_hit.x, a_hit.y), ("click", card_mob.x, card_mob.y))
        # Blocker dies (no cardinal mobs left) -> resumes migration
        f_clear = FrameAnalysis(
            width=1024, height=576, tile_px=64.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        t += 1.0
        self.assertIn("retomando", eng_bo.step(f_clear, now=t).reason)

        # 5) Engine: unable to leave (no valid walk floor & no blockers) aborts migration instead of looping
        eng_ne = TrainerEngine(MacroConfig(mode="melee", migrate_steps=4))
        eng_ne._player_evading = True
        eng_ne._migrate_steps_left = 4
        f_no_exit = FrameAnalysis(
            width=1024, height=576, tile_px=64.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=((0, 512, 288),),
        )
        a_ne = eng_ne.step(f_no_exit, now=5.0)
        self.assertIn("Sem saída", a_ne.reason)
        self.assertEqual(eng_ne._migrate_steps_left, 0)

        # 5b) Engine: 6 consecutive blocked walks with no killable blockers aborts migration cleanly
        eng_6b = TrainerEngine(MacroConfig(mode="melee", migrate_steps=4))
        eng_6b._player_evading = True
        eng_6b._migrate_steps_left = 4
        f_walled = FrameAnalysis(
            width=1024, height=576, tile_px=64.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        t6 = 5.0
        a_6b = eng_6b.step(f_walled, now=t6)
        for _ in range(7):
            t6 += 1.0
            a_6b = eng_6b.step(f_walled, now=t6)
            if "Sem saída" in a_6b.reason:
                break
        self.assertIn("Sem saída", a_6b.reason)
        self.assertEqual(eng_6b._migrate_steps_left, 0)

        # 6) Engine: breakout with strong_sword=False and 0% damage for 15s aborts cleanly & attacks locally
        eng_nd = TrainerEngine(MacroConfig(mode="melee", strong_sword=False, migrate_steps=4))
        eng_nd._player_evading = True
        eng_nd._breakout = True
        eng_nd._breakout_start = 10.0
        eng_nd._breakout_last_progress = 10.0
        eng_nd._breakout_steps = 4
        f_stuck_dmg = FrameAnalysis(
            width=1024, height=576, tile_px=64.0, has_target=True,
            target_box=(482, 192, 542, 256), target_dist=1.0, target_hp_pct=0.8,
            enemies=[card_mob], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        eng_nd.step(f_stuck_dmg, now=11.0)
        a_nd = eng_nd.step(f_stuck_dmg, now=26.5)
        self.assertIn("Sem dano", a_nd.reason)
        self.assertFalse(eng_nd._breakout)
        self.assertTrue(eng_nd._breakout_exhausted)
        self.assertEqual(eng_nd._migrate_steps_left, 0)


class TestBackgroundIO(unittest.TestCase):
    def test_parse_adb_devices(self) -> None:
        raw = (
            "* daemon not running; starting now at tcp:5037\n"
            "* daemon started successfully\n"
            "List of devices attached\n"
            "emulator-5554\tdevice\n"
            "127.0.0.1:5555\toffline\n"
            "RF8M123456\tunauthorized\n"
            "127.0.0.1:62001   device product:foo model:bar\n"
            "\n"
        )
        self.assertEqual(
            adb_io.parse_adb_devices(raw),
            ["emulator-5554", "127.0.0.1:62001"],
        )

    def test_make_lparam(self) -> None:
        self.assertEqual(win32_io.make_lparam(512, 287), (287 << 16) | 512)
        self.assertEqual(win32_io.make_lparam(0, 0), 0)
        # Signed negative client coordinate stays masked to 16 bits per component
        self.assertEqual(win32_io.make_lparam(-1, 10), (10 << 16) | 0xFFFF)

    def test_adb_capture_tap_and_key_mocked(self) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (64, 36), (12, 34, 56)).save(buf, format="PNG")
        png_bytes = buf.getvalue()

        with patch("adb_io.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout=png_bytes)
            img = adb_io.capture_adb("emulator-5554", adb_path="adb.exe")
            self.assertIsNotNone(img)
            self.assertEqual(img.size, (64, 36))
            self.assertEqual(img.getpixel((0, 0)), (12, 34, 56))
            _, kwargs = mock_run.call_args
            self.assertEqual(kwargs["creationflags"], adb_io.CREATE_NO_WINDOW)

            mock_run.reset_mock()
            mock_run.return_value = MagicMock(returncode=0, stdout=b"")
            self.assertTrue(adb_io.adb_tap("emulator-5554", 500, 300, jitter_px=0, adb_path="adb.exe"))
            args, kwargs = mock_run.call_args
            self.assertEqual(args[0], ["adb.exe", "-s", "emulator-5554", "shell", "input", "tap", "500", "300"])
            self.assertEqual(kwargs["creationflags"], adb_io.CREATE_NO_WINDOW)

            mock_run.reset_mock()
            self.assertTrue(adb_io.adb_key("emulator-5554", SC_E, adb_path="adb.exe"))
            args, kwargs = mock_run.call_args
            self.assertEqual(args[0], ["adb.exe", "-s", "emulator-5554", "shell", "input", "keyevent", "11"])
            self.assertEqual(kwargs["creationflags"], adb_io.CREATE_NO_WINDOW)

            # Unknown scancode returns False without invoking subprocess
            mock_run.reset_mock()
            self.assertFalse(adb_io.adb_key("emulator-5554", 0x99, adb_path="adb.exe"))
            mock_run.assert_not_called()

    def test_capture_window_background_only_never_uses_imagegrab(self) -> None:
        with (
            patch("win32_io._resolve_viewport", return_value=(1234, (10, 20, 210, 170))),
            patch("win32_io._print_window_image", return_value=None),
            patch("win32_io.ImageGrab.grab") as mock_grab,
        ):
            res = win32_io.capture_window(1234, background_only=True)
            mock_grab.assert_not_called()
            self.assertIsNotNone(res)
            img, rect = res
            self.assertEqual(rect, (10, 20, 210, 170))
            self.assertEqual(img.size, (200, 150))
            self.assertTrue(win32_io._is_black_image(img))

    def test_ptrain_needs_three_adjacent_mobs(self) -> None:
        def frame_with(n: int) -> FrameAnalysis:
            mobs = [
                Enemy(x=720, y=360 + 10 * i, dist_tiles=1.0, hp_pct=0.8, bar_bbox=(684, 310, 756, 316))
                for i in range(n)
            ]
            return FrameAnalysis(
                width=1280, height=720, tile_px=80.0, has_target=True,
                target_box=(680, 320, 760, 400), target_dist=1.0, target_hp_pct=0.8,
                enemies=mobs, player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=tuple([50] * 160), walk_points=(),
            )

        for n, expect_q in ((2, False), (3, True)):
            engine = TrainerEngine(MacroConfig(mode="melee", ptrain_mode=True, anti_exhaust_sec=0.0))
            engine.step(frame_with(n), now=10.0)  # first frame just registers the target
            act = engine.step(frame_with(n), now=15.0)
            self.assertEqual(act.kind == "key" and act.scancode == SC_Q, expect_q, f"{n} mobs")

    def test_ptrain_lure_to_skill_until_all_dead_then_lure_again(self) -> None:
        walk_pts = ((0, 900, 360), (2, 640, 120), (4, 380, 360), (6, 640, 600))

        def _make_frame(
            adj: int,
            *,
            distant: bool = False,
            blocked_extra: int = 0,
            loot_btn: tuple[int, int] | None = None,
            sig_val: int = 50,
        ) -> FrameAnalysis:
            mobs = [
                Enemy(
                    x=720,
                    y=360 + 8 * i,
                    dist_tiles=1.0,
                    hp_pct=0.8,
                    bar_bbox=(684, 310, 756, 316),
                    line_blocked=False,
                )
                for i in range(adj)
            ]
            for i in range(blocked_extra):
                mobs.append(
                    Enemy(
                        x=560,
                        y=360 + 8 * i,
                        dist_tiles=1.0,
                        hp_pct=0.9,
                        bar_bbox=(524, 310, 596, 316),
                        line_blocked=True,
                    )
                )
            if distant:
                mobs.append(
                    Enemy(
                        x=980,
                        y=360,
                        dist_tiles=4.0,
                        hp_pct=1.0,
                        bar_bbox=(944, 310, 1016, 316),
                    )
                )
            return FrameAnalysis(
                width=1280,
                height=720,
                tile_px=80.0,
                has_target=False,
                target_box=None,
                target_dist=None,
                target_hp_pct=None,
                enemies=mobs,
                player_hp=1.0,
                player_mp=1.0,
                is_black_frame=False,
                terrain_sig=tuple([sig_val] * 160),
                walk_points=walk_pts,
                loot_button=loot_btn,
            )

        eng = TrainerEngine(
            MacroConfig(
                mode="melee",
                ptrain_mode=True,
                ptrain_interval_sec=1.5,
                auto_loot=True,
                anti_exhaust_sec=0.0,
            )
        )
        # 0, 1, 2 adjacent + 1 distant + 1 line_blocked -> must stay in LURE and walk (never click mob / never SC_Q)
        for idx, (adj, blk) in enumerate(((0, 0), (1, 0), (2, 1))):
            t = 10.0 + idx * 0.1
            act = eng.step(_make_frame(adj, distant=True, blocked_extra=blk), now=t)
            if idx == 0:
                self.assertEqual(act.kind, "click")
                self.assertIn((act.x, act.y), [(x, y) for _, x, y in walk_pts])
            else:
                # Active walk must NOT be interrupted for 1-2 adjacent mobs or blocked mobs
                self.assertEqual(act.kind, "none")
            self.assertEqual(eng.ptrain_state, "lure")

        # 3 unblocked adjacent mobs -> 0.25s confirmation -> stops walking and toggles Skill 2 ON once
        a_conf = eng.step(_make_frame(3), now=11.0)
        self.assertEqual(a_conf.kind, "none")
        self.assertEqual(eng.ptrain_state, "lure")
        a_q1 = eng.step(_make_frame(3), now=11.30)
        self.assertEqual((a_q1.kind, a_q1.scancode), ("key", SC_Q))
        self.assertEqual(eng.ptrain_state, "kill")

        # Drops to 2 then 1 mob -> stays in KILL with Skill 2 ON (never spams SC_Q again!)
        a_cd = eng.step(_make_frame(2), now=12.0)
        self.assertEqual(a_cd.kind, "none")
        self.assertEqual(eng.ptrain_state, "kill")
        a_q2 = eng.step(_make_frame(2), now=12.9)
        self.assertEqual(a_q2.kind, "none")
        a_q3 = eng.step(_make_frame(1), now=14.5)
        self.assertEqual(a_q3.kind, "none")
        self.assertEqual(eng.ptrain_state, "kill")

        # Drops to 0 mobs -> immediately toggles Skill 2 OFF once, waits 0.50s before returning to LURE
        a_off = eng.step(_make_frame(0), now=15.0)
        self.assertEqual((a_off.kind, a_off.scancode), ("key", SC_Q))
        self.assertIn("Desativando Skill 2", a_off.reason)
        self.assertEqual(eng.ptrain_state, "kill")
        a_loot = eng.step(_make_frame(0, loot_btn=(1100, 620)), now=15.6)
        self.assertEqual(eng.ptrain_state, "lure")
        self.assertEqual((a_loot.kind, a_loot.x, a_loot.y), ("hud_click", 1100, 620))
        a_walk_again = eng.step(_make_frame(0), now=16.0)
        self.assertEqual(a_walk_again.kind, "click")
        self.assertIn((a_walk_again.x, a_walk_again.y), [(x, y) for _, x, y in walk_pts])

    def test_skill2_hud_toggle_detection_and_closed_loop_sync(self) -> None:
        from pathlib import Path
        import numpy as np
        from vision import _detect_skill2_active

        # 1) Real-capture HUD cyan-border detection
        cap_dir = Path(__file__).resolve().parent / "debug" / "capturas"
        cases = (
            ("20261230_001332_179.png", True),
            ("20261230_001535_010.png", True),
            ("20261230_001109_279.png", False),
            ("20261229_222145_866.png", False),
            ("20261230_001730_018.png", None),
        )
        for fname, expected in cases:
            p = cap_dir / fname
            if p.is_file():
                im = Image.open(p).convert("RGB")
                arr = np.asarray(im, dtype=np.uint8)
                self.assertIs(_detect_skill2_active(arr, im.width, im.height), expected, fname)

        def _f(adj: int, s2: bool | None) -> FrameAnalysis:
            mobs = [
                Enemy(x=720, y=360 + 8 * i, dist_tiles=1.0, hp_pct=0.8, bar_bbox=(684, 310, 756, 316))
                for i in range(adj)
            ]
            return FrameAnalysis(
                width=1212, height=682, tile_px=682 / 9.0, has_target=(adj > 0),
                target_box=(680, 320, 760, 400) if adj > 0 else None,
                target_dist=1.0 if adj > 0 else None,
                target_hp_pct=0.8 if adj > 0 else None,
                enemies=mobs, player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=tuple([50] * 160), walk_points=((0, 880, 340),),
                skill2_active=s2,
            )

        # 2) Already ON in HUD during lure/farm -> turns it OFF once
        eng = TrainerEngine(MacroConfig(mode="melee", ptrain_mode=True, anti_exhaust_sec=0.0))
        a_off = eng.step(_f(0, True), now=10.0)
        self.assertEqual((a_off.kind, a_off.scancode), ("key", SC_Q))
        self.assertIn("Desativando Skill 2", a_off.reason)

        # 3) Already ON in HUD when entering pTrain kill -> keeps it ON without pressing SC_Q
        eng2 = TrainerEngine(MacroConfig(mode="melee", ptrain_mode=True, anti_exhaust_sec=0.0))
        eng2.step(_f(3, True), now=10.0)
        a_keep = eng2.step(_f(3, True), now=10.35)
        self.assertEqual(a_keep.kind, "none")

        # 4) Missed keypress (HUD still shows OFF >0.55s later) -> retries SC_Q once
        eng3 = TrainerEngine(MacroConfig(mode="melee", ptrain_mode=True, anti_exhaust_sec=0.0))
        eng3.step(_f(3, False), now=10.0)
        a_try1 = eng3.step(_f(3, False), now=10.35)
        self.assertEqual((a_try1.kind, a_try1.scancode), ("key", SC_Q))
        a_retry = eng3.step(_f(3, False), now=11.00)
        self.assertEqual((a_retry.kind, a_retry.scancode), ("key", SC_Q))

        # 5) unstick_10hit="skill_q" enables once and auto-disables after 1.8s
        eng4 = TrainerEngine(
            MacroConfig(mode="melee", unstick_10hit="skill_q", no_damage_sec=12.0, anti_exhaust_sec=0.0)
        )
        eng4.step(_f(1, False), now=10.0)
        a_on = eng4.step(_f(1, False), now=23.0)
        self.assertEqual((a_on.kind, a_on.scancode), ("key", SC_Q))
        self.assertIn("Ativando Skill 2", a_on.reason)
        a_hold = eng4.step(_f(1, True), now=24.0)
        self.assertEqual(a_hold.kind, "none")
        a_auto_off = eng4.step(_f(1, True), now=25.0)
        self.assertEqual((a_auto_off.kind, a_auto_off.scancode), ("key", SC_Q))
        self.assertIn("Desativando Skill 2", a_auto_off.reason)

    def test_ptrain_enforces_training_sword_never_yellow(self) -> None:
        w, h = 1024, 576
        t = h / 9.0
        sx, sy = int(w - 0.54 * t), int(h - 2.72 * t)
        mobs = [
            Enemy(x=640, y=288 + 8 * i, dist_tiles=1.0, hp_pct=0.9, bar_bbox=(604, 240, 676, 246))
            for i in range(3)
        ]

        def _fr(*, training: bool) -> FrameAnalysis:
            return FrameAnalysis(
                width=w,
                height=h,
                tile_px=t,
                has_target=True,
                target_box=(600, 248, 680, 328),
                target_dist=1.0,
                target_hp_pct=0.9,
                enemies=mobs,
                player_hp=1.0,
                player_mp=1.0,
                is_black_frame=False,
                terrain_sig=tuple([50] * 160),
                walk_points=(),
                training_sword_equipped=training,
                weapon_cell_sig=tuple([30] * 64),
                weapon_slot_sig=tuple([70] * 64),
            )

        eng = TrainerEngine(
            MacroConfig(
                mode="melee",
                ptrain_mode=True,
                strong_sword=True,
                strong_sword_sec=30.0,
                farm_mode=False,
            )
        )
        # Wrong sword equipped -> immediately swaps back to training sword
        a_swap = eng.step(_fr(training=False), now=10.0)
        self.assertEqual((a_swap.kind, a_swap.x, a_swap.y), ("hud_click", sx, sy))
        self.assertEqual(eng.action_lock, "sword_swap")

        # Training sword confirmed -> activates Skill 2 once and keeps it ON even long past strong_sword_sec
        a_on = eng.step(_fr(training=True), now=11.0)
        self.assertEqual(eng.action_lock, "")
        self.assertFalse(eng.sword_strong)
        self.assertEqual((a_on.kind, a_on.scancode), ("key", SC_Q))
        a_hold = eng.step(_fr(training=True), now=500.0)
        self.assertEqual(a_hold.kind, "none")
        self.assertIn("Skill 2 ativa", a_hold.reason)
        self.assertFalse(eng.sword_strong)
        self.assertNotEqual(eng.action_lock, "sword_swap")

    def test_ptrain_mp_and_pots_empty_switches_to_farm_mode(self) -> None:
        w, h = 1024, 576
        t = h / 9.0
        sx, sy = int(w - 0.54 * t), int(h - 2.72 * t)
        cx = int(sx - 1.03 * t)
        mob = Enemy(x=640, y=288, dist_tiles=1.0, hp_pct=0.9, bar_bbox=(604, 240, 676, 246))

        def _fr(mp: float, *, training: bool = True, csig: int = 30) -> FrameAnalysis:
            return FrameAnalysis(
                width=w,
                height=h,
                tile_px=t,
                has_target=False,
                target_box=None,
                target_dist=None,
                target_hp_pct=None,
                enemies=[mob],
                player_hp=1.0,
                player_mp=mp,
                is_black_frame=False,
                terrain_sig=tuple([50] * 160),
                walk_points=((0, 820, 288),),
                training_sword_equipped=training,
                weapon_cell_sig=tuple([csig] * 64),
                weapon_slot_sig=tuple([70] * 64),
            )

        # 1) auto_mp=True: 3 failed SC_W attempts at low MP -> fallback to Farm mode & swap to yellow sword
        eng = TrainerEngine(
            MacroConfig(
                mode="melee",
                ptrain_mode=True,
                auto_mp=True,
                mp_threshold=0.50,
                potion_cooldown=1.6,
                farm_mode=False,
            )
        )
        for i in range(3):
            act_mp = eng.step(_fr(0.10, training=True), now=10.0 + i * 2.0)
            self.assertEqual((act_mp.kind, act_mp.scancode), ("key", SC_W))
            self.assertFalse(eng.ptrain_farm_fallback)

        # Next step after cooldown beat: MP still 0.10 -> triggers fallback and opens weapon menu
        a_fb = eng.step(_fr(0.10, training=True), now=16.0)
        self.assertTrue(eng.ptrain_farm_fallback)
        self.assertTrue(eng.effective_farm_mode)
        self.assertEqual(eng.ptrain_state, "farm_fallback")
        self.assertEqual((a_fb.kind, a_fb.x, a_fb.y), ("hud_click", sx, sy))
        self.assertEqual(eng.action_lock, "sword_swap")

        # Complete swap to farm sword -> attacks single adjacent mob normally
        a_pick = eng.step(_fr(0.10, training=True, csig=180), now=16.5)
        self.assertEqual((a_pick.kind, a_pick.x, a_pick.y), ("hud_click", cx, sy))
        a_atk = eng.step(_fr(0.10, training=False), now=17.0)
        self.assertTrue(eng.sword_strong)
        self.assertEqual(a_atk.kind, "click")
        self.assertAlmostEqual(a_atk.x, mob.x, delta=4)

        # 2) Recovery subcase: MP rises after 2 SC_W -> resets attempts and stays in pTrain
        eng_rec = TrainerEngine(
            MacroConfig(
                mode="melee",
                ptrain_mode=True,
                auto_mp=True,
                mp_threshold=0.50,
                potion_cooldown=1.6,
                farm_mode=False,
            )
        )
        self.assertEqual(eng_rec.step(_fr(0.10), now=10.0).scancode, SC_W)
        self.assertEqual(eng_rec.step(_fr(0.10), now=12.0).scancode, SC_W)
        eng_rec.step(_fr(0.55), now=13.0)
        self.assertFalse(eng_rec.ptrain_farm_fallback)
        self.assertEqual(eng_rec._mp_pot_attempts, 0)

        # 3) auto_mp=False subcase: MP <= 0.15 for >= 2.0s triggers fallback
        eng_no_pot = TrainerEngine(
            MacroConfig(
                mode="melee",
                ptrain_mode=True,
                auto_mp=False,
                farm_mode=False,
            )
        )
        eng_no_pot.step(_fr(0.10, training=True), now=20.0)
        self.assertFalse(eng_no_pot.ptrain_farm_fallback)
        eng_no_pot.step(_fr(0.10, training=True), now=22.1)
        self.assertTrue(eng_no_pot.ptrain_farm_fallback)
        self.assertTrue(eng_no_pot.effective_farm_mode)

    def test_strong_sword_after_7min_then_back_to_training(self) -> None:
        mob = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=0.9, bar_bbox=(684, 310, 756, 316))

        def fr(target: bool) -> FrameAnalysis:
            return FrameAnalysis(
                width=1024, height=576, tile_px=64.0, has_target=target,
                target_box=(620, 260, 700, 340) if target else None,
                target_dist=1.0 if target else None, target_hp_pct=0.9 if target else None,
                enemies=[mob] if target else [], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=tuple([50] * 160), walk_points=(),
            )

        slot, cell = (989, 401), (923, 401)  # medido no print 1024x576
        e = TrainerEngine(MacroConfig(mode="melee", strong_sword=True, anti_exhaust_sec=300.0, stuck_timeout_sec=90.0))
        e.step(fr(True), now=10.0)
        self.assertEqual(e.step(fr(True), now=320.0).kind, "none")  # nem stuck nem anti-exhaust tiram do mob
        a = e.step(fr(True), now=431.0)
        self.assertEqual((a.kind, a.x, a.y), ("hud_click", *slot))
        self.assertEqual(e.step(fr(True), now=431.3).kind, "none")  # espera o popup abrir
        a = e.step(fr(True), now=432.0)
        self.assertEqual((a.kind, a.x, a.y), ("hud_click", *cell))
        self.assertEqual(e.step(fr(True), now=440.0).kind, "none")  # matando com a amarela, sem nova troca
        # Mob morreu -> mesmo gesto volta p/ espada de treino
        a = e.step(fr(False), now=442.0)
        self.assertEqual((a.kind, a.x, a.y), ("hud_click", *slot))
        a = e.step(fr(False), now=443.0)
        self.assertEqual((a.kind, a.x, a.y), ("hud_click", *cell))
        self.assertNotEqual(e.step(fr(False), now=446.0).kind, "hud_click")

    def test_weapon_swap_positional_verified_and_uninterruptible(self) -> None:
        w, h, tile = 1024, 576, 64.0
        slot, cell = (989, 401), (923, 401)
        mob = Enemy(x=576, y=288, dist_tiles=1.0, hp_pct=0.4, bar_bbox=(546, 240, 606, 246))

        # Assinaturas de celula (apenas posicao, sem heuristica de cor)
        sig_slot_train = tuple([40] * 108)
        sig_slot_strong = tuple([180] * 108)
        sig_cell_wall = tuple([95, 118, 86] * 36)
        sig_cell_open = tuple([125, 40, 145] * 36)

        def _f(
            slot_sig: tuple[int, ...],
            cell_sig: tuple[int, ...],
            *,
            enemies: list[Enemy] | None = None,
            has_target: bool = False,
            hp: float = 1.0,
            pk: bool = False,
            loot: tuple[int, int] | None = None,
        ) -> FrameAnalysis:
            return FrameAnalysis(
                width=w, height=h, tile_px=tile, has_target=has_target,
                target_box=(546, 256, 606, 320) if has_target else None,
                target_dist=1.0 if has_target else None,
                target_hp_pct=0.4 if has_target else None,
                enemies=list(enemies or []), player_hp=hp, player_mp=1.0, is_black_frame=False,
                terrain_sig=tuple([50] * 160), walk_points=(),
                danger_pk=pk, loot_button=loot,
                weapon_slot_sig=slot_sig, weapon_cell_sig=cell_sig,
            )

        # 1) analyze_frame popula assinaturas por posicao sem nunca disparar troca em parede verde
        res_img = analyze_frame(_blank_hud_frame(w, h))
        self.assertEqual(len(res_img.weapon_slot_sig), 108)
        self.assertEqual(len(res_img.weapon_cell_sig), 108)

        # 2) Fluxo completo verificado + intransponivel (nem Auto-HP, PK, loot ou mob interrompem)
        eng = TrainerEngine(MacroConfig(mode="melee", strong_sword=True, strong_sword_sec=0.5, auto_hp=True, hp_threshold=0.70, auto_loot=True, alert_on_pk=True))
        # Aquecimento: alvo parado por >= strong_sword_sec ativa a espada forte
        eng.step(_f(sig_slot_train, sig_cell_wall, enemies=[mob], has_target=True), now=9.0)
        # Passo 1: clica no slot para abrir menu
        a1 = eng.step(_f(sig_slot_train, sig_cell_wall, enemies=[mob], has_target=True), now=10.0)
        self.assertEqual((a1.kind, a1.x, a1.y), ("hud_click", *slot))
        self.assertEqual(eng.action_lock, "sword_swap")

        # Durante a espera, mesmo com HP baixo, PK e loot na tela, NENHUMA acao passa por cima
        a_lock = eng.step(_f(sig_slot_train, sig_cell_wall, enemies=[mob], has_target=True, hp=0.2, pk=True, loot=(500, 500)), now=10.2)
        self.assertEqual(a_lock.kind, "none")

        # Se o menu ainda nao abriu (cell_sig igual) apos 0.4s, espera; apos 0.9s tenta reabrir
        self.assertEqual(eng.step(_f(sig_slot_train, sig_cell_wall, hp=0.2), now=10.5).kind, "none")
        a_retry = eng.step(_f(sig_slot_train, sig_cell_wall, hp=0.2), now=10.95)
        self.assertEqual((a_retry.kind, a_retry.x, a_retry.y), ("hud_click", *slot))

        # Menu abriu (cell_sig mudou) -> Passo 2 clica na celula a esquerda
        a2 = eng.step(_f(sig_slot_train, sig_cell_open, hp=0.2, pk=True), now=11.4)
        self.assertEqual((a2.kind, a2.x, a2.y), ("hud_click", *cell))
        self.assertEqual(eng.action_lock, "sword_swap")

        # Enquanto confirma troca, continua intransponivel
        self.assertEqual(eng.step(_f(sig_slot_train, sig_cell_open, hp=0.2), now=11.6).kind, "none")

        # Slot mudou + menu fechou -> troca confirmada, libera lock e Auto-HP volta a atuar
        a_done = eng.step(_f(sig_slot_strong, sig_cell_wall, hp=0.2), now=11.8)
        self.assertTrue(eng.sword_strong)
        self.assertEqual(eng.action_lock, "")
        self.assertEqual(a_done.kind, "key")

        # 3) Se o passo 2 falhar todas as tentativas (arma nao mudou), fecha menu e libera sem loop
        eng_fail = TrainerEngine(MacroConfig(mode="melee", strong_sword=True, strong_sword_sec=0.5))
        eng_fail.step(_f(sig_slot_train, sig_cell_wall, enemies=[mob], has_target=True), now=19.0)
        eng_fail.step(_f(sig_slot_train, sig_cell_wall, enemies=[mob], has_target=True), now=20.0)
        eng_fail.step(_f(sig_slot_train, sig_cell_open, enemies=[mob], has_target=True), now=20.4)  # clica cell
        eng_fail.step(_f(sig_slot_train, sig_cell_open, enemies=[mob], has_target=True), now=21.3)  # retry 1
        eng_fail.step(_f(sig_slot_train, sig_cell_open, enemies=[mob], has_target=True), now=22.2)  # retry 2
        a_close = eng_fail.step(_f(sig_slot_train, sig_cell_open, enemies=[mob], has_target=True), now=23.1)
        self.assertEqual((a_close.kind, a_close.x, a_close.y), ("hud_click", *slot))
        eng_fail.step(_f(sig_slot_train, sig_cell_wall, enemies=[mob], has_target=True), now=23.5)
        self.assertEqual(eng_fail.action_lock, "")
        self.assertFalse(eng_fail.sword_strong)

    def test_trapped_by_exhausted_mobs_kills_them_then_resumes_migration(self) -> None:
        walk_pts = analyze_frame(_blank_hud_frame(1024, 576)).walk_points
        mob = Enemy(x=576, y=288, dist_tiles=1.0, hp_pct=0.9, bar_bbox=(546, 240, 606, 246))

        def fr(enemies: list[Enemy], target: bool = False, exhausted: bool = False) -> FrameAnalysis:
            return FrameAnalysis(
                width=1024, height=576, tile_px=64.0, has_target=target,
                target_box=(546, 256, 606, 320) if target else None,
                target_dist=1.0 if target else None, target_hp_pct=0.9 if target else None,
                enemies=enemies, player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=tuple([50] * 160), walk_points=walk_pts, is_exhausted_msg=exhausted,
            )

        e = TrainerEngine(MacroConfig(mode="melee", strong_sword=True, migrate_steps=6))
        t = 10.0
        a = e.step(fr([mob], exhausted=True), now=t)  # msg vermelha -> migrar
        self.assertEqual(a.kind, "click")
        # Cada clique no chao nao move a tela (terreno igual) -> 4 falhas seguidas com mob colado
        reasons = []
        for _ in range(12):
            t += 1.0
            a = e.step(fr([mob], exhausted=True), now=t)
            reasons.append(a.reason)
            if "Preso" in a.reason:
                break
        self.assertIn("Preso entre mobs", reasons[-1])
        # Pega a espada amarela e ataca o mob colado (msg vermelha nao reinicia a migracao)
        t += 1.0
        self.assertEqual(e.step(fr([mob], exhausted=True), now=t).kind, "hud_click")
        t += 1.0
        self.assertEqual(e.step(fr([mob], exhausted=True), now=t).kind, "hud_click")
        t += 1.5
        a = e.step(fr([mob], exhausted=True), now=t)
        self.assertEqual((a.kind, a.x, a.y), ("click", mob.x, mob.y))
        t += 1.0
        self.assertEqual(e.step(fr([mob], target=True), now=t).kind, "none")  # batendo
        # Mob morreu e nao ha mais ninguem colado -> volta p/ espada de treino e retoma a migracao
        t += 2.0
        self.assertIn("retomando", e.step(fr([]), now=t).reason)
        t += 1.0
        self.assertEqual(e.step(fr([]), now=t).kind, "hud_click")
        t += 1.0
        self.assertEqual(e.step(fr([]), now=t).kind, "hud_click")
        t += 1.5
        a = e.step(fr([]), now=t)
        self.assertEqual(a.kind, "click")
        self.assertIn("migr", a.reason.lower())

    def test_red_exhaust_banner_triggers_room_migration(self) -> None:
        img = _blank_hud_frame(1280, 720)
        draw = ImageDraw.Draw(img)
        # Simulate red "This monster is exhausted..." banner centered at ~0.71h (as in the real client)
        for bx in range(300, 980, 28):
            draw.rectangle([bx, 506, bx + 14, 516], fill=(255, 61, 61))
        f_ex = analyze_frame(img)
        self.assertTrue(f_ex.is_exhausted_msg)
        # A red damage number / target box of the same color must not trigger it
        img2 = _blank_hud_frame(1280, 720)
        ImageDraw.Draw(img2).rectangle([600, 480, 680, 560], outline=(255, 61, 61), width=3)
        self.assertFalse(analyze_frame(img2).is_exhausted_msg)
        # Wide red carpet (207,50,50) or even a solid bright-red bar must not trigger exhaust
        img_carpet = _blank_hud_frame(1280, 720)
        cd = ImageDraw.Draw(img_carpet)
        cd.rectangle([200, 400, 1080, 620], fill=(207, 50, 50))
        for hx in range(240, 1040, 40):
            cd.rectangle([hx, 506, hx + 6, 512], fill=(230, 55, 55))
        self.assertFalse(analyze_frame(img_carpet).is_exhausted_msg)
        img_solid = _blank_hud_frame(1280, 720)
        ImageDraw.Draw(img_solid).rectangle([200, 490, 1080, 540], fill=(255, 61, 61))
        self.assertFalse(analyze_frame(img_solid).is_exhausted_msg)
        # Real exhaust text drawn on top of the red carpet must still be detected
        for bx in range(300, 980, 28):
            cd.rectangle([bx, 506, bx + 14, 516], fill=(255, 61, 61))
        self.assertTrue(analyze_frame(img_carpet).is_exhausted_msg)

        # Even while targeting an adjacent mob, engine immediately walks away to migrate rooms
        mob = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=0.8, bar_bbox=(684, 310, 756, 316))
        f_combat_ex = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=True,
            target_box=(680, 320, 760, 400), target_dist=1.0, target_hp_pct=0.8,
            enemies=[mob], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=tuple([50] * 160), walk_points=f_ex.walk_points, is_exhausted_msg=True,
        )
        engine = TrainerEngine(MacroConfig(mode="melee", migrate_steps=2))
        a1 = engine.step(f_combat_ex, now=10.0)
        self.assertEqual(a1.kind, "click")
        self.assertNotEqual((a1.x, a1.y), (mob.x, mob.y))  # Walks away instead of hitting exhausted mob!

    def test_never_backtracks_on_wall_or_distant_mob_behind(self) -> None:
        f_base = analyze_frame(_blank_hud_frame(1280, 720))
        sig_a = tuple([40] * 160)
        sig_b = tuple([65] * 160)
        f1 = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=f_base.walk_points,
        )
        engine = TrainerEngine(MacroConfig(mode="melee"))
        engine.step(f1, now=0.0)

        # Step 1 walks East (x > 640)
        w1 = engine.step(f1, now=1.1)
        self.assertEqual(w1.kind, "click")
        self.assertGreater(w1.x, 640)

        # Step 2: terrain moved, AND a distant mob behind a wall on the West is skipped (no backtrack)
        mob_behind_wall = Enemy(x=350, y=360, dist_tiles=3.6, hp_pct=1.0, bar_bbox=(314, 310, 386, 316))
        f2_with_walled_mob = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[mob_behind_wall], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_b, walk_points=f_base.walk_points,
            blocked_points=((480, 360),),
        )
        # Waits for walk to settle before issuing next walk click
        self.assertEqual(engine.step(f2_with_walled_mob, now=2.1).kind, "none")
        w2 = engine.step(f2_with_walled_mob, now=2.5)
        self.assertEqual(w2.kind, "click")
        self.assertGreater(w2.x, 640)  # Kept going East, skipped walled mob behind on West!

        # Step 3: hits East wall (same sig_b) -> turns 45/90 deg (x >= 640), NEVER 135/180 backward (x < 640)!
        w3 = engine.step(f2_with_walled_mob, now=3.5)
        self.assertEqual(w3.kind, "click")
        self.assertGreaterEqual(w3.x, 640)

    def test_v2_unstick_target_priority_circuit_and_panic_alert(self) -> None:
        # 1) unstick_10hit="skill_q" fires SC_Q after 12s of unchanged target HP
        mob = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=0.80, bar_bbox=(684, 310, 756, 316))
        f_stuck = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=True,
            target_box=(680, 320, 760, 400), target_dist=1.0, target_hp_pct=0.80,
            enemies=[mob], player_hp=1.0, player_mp=1.0, is_black_frame=False,
        )
        eng_unstick = TrainerEngine(
            MacroConfig(mode="melee", unstick_10hit="skill_q", no_damage_sec=12.0, stuck_timeout_sec=90.0)
        )
        self.assertEqual(eng_unstick.step(f_stuck, now=0.0).kind, "none")
        act_q = eng_unstick.step(f_stuck, now=12.5)
        self.assertEqual(act_q.kind, "key")
        self.assertEqual(act_q.scancode, SC_Q)

        # 2) target_priority="max_hp" picks fuller-HP adjacent mob
        weak = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=0.25, bar_bbox=(684, 310, 756, 316))
        full = Enemy(x=560, y=360, dist_tiles=1.0, hp_pct=0.95, bar_bbox=(524, 310, 596, 316))
        eng_max = TrainerEngine(MacroConfig(mode="melee", target_priority="max_hp"))
        act_pick = eng_max.step(
            FrameAnalysis(
                width=1280, height=720, tile_px=80.0, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[weak, full], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            ),
            now=10.0,
        )
        self.assertEqual(act_pick.kind, "click")
        self.assertEqual((act_pick.x, act_pick.y), (full.x, full.y))

        # 3) nav_mode="circuit" reverses heading after circuit_steps confirmed steps
        f_base = analyze_frame(_blank_hud_frame(1280, 720))
        sig_a = tuple([40] * 160)
        sig_b = tuple([65] * 160)
        f_a = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=f_base.walk_points,
        )
        f_b = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_b, walk_points=f_base.walk_points,
        )
        eng_circ = TrainerEngine(MacroConfig(mode="melee", nav_mode="circuit", circuit_steps=2))
        eng_circ.step(f_a, now=0.0)
        c1 = eng_circ.step(f_a, now=1.1)
        self.assertGreater(c1.x, 640)  # Step 1 East
        self.assertEqual(eng_circ.step(f_b, now=1.6).kind, "none")  # Still walking Step 1
        c2 = eng_circ.step(f_b, now=2.0)
        self.assertGreater(c2.x, 640)  # Step 1 settled, Step 2 East
        self.assertEqual(eng_circ.step(f_a, now=2.5).kind, "none")  # Still walking Step 2
        c3 = eng_circ.step(f_a, now=2.9)
        self.assertEqual(c3.kind, "click")
        self.assertLess(c3.x, 640)     # Step 2 settled -> reversed West!

        # 4) Critical HP panic sets action.alert=True after 2 potions without recovery
        eng_panic = TrainerEngine(
            MacroConfig(auto_hp=True, hp_threshold=0.45, panic_hp=0.22, potion_cooldown=1.6)
        )
        f_crit = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=0.15, player_mp=1.0, is_black_frame=False,
        )
        p1 = eng_panic.step(f_crit, now=10.0)
        self.assertEqual((p1.kind, p1.scancode), ("key", SC_E))
        p2 = eng_panic.step(f_crit, now=11.7)
        self.assertEqual((p2.kind, p2.scancode), ("key", SC_E))
        p3 = eng_panic.step(f_crit, now=12.0)
        self.assertEqual(p3.kind, "none")
        self.assertTrue(p3.alert)
        p4 = eng_panic.step(f_crit, now=13.5)
        self.assertEqual((p4.kind, p4.scancode), ("key", SC_E))
        self.assertTrue(p4.alert)
        self.assertEqual(eng_panic.potions_used, 3)

        # 5) HUD lost watchdog + auto_loot
        f_no_hud = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            hud_present=False,
        )
        eng_hud = TrainerEngine(MacroConfig())
        for i in range(7):
            self.assertFalse(eng_hud.step(f_no_hud, now=float(i)).alert)
        hud_alert = eng_hud.step(f_no_hud, now=8.0)
        self.assertEqual(hud_alert.kind, "none")
        self.assertTrue(hud_alert.alert)

    def test_gray_dungeon_long_walk_avoids_loop_and_post_combat_backtrack(self) -> None:
        from math import hypot
        from engine import _WALK_DIRS

        walkable: set[tuple[int, int]] = set()
        for x in range(0, 15):
            for y in range(-2, 3):
                walkable.add((x, y))
        for y in range(-14, 3):
            for x in range(10, 15):
                walkable.add((x, y))
        for x in range(-4, 35):
            for y in range(-14, -9):
                walkable.add((x, y))
        for y in range(-14, 3):
            for x in range(-4, 1):
                walkable.add((x, y))
        for y in range(-26, -9):
            for x in range(30, 35):
                walkable.add((x, y))
        for x in range(30, 45):
            for y in range(-26, -21):
                walkable.add((x, y))

        def render(px: float, py: float) -> FrameAnalysis:
            w, h, t = 1024, 576, 64
            cx, cy = w // 2, h // 2
            img = _blank_hud_frame(w, h)
            dr = ImageDraw.Draw(img)
            dr.rectangle([0, int(h * 0.12), w - 1, h - 1], fill=(77, 77, 77))
            for tx in range(int(px) - 10, int(px) + 11):
                for ty in range(int(py) - 6, int(py) + 7):
                    if (tx, ty) in walkable:
                        x1 = int(cx + (tx - px - 0.5) * t)
                        y1 = int(cy + (ty - py - 0.5) * t)
                        dr.rectangle([x1, y1, x1 + t - 1, y1 + t - 1], fill=(61, 61, 61), outline=(38, 38, 38), width=2)
            return analyze_frame(img)

        f4 = render(4.0, 0.0)
        walk_by_dir = {d: (wx, wy) for d, wx, wy in f4.walk_points}
        self.assertIn(0, walk_by_dir)
        self.assertGreaterEqual(walk_by_dir[0][0] - 512, int(4.8 * 64))
        self.assertLess(abs(walk_by_dir[2][1] - 288), 2.5 * 64)
        self.assertLess(abs(walk_by_dir[6][1] - 288), 2.5 * 64)
        self.assertGreaterEqual(terrain_motion(f4.terrain_sig, render(5.4, 0.0).terrain_sig), 1.4)

        eng = TrainerEngine(MacroConfig(mode="melee"))
        px, py, t = 2.0, 0.0, 0.0
        eng.step(render(px, py), t)
        fought = False
        revisited_start = False

        for _ in range(45):
            t += 0.45
            fr = render(px, py)
            if px >= 8.0 and not fought:
                fought = True
                mob_t = FrameAnalysis(
                    width=fr.width, height=fr.height, tile_px=fr.tile_px, has_target=True,
                    target_box=(540, 256, 604, 320), target_dist=1.0, target_hp_pct=0.8,
                    enemies=[Enemy(x=572, y=288, dist_tiles=1.0, hp_pct=0.8, bar_bbox=(540, 240, 604, 246))],
                    player_hp=1.0, player_mp=1.0, is_black_frame=False, terrain_sig=fr.terrain_sig,
                    walk_points=fr.walk_points, blocked_points=fr.blocked_points,
                )
                eng.step(mob_t, t)
                t += 20.0
                eng.step(mob_t, t)
                t += 0.7
                eng.step(fr, t)
                t += 0.7
                eng.step(fr, t)

            act = eng.step(fr, t)
            if act.kind == "click":
                dx_t = (act.x - 512) / 64.0
                dy_t = (act.y - 288) / 64.0
                dist_t = hypot(dx_t, dy_t)
                move_t = min(dist_t, 3.1)
                best_px, best_py = px, py
                steps_n = max(1, int(move_t / 0.25))
                for k in range(1, steps_n + 1):
                    nx = px + (dx_t / dist_t) * (move_t * k / steps_n)
                    ny = py + (dy_t / dist_t) * (move_t * k / steps_n)
                    if (round(nx), round(ny)) not in walkable:
                        break
                    best_px, best_py = nx, ny
                px, py = best_px, best_py
                if fought and hypot(px - 2.0, py) < 4.0:
                    revisited_start = True

        self.assertTrue(fought)
        self.assertFalse(revisited_start)
        self.assertGreaterEqual(px, 28.0)
        self.assertGreaterEqual(hypot(px - 2.0, py), 32.0)

    def test_uninteractable_in_range_target_blacklisted_and_walks_away(self) -> None:
        walk_pts = analyze_frame(_blank_hud_frame(1280, 720)).walk_points
        fake = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=0.40, bar_bbox=(684, 310, 756, 316))
        f_fake = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[fake], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=tuple([50] * 160), walk_points=walk_pts,
        )
        eng = TrainerEngine(MacroConfig(mode="melee"))
        a1 = eng.step(f_fake, now=10.0)
        self.assertEqual((a1.kind, a1.x, a1.y), ("click", fake.x, fake.y))
        a2 = eng.step(f_fake, now=11.0)
        self.assertEqual((a2.kind, a2.x, a2.y), ("click", fake.x, fake.y))
        # After 2 failed clicks with no target box, blacklists fake slot and walks away instead of looping
        a3 = eng.step(f_fake, now=12.0)
        self.assertEqual(a3.kind, "click")
        self.assertNotEqual((a3.x, a3.y), (fake.x, fake.y))
        self.assertTrue(is_safe_game_point(a3.x, a3.y, 1280, 720, 80.0, for_walk=True))

    def test_edge_of_screen_enemy_detected_and_safely_approached(self) -> None:
        img = _blank_hud_frame(1024, 576)  # tile_px = 64.0
        draw = ImageDraw.Draw(img)
        # Far-right enemy above weapon buttons (x=930..985, y=185..188 -> dist ~7.0t, x=0.935w)
        draw.rectangle([930, 185, 985, 188], fill=(30, 186, 74))
        # HUD-overlapping green bar inside top-right icons must stay ignored
        draw.rectangle([820, 30, 875, 34], fill=(30, 186, 74))

        res = analyze_frame(img)
        self.assertEqual(len(res.enemies), 1)
        self.assertGreater(res.enemies[0].dist_tiles, 6.0)

        eng = TrainerEngine(MacroConfig(mode="melee"))
        eng.step(res, now=0.0)
        act = eng.step(res, now=1.2)
        self.assertEqual(act.kind, "click")
        self.assertIn("Indo até mob", act.reason)
        self.assertGreater(act.x, 800)
        self.assertTrue(is_safe_game_point(act.x, act.y, res.width, res.height, res.tile_px, for_walk=True))

    def test_disconnected_screen_clicks_reconnect_with_cooldown(self) -> None:
        w, h = 1024, 576
        img = Image.new("RGB", (w, h), (0, 0, 0))
        d = ImageDraw.Draw(img)
        # "Disconnected" centered white title
        d.rectangle([380, 130, 645, 155], fill=(245, 245, 245))
        # Left "Reconnect" and right "Change character" white-bordered buttons + text
        d.rectangle([161, 354, 480, 417], outline=(255, 255, 255), width=4)
        d.rectangle([245, 376, 395, 396], fill=(245, 245, 245))
        d.rectangle([546, 354, 865, 417], outline=(255, 255, 255), width=4)
        d.rectangle([590, 376, 820, 396], fill=(245, 245, 245))

        res = analyze_frame(img)
        self.assertFalse(res.is_black_frame)
        self.assertIsNotNone(res.reconnect_button)
        rx, ry = res.reconnect_button
        self.assertLessEqual(abs(rx - 320), 3)
        self.assertLessEqual(abs(ry - 385), 3)

        eng = TrainerEngine(MacroConfig())
        a1 = eng.step(res, now=10.0)
        self.assertEqual((a1.kind, a1.x, a1.y), ("hud_click", rx, ry))
        self.assertFalse(a1.alert)
        # Cooldown prevents spam clicking and does not trigger HUD-lost alert
        self.assertEqual(eng.step(res, now=11.5).kind, "none")
        a2 = eng.step(res, now=13.6)
        self.assertEqual((a2.kind, a2.x, a2.y), ("hud_click", rx, ry))

    def test_far_away_overlay_clicks_top_right_back_button_with_cooldown(self) -> None:
        def _make_far_away(w: int, h: int, *, with_text: bool = True, with_hud_strip: bool = False) -> Image.Image:
            im = Image.new("RGB", (w, h), (35, 31, 15))
            dr = ImageDraw.Draw(im)
            sx, sy = w / 1024.0, h / 574.0
            # Top-right curved back arrow
            pts = [
                (round(962 * sx), round(22 * sy)),
                (round(986 * sx), round(4 * sy)),
                (round(986 * sx), round(14 * sy)),
                (round(1014 * sx), round(18 * sy)),
                (round(1014 * sx), round(34 * sy)),
                (round(1002 * sx), round(34 * sy)),
                (round(1000 * sx), round(28 * sy)),
                (round(986 * sx), round(28 * sy)),
                (round(986 * sx), round(40 * sy)),
            ]
            dr.polygon(pts, fill=(205, 205, 205))
            if with_hud_strip:
                dr.rectangle([round(720 * sx), round(8 * sy), round(910 * sx), round(38 * sy)], fill=(210, 210, 210))
            if with_text:
                # Centered white text-like letter blocks
                for i in range(34):
                    x1 = round((226 + i * 17) * sx)
                    x2 = round((226 + i * 17 + 10) * sx)
                    dr.rectangle([x1, round(282 * sy), x2, round(298 * sy)], fill=(245, 245, 245))
            return im

        # 1) Synthetic 1024x574 dimmed screen triggers back_button near (988, 22)
        res = analyze_frame(_make_far_away(1024, 574))
        self.assertFalse(res.is_black_frame)
        self.assertFalse(res.hud_present)
        self.assertIsNone(res.reconnect_button)
        self.assertIsNotNone(res.back_button)
        bx, by = res.back_button
        self.assertLessEqual(abs(bx - 988), 5)
        self.assertLessEqual(abs(by - 22), 5)

        # 2) Engine clicks with 1.5s cooldown and never raises HUD-lost alert
        eng = TrainerEngine(MacroConfig())
        a1 = eng.step(res, now=10.0)
        self.assertEqual((a1.kind, a1.x, a1.y), ("hud_click", bx, by))
        self.assertFalse(a1.alert)
        a_cd = eng.step(res, now=11.0)
        self.assertEqual(a_cd.kind, "none")
        self.assertFalse(a_cd.alert)
        a2 = eng.step(res, now=11.6)
        self.assertEqual((a2.kind, a2.x, a2.y), ("hud_click", bx, by))
        self.assertFalse(a2.alert)
        for i in range(10):
            self.assertFalse(eng.step(res, now=12.0 + i * 0.5).alert)

        # 3) High-res (> MAX_VISION_H=1080) rescales back_button to full-res coordinates
        res_hi = analyze_frame(_make_far_away(2560, 1440))
        self.assertIsNotNone(res_hi.back_button)
        self.assertLessEqual(abs(res_hi.back_button[0] - round(988 * 2560 / 1024)), 12)
        self.assertLessEqual(abs(res_hi.back_button[1] - round(22 * 1440 / 574)), 12)

        # 4) Negatives: normal bright HUD bars, bright top-right HUD strip, missing center text
        im_hud = _blank_hud_frame(1024, 574)
        dr_hud = ImageDraw.Draw(im_hud)
        dr_hud.polygon([(962, 22), (986, 4), (986, 14), (1014, 18), (1014, 34), (986, 28), (986, 40)], fill=(205, 205, 205))
        for i in range(34):
            dr_hud.rectangle([226 + i * 17, 282, 226 + i * 17 + 10, 298], fill=(245, 245, 245))
        self.assertIsNone(analyze_frame(im_hud).back_button)
        self.assertIsNone(analyze_frame(_make_far_away(1024, 574, with_hud_strip=True)).back_button)
        self.assertIsNone(analyze_frame(_make_far_away(1024, 574, with_text=False)).back_button)

        # 5) Real uploaded screenshot (if present on disk)
        real_far_away = (
            r"C:\Users\Bernardo\.gemini\antigravity\brain"
            r"\43bb173f-8e10-47fc-897a-2ebd4f044365\.user_uploaded"
            r"\media_1797654045806_88f6a734.jpg"
        )
        if os.path.exists(real_far_away):
            res_real = analyze_frame(Image.open(real_far_away))
            self.assertIsNotNone(res_real.back_button)
            self.assertLessEqual(abs(res_real.back_button[0] - 988), 5)
            self.assertLessEqual(abs(res_real.back_button[1] - 22), 5)
            act_real = TrainerEngine(MacroConfig()).step(res_real, now=1.0)
            self.assertEqual((act_real.kind, act_real.x, act_real.y), ("hud_click", *res_real.back_button))

    def test_unreachable_enemy_fast_escape_away_and_wall_skip(self) -> None:
        walk_pts = analyze_frame(_blank_hud_frame(1280, 720)).walk_points
        sig_a = tuple([40] * 160)
        sig_b = tuple([70] * 160)
        archer_e = Enemy(x=920, y=360, dist_tiles=3.5, hp_pct=1.0, bar_bbox=(884, 310, 956, 316))

        # 1) Failed approach walk (no red box): reverses West away from mob and chains 4 verified steps
        eng = TrainerEngine(MacroConfig(mode="melee", unreachable_escape_steps=4))
        f_still = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[archer_e], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        eng.step(f_still, now=0.0)
        a_try = eng.step(f_still, now=1.0)
        self.assertEqual((a_try.kind, a_try.x, a_try.y), ("click", archer_e.x, archer_e.y))

        # After 0.72s with zero motion -> immediately flees West (x < 640), opposite to East mob!
        a_esc1 = eng.step(f_still, now=1.8)
        self.assertEqual(a_esc1.kind, "click")
        self.assertLess(a_esc1.x, 640)
        self.assertIn("fora de alcance", a_esc1.reason.lower())

        # Even if mob shifts slot while fleeing, bot chains 4 full West steps (move + settle) without re-clicking mob
        archer_shifted = Enemy(x=900, y=420, dist_tiles=3.3, hp_pct=1.0, bar_bbox=(864, 370, 936, 376))
        t = 1.8
        for step_i in range(4):
            sig_cur = sig_b if step_i % 2 == 0 else sig_a
            f_move = FrameAnalysis(
                width=1280, height=720, tile_px=80.0, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[archer_shifted], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_cur, walk_points=walk_pts,
            )
            t += 0.45
            self.assertEqual(eng.step(f_move, now=t).kind, "none")  # moving, waiting for walk finish
            t += 0.45
            act = eng.step(f_move, now=t)  # settled -> walk complete
            if step_i < 3:
                self.assertEqual(act.kind, "click")
                self.assertLess(act.x, 640)
            else:
                self.assertEqual(act.kind, "none")
                self.assertIn("Novo spot", act.reason)

        # 2) Targeted distant mob with fake terrain motion (arrows flying): escapes by ~2.2s instead of 8s
        eng_arrow = TrainerEngine(MacroConfig(mode="melee", unreachable_escape_steps=3))
        f_t0 = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=True,
            target_box=(880, 320, 960, 400), target_dist=3.5, target_hp_pct=1.0,
            enemies=[archer_e], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        self.assertEqual(eng_arrow.step(f_t0, now=10.0).kind, "none")
        # Terrain flips every 0.6s (arrow animation), but target_dist stays 3.5 -> escapes at 12.3s!
        for dt, sig_cur in ((0.6, sig_b), (1.2, sig_a), (1.8, sig_b)):
            f_anim = FrameAnalysis(
                width=1280, height=720, tile_px=80.0, has_target=True,
                target_box=(880, 320, 960, 400), target_dist=3.5, target_hp_pct=1.0,
                enemies=[archer_e], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_cur, walk_points=walk_pts,
            )
            self.assertEqual(eng_arrow.step(f_anim, now=10.0 + dt).kind, "none")
        f_anim_end = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=True,
            target_box=(880, 320, 960, 400), target_dist=3.5, target_hp_pct=1.0,
            enemies=[archer_e], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        a_esc_arrow = eng_arrow.step(f_anim_end, now=12.3)
        self.assertEqual(a_esc_arrow.kind, "click")
        self.assertLess(a_esc_arrow.x, 640)

        # 2b) Approach walk without target box where arrows fake terrain motion and distance never shrinks
        eng_fake = TrainerEngine(MacroConfig(mode="melee", unreachable_escape_steps=3))
        f_fa = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[archer_e], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        f_fb = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[archer_e], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_b, walk_points=walk_pts,
        )
        eng_fake.step(f_fa, now=0.0)
        self.assertEqual((eng_fake.step(f_fa, now=1.0).x, eng_fake.step(f_fa, now=1.1).kind), (archer_e.x, "none"))
        # Arrows keep flipping terrain while dist stays 3.5 -> waits until max_walk, then escapes West
        self.assertEqual(eng_fake.step(f_fb, now=1.8).kind, "none")
        self.assertEqual(eng_fake.step(f_fa, now=2.6).kind, "none")
        a_fake_esc = eng_fake.step(f_fb, now=4.1)
        self.assertEqual(a_fake_esc.kind, "click")
        self.assertLess(a_fake_esc.x, 640)

        # 3) Distant mob behind a detected wall (blocked_points) is skipped immediately without clicking it
        eng_wall = TrainerEngine(MacroConfig(mode="melee"))
        f_wall = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[archer_e], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=tuple(p for p in walk_pts if p[0] != 0),
            blocked_points=((770, 360),),
        )
        eng_wall.step(f_wall, now=0.0)
        a_skip = eng_wall.step(f_wall, now=1.0)
        self.assertEqual(a_skip.kind, "click")
        self.assertNotEqual((a_skip.x, a_skip.y), (archer_e.x, archer_e.y))

        # 4) Spot mode ignores unreachable target without walking away
        eng_spot = TrainerEngine(MacroConfig(mode="melee", nav_mode="spot"))
        self.assertEqual(eng_spot.step(f_t0, now=0.0).kind, "none")
        a_spot = eng_spot.step(f_t0, now=1.5)
        self.assertEqual(a_spot.kind, "none")
        self.assertNotIn("Atacando", a_spot.reason)

    def test_walk_completion_lock_and_exhaust_spot_action_lock(self) -> None:
        walk_pts = analyze_frame(_blank_hud_frame(1280, 720)).walk_points
        sig_0 = tuple([30] * 160)
        sig_1 = tuple([55] * 160)
        sig_2 = tuple([80] * 160)
        sig_3 = tuple([105] * 160)
        adj_mob = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=0.90, bar_bbox=(684, 310, 756, 316))

        def mk(
            sig: tuple[int, ...],
            enemies: list[Enemy] | None = None,
            has_target: bool = False,
            exhausted: bool = False,
            hp: float = 1.0,
            loot: tuple[int, int] | None = None,
        ) -> FrameAnalysis:
            return FrameAnalysis(
                width=1280, height=720, tile_px=80.0, has_target=has_target,
                target_box=(680, 320, 760, 400) if has_target else None,
                target_dist=1.0 if has_target else None,
                target_hp_pct=0.90 if has_target else None,
                enemies=enemies or [], player_hp=hp, player_mp=1.0,
                is_black_frame=False, terrain_sig=sig, walk_points=walk_pts,
                is_exhausted_msg=exhausted, loot_button=loot,
            )

        # 1) Patrol walk lock: while patrolling with no enemy in range, loot NEVER interrupts it and Auto-HP fires
        #    without cancelling the walk; as soon as an enemy enters attack range during normal patrol, it attacks immediately!
        eng = TrainerEngine(MacroConfig(mode="melee", auto_hp=True, hp_threshold=0.50, auto_loot=True))
        eng.step(mk(sig_0), now=0.0)
        w1 = eng.step(mk(sig_0), now=1.0)
        self.assertEqual(w1.kind, "click")
        self.assertEqual(eng.action_lock, "walk")

        # Still moving at t=1.4 and t=1.8 with loot present (no enemy in range) -> stays locked waiting for walk!
        self.assertEqual(eng.step(mk(sig_1, loot=(980, 145)), now=1.4).kind, "none")
        self.assertEqual(eng.step(mk(sig_2, loot=(980, 145)), now=1.8).kind, "none")
        # Emergency Auto-HP fires while walking without breaking walk lock
        pot = eng.step(mk(sig_2, hp=0.35), now=1.9)
        self.assertEqual((pot.kind, pot.scancode), ("key", SC_E))
        self.assertEqual(eng.action_lock, "walk")
        # Still settling at t=2.05 (< 0.35s since last motion at t=1.8) with no enemy -> still locked
        self.assertEqual(eng.step(mk(sig_2), now=2.05).kind, "none")
        # Enemy enters melee range while patrol walk is still active -> immediately cancels patrol and attacks!
        atk = eng.step(mk(sig_2, enemies=[adj_mob]), now=2.10)
        self.assertEqual((atk.kind, atk.x, atk.y), ("click", adj_mob.x, adj_mob.y))
        self.assertEqual(eng.action_lock, "")

        # 2) Exhaust spot migration action lock: locks until ALL migrate_steps finish (move + settle per step),
        #    ignoring adjacent mobs/target/loot/repeated exhaust banners, then releases to attack in new spot!
        eng_mig = TrainerEngine(MacroConfig(mode="melee", migrate_steps=2, auto_loot=True))
        # Red exhaust banner while attacking mob -> enters "migrate" lock and emits Step 1 walk
        m1 = eng_mig.step(mk(sig_0, enemies=[adj_mob], has_target=True, exhausted=True), now=10.0)
        self.assertEqual(m1.kind, "click")
        self.assertNotEqual((m1.x, m1.y), (adj_mob.x, adj_mob.y))
        self.assertEqual(eng_mig.action_lock, "migrate")

        # Step 1 walking (sig_0 -> sig_1): stays locked, ignores mob & loot & exhaust repeat
        self.assertEqual(
            eng_mig.step(mk(sig_1, enemies=[adj_mob], has_target=True, exhausted=True, loot=(980, 145)), now=10.5).kind,
            "none",
        )
        # Step 1 settles at t=10.9 -> emits Step 2 walk (still locked in "migrate", NEVER attacks adj_mob!)
        m2 = eng_mig.step(mk(sig_1, enemies=[adj_mob], loot=(980, 145)), now=10.9)
        self.assertEqual(m2.kind, "click")
        self.assertNotEqual((m2.x, m2.y), (adj_mob.x, adj_mob.y))
        self.assertEqual(eng_mig.action_lock, "migrate")

        # Step 2 walking (sig_1 -> sig_2 -> sig_3): still locked, does NOT click again while still moving!
        self.assertEqual(eng_mig.step(mk(sig_2, enemies=[adj_mob]), now=11.4).kind, "none")
        self.assertEqual(eng_mig.step(mk(sig_3, enemies=[adj_mob]), now=11.9).kind, "none")
        # Step 2 settles at t=12.3 -> migration finishes ("Novo spot alcançado!") and releases action lock!
        done = eng_mig.step(mk(sig_3, enemies=[adj_mob]), now=12.3)
        self.assertEqual(done.kind, "none")
        self.assertIn("Novo spot", done.reason)
        self.assertEqual(eng_mig.action_lock, "")

        # Next tick after lock released -> attacks mob in the new spot!
        atk_new = eng_mig.step(mk(sig_3, enemies=[adj_mob]), now=12.5)
        self.assertEqual((atk_new.kind, atk_new.x, atk_new.y), ("click", adj_mob.x, adj_mob.y))

        # 3) Exhaust banner appearing mid-walk waits for the current walk to finish FIRST, then runs full migration
        eng_mid = TrainerEngine(MacroConfig(mode="melee", migrate_steps=2))
        eng_mid.step(mk(sig_0), now=0.0)
        self.assertEqual(eng_mid.step(mk(sig_0), now=1.0).kind, "click")  # patrol walk starts
        # Exhaust banner arrives at t=1.4 while patrol walk is still moving -> latches migration, finishes walk first!
        self.assertEqual(eng_mid.step(mk(sig_1, exhausted=True), now=1.4).kind, "none")
        self.assertEqual(eng_mid.action_lock, "migrate")
        # Patrol walk settles at t=1.8 -> NOW emits Migration Step 1 (still 2 full steps left!)
        s1 = eng_mid.step(mk(sig_1), now=1.8)
        self.assertEqual(s1.kind, "click")
        self.assertIn("2 passos", s1.reason)

    def test_nearby_enemy_clicked_instead_of_walking_away(self) -> None:
        walk_pts = analyze_frame(_blank_hud_frame(1280, 720)).walk_points
        sig_0 = tuple([30] * 160)
        sig_1 = tuple([60] * 160)

        # 1) Walk arrives at dt=0.75s (< click_cooldown=0.85s) with an enemy in range -> MUST attack, NEVER walk away!
        eng = TrainerEngine(MacroConfig(mode="melee", click_cooldown=0.85))
        f0 = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_0, walk_points=walk_pts,
        )
        eng.step(f0, now=0.0)
        self.assertEqual(eng.step(f0, now=1.0).kind, "click")  # starts walk at t=1.0
        mob_near = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=1.0, bar_bbox=(684, 310, 756, 316))
        f_moving_empty = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_1, walk_points=walk_pts,
        )
        f_arrived_mob = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[mob_near], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_1, walk_points=walk_pts,
        )
        self.assertEqual(eng.step(f_moving_empty, now=1.35).kind, "none")  # moving
        act_atk = eng.step(f_arrived_mob, now=1.75)  # settled at 0.75s (< 0.85s click_cooldown)
        self.assertEqual((act_atk.kind, act_atk.x, act_atk.y), ("click", mob_near.x, mob_near.y))
        self.assertIn("Atacar", act_atk.reason)

        # 2) Standing still after walking East: nearby mob (2.1t) on West is clicked immediately, NOT walked past!
        mob_west_close = Enemy(x=472, y=360, dist_tiles=2.1, hp_pct=1.0, bar_bbox=(436, 310, 508, 316))
        f_west = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[mob_west_close], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_1, walk_points=walk_pts,
            # Corridor side-wall 0.55t off the ray must NOT falsely block this mob
            blocked_points=((560, 316),),
        )
        act_west = eng.step(f_west, now=2.7)
        self.assertEqual((act_west.kind, act_west.x, act_west.y), ("click", mob_west_close.x, mob_west_close.y))

        # 3) Slightly off-grid diagonal adjacent mob (1.75t) is attacked immediately in melee pool
        eng_diag = TrainerEngine(MacroConfig(mode="melee"))
        mob_diag = Enemy(x=740, y=458, dist_tiles=1.75, hp_pct=1.0, bar_bbox=(704, 408, 776, 414))
        f_diag = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[mob_diag], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_0, walk_points=walk_pts,
        )
        act_diag = eng_diag.step(f_diag, now=5.0)
        self.assertEqual((act_diag.kind, act_diag.x, act_diag.y), ("click", mob_diag.x, mob_diag.y))
        self.assertIn("Atacar", act_diag.reason)

        # 4) Ranged enemy at 3.15t behind heading after walk/combat is clicked instead of walking away
        mob_ranged_behind = Enemy(x=388, y=360, dist_tiles=3.15, hp_pct=1.0, bar_bbox=(352, 310, 424, 316))
        f_ranged_behind = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[mob_ranged_behind], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_1, walk_points=walk_pts,
        )
        act_rb = eng.step(f_ranged_behind, now=3.8)
        self.assertEqual((act_rb.kind, act_rb.x, act_rb.y), ("click", mob_ranged_behind.x, mob_ranged_behind.y))
        self.assertIn("Indo até mob", act_rb.reason)

        # 5) Patrol walk blocked by wall when an enemy is nearby attacks/approaches enemy instead of rotating ground walk
        eng_wall_mob = TrainerEngine(MacroConfig(mode="melee"))
        eng_wall_mob.step(f0, now=0.0)
        self.assertEqual(eng_wall_mob.step(f0, now=1.0).kind, "click")  # patrol walk starts on sig_0
        f_wall_blocked_with_ranged = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[mob_ranged_behind], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_0, walk_points=walk_pts,  # static sig_0 -> walk_state == "blocked"
        )
        act_wb = eng_wall_mob.step(f_wall_blocked_with_ranged, now=1.8)
        self.assertEqual((act_wb.kind, act_wb.x, act_wb.y), ("click", mob_ranged_behind.x, mob_ranged_behind.y))

        # 6) Approach to 3.15t mob body-blocked by a 1.0t melee mob attacks the melee mob instead of 4-step escape
        eng_body = TrainerEngine(MacroConfig(mode="melee"))
        eng_body.step(f0, now=0.0)
        f_far_only = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[mob_ranged_behind], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_0, walk_points=walk_pts,
        )
        self.assertEqual(eng_body.step(f_far_only, now=1.0).x, mob_ranged_behind.x)
        mob_blocker = Enemy(x=560, y=360, dist_tiles=1.0, hp_pct=1.0, bar_bbox=(524, 310, 596, 316))
        f_body_blocked = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[mob_blocker, mob_ranged_behind], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_0, walk_points=walk_pts,
        )
        act_body = eng_body.step(f_body_blocked, now=1.8)
        self.assertEqual((act_body.kind, act_body.x, act_body.y), ("click", mob_blocker.x, mob_blocker.y))
        self.assertEqual(eng_body.action_lock, "")
        self.assertNotIn(eng_body._slot(mob_ranged_behind.x, mob_ranged_behind.y, f_body_blocked), eng_body._blacklist)

        # 7) Failed approach to one distant mob switches to another nearby distant mob instead of fleeing 4 steps
        eng_two = TrainerEngine(MacroConfig(mode="melee"))
        mob_a = Enemy(x=896, y=360, dist_tiles=3.2, hp_pct=1.0, bar_bbox=(860, 310, 932, 316))
        mob_b = Enemy(x=640, y=624, dist_tiles=3.3, hp_pct=1.0, bar_bbox=(604, 574, 676, 580))
        f_two = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[mob_a, mob_b], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_0, walk_points=walk_pts,
        )
        eng_two.step(f_two, now=0.0)
        self.assertEqual((eng_two.step(f_two, now=1.0).x, eng_two.step(f_two, now=1.0).kind), (mob_a.x, "none"))
        act_switch = eng_two.step(f_two, now=1.8)  # mob_a approach blocked -> switches to mob_b, NEVER flees!
        self.assertEqual((act_switch.kind, act_switch.x, act_switch.y), ("click", mob_b.x, mob_b.y))
        self.assertNotEqual(eng_two.action_lock, "escape_unreachable")

    def test_fast_attack_response_gray_floor_loot_and_target_switch(self) -> None:
        # 1) Gray stone floor (95,95,95) must NOT erase framed green, yellow+gray, red+gray, or 0%-HP gray bars
        w, h = 1280, 720
        img = Image.new("RGB", (w, h), (95, 95, 95))
        d = ImageDraw.Draw(img)
        d.rectangle([6, 5, int(w * 0.31), int(h * 0.05)], fill=(210, 30, 30))
        d.rectangle([6, int(h * 0.062), int(w * 0.31), int(h * 0.068)], fill=(30, 150, 220))
        tpx = h / 9.0
        bw = int(tpx * 0.90)
        spots = [
            (w // 2 + 120, h // 2, "green"),
            (w // 2 - 120, h // 2, "yellow"),
            (w // 2, h // 2 + 120, "red"),
            (w // 2 - 120, h // 2 - 120, "empty"),
        ]
        for ex, ey, kind in spots:
            x1, y1 = ex - bw // 2, ey - int(tpx * 0.55) - 5
            x2, y2 = x1 + bw - 1, y1 + 5
            d.rectangle([x1 - 1, y1 - 1, x2 + 1, y2 + 1], fill=(15, 15, 15))
            if kind == "green":
                d.rectangle([x1, y1, x2, y2], fill=(30, 200, 70))
            elif kind == "yellow":
                d.rectangle([x1, y1, x1 + bw // 2, y2], fill=(225, 200, 30))
                d.rectangle([x1 + bw // 2 + 1, y1, x2, y2], fill=(105, 105, 108))
            elif kind == "red":
                d.rectangle([x1, y1, x1 + bw // 5, y2], fill=(215, 30, 30))
                d.rectangle([x1 + bw // 5 + 1, y1, x2, y2], fill=(105, 105, 108))
            else:
                d.rectangle([x1, y1, x2, y2], fill=(104, 106, 106))
        res_gray = analyze_frame(img)
        self.assertEqual(len(res_gray.enemies), 4, f"Expected all 4 mobs on gray floor, got {res_gray.enemies}")

        # 2) Auto-loot click during combat does NOT impose attack click_cooldown; dead target + adjacent mob switches fast (0.15s)
        mob1 = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=0.2, bar_bbox=(684, 310, 756, 316))
        mob2 = Enemy(x=560, y=360, dist_tiles=1.0, hp_pct=0.9, bar_bbox=(524, 310, 596, 316))
        f_fight = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=True,
            target_box=(680, 320, 760, 400), target_dist=1.0, target_hp_pct=0.2,
            enemies=[mob1, mob2], player_hp=1.0, player_mp=1.0,
            is_black_frame=False, loot_button=(980, 145),
        )
        f_mob1_dead = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[mob2], player_hp=1.0, player_mp=1.0,
            is_black_frame=False, loot_button=(980, 145),
        )
        eng = TrainerEngine(MacroConfig(mode="melee", auto_loot=True))
        self.assertEqual(eng.step(f_fight, now=10.0).kind, "hud_click")
        self.assertEqual(eng.step(f_fight, now=11.5).kind, "hud_click")
        # mob1 dies -> 0.15s later mob2 is attacked immediately (neither loot cooldown nor 0.36s delay blocks it)
        act_next = eng.step(f_mob1_dead, now=11.65)
        self.assertEqual((act_next.kind, act_next.x, act_next.y), ("click", mob2.x, mob2.y))
        self.assertEqual(eng.kills_estimate, 1)

        # 3) Out of combat with a nearby enemy (2.8t) and loot button visible: approaches enemy instead of spamming loot
        mob_close = Enemy(x=864, y=360, dist_tiles=2.8, hp_pct=1.0, bar_bbox=(828, 310, 900, 316))
        f_near_loot = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[mob_close], player_hp=1.0, player_mp=1.0,
            is_black_frame=False, loot_button=(980, 145),
        )
        eng_loot = TrainerEngine(MacroConfig(mode="melee", auto_loot=True))
        act_app = eng_loot.step(f_near_loot, now=10.0)
        self.assertEqual((act_app.kind, act_app.x, act_app.y), ("click", mob_close.x, mob_close.y))

        # 4) Blocked distant target switching to another distant mob does NOT crash (UnboundLocalError regression)
        far_a = Enemy(x=960, y=360, dist_tiles=4.0, hp_pct=1.0, bar_bbox=(924, 310, 996, 316))
        far_b = Enemy(x=640, y=600, dist_tiles=3.0, hp_pct=1.0, bar_bbox=(604, 550, 676, 556))
        f_far_stuck = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=True,
            target_box=(920, 320, 1000, 400), target_dist=4.0, target_hp_pct=1.0,
            enemies=[far_a, far_b], player_hp=1.0, player_mp=1.0,
            is_black_frame=False, terrain_sig=tuple([40] * 160),
        )
        eng_sw = TrainerEngine(MacroConfig(mode="melee"))
        self.assertEqual(eng_sw.step(f_far_stuck, now=0.0).kind, "none")
        act_far_sw = eng_sw.step(f_far_stuck, now=1.3)
        self.assertEqual((act_far_sw.kind, act_far_sw.x, act_far_sw.y), ("click", far_b.x, far_b.y))

    def test_live_drow_walls_trees_damaged_mob_no_red_box_and_pw_cache(self) -> None:
        # 1) Dark stone wall (61,61,61) on dark olive floor (66,61,41) + pine trees (0,99,68) are blocked
        w, h = 1280, 720
        img = Image.new("RGB", (w, h), (66, 61, 41))
        d = ImageDraw.Draw(img)
        d.rectangle([6, 5, int(w * 0.31), int(h * 0.05)], fill=(210, 30, 30))
        d.rectangle([6, int(h * 0.062), int(w * 0.31), int(h * 0.068)], fill=(30, 150, 220))
        # West dark stone wall covering 1.6t..4.0t
        d.rectangle([280, 240, 520, 480], fill=(61, 61, 61))
        # Southeast pine tree cluster
        d.rectangle([720, 420, 920, 580], fill=(0, 99, 68))
        res = analyze_frame(img)
        open_dirs = {dir_idx for dir_idx, _, _ in res.walk_points}
        self.assertNotIn(4, open_dirs)  # West wall blocked
        self.assertNotIn(7, open_dirs)  # SE pine trees blocked
        self.assertIn(0, open_dirs)     # East open floor stays walkable
        self.assertGreaterEqual(len(res.blocked_points), 2)

        # 2) Anti-double-click: clicking a mob does NOT double-click it while waiting for red target box,
        #    even after note_click_completed() or when an approached 2.0t mob steps into melee range!
        drow = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=1.00, bar_bbox=(684, 310, 756, 316))
        drow_2t = Enemy(x=800, y=360, dist_tiles=2.0, hp_pct=1.00, bar_bbox=(764, 310, 836, 316))
        other_adj = Enemy(x=560, y=360, dist_tiles=1.0, hp_pct=0.90, bar_bbox=(524, 310, 596, 316))
        f_adj = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[drow], player_hp=1.0, player_mp=1.0, is_black_frame=False,
        )
        eng = TrainerEngine(MacroConfig(mode="melee"))
        self.assertEqual((eng.step(f_adj, now=10.0).kind, eng._pending_attack_clicks), ("click", 1))
        eng.note_click_completed(10.20)  # OS click finished 200ms after capture
        # At 10.65 (0.45s after OS click) and 11.00 (0.80s): MUST NOT double-click same mob!
        self.assertEqual(eng.step(f_adj, now=10.65).kind, "none")
        self.assertEqual(eng.step(f_adj, now=11.00).kind, "none")
        # At 11.20 (>= 0.95s after OS click) if still no red box: retries cleanly
        self.assertEqual(eng.step(f_adj, now=11.20).kind, "click")

        # Approach 2.0t mob -> mob steps to 1.0t 0.35s later -> MUST NOT double-click same mob!
        f_app = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[drow_2t], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=tuple([40] * 160),
        )
        eng_app = TrainerEngine(MacroConfig(mode="melee"))
        self.assertEqual(eng_app.step(f_app, now=20.0).x, drow_2t.x)
        self.assertEqual(eng_app.step(f_adj, now=20.35).kind, "none")
        self.assertEqual(eng_app.step(f_adj, now=20.80).kind, "none")
        # Different adjacent mob entering range IS still attacked immediately without waiting 0.95s
        f_other = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[other_adj], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=tuple([40] * 160),
        )
        self.assertEqual(eng_app.step(f_other, now=20.85).x, other_adj.x)

        # 2b) Floating red damage numbers 16px above a red target box must NOT merge and break has_target
        img_dmg = _blank_hud_frame(1280, 720)
        dd = ImageDraw.Draw(img_dmg)
        dd.rectangle([680, 320, 760, 400], outline=(204, 49, 45), width=4)  # 80x80 red target box
        dd.rectangle([705, 292, 735, 304], fill=(255, 55, 55))  # floating red damage text 16px above box
        res_dmg = analyze_frame(img_dmg)
        self.assertTrue(res_dmg.has_target)
        self.assertIsNotNone(res_dmg.target_box)

        # 3) PrintWindow HWND cache skips black child HWND on subsequent captures
        win32_io._pw_hwnd_cache.clear()
        good_img = Image.new("RGB", (200, 150), (80, 90, 100))
        black_img = Image.new("RGB", (200, 150), (0, 0, 0))
        calls: list[int] = []

        def fake_pw(h_arg: int, _rect: tuple[int, int, int, int]) -> Image.Image:
            calls.append(h_arg)
            return black_img if h_arg == 200 else good_img

        with (
            patch("win32_io._resolve_viewport", return_value=(200, (0, 0, 200, 150))),
            patch("win32_io._print_window_image", side_effect=fake_pw),
        ):
            win32_io.capture_window(100, background_only=True)
            self.assertEqual(calls, [200, 100])
            calls.clear()
            win32_io.capture_window(100, background_only=True)
            self.assertEqual(calls, [100])
        win32_io._pw_hwnd_cache.clear()

    def test_moving_enemy_lead_reaim_fast_retry_and_chase(self) -> None:
        walk_pts = analyze_frame(_blank_hud_frame(1280, 720)).walk_points
        sig_a = tuple([40] * 160)
        sig_b = tuple([70] * 160)

        def mk_frame(
            enemies: list[Enemy],
            *,
            has_target: bool = False,
            target_box: tuple[int, int, int, int] | None = None,
            target_dist: float | None = None,
            sig: tuple[int, ...] = sig_a,
        ) -> FrameAnalysis:
            return FrameAnalysis(
                width=1280,
                height=720,
                tile_px=80.0,
                has_target=has_target,
                target_box=target_box,
                target_dist=target_dist,
                target_hp_pct=1.0 if has_target else None,
                enemies=enemies,
                player_hp=1.0,
                player_mp=1.0,
                is_black_frame=False,
                terrain_sig=sig,
                walk_points=walk_pts,
            )

        # 1) Moving mob with still camera gets conservative lead (<= 0.42 * tile_px); when player walks East
        #    and mob stays on the East ray, walk is NOT interrupted; if mob walks South off the ray, re-aims!
        eng = TrainerEngine(MacroConfig(mode="melee"))
        mob_t0 = Enemy(x=900, y=360, dist_tiles=3.25, hp_pct=1.0, bar_bbox=(864, 310, 936, 316))
        mob_t1 = Enemy(x=940, y=360, dist_tiles=3.75, hp_pct=1.0, bar_bbox=(904, 310, 976, 316))
        eng.step(mk_frame([mob_t0]), now=0.0)
        a_lead = eng.step(mk_frame([mob_t1]), now=0.40)
        self.assertEqual(a_lead.kind, "click")
        self.assertGreater(a_lead.x, mob_t1.x)
        self.assertLessEqual(a_lead.x, mob_t1.x + 34)  # capped <= 0.42 * tile_px

        # Camera moves East while mob stays on the East ray -> MUST NOT interrupt walk or double-click!
        mob_on_ray = Enemy(x=860, y=360, dist_tiles=2.75, hp_pct=1.0, bar_bbox=(824, 310, 896, 316))
        self.assertEqual(eng.step(mk_frame([mob_on_ray], sig=sig_b), now=0.86).kind, "none")

        # Mob steps South off the East walk ray (perp = 100px >= 0.85 * 80) with no red box -> cancels walk & re-aims!
        mob_off_ray = Enemy(x=860, y=460, dist_tiles=3.02, hp_pct=1.0, bar_bbox=(824, 410, 896, 416))
        a_reaim = eng.step(mk_frame([mob_off_ray], sig=sig_b), now=0.95)
        self.assertEqual((a_reaim.kind, a_reaim.x, a_reaim.y), ("click", mob_off_ray.x, mob_off_ray.y))

        # 2) In-range moving mob that shifts away from a missed click retries after ~0.35s (not 0.95s)
        #    and is NOT blacklisted as uninteractable scenery; if it walks INTO our led click, we wait for red box.
        eng_melee = TrainerEngine(MacroConfig(mode="melee", click_cooldown=0.30))
        m1 = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=1.0, bar_bbox=(684, 310, 756, 316))
        m2 = Enemy(x=720, y=420, dist_tiles=1.25, hp_pct=1.0, bar_bbox=(684, 370, 756, 376))
        m3_hit = Enemy(x=720, y=452, dist_tiles=1.55, hp_pct=1.0, bar_bbox=(684, 402, 756, 408))
        m3_dodge = Enemy(x=780, y=420, dist_tiles=1.80, hp_pct=1.0, bar_bbox=(744, 370, 816, 376))
        a1 = eng_melee.step(mk_frame([m1]), now=5.00)
        self.assertEqual((a1.kind, a1.x, a1.y), ("click", m1.x, m1.y))
        a2 = eng_melee.step(mk_frame([m2]), now=5.35)
        self.assertEqual(a2.kind, "click")
        self.assertGreater(a2.y, m2.y)
        self.assertEqual(eng_melee.step(mk_frame([m3_hit]), now=5.70).kind, "none")
        a3 = eng_melee.step(mk_frame([m3_dodge]), now=5.75)
        self.assertEqual(a3.kind, "click")
        self.assertEqual(eng_melee.action_lock, "")
        self.assertEqual(len(eng_melee._blacklist), 0)

        # 3) Kiting mob (Drow Mage / Sorceress): fought in melee for 12s (> 4.5s), then steps back to 2.6t!
        #    Must NOT instantly trigger _start_unreachable_escape or blacklist while player chases it!
        eng_kite = TrainerEngine(MacroConfig(mode="melee", unreachable_escape_steps=4))
        drow_melee = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=0.35, bar_bbox=(684, 310, 756, 316))
        eng_kite.step(
            mk_frame([drow_melee], has_target=True, target_box=(680, 320, 760, 400), target_dist=1.0, sig=sig_a),
            now=10.0,
        )
        eng_kite.step(
            mk_frame([drow_melee], has_target=True, target_box=(680, 320, 760, 400), target_dist=1.0, sig=sig_a),
            now=22.0,
        )
        for idx in range(5):
            sig_cur = sig_b if idx % 2 == 0 else sig_a
            drow_kite = Enemy(x=848, y=360, dist_tiles=2.6, hp_pct=0.35, bar_bbox=(812, 310, 884, 316))
            act_k = eng_kite.step(
                mk_frame([drow_kite], has_target=True, target_box=(808, 320, 888, 400), target_dist=2.6, sig=sig_cur),
                now=22.4 + idx * 0.65,
            )
            self.assertEqual(act_k.kind, "none")
            self.assertNotEqual(eng_kite.action_lock, "escape_unreachable")

        # 4) 1-frame red-box flicker while mob crosses a slot rounding boundary must NOT false-confirm kill or re-click!
        drow_shifted = Enemy(x=720, y=408, dist_tiles=1.16, hp_pct=0.35, bar_bbox=(684, 358, 756, 364))  # slot (1, 1)
        eng_kite.step(
            mk_frame([drow_melee], has_target=True, target_box=(680, 320, 760, 400), target_dist=1.0, sig=sig_a),
            now=26.0,
        )
        act_flick = eng_kite.step(mk_frame([drow_shifted], has_target=False, sig=sig_a), now=26.20)
        self.assertEqual(act_flick.kind, "none")
        self.assertEqual(eng_kite.kills_estimate, 0)

        # 5) Split [ ] red target box (tall sprite occluding middle 30px of top & bottom borders + low-red HP bar)
        img_sp = _blank_hud_frame(1280, 720)
        ds = ImageDraw.Draw(img_sp)
        ds.rectangle([680, 320, 760, 400], outline=(213, 50, 50), width=4)
        ds.rectangle([705, 316, 736, 404], fill=(60, 65, 140))  # tall sprite covering middle top & bottom borders
        ds.rectangle([683, 307, 757, 313], fill=(15, 15, 15))
        ds.rectangle([684, 308, 708, 312], fill=(235, 50, 50))  # <35% red HP bar right above box
        ds.rectangle([709, 308, 756, 312], fill=(105, 105, 108))
        res_sp = analyze_frame(img_sp)
        self.assertTrue(res_sp.has_target)
        self.assertIsNotNone(res_sp.target_box)

    def test_instant_clicks_and_patrol_interrupt_on_distant_mob(self) -> None:
        # 1) Default clicks have zero human jitter and execute instantaneously (< 15ms, no 60-200ms human sleeps)
        with (
            patch.object(win32_io.user32, "SetCursorPos") as mock_set_pos,
            patch.object(win32_io.user32, "SendInput"),
            patch.object(win32_io.user32, "ScreenToClient", return_value=1),
            patch.object(win32_io.user32, "ChildWindowFromPointEx", return_value=0),
            patch.object(win32_io.user32, "PostMessageW", return_value=1),
            patch("win32_io._resolve_viewport", return_value=(1234, (0, 0, 1280, 720))),
        ):
            t0 = macro.time.perf_counter()
            win32_io.send_click(500, 300)
            win32_io.post_click(1234, 500, 300)
            elapsed_ms = (macro.time.perf_counter() - t0) * 1000.0
            mock_set_pos.assert_called_once_with(500, 300)
            self.assertLess(elapsed_ms, 25.0)

        # 2) Active ground patrol walk immediately cancels and clicks a newly spotted distant mob (no 2s walk wait)
        walk_pts = analyze_frame(_blank_hud_frame(1280, 720)).walk_points
        sig_a = tuple([40] * 160)
        sig_b = tuple([70] * 160)
        far_mob = Enemy(x=960, y=360, dist_tiles=4.0, hp_pct=1.0, bar_bbox=(924, 310, 996, 316))
        f_empty = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        f_far_spotted = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[far_mob], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_b, walk_points=walk_pts,
        )
        eng = TrainerEngine(MacroConfig(mode="melee"))
        eng.step(f_empty, now=0.0)
        self.assertEqual(eng.step(f_empty, now=1.0).kind, "click")  # starts untargeted patrol walk
        act_interrupt = eng.step(f_far_spotted, now=1.12)
        self.assertEqual((act_interrupt.kind, act_interrupt.x, act_interrupt.y), ("click", far_mob.x, far_mob.y))

        # 3) Target dies and only a distant mob (4.0t) is visible -> switches & clicks in 1 frame (0.09s)
        near_mob = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=0.1, bar_bbox=(684, 310, 756, 316))
        f_fighting = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=True,
            target_box=(680, 320, 760, 400), target_dist=1.0, target_hp_pct=0.1,
            enemies=[near_mob, far_mob], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        eng_kill = TrainerEngine(MacroConfig(mode="melee"))
        eng_kill.step(f_fighting, now=5.0)
        act_after_kill = eng_kill.step(f_far_spotted, now=5.04)  # 25 FPS (dt=0.04s): switches on 1st frame!
        self.assertEqual((act_after_kill.kind, act_after_kill.x, act_after_kill.y), ("click", far_mob.x, far_mob.y))

        # 4) pTrain pack: 10% HP mob dies and a 100% HP mob occupies the SAME tile -> retargets in 1 frame (no 0.52s wait!)
        fresh_same_slot = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=1.0, bar_bbox=(684, 310, 756, 316))
        f_pack_replaced = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[fresh_same_slot], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        eng_pack = TrainerEngine(MacroConfig(mode="melee"))
        eng_pack.step(f_fighting, now=10.0)
        act_pack = eng_pack.step(f_pack_replaced, now=10.04)
        self.assertEqual((act_pack.kind, act_pack.x, act_pack.y), ("click", fresh_same_slot.x, fresh_same_slot.y))

        # 5) Zero-copy DIB capture buffer attaches _rgb_arr and _mask_rect preserves isolated _rgb_arr
        buf = win32_io._get_dib_buffer(300 * 200 * 4)
        dib_img = win32_io._dib_crop_to_image(buf, 300, 200, 10, 10, 260, 170)
        self.assertEqual(dib_img.size, (250, 160))
        self.assertTrue(hasattr(dib_img, "_rgb_arr"))
        self.assertTrue(win32_io._is_black_image(dib_img))
        masked_img = win32_io._mask_rect(dib_img, (0, 0, 250, 160), (20, 20, 80, 80))
        self.assertFalse(win32_io._is_black_image(masked_img))
        self.assertTrue(win32_io._is_black_image(dib_img))

    def test_lizard_grass_floor_walk_box_north_target_and_persistence(self) -> None:
        # 1) Green grass floor (53,117,53): detects framed full-HP mob, rejects walk square & Lizard orange belly,
        #    blocks teal temple wall (77,153,153) West & blue water lake (56,96,168) SE, and pairs North occluded red box!
        w, h = 1213, 683
        img = Image.new("RGB", (w, h), (53, 117, 53))
        d = ImageDraw.Draw(img)
        d.rectangle([6, 5, int(w * 0.31), int(h * 0.05)], fill=(210, 30, 30))
        d.rectangle([6, int(h * 0.062), int(w * 0.31), int(h * 0.068)], fill=(30, 150, 220))
        # Hollow green walk-destination square on grass floor (no dark border)
        d.rectangle([684, 304, 756, 376], outline=(30, 186, 74), width=6)
        # Real Lizard East: dark-framed 100% HP bar + green arms (26,161,64) + orange belly (248,153,63)
        d.rectangle([899, 255, 969, 262], fill=(38, 38, 38))
        d.rectangle([900, 256, 968, 261], fill=(30, 186, 74))
        d.rectangle([914, 286, 922, 312], fill=(26, 161, 64))
        d.rectangle([924, 286, 942, 312], fill=(248, 153, 63))
        d.rectangle([944, 286, 952, 312], fill=(26, 161, 64))
        # Teal Lizard Temple wall West (dir 4) & blue lake SE (dir 7)
        d.rectangle([180, 280, 490, 410], fill=(77, 153, 153))
        d.rectangle([675, 410, 980, 620], fill=(56, 96, 168))
        # North red target box (570..643, 210..283) occluded across y=252..270 & bottom-left by player name/bar
        d.rectangle([570, 210, 643, 283], outline=(204, 49, 45), width=4)
        d.rectangle([565, 252, 648, 270], fill=(53, 117, 53))
        d.rectangle([568, 271, 618, 285], fill=(30, 186, 74))

        res = analyze_frame(img)
        self.assertTrue(res.has_target)
        self.assertEqual(len(res.enemies), 1, f"Expected only real Lizard, got {res.enemies}")
        self.assertGreaterEqual(res.enemies[0].hp_pct, 0.95)
        open_dirs = {d_i for d_i, _, _ in res.walk_points}
        self.assertNotIn(4, open_dirs)  # Teal wall blocked
        self.assertNotIn(7, open_dirs)  # Blue lake blocked

        # 2) Persistence: while targeted mob stays on screen / loses HP during red-box occlusion, never re-clicks or false-kills;
        #    and blocked diagonal target in melee with strong_sword=True switches to orthogonal mob instead of freezing 7m
        mob_t0 = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=0.80, bar_bbox=(684, 310, 756, 316))
        mob_t1 = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=0.70, bar_bbox=(684, 310, 756, 316))
        eng = TrainerEngine(MacroConfig(mode="melee", strong_sword=True))
        f_on = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=True,
            target_box=(680, 320, 760, 400), target_dist=1.0, target_hp_pct=0.80,
            enemies=[mob_t0], player_hp=1.0, player_mp=1.0, is_black_frame=False,
        )
        f_occ0 = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[mob_t0], player_hp=1.0, player_mp=1.0, is_black_frame=False,
        )
        f_occ1 = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[mob_t1], player_hp=1.0, player_mp=1.0, is_black_frame=False,
        )
        eng.step(f_on, now=0.0)
        self.assertEqual(eng.step(f_occ0, now=0.60).kind, "none")
        self.assertEqual(eng.step(f_occ1, now=1.40).kind, "none")
        self.assertEqual(eng.kills_estimate, 0)

        diag_box = (700, 220, 780, 300)  # dx=+1.25t, dy=-1.25t (diagonal, non-orthogonal melee)
        orth_mob = Enemy(x=720, y=360, dist_tiles=1.0, hp_pct=1.0, bar_bbox=(684, 310, 756, 316))
        eng_diag = TrainerEngine(MacroConfig(mode="melee", strong_sword=True))
        f_diag = FrameAnalysis(
            width=1280, height=720, tile_px=80.0, has_target=True,
            target_box=diag_box, target_dist=1.55, target_hp_pct=1.0,
            enemies=[orth_mob], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=tuple([40] * 160),
        )
        self.assertEqual(eng_diag.step(f_diag, now=10.0).kind, "none")
        act_sw = eng_diag.step(f_diag, now=11.3)
        self.assertEqual((act_sw.kind, act_sw.x, act_sw.y), ("click", orth_mob.x, orth_mob.y))

    def test_rucoy_edge_target_walk_box_post_kill_loot_and_raycast(self) -> None:
        # 1) Edge target_box (x > 0.90w, y > 0.88h) detected without false HUD hits + anti-double-click during chase
        w, h = 1213, 683
        img_edge = Image.new("RGB", (w, h), (53, 117, 53))
        de = ImageDraw.Draw(img_edge)
        de.rectangle([6, 5, int(w * 0.31), int(h * 0.05)], fill=(210, 30, 30))
        de.rectangle([6, int(h * 0.062), int(w * 0.31), int(h * 0.068)], fill=(30, 150, 220))
        # Red potion icon in bottom-left HUD must be ignored; crimson target box near bottom edge (y > 0.88h) detected
        de.rectangle([20, int(h * 0.72), 95, int(h * 0.84)], fill=(210, 30, 30))
        de.rectangle([1015, 598, 1090, 672], outline=(204, 49, 45), width=4)
        res_edge = analyze_frame(img_edge)
        self.assertTrue(res_edge.has_target)
        self.assertIsNotNone(res_edge.target_box)
        self.assertGreater(res_edge.target_box[3], 660)

        sig_a = tuple([40] * 160)
        sig_b = tuple([70] * 160)
        walk_pts = res_edge.walk_points
        eng_chase = TrainerEngine(MacroConfig(mode="melee"))
        far_mob = Enemy(x=870, y=341, dist_tiles=3.5, hp_pct=1.0, bar_bbox=(836, 290, 904, 296))
        f_far = FrameAnalysis(
            width=w, height=h, tile_px=75.9, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[far_mob], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        eng_chase.step(f_far, now=0.0)
        a_go = eng_chase.step(f_far, now=1.0)
        self.assertEqual((a_go.kind, a_go.x, a_go.y), ("click", far_mob.x, far_mob.y))
        # Mob closes in to 1.3t while camera moves & walk_box is visible -> MUST NOT double-click!
        chased_close = Enemy(x=705, y=341, dist_tiles=1.3, hp_pct=1.0, bar_bbox=(671, 290, 739, 296))
        f_chasing = FrameAnalysis(
            width=w, height=h, tile_px=75.9, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[chased_close], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_b, walk_points=walk_pts, walk_box=(667, 303, 743, 379),
        )
        self.assertEqual(eng_chase.step(f_chasing, now=1.30).kind, "none")

        # 2) Green walk_box detected (while Lizard sprite with green arms + orange belly is ignored) & finishes walk early
        img_wb = Image.new("RGB", (w, h), (53, 117, 53))
        dw = ImageDraw.Draw(img_wb)
        dw.rectangle([6, 5, int(w * 0.31), int(h * 0.05)], fill=(210, 30, 30))
        dw.rectangle([6, int(h * 0.062), int(w * 0.31), int(h * 0.068)], fill=(30, 150, 220))
        dw.rectangle([764, 228, 836, 302], outline=(23, 200, 77), width=5)
        # Lizard sprite with green arms & orange belly must NOT be mistaken for walk_box
        dw.rectangle([900, 255, 968, 261], fill=(30, 186, 74))
        dw.rectangle([912, 286, 922, 312], fill=(26, 161, 64))
        dw.rectangle([924, 286, 944, 312], fill=(248, 153, 63))
        dw.rectangle([946, 286, 956, 312], fill=(26, 161, 64))
        res_wb = analyze_frame(img_wb)
        self.assertIsNotNone(res_wb.walk_box)
        self.assertLessEqual(abs(res_wb.walk_box[0] - 764), 6)

        eng_wb = TrainerEngine(MacroConfig(mode="melee"))
        f_idle0 = FrameAnalysis(
            width=w, height=h, tile_px=75.9, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        eng_wb.step(f_idle0, now=0.0)
        self.assertEqual(eng_wb.step(f_idle0, now=1.0).kind, "click")
        f_wb_on = FrameAnalysis(
            width=w, height=h, tile_px=75.9, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_b, walk_points=walk_pts, walk_box=(764, 228, 836, 302),
        )
        self.assertEqual(eng_wb.step(f_wb_on, now=1.10).kind, "none")
        f_wb_off = FrameAnalysis(
            width=w, height=h, tile_px=75.9, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_b, walk_points=walk_pts, walk_box=None,
        )
        a_done = eng_wb.step(f_wb_off, now=1.20)  # finishes walk immediately without 0.72s/0.35s wait
        self.assertEqual(a_done.kind, "click")

        # 3) Instant post-kill loot clicks hand BEFORE next mob (even at 1.1t), then clicks mob next tick; fast 0.15s patrol
        eng_loot = TrainerEngine(MacroConfig(mode="melee", auto_loot=True))
        m_cur = Enemy(x=682, y=341, dist_tiles=1.0, hp_pct=0.25, bar_bbox=(648, 290, 716, 296))
        m_next = Enemy(x=530, y=341, dist_tiles=1.1, hp_pct=1.0, bar_bbox=(496, 290, 564, 296))
        f_kill0 = FrameAnalysis(
            width=w, height=h, tile_px=75.9, has_target=True,
            target_box=(644, 303, 720, 379), target_dist=1.0, target_hp_pct=0.25,
            enemies=[m_cur, m_next], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        eng_loot.step(f_kill0, now=10.0)
        f_dead_loot = FrameAnalysis(
            width=w, height=h, tile_px=75.9, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[m_next], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts, loot_button=(1170, 154),
        )
        a_pk_loot = eng_loot.step(f_dead_loot, now=10.08)
        self.assertEqual((a_pk_loot.kind, a_pk_loot.x, a_pk_loot.y), ("hud_click", 1170, 154))
        a_after_loot = eng_loot.step(f_dead_loot, now=10.14)
        self.assertEqual((a_after_loot.kind, a_after_loot.x, a_after_loot.y), ("click", m_next.x, m_next.y))

        # Room cleared after kill -> patrols after 0.15s instead of 0.85s
        eng_fast_p = TrainerEngine(MacroConfig(mode="melee"))
        eng_fast_p.step(f_kill0, now=20.0)
        f_empty_room = FrameAnalysis(
            width=w, height=h, tile_px=75.9, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        self.assertEqual(eng_fast_p.step(f_empty_room, now=20.05).kind, "none")
        self.assertEqual(eng_fast_p.step(f_empty_room, now=20.22).kind, "click")

        # 4) Direct raycast blocks mob behind angled teal wall while keeping open-door dark floor mob clear + melee intercept
        img_ray = Image.new("RGB", (w, h), (53, 117, 53))
        dr = ImageDraw.Draw(img_ray)
        dr.rectangle([6, 5, int(w * 0.31), int(h * 0.05)], fill=(210, 30, 30))
        dr.rectangle([6, int(h * 0.062), int(w * 0.31), int(h * 0.068)], fill=(30, 150, 220))
        # Dark temple floor (33,64,64) on right side with angled teal wall (77,153,153) only blocking SE ray (~22 deg)
        dr.rectangle([820, 120, w - 1, h - 1], fill=(33, 64, 64))
        dr.rectangle([820, 360, 865, 580], fill=(77, 153, 153))
        # Mob A (SE behind wall, ~5.0t): bar at y=440..445 -> click center ~(985, 487)
        dr.rectangle([951, 440, 1019, 445], fill=(30, 186, 74))
        # Mob B (NE through open dark floor door, ~5.0t): bar at y=160..165 -> click center ~(985, 207)
        dr.rectangle([951, 160, 1019, 165], fill=(30, 186, 74))
        res_ray = analyze_frame(img_ray)
        mob_se = min(res_ray.enemies, key=lambda e: abs(e.y - 487))
        mob_ne = min(res_ray.enemies, key=lambda e: abs(e.y - 207))
        self.assertTrue(mob_se.line_blocked)
        self.assertFalse(mob_ne.line_blocked)

        # While chasing >2.5t target, an adjacent <=1.65t interceptor steals target immediately
        eng_int = TrainerEngine(MacroConfig(mode="melee"))
        far_t = Enemy(x=985, y=341, dist_tiles=5.0, hp_pct=1.0, bar_bbox=(951, 290, 1019, 296))
        adj_i = Enemy(x=682, y=341, dist_tiles=1.0, hp_pct=1.0, bar_bbox=(648, 290, 716, 296))
        f_int = FrameAnalysis(
            width=w, height=h, tile_px=75.9, has_target=True,
            target_box=(947, 303, 1023, 379), target_dist=5.0, target_hp_pct=1.0,
            enemies=[adj_i, far_t], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=walk_pts,
        )
        act_int = eng_int.step(f_int, now=30.0)
        self.assertEqual((act_int.kind, act_int.x, act_int.y), ("click", adj_i.x, adj_i.y))

    def test_hud_preview_banners_and_app_ui_smoke(self) -> None:
        self.assertEqual(macro._fmt_duration(0), "00:00")
        self.assertEqual(macro._fmt_duration(65), "01:05")
        self.assertEqual(macro._fmt_duration(3661), "01:01:01")

        w, h = 1024, 576
        img = _blank_hud_frame(w, h)
        enemies = [
            Enemy(x=420, y=280, dist_tiles=1.2, hp_pct=0.45, bar_bbox=(390, 235, 450, 241), line_blocked=False),
            Enemy(x=700, y=310, dist_tiles=3.1, hp_pct=0.90, bar_bbox=(670, 265, 730, 271), line_blocked=True),
        ]
        frame = FrameAnalysis(
            width=w, height=h, tile_px=64.0, has_target=True,
            target_box=(388, 248, 452, 312), target_dist=1.2, target_hp_pct=0.45,
            enemies=enemies, player_hp=0.20, player_mp=0.75, is_black_frame=False,
            is_exhausted_msg=True, hud_present=False, danger_pk=True,
            loot_button=(940, 140), walk_box=(520, 260, 584, 324),
        )
        prev = macro._draw_preview(img, frame, "melee", (420, 280))
        self.assertEqual(prev.size, (macro.PREVIEW_W, macro.PREVIEW_H))

        import tkinter as tk
        import tempfile
        from unittest import mock

        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest("Tk display unavailable")
            return
        root.withdraw()
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_file = os.path.join(tmpdir, "config.json")
            with (
                mock.patch.object(macro, "CONFIG_PATH", cfg_file),
                mock.patch.object(macro.win32_io, "list_windows", return_value=[]),
                mock.patch.object(macro.win32_io, "find_best_game_window", return_value=None),
            ):
                app = macro.TrainerApp(root)
                app.engine._sword_strong = True
                app._last_analyze_ms = 18.4
                app._update_telemetry(frame)
                self.assertIn("2 mobs · 18ms", app.preview_meta_var.get())
                self.assertIn("Espada Amarela", app.badge_text_var.get())
                self.assertIn("Kills: 0", app.telemetry_var.get())

                app._toggle_compact_mode()
                self.assertTrue(app.compact_mode_var.get())
                app._toggle_compact_mode()
                self.assertFalse(app.compact_mode_var.get())

                app.auto_hp_var.set(False)
                app._sync_control_states()
                self.assertEqual(str(app._hp_spin.cget("state")), "disabled")

                # Captura de prints de debug fica desligada por padrao e so sobe monitor.py quando habilitada
                self.assertFalse(app.debug_capture_var.get())
                with mock.patch.object(macro.subprocess, "Popen") as popen_mock:
                    app._start_monitor()
                    popen_mock.assert_not_called()

                    app.running = True
                    app.debug_capture_var.set(True)
                    app._on_debug_capture_toggled()
                    popen_mock.assert_called_once()
                    app.running = False
                    app.debug_capture_var.set(False)

                app._on_close()

    def test_definitive_floor_medoid_damage_occlusion_spawn_and_walk_guards(self) -> None:
        w, h = 1213, 683  # tile_px = 75.89, cx=606.5, cy=341.5
        # 1) 3D floor medoid stays at (54,72,88) and blocks coffins, torch, pots, and skull-arch wall
        img_room = Image.new("RGB", (w, h), (54, 72, 88))
        dr = ImageDraw.Draw(img_room)
        x_end = int(w * 0.310)
        dr.rectangle([3, 3, x_end, 34], fill=(210, 30, 30))
        dr.rectangle([3, 38, x_end, 47], fill=(60, 188, 252))
        for gx in range(34, w, 76):
            dr.rectangle([gx, 76, gx + 4, h - 1], fill=(38, 38, 38))
        for gy in range(150, h, 76):
            dr.rectangle([0, gy, w - 1, gy + 4], fill=(38, 38, 38))
        # West 3x3 wooden coffins (154,88,0) + bright torch core (235,185,0)
        dr.rectangle([340, 228, 560, 456], fill=(154, 88, 0))
        dr.rectangle([420, 305, 490, 375], fill=(235, 185, 0))
        # East intact/broken ceramic pots (124,148,164) / (89,115,133)
        dr.rectangle([900, 304, 976, 380], fill=(124, 148, 164))
        dr.rectangle([978, 304, 1054, 380], fill=(89, 115, 133))
        # North recessed skull-arch wall (31,41,51) + cap (75,100,123)
        dr.rectangle([568, 150, 646, 225], fill=(31, 41, 51))
        dr.rectangle([568, 120, 646, 150], fill=(75, 100, 123))

        res_room = analyze_frame(img_room)
        walk_map = {d: (wx, wy) for d, wx, wy in res_room.walk_points}
        self.assertNotIn(4, walk_map)  # West coffins/torch blocked
        self.assertTrue(0 not in walk_map or walk_map[0][0] < 900)  # East pots not crossed
        self.assertTrue(2 not in walk_map or walk_map[2][1] > 225)  # North skull-arch not crossed
        self.assertIn(6, walk_map)  # South open corridor stays walkable

        # 2) Player overhead HP bar split by floating red damage text ("21") never erases East/West bars
        img_split = Image.new("RGB", (w, h), (54, 72, 88))
        ds = ImageDraw.Draw(img_split)
        ds.rectangle([3, 3, x_end, 34], fill=(210, 30, 30))
        ds.rectangle([3, 38, x_end, 47], fill=(60, 188, 252))
        # West bar (496..564), player bar (572..640) split by (255,61,61), East bar (648..716)
        ds.rectangle([496, 294, 564, 299], fill=(30, 186, 74))
        ds.rectangle([572, 294, 640, 299], fill=(30, 186, 74))
        ds.rectangle([590, 286, 622, 302], fill=(255, 61, 61))
        ds.rectangle([648, 294, 716, 299], fill=(30, 186, 74))
        res_split = analyze_frame(img_split)
        self.assertEqual(len(res_split.enemies), 2, f"Expected West+East mobs, got {res_split.enemies}")
        xs_found = sorted(e.x for e in res_split.enemies)
        self.assertLess(xs_found[0], 560)
        self.assertGreater(xs_found[1], 650)

        # 3) Adjacent red cape + red damage text ("28") touching low-red (<25%) HP bar & target_box
        img_low = Image.new("RGB", (w, h), (54, 72, 88))
        dl = ImageDraw.Draw(img_low)
        dl.rectangle([3, 3, x_end, 34], fill=(210, 30, 30))
        dl.rectangle([3, 38, x_end, 47], fill=(60, 188, 252))
        # West red cape 14px left of South bar
        dl.rectangle([535, 360, 558, 376], fill=(255, 0, 0))
        # South <25% red+gray HP bar (572..640, 370..375)
        dl.rectangle([571, 369, 641, 376], fill=(38, 38, 38))
        dl.rectangle([572, 370, 588, 375], fill=(207, 50, 50))
        dl.rectangle([589, 370, 640, 375], fill=(105, 105, 105))
        # South square target_box (570..642, 380..450)
        dl.rectangle([570, 380, 642, 450], outline=(204, 49, 45), width=4)
        # Floating red "28" damage blob touching top of HP bar & target_box
        dl.rectangle([592, 358, 620, 371], fill=(225, 55, 55))
        res_low = analyze_frame(img_low)
        self.assertTrue(res_low.has_target)
        self.assertIsNotNone(res_low.target_box)
        self.assertGreaterEqual(res_low.target_box[1], 376)
        self.assertTrue(any(abs(e.x - 606) <= 15 and abs(e.y - 416) <= 15 for e in res_low.enemies))

        # 4) Respawning mob spawn-cloud grace: gets 3rd/4th click instead of 2-click blacklist & 4-step escape
        sig_a = tuple([40] * 160)
        sig_b = tuple([72] * 160)
        f_empty = FrameAnalysis(
            width=w, height=h, tile_px=75.89, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=res_room.walk_points,
        )
        fresh_mob = Enemy(x=682, y=340, dist_tiles=1.0, hp_pct=1.0, bar_bbox=(648, 294, 716, 299))
        f_spawn = FrameAnalysis(
            width=w, height=h, tile_px=75.89, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[fresh_mob], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=res_room.walk_points,
        )
        eng_sp = TrainerEngine(MacroConfig(mode="melee", same_mob_retry_sec=0.95))
        eng_sp.step(f_empty, now=0.0)
        a_s1 = eng_sp.step(f_spawn, now=0.5)
        a_s2 = eng_sp.step(f_spawn, now=1.5)
        a_s3 = eng_sp.step(f_spawn, now=2.5)
        self.assertEqual((a_s1.kind, a_s1.x, a_s1.y), ("click", fresh_mob.x, fresh_mob.y))
        self.assertEqual((a_s2.kind, a_s2.x, a_s2.y), ("click", fresh_mob.x, fresh_mob.y))
        self.assertEqual((a_s3.kind, a_s3.x, a_s3.y), ("click", fresh_mob.x, fresh_mob.y))
        self.assertEqual(eng_sp._migrate_steps_left, 0)

        # 5) 1-frame walk_box dropout while sprinting (m_frame >= min_motion_score) stays locked walking
        eng_wk = TrainerEngine(MacroConfig(mode="melee"))
        eng_wk.step(f_empty, now=0.0)
        self.assertEqual(eng_wk.step(f_empty, now=1.0).kind, "click")
        f_wb_on = FrameAnalysis(
            width=w, height=h, tile_px=75.89, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_b, walk_points=res_room.walk_points, walk_box=(764, 228, 836, 302),
        )
        f_wb_drop_moving = FrameAnalysis(
            width=w, height=h, tile_px=75.89, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=res_room.walk_points, walk_box=None,
        )
        f_wb_stopped = FrameAnalysis(
            width=w, height=h, tile_px=75.89, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, walk_points=res_room.walk_points, walk_box=None,
        )
        self.assertEqual(eng_wk.step(f_wb_on, now=1.08).kind, "none")
        self.assertEqual(eng_wk.step(f_wb_drop_moving, now=1.20).kind, "none")
        self.assertEqual(eng_wk.action_lock, "walk")
        self.assertEqual(eng_wk.step(f_wb_stopped, now=1.32).kind, "click")

        # 6) Weapon swap motion guard ignores floor scrolling behind cell; post-mob-click 0.26s guard blocks double-click
        sig_slot_t = tuple([40] * 108)
        sig_cell_0 = tuple([54, 72, 88] * 36)
        sig_cell_scroll = tuple([120, 40, 140] * 36)
        mob_adj = Enemy(x=576, y=288, dist_tiles=1.0, hp_pct=0.5, bar_bbox=(546, 240, 606, 246))
        eng_sw = TrainerEngine(MacroConfig(mode="melee", strong_sword=True, strong_sword_sec=0.5))
        f_sw0 = FrameAnalysis(
            width=1024, height=576, tile_px=64.0, has_target=True,
            target_box=(546, 256, 606, 320), target_dist=1.0, target_hp_pct=0.5,
            enemies=[mob_adj], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_a, weapon_slot_sig=sig_slot_t, weapon_cell_sig=sig_cell_0,
        )
        f_sw_moving = FrameAnalysis(
            width=1024, height=576, tile_px=64.0, has_target=True,
            target_box=(546, 256, 606, 320), target_dist=1.0, target_hp_pct=0.5,
            enemies=[mob_adj], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_b, weapon_slot_sig=sig_slot_t, weapon_cell_sig=sig_cell_scroll,
        )
        eng_sw.step(f_sw0, now=9.0)
        self.assertEqual(eng_sw.step(f_sw0, now=10.0).kind, "hud_click")
        a_wait_cam = eng_sw.step(f_sw_moving, now=10.4)
        self.assertEqual(a_wait_cam.kind, "none")
        self.assertEqual(eng_sw._swap_step, 1)

        m_left = Enemy(x=530, y=340, dist_tiles=1.0, hp_pct=1.0, bar_bbox=(496, 294, 564, 299))
        m_right = Enemy(x=682, y=340, dist_tiles=1.0, hp_pct=1.0, bar_bbox=(648, 294, 716, 299))
        eng_lat = TrainerEngine(MacroConfig(mode="melee", click_cooldown=0.12))
        a_first = eng_lat.step(
            FrameAnalysis(
                width=w, height=h, tile_px=75.89, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[m_left, m_right], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_a,
            ),
            now=20.0,
        )
        self.assertEqual(a_first.kind, "click")
        # Only m_right visible 0.14s later before target_box renders -> waits instead of clicking a second mob
        a_wait = eng_lat.step(
            FrameAnalysis(
                width=w, height=h, tile_px=75.89, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[m_right], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_a,
            ),
            now=20.14,
        )
        self.assertEqual(a_wait.kind, "none")

    def test_post_attack_click_never_drifts_or_cancels_target(self) -> None:
        w, h = 1213, 683  # tile_px = 75.89, cx=606.5, cy=341.5
        tpx = h / 9.0
        x_end = int(w * 0.310)
        sig_a = tuple([40] * 160)

        # 1) North mob red target_box with BOTH bottom corners covered by player name/HP bar is still recognized
        img_north = Image.new("RGB", (w, h), (42, 42, 46))
        dn = ImageDraw.Draw(img_north)
        dn.rectangle([3, 3, x_end, 34], fill=(210, 30, 30))
        dn.rectangle([3, 38, x_end, 47], fill=(60, 188, 252))
        # North mob HP bar + target box [570..642, 227..303], bottom y=266..305 fully occluded by player name & bar
        dn.rectangle([572, 218, 640, 223], fill=(30, 186, 74))
        dn.rectangle([570, 227, 642, 303], outline=(204, 49, 45), width=4)
        dn.rectangle([564, 266, 648, 306], fill=(42, 42, 46))
        dn.rectangle([572, 294, 640, 299], fill=(30, 186, 74))
        # Orange torch/drop inside right playfield (x = w - 1.65*tile_px) on dark dungeon floor must NOT be loot_button
        dn.rectangle([1072, 160, 1112, 218], fill=(248, 153, 63))

        res_north = analyze_frame(img_north)
        self.assertTrue(res_north.has_target)
        self.assertIsNotNone(res_north.target_box)
        self.assertIsNone(res_north.loot_button)
        self.assertLessEqual(res_north.target_dist or 9.0, 1.25)

        # 2) Post-kill fast patrol (0.15s) or 1-frame HP bar dropout right after clicking next mob NEVER clicks random floor
        walk_pts = res_north.walk_points
        mob_a = Enemy(x=682, y=341, dist_tiles=1.0, hp_pct=0.15, bar_bbox=(648, 294, 716, 299))
        mob_b = Enemy(x=530, y=341, dist_tiles=1.0, hp_pct=1.00, bar_bbox=(496, 294, 564, 299))
        far_c = Enemy(x=910, y=341, dist_tiles=4.0, hp_pct=1.00, bar_bbox=(876, 294, 944, 299))
        eng = TrainerEngine(MacroConfig(mode="melee", nav_mode="explore", auto_loot=True))
        eng.step(
            FrameAnalysis(
                width=w, height=h, tile_px=tpx, has_target=True,
                target_box=(644, 303, 720, 379), target_dist=1.0, target_hp_pct=0.15,
                enemies=[mob_a, mob_b], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_a, walk_points=walk_pts,
            ),
            now=10.0,
        )
        # Mob A dies at 10.05 -> clicks adjacent Mob B accurately
        a_hit_b = eng.step(
            FrameAnalysis(
                width=w, height=h, tile_px=tpx, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[mob_b], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_a, walk_points=walk_pts,
            ),
            now=10.05,
        )
        self.assertEqual((a_hit_b.kind, a_hit_b.x, a_hit_b.y), ("click", mob_b.x, mob_b.y))
        # 0.18s later (> 0.15s post-kill patrol_wait!), Mob B's bar flickers out for 1 frame before target_box renders:
        # must NOT emit random floor walk OR run away to distant far_c!
        a_dropout_empty = eng.step(
            FrameAnalysis(
                width=w, height=h, tile_px=tpx, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_a, walk_points=walk_pts,
            ),
            now=10.23,
        )
        self.assertEqual(a_dropout_empty.kind, "none")
        a_dropout_far = eng.step(
            FrameAnalysis(
                width=w, height=h, tile_px=tpx, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[far_c], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_a, walk_points=walk_pts,
            ),
            now=10.30,
        )
        self.assertEqual(a_dropout_far.kind, "none")

        # 3) Neighbor mob 1 tile away at 25 FPS never injects fake lateral lead; small <0.48t step doesn't re-click at 0.25s
        eng_lead = TrainerEngine(MacroConfig(mode="melee"))
        m_east = Enemy(x=682, y=341, dist_tiles=1.0, hp_pct=1.0, bar_bbox=(648, 294, 716, 299))
        m_se = Enemy(x=682, y=415, dist_tiles=1.38, hp_pct=1.0, bar_bbox=(648, 368, 716, 373))
        eng_lead._prev_enemies = [m_east]
        eng_lead._prev_frame_ts = 20.00
        eng_lead._prev_terrain_sig = sig_a
        a_no_cross_lead = eng_lead.step(
            FrameAnalysis(
                width=w, height=h, tile_px=tpx, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[m_se], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_a, walk_points=walk_pts,
            ),
            now=20.04,
        )
        self.assertEqual((a_no_cross_lead.kind, a_no_cross_lead.x, a_no_cross_lead.y), ("click", m_se.x, m_se.y))
        # Sub-half-tile shift (30px = 0.39t) 0.25s after click must wait for red box instead of clicking beside mob
        m_se_small_shift = Enemy(x=682, y=385, dist_tiles=1.15, hp_pct=1.0, bar_bbox=(648, 338, 716, 343))
        a_hold_subtile = eng_lead.step(
            FrameAnalysis(
                width=w, height=h, tile_px=tpx, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[m_se_small_shift], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_a, walk_points=walk_pts,
            ),
            now=20.29,
        )
        self.assertEqual(a_hold_subtile.kind, "none")

        # 4) Melee target sorting prioritizes cardinal mob over lower-HP diagonal mob
        eng_card = TrainerEngine(MacroConfig(mode="melee", target_priority="min_hp"))
        diag_low = Enemy(x=660, y=285, dist_tiles=1.03, hp_pct=0.30, bar_bbox=(626, 238, 694, 243))
        card_full = Enemy(x=685, y=341, dist_tiles=1.04, hp_pct=1.00, bar_bbox=(651, 294, 719, 299))
        a_card = eng_card.step(
            FrameAnalysis(
                width=w, height=h, tile_px=tpx, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[diag_low, card_full], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_a, walk_points=walk_pts,
            ),
            now=30.0,
        )
        self.assertEqual((a_card.kind, a_card.x, a_card.y), ("click", card_full.x, card_full.y))

        # 5) Approach walk arrival with 1-frame HP-bar dropout holds for target box instead of walking away;
        #    and distant mob walking toward player (2.6t -> 2.1t) with still camera does NOT trigger 4-step escape
        sig_b = tuple([72] * 160)
        eng_arr = TrainerEngine(MacroConfig(mode="melee", nav_mode="explore"))
        eng_arr.step(
            FrameAnalysis(
                width=w, height=h, tile_px=tpx, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[far_c], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_a, walk_points=walk_pts,
            ),
            now=0.0,
        )
        # Camera moved (sig_b) and settled for 0.40s -> walk_state == "arrived", but enemy bar flickered empty
        eng_arr.step(
            FrameAnalysis(
                width=w, height=h, tile_px=tpx, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[far_c], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_b, walk_points=walk_pts,
            ),
            now=0.40,
        )
        a_arr_hold = eng_arr.step(
            FrameAnalysis(
                width=w, height=h, tile_px=tpx, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_b, walk_points=walk_pts,
            ),
            now=0.82,
        )
        self.assertEqual(a_arr_hold.kind, "none")

        eng_close = TrainerEngine(MacroConfig(mode="melee", nav_mode="explore"))
        mob_26 = Enemy(x=804, y=341, dist_tiles=2.6, hp_pct=1.0, bar_bbox=(770, 294, 838, 299))
        mob_21 = Enemy(x=766, y=341, dist_tiles=2.1, hp_pct=1.0, bar_bbox=(732, 294, 800, 299))
        a_c0 = eng_close.step(
            FrameAnalysis(
                width=w, height=h, tile_px=tpx, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[mob_26], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_a, walk_points=walk_pts,
            ),
            now=0.0,
        )
        self.assertEqual((a_c0.kind, a_c0.x, a_c0.y), ("click", mob_26.x, mob_26.y))
        a_c1 = eng_close.step(
            FrameAnalysis(
                width=w, height=h, tile_px=tpx, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[mob_21], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=sig_a, walk_points=walk_pts,
            ),
            now=0.80,
        )
        self.assertNotEqual(eng_close.action_lock, "escape_unreachable")
        self.assertEqual(len(eng_close._blacklist), 0)
        self.assertEqual(a_c1.kind, "none")

    def test_narrow_ledge_single_walk_dir_rotates_to_short_step(self) -> None:
        # Simulates the narrow stone corridor pocket: only North (dir 2) is in walk_points (606, 170),
        # while East/NE/South are blocked at ~1.05t and NW/West have 1-tile open corridor before wall at >=1.45t.
        w, h, tpx = 1213, 683, 75.89
        cx, cy = w / 2.0, h / 2.0
        sig_still = tuple([55] * 160)
        blocked_pts = (
            (int(cx + 1.05 * tpx), int(cy)),                              # East cliff edge
            (int(cx + 0.75 * 1.05 * tpx), int(cy - 0.75 * 1.05 * tpx)),   # NE cliff edge
            (int(cx), int(cy - 2.65 * tpx)),                              # North dead-end wall beyond (606, 170)
            (int(cx - 0.75 * 1.85 * tpx), int(cy - 0.75 * 1.85 * tpx)),   # NW corridor turn (open at 1t)
            (int(cx - 1.45 * tpx), int(cy)),                              # West wall beyond 1t stone tile
            (int(cx - 0.75 * 1.05 * tpx), int(cy + 0.75 * 1.05 * tpx)),   # SW cliff/wall
            (int(cx), int(cy + 1.05 * tpx)),                              # South wall
            (int(cx + 0.75 * 1.05 * tpx), int(cy + 0.75 * 1.05 * tpx)),   # SE cliff edge
        )
        f_pocket = FrameAnalysis(
            width=w, height=h, tile_px=tpx, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_still,
            walk_points=((2, 606, 170),),
            blocked_points=blocked_pts,
        )
        eng = TrainerEngine(MacroConfig(mode="melee", nav_mode="explore"))
        eng.step(f_pocket, now=0.0)

        # 1st walk tries the single walk_map point (606, 170)
        a1 = eng.step(f_pocket, now=1.0)
        self.assertEqual((a1.kind, a1.x, a1.y), ("click", 606, 170))

        # 2nd walk after North is blocked must NOT repeat (606, 170); falls back to ~1-tile unblocked turn (NW/West)
        a2 = eng.step(f_pocket, now=1.8)
        self.assertEqual(a2.kind, "click")
        self.assertNotEqual((a2.x, a2.y), (606, 170))
        self.assertLess(a2.x, int(cx) - 20)  # Escapes left/NW instead of East cliff or North loop
        self.assertTrue(is_safe_game_point(a2.x, a2.y, w, h, tpx, for_walk=True))

        # 3rd walk if a2 also fails must keep rotating to another unblocked direction (never back to 606, 170)
        a3 = eng.step(f_pocket, now=2.6)
        self.assertEqual(a3.kind, "click")
        self.assertNotEqual((a3.x, a3.y), (606, 170))
        self.assertNotEqual((a3.x, a3.y), (a2.x, a2.y))

    def test_engine_blocks_blind_walk_across_wall(self) -> None:
        w, h, tpx = 1213, 683, 75.89
        cx, cy = w / 2.0, h / 2.0
        sig_still = tuple([55] * 160)

        # When walk_points is empty and West/North have nearby wall blocked_points, blind walk must not cross wall
        wall_pts = (
            (int(cx - 1.3 * tpx), int(cy)),
            (int(cx - 1.3 * tpx), int(cy - 1.3 * tpx)),
            (int(cx), int(cy - 1.3 * tpx)),
            (int(cx + 1.3 * tpx), int(cy - 1.3 * tpx)),
            (int(cx - 1.3 * tpx), int(cy + 1.3 * tpx)),
        )
        f_wall = FrameAnalysis(
            width=w, height=h, tile_px=tpx, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[], player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=sig_still,
            walk_points=(),
            blocked_points=wall_pts,
        )
        eng2 = TrainerEngine(MacroConfig(mode="melee", nav_mode="explore"))
        eng2.step(f_wall, now=0.0)
        act_w = eng2.step(f_wall, now=1.2)
        self.assertEqual(act_w.kind, "click")
        # Must escape toward open East/South/SE rather than crossing the West/North wall into void
        self.assertTrue(act_w.x >= int(cx) - 5 and act_w.y >= int(cy) - 5, f"Clicked behind wall: ({act_w.x}, {act_w.y})")

    def test_training_sword_hud_detection_ignores_other_swords_and_finds_popup(self) -> None:
        w, h = 1213, 683
        t = h / 9.0
        c0 = int(round(w - 0.54 * t))
        cy = int(round(h - 2.72 * t))
        r = int(round(0.42 * t))

        def _draw_training_sword(draw: ImageDraw.ImageDraw, cx_s: int, cy_s: int) -> None:
            draw.rectangle([cx_s - r, cy_s - r, cx_s + r, cy_s + r], fill=(22, 22, 24))
            # Thin neutral grey blade (~9% of slot)
            draw.polygon([
                (cx_s - 6, cy_s + 2),
                (cx_s + 20, cy_s - 24),
                (cx_s + 26, cy_s - 18),
                (cx_s, cy_s + 8),
            ], fill=(145, 145, 145))
            # Brass/ochre crossguard (~3% of slot)
            draw.rectangle([cx_s - 14, cy_s + 2, cx_s + 2, cy_s + 11], fill=(136, 112, 0))
            # Brown leather grip (~3% of slot)
            draw.rectangle([cx_s - 20, cy_s + 11, cx_s - 6, cy_s + 22], fill=(105, 71, 44))

        def _draw_sword(draw: ImageDraw.ImageDraw, cx_s: int, cy_s: int, blade_rgb: tuple[int, int, int], hilt_rgb: tuple[int, int, int]) -> None:
            draw.rectangle([cx_s - r, cy_s - r, cx_s + r, cy_s + r], fill=(22, 22, 24))
            # Wide diagonal blade filling ~20% of slot
            draw.polygon([
                (cx_s - 10, cy_s + 2),
                (cx_s + 18, cy_s - 28),
                (cx_s + 30, cy_s - 16),
                (cx_s + 2, cy_s + 14),
            ], fill=blade_rgb)
            # Guard/hilt filling ~8% of slot
            draw.rectangle([cx_s - 20, cy_s + 4, cx_s + 6, cy_s + 18], fill=hilt_rgb)
            draw.rectangle([cx_s - 24, cy_s + 14, cx_s - 10, cy_s + 28], fill=hilt_rgb)

        # 0) Blank HUD frame without weapon slot returns None (safe for synthetic tests)
        self.assertIsNone(analyze_frame(_blank_hud_frame(w, h)).training_sword_equipped)

        # 1) Real Training sword (thin gray blade + brass guard + brown grip) equipped -> True
        img_train = _blank_hud_frame(w, h)
        _draw_training_sword(ImageDraw.Draw(img_train), c0, cy)
        res_train = analyze_frame(img_train)
        self.assertTrue(res_train.training_sword_equipped)
        self.assertIsNone(res_train.training_sword_popup_pos)

        # 2) Any other sword (farm silver+lime sword, yellow/gold, blue/ice, red/dragon) -> False
        for blade, hilt in (
            ((196, 188, 204), (187, 225, 36)),
            ((230, 200, 45), (160, 110, 20)),
            ((60, 185, 245), (30, 90, 160)),
            ((220, 45, 45), (120, 25, 25)),
        ):
            img_other = _blank_hud_frame(w, h)
            _draw_sword(ImageDraw.Draw(img_other), c0, cy, blade, hilt)
            self.assertIs(analyze_frame(img_other).training_sword_equipped, False)

        # 3) Farm sword equipped + Training Sword sitting in popup cell k=2 -> located!
        img_popup = _blank_hud_frame(w, h)
        d_pop = ImageDraw.Draw(img_popup)
        _draw_sword(d_pop, c0, cy, (196, 188, 204), (187, 225, 36))
        c1 = int(round(c0 - 1.03 * t))
        c2 = int(round(c0 - 2 * 1.03 * t))
        _draw_sword(d_pop, c1, cy, (60, 185, 245), (30, 90, 160))
        _draw_training_sword(d_pop, c2, cy)
        res_pop = analyze_frame(img_popup)
        self.assertIs(res_pop.training_sword_equipped, False)
        self.assertIsNotNone(res_pop.training_sword_popup_pos)
        px, py = res_pop.training_sword_popup_pos
        self.assertLessEqual(abs(px - c2), 4)
        self.assertLessEqual(abs(py - cy), 4)

    def test_engine_auto_returns_to_training_sword_and_farm_mode_never_swaps(self) -> None:
        w, h, t = 1213, 683, 683 / 9.0
        sx = int(w - 0.54 * t)
        sy = int(h - 2.72 * t)
        pop_x = int(round(sx - 2 * 1.03 * t))
        mob = Enemy(x=682, y=340, dist_tiles=1.0, hp_pct=1.0, bar_bbox=(648, 294, 716, 299))
        sig_a = tuple([40] * 160)
        sig_b = tuple([90] * 160)
        cell_closed = tuple([40, 45, 50] * 36)
        cell_flicker = tuple([120, 40, 140] * 36)
        slot_sig = tuple([180] * 108)

        def _fr(
            *,
            training: bool,
            popup: tuple[int, int] | None = None,
            tsig: tuple[int, ...] = sig_a,
            csig: tuple[int, ...] = cell_closed,
        ) -> FrameAnalysis:
            return FrameAnalysis(
                width=w, height=h, tile_px=t, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[mob], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=tsig, weapon_slot_sig=slot_sig, weapon_cell_sig=csig,
                training_sword_equipped=training, training_sword_popup_pos=popup,
            )

        # 1) Normal melee mode (even with strong_sword=False) detects wrong sword and immediately swaps back
        eng = TrainerEngine(MacroConfig(mode="melee", strong_sword=False, farm_mode=False))
        a_open = eng.step(_fr(training=False), now=10.0)
        self.assertEqual((a_open.kind, a_open.x, a_open.y), ("hud_click", sx, sy))
        self.assertEqual(eng.action_lock, "sword_swap")

        # Camera moved during step 1, BUT training sword popup is visible -> clicks popup directly (never closes menu!)
        a_pick = eng.step(_fr(training=False, popup=(pop_x, sy), tsig=sig_b), now=10.4)
        self.assertEqual((a_pick.kind, a_pick.x, a_pick.y), ("hud_click", pop_x, sy))

        # Step 2: cell flicker while training_sword_equipped=False MUST NOT falsely confirm swap done
        a_wait = eng.step(_fr(training=False, popup=(pop_x, sy), csig=cell_flicker), now=10.8)
        self.assertEqual(a_wait.kind, "none")
        self.assertEqual(eng.action_lock, "sword_swap")

        # Once training_sword_equipped=True -> confirms immediately and resumes attacking the mob
        a_atk = eng.step(_fr(training=True), now=11.0)
        self.assertEqual(eng.action_lock, "")
        self.assertFalse(eng.sword_strong)
        self.assertEqual(a_atk.kind, "click")
        self.assertAlmostEqual(a_atk.x, mob.x, delta=4)

        # 2) Farm mode NEVER swaps back to training sword when another sword is equipped
        for ss in (False, True):
            eng_farm = TrainerEngine(MacroConfig(mode="melee", strong_sword=ss, farm_mode=True))
            a_farm = eng_farm.step(_fr(training=False), now=20.0)
            self.assertEqual(a_farm.kind, "click")
            self.assertAlmostEqual(a_farm.x, mob.x, delta=4)
            self.assertEqual(eng_farm.action_lock, "")

        # 3) Farm mode AUTOMATICALLY swaps away from Training Sword when it is equipped (even with strong_sword=False)
        cx = int(sx - 1.03 * t)
        eng_farm_sw = TrainerEngine(MacroConfig(mode="melee", strong_sword=False, farm_mode=True))
        a_f_open = eng_farm_sw.step(_fr(training=True), now=30.0)
        self.assertEqual((a_f_open.kind, a_f_open.x, a_f_open.y), ("hud_click", sx, sy))
        self.assertEqual(eng_farm_sw.action_lock, "sword_swap")
        # Menu opened -> clicks left cell to equip farm sword
        a_f_pick = eng_farm_sw.step(_fr(training=True, csig=cell_flicker), now=30.4)
        self.assertEqual((a_f_pick.kind, a_f_pick.x, a_f_pick.y), ("hud_click", cx, sy))
        # Once training_sword_equipped=False -> confirms swap and attacks immediately without swapping back
        a_f_atk = eng_farm_sw.step(_fr(training=False), now=30.8)
        self.assertEqual(eng_farm_sw.action_lock, "")
        self.assertTrue(eng_farm_sw.sword_strong)
        self.assertEqual(a_f_atk.kind, "click")
        self.assertAlmostEqual(a_f_atk.x, mob.x, delta=4)

    def test_swap_hud_none_popup_cam_move_and_breakout_retry_cooldown(self) -> None:
        import numpy as np
        from vision import _detect_training_sword_hud

        w, h = 1213, 683
        t = h / 9.0
        c0 = int(round(w - 0.54 * t))
        cy = int(round(h - 2.72 * t))
        r = int(round(0.42 * t))
        c2 = int(round(c0 - 2 * 1.03 * t))

        # 1) c0 returns None (overlay/highlight) -> still scans popup slots k=1..4 and finds training sword
        img = _blank_hud_frame(w, h)
        draw = ImageDraw.Draw(img)
        draw.rectangle([c2 - r, cy - r, c2 + r, cy + r], fill=(22, 22, 24))
        draw.polygon([
            (c2 - 6, cy + 2),
            (c2 + 20, cy - 24),
            (c2 + 26, cy - 18),
            (c2, cy + 8),
        ], fill=(145, 145, 145))
        draw.rectangle([c2 - 14, cy + 2, c2 + 2, cy + 11], fill=(136, 112, 0))
        draw.rectangle([c2 - 20, cy + 11, c2 - 6, cy + 22], fill=(105, 71, 44))

        eq, pop = _detect_training_sword_hud(np.asarray(img), w, h, t)
        self.assertIsNone(eq)
        self.assertIsNotNone(pop)
        self.assertLessEqual(abs(pop[0] - c2), 4)
        self.assertLessEqual(abs(pop[1] - cy), 4)

        # 2) Engine recognizes menu opened when training_sword_equipped drops to None even if cam moved
        sx = int(w - 0.54 * t)
        sy = int(h - 2.72 * t)
        sig_a = tuple([40] * 160)
        sig_b = tuple([95] * 160)
        slot_0 = tuple([50] * 108)
        slot_1 = tuple([120] * 108)
        cell_0 = tuple([50, 60, 70] * 36)
        mob = Enemy(x=682, y=340, dist_tiles=1.0, hp_pct=1.0, bar_bbox=(648, 294, 716, 299))

        def _f(train: bool | None, slot_sig: tuple[int, ...], tsig: tuple[int, ...], *, exh: bool = False) -> FrameAnalysis:
            return FrameAnalysis(
                width=w, height=h, tile_px=t, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=[mob], player_hp=1.0, player_mp=1.0, is_black_frame=False,
                terrain_sig=tsig, weapon_slot_sig=slot_sig, weapon_cell_sig=cell_0,
                training_sword_equipped=train, is_exhausted_msg=exh,
            )

        eng = TrainerEngine(MacroConfig(mode="melee", strong_sword=True, strong_sword_sec=0.5))
        eng._breakout = True
        eng._breakout_start = 10.0
        eng._breakout_last_progress = 10.0
        a1 = eng.step(_f(True, slot_0, sig_a), now=10.0)
        self.assertEqual((a1.kind, a1.x, a1.y), ("hud_click", sx, sy))
        self.assertEqual(eng._swap_step, 1)

        # Menu highlight makes c0 -> None and camera scrolls: still proceeds to step 2 (clicks left cell) instead of closing menu
        a2 = eng.step(_f(None, slot_1, sig_b), now=10.4)
        self.assertEqual(a2.kind, "hud_click")
        self.assertNotEqual((a2.x, a2.y), (sx, sy))
        self.assertEqual(eng._swap_step, 2)
        self.assertTrue(eng._swap_slot_opened)

        # 3) If swap step 1 fails during breakout, retry cooldown is short (2.5s), not 10s
        eng_bo = TrainerEngine(MacroConfig(mode="melee", strong_sword=True, strong_sword_sec=0.5))
        eng_bo._breakout = True
        eng_bo._breakout_start = 20.0
        eng_bo._breakout_last_progress = 20.0
        eng_bo.step(_f(True, slot_0, sig_a), now=20.0)
        eng_bo.step(_f(True, slot_0, sig_a), now=20.9)  # retry 1
        eng_bo.step(_f(True, slot_0, sig_a), now=21.8)  # retry 2
        a_fail = eng_bo.step(_f(True, slot_0, sig_a), now=22.7)
        self.assertIn("Troca falhou", a_fail.reason)
        self.assertAlmostEqual(eng_bo._swap_missing_until, 22.7 + 2.5, delta=0.05)

    def test_pvp_timer_icon_hud_exclamation_and_new_title_modal(self) -> None:
        import numpy as np
        from vision import _find_back_button, _is_hud_point

        w, h = 1213, 683
        t = h / 9.0

        # 1) Blue '!' notification button area must be treated as HUD
        self.assertTrue(_is_hud_point(int(w * 0.58), int(h * 0.05), w, h))

        # 2) PvP red no-PZ timer icon below MP bar triggers danger_pk=True
        img_pvp = _blank_hud_frame(w, h)
        d = ImageDraw.Draw(img_pvp)
        cx_i, cy_i = int(w * 0.077), int(h * 0.110)
        d.ellipse([cx_i - 13, cy_i - 13, cx_i + 13, cy_i + 13], outline=(230, 30, 30), width=4)
        d.line([(cx_i - 9, cy_i - 9), (cx_i + 9, cy_i + 9)], fill=(230, 30, 30), width=4)
        self.assertTrue(analyze_frame(img_pvp).danger_pk)

        # Without icon or with green/purple potion timer icon -> danger_pk=False
        self.assertFalse(analyze_frame(_blank_hud_frame(w, h)).danger_pk)
        img_pot = _blank_hud_frame(w, h)
        dp = ImageDraw.Draw(img_pot)
        dp.ellipse([cx_i - 13, cy_i - 13, cx_i + 13, cy_i + 13], outline=(80, 210, 90), width=4)
        self.assertFalse(analyze_frame(img_pot).danger_pk)

        # 3) "New Title" modal with short text + white "Close" button in bottom-right + top-right back arrow
        img_modal = Image.new("RGB", (w, h), (35, 35, 40))
        dm = ImageDraw.Draw(img_modal)
        # Top-right back arrow (dim background, bright grey/white arrow)
        ax0, ay0 = w - int(t * 0.95), int(t * 0.18)
        dm.polygon([
            (ax0, ay0 + 18),
            (ax0 + 24, ay0),
            (ax0 + 24, ay0 + 11),
            (ax0 + 46, ay0 + 11),
            (ax0 + 46, ay0 + 25),
            (ax0 + 24, ay0 + 25),
            (ax0 + 24, ay0 + 36),
        ], fill=(205, 205, 205))
        # Bottom-right "Close" button white rectangle border
        dm.rectangle([int(w * 0.81), int(h * 0.72), int(w * 0.94), int(h * 0.83)], outline=(240, 240, 240), width=4)
        back_btn, player_menu = _find_back_button(np.asarray(img_modal), w, h, t)
        self.assertIsNotNone(back_btn)
        self.assertFalse(player_menu)

    def test_pvp_timer_icon_rejects_cape_and_square_target_box(self) -> None:
        import numpy as np
        from vision import _detect_pvp_timer_icon

        for (w, h) in ((1213, 683), (866, 487)):
            t = h / 9.0
            cx_i, cy_i = int(w * 0.077), int(h * 0.110)
            rad = max(7, round(13 * h / 683.0))
            wd = max(2, round(4 * h / 683.0))

            # Real circular slashed PvP icon must return True
            img_ok = Image.new("RGB", (w, h), (50, 60, 70))
            d_ok = ImageDraw.Draw(img_ok)
            d_ok.ellipse([cx_i - rad, cy_i - rad, cx_i + rad, cy_i + rad], outline=(230, 30, 30), width=wd)
            d_ok.line(
                [(cx_i - int(rad * 0.7), cy_i - int(rad * 0.7)), (cx_i + int(rad * 0.7), cy_i + int(rad * 0.7))],
                fill=(230, 30, 30),
                width=wd,
            )
            self.assertTrue(_detect_pvp_timer_icon(np.asarray(img_ok), w, h, t))

            # Solid red vampire cape inside ROI -> False
            img_cape = Image.new("RGB", (w, h), (50, 60, 70))
            ImageDraw.Draw(img_cape).rectangle([cx_i - rad, cy_i - rad, cx_i + rad, cy_i + rad], fill=(220, 20, 20))
            self.assertFalse(_detect_pvp_timer_icon(np.asarray(img_cape), w, h, t))

            # Red blob touching bottom ROI edge (entering from playfield) -> False
            img_edge = Image.new("RGB", (w, h), (50, 60, 70))
            y_bot = int(h * 0.145)
            ImageDraw.Draw(img_edge).ellipse([cx_i - rad, y_bot - rad * 2, cx_i + rad, y_bot + 4], outline=(230, 30, 30), width=wd)
            self.assertFalse(_detect_pvp_timer_icon(np.asarray(img_edge), w, h, t))

            # Square red target box inside ROI -> False
            img_box = Image.new("RGB", (w, h), (50, 60, 70))
            ImageDraw.Draw(img_box).rectangle([cx_i - rad, cy_i - rad, cx_i + rad, cy_i + rad], outline=(230, 30, 30), width=wd)
            self.assertFalse(_detect_pvp_timer_icon(np.asarray(img_box), w, h, t))

    def test_pk_flee_expires_breaks_out_and_clears_walk_status(self) -> None:
        w, h = 866, 487
        t = h / 9.0
        cx, cy = w // 2, h // 2
        mob = Enemy(x=int(cx + t), y=cy, dist_tiles=1.0, hp_pct=0.9, bar_bbox=(int(cx + t - 20), cy - 28, int(cx + t + 20), cy - 22))

        def _mk_frame(*, danger_pk: bool, walk_points=(), loot_button=None, sig_val: int = 10) -> FrameAnalysis:
            return FrameAnalysis(
                width=w,
                height=h,
                tile_px=t,
                has_target=False,
                target_box=None,
                target_dist=None,
                target_hp_pct=None,
                enemies=[mob],
                player_hp=1.0,
                player_mp=1.0,
                hud_present=True,
                is_black_frame=False,
                is_exhausted_msg=False,
                danger_pk=danger_pk,
                walk_points=walk_points,
                blocked_points=(),
                terrain_sig=(sig_val,) * 16,
                loot_button=loot_button,
            )

        # (a) Single false-positive PK frame while cornered (no adjacent blocker) -> expires and attacks mob again
        eng_a = TrainerEngine(MacroConfig(alert_on_pk=True, auto_hp=False, mode="melee"))
        f_pk_empty = FrameAnalysis(
            width=w,
            height=h,
            tile_px=t,
            has_target=False,
            target_box=None,
            target_dist=None,
            target_hp_pct=None,
            enemies=[],
            player_hp=1.0,
            player_mp=1.0,
            hud_present=True,
            is_black_frame=False,
            is_exhausted_msg=False,
            danger_pk=True,
            walk_points=(),
            blocked_points=(),
            terrain_sig=(10,) * 16,
        )
        act0 = eng_a.step(f_pk_empty, now=10.0)
        self.assertEqual(eng_a.action_lock, "pk_flee")
        self.assertTrue(act0.alert)
        act1 = eng_a.step(_mk_frame(danger_pk=False, walk_points=()), now=23.0)
        self.assertEqual(eng_a.action_lock, "")
        self.assertEqual(act1.kind, "click")
        self.assertIn("Atacar", act1.reason)

        # (b) Persistent PK while cornered with adjacent blocker -> enters breakout after blocked walks and stays in it
        eng_b = TrainerEngine(MacroConfig(alert_on_pk=True, auto_hp=False, mode="melee"))
        now_b = 10.0
        for _ in range(12):
            eng_b.step(_mk_frame(danger_pk=True, walk_points=()), now=now_b)
            if eng_b.action_lock == "breakout":
                break
            now_b += 0.9
        self.assertEqual(eng_b.action_lock, "breakout")
        self.assertTrue(eng_b._pk_breakout)
        # Persistent danger_pk must not cancel active pk_breakout
        eng_b.step(_mk_frame(danger_pk=True, walk_points=()), now=now_b + 0.5)
        self.assertEqual(eng_b.action_lock, "breakout")
        self.assertTrue(eng_b._pk_breakout)

        # (c) Residual walk_status cleared on loot click and on attack click
        eng_c = TrainerEngine(MacroConfig(alert_on_pk=True, auto_hp=False, auto_loot=True, mode="melee"))
        eng_c._walk_status = "Sem saída do local -> mantendo treino (player ignorado)"
        eng_c._post_kill_loot_until = 15.0
        act_loot = eng_c.step(_mk_frame(danger_pk=False, walk_points=(), loot_button=(836, 110)), now=10.0)
        self.assertEqual(act_loot.kind, "hud_click")
        self.assertEqual(eng_c.walk_status, "")

        eng_c2 = TrainerEngine(MacroConfig(alert_on_pk=True, auto_hp=False, auto_loot=False, mode="melee"))
        eng_c2._walk_status = "Sem saída do local -> mantendo treino (player ignorado)"
        act_atk = eng_c2.step(_mk_frame(danger_pk=False, walk_points=()), now=10.0)
        self.assertIn("Atacar", act_atk.reason)
        self.assertEqual(eng_c2.walk_status, "")

    def test_disable_pk_alert_disables_detection_banner_and_active_flee(self) -> None:
        # 1a) PK player skull/orange name: detect_pk=False clears danger_pk while still excluding PK from enemies
        img_pk = _blank_hud_frame(1280, 720)
        d = ImageDraw.Draw(img_pk)
        d.rectangle([800, 260, 859, 265], fill=(40, 210, 40))
        d.rectangle([812, 238, 860, 250], fill=(240, 240, 240))
        d.rectangle([360, 260, 431, 265], fill=(40, 210, 40))
        d.rectangle([370, 238, 420, 252], fill=(235, 70, 20))

        res_on = analyze_frame(img_pk, detect_pk=True)
        self.assertTrue(res_on.danger_pk)
        res_off = analyze_frame(img_pk, detect_pk=False)
        self.assertFalse(res_off.danger_pk)
        self.assertEqual(len(res_off.enemies), 1)
        self.assertGreater(res_off.enemies[0].x, 750)

        # 1b) PvP red no-PZ timer icon: detect_pk=False skips icon trigger
        w, h = 1213, 683
        img_pvp = _blank_hud_frame(w, h)
        dp = ImageDraw.Draw(img_pvp)
        cx_i, cy_i = int(w * 0.077), int(h * 0.110)
        dp.ellipse([cx_i - 13, cy_i - 13, cx_i + 13, cy_i + 13], outline=(230, 30, 30), width=4)
        dp.line([(cx_i - 9, cy_i - 9), (cx_i + 9, cy_i + 9)], fill=(230, 30, 30), width=4)
        self.assertTrue(analyze_frame(img_pvp, detect_pk=True).danger_pk)
        self.assertFalse(analyze_frame(img_pvp, detect_pk=False).danger_pk)

        # 2) Preview banner obeys show_pk_alert
        from macro import _draw_preview

        prev_on = _draw_preview(img_pk, res_on, "melee", None, show_pk_alert=True)
        prev_off = _draw_preview(img_pk, res_on, "melee", None, show_pk_alert=False)
        self.assertEqual(prev_on.getpixel((10, 4)), (0xDA, 0x36, 0x33))
        self.assertNotEqual(prev_off.getpixel((10, 4)), (0xDA, 0x36, 0x33))

        # 3) Engine immediately clears active pk_flee and pk_breakout when alert_on_pk becomes False
        mob = Enemy(x=720, y=360, hp_pct=0.8, dist_tiles=1.0, bar_bbox=(690, 300, 750, 306))
        f_pk = FrameAnalysis(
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
            hud_present=True,
            danger_pk=True,
            walk_points=((0, 720, 360), (4, 560, 360)),
            blocked_points=(),
            terrain_sig=(10,) * 16,
        )
        eng_flee = TrainerEngine(MacroConfig(alert_on_pk=True, auto_hp=False, mode="melee"))
        act0 = eng_flee.step(f_pk, now=10.0)
        self.assertEqual(eng_flee.action_lock, "pk_flee")
        self.assertTrue(act0.alert)

        eng_flee.config = MacroConfig(alert_on_pk=False, auto_hp=False, mode="melee")
        act1 = eng_flee.step(f_pk, now=10.5)
        self.assertFalse(eng_flee._pk_fleeing)
        self.assertFalse(eng_flee._pk_breakout)
        self.assertEqual(eng_flee._migrate_steps_left, 0)
        self.assertFalse(act1.alert)

        eng_bo = TrainerEngine(MacroConfig(alert_on_pk=True, auto_hp=False, mode="melee"))
        eng_bo._pk_breakout = True
        eng_bo._breakout = True
        eng_bo._breakout_steps = 4
        eng_bo.config = MacroConfig(alert_on_pk=False, auto_hp=False, mode="melee")
        act_bo = eng_bo.step(f_pk, now=10.5)
        self.assertFalse(eng_bo._pk_breakout)
        self.assertFalse(eng_bo._breakout)
        self.assertEqual(eng_bo._breakout_steps, 0)
        self.assertFalse(act_bo.alert)

    def test_ptrain_trapped_in_corner_uses_yellow_sword_breakout_then_exits(self) -> None:
        # Scenario from 20261229_214222_607.png: 866x487, corner with all 8 dirs blocked and 1 adjacent blocker
        blocker = Enemy(
            x=378,
            y=242,
            dist_tiles=1.02,
            hp_pct=0.18,
            bar_bbox=(354, 210, 402, 213),
            line_blocked=False,
        )
        blocked_8 = (
            (489, 243), (475, 200), (433, 186), (374, 184),
            (332, 243), (390, 286), (433, 300), (475, 286),
        )

        def _corner_frame(
            *,
            enemies,
            walk_points=(),
            blocked_points=blocked_8,
            has_target=False,
            training_sword=True,
            cell_sig=30,
            slot_sig=70,
        ) -> FrameAnalysis:
            return FrameAnalysis(
                width=866,
                height=487,
                tile_px=54.1,
                has_target=has_target,
                target_box=(353, 218, 405, 270) if has_target else None,
                target_dist=1.02 if has_target else None,
                target_hp_pct=0.18 if has_target else None,
                enemies=enemies,
                player_hp=0.60,
                player_mp=0.90,
                is_black_frame=False,
                hud_present=True,
                walk_points=walk_points,
                blocked_points=blocked_points,
                training_sword_equipped=training_sword,
                weapon_cell_sig=(cell_sig,) * 64,
                weapon_slot_sig=(slot_sig,) * 64,
                terrain_sig=(50,) * 160,
            )

        # (a) After 3 failed walks with constant terrain_sig, enters breakout ("Preso entre mobs")
        eng = TrainerEngine(
            MacroConfig(
                mode="melee",
                ptrain_mode=True,
                strong_sword=True,
                ptrain_interval_sec=1.5,
                anti_exhaust_sec=0.0,
                auto_hp=False,
                auto_mp=False,
            )
        )
        now = 10.0
        enter_act = None
        for _ in range(16):
            act = eng.step(_corner_frame(enemies=[blocker]), now=now)
            if eng.action_lock == "breakout":
                enter_act = act
                break
            now += 0.6
        self.assertIsNotNone(enter_act)
        self.assertEqual(eng.action_lock, "breakout")
        self.assertIn("Preso entre mobs", enter_act.reason)

        # Swaps to yellow sword, then clicks blocker
        now += 0.5
        a_open = eng.step(_corner_frame(enemies=[blocker], training_sword=True), now=now)
        self.assertEqual(a_open.kind, "hud_click")
        self.assertIn("abrindo armas", a_open.reason)
        now += 0.5
        a_equip = eng.step(
            _corner_frame(enemies=[blocker], training_sword=True, cell_sig=90, slot_sig=70),
            now=now,
        )
        self.assertEqual(a_equip.kind, "hud_click")
        now += 0.8
        a_atk = eng.step(
            _corner_frame(enemies=[blocker], training_sword=False, cell_sig=30, slot_sig=120),
            now=now,
        )
        self.assertTrue(eng.sword_strong)
        self.assertEqual((a_atk.kind, a_atk.x, a_atk.y), ("click", blocker.x, blocker.y))
        self.assertIn("Preso: atacando mob", a_atk.reason)

        # Blocker dies -> exits breakout ("Caminho livre"), swaps back to training sword, then walks out
        exit_pt = (280, 243)
        now += 0.5
        a_clear = eng.step(
            _corner_frame(
                enemies=[],
                walk_points=((4, exit_pt[0], exit_pt[1]),),
                blocked_points=(),
                training_sword=False,
                cell_sig=30,
                slot_sig=120,
            ),
            now=now,
        )
        self.assertIn("Caminho livre", a_clear.reason)
        now += 0.6
        a_back_open = eng.step(
            _corner_frame(
                enemies=[],
                walk_points=((4, exit_pt[0], exit_pt[1]),),
                blocked_points=(),
                training_sword=False,
                cell_sig=30,
                slot_sig=120,
            ),
            now=now,
        )
        self.assertEqual(a_back_open.kind, "hud_click")
        now += 0.5
        a_back_equip = eng.step(
            _corner_frame(
                enemies=[],
                walk_points=((4, exit_pt[0], exit_pt[1]),),
                blocked_points=(),
                training_sword=False,
                cell_sig=90,
                slot_sig=120,
            ),
            now=now,
        )
        self.assertEqual(a_back_equip.kind, "hud_click")
        now += 0.8
        a_exit = eng.step(
            _corner_frame(
                enemies=[],
                walk_points=((4, exit_pt[0], exit_pt[1]),),
                blocked_points=(),
                training_sword=True,
                cell_sig=30,
                slot_sig=70,
            ),
            now=now,
        )
        self.assertFalse(eng.sword_strong)
        self.assertEqual((a_exit.kind, a_exit.x, a_exit.y), ("click", exit_pt[0], exit_pt[1]))

        # (b) When _emit_safe_walk returns kind=='none' (e.g. player overlapping all dirs) with adjacent mob -> immediate breakout
        eng2 = TrainerEngine(
            MacroConfig(
                mode="melee",
                ptrain_mode=True,
                strong_sword=True,
                ptrain_interval_sec=1.5,
                anti_exhaust_sec=0.0,
                auto_hp=False,
                auto_mp=False,
            )
        )
        ring_players = tuple(
            (433 + int(dx * 54.1 * (1.60 if (dx, dy) == (-1, 0) else 1.0)), 243 + int(dy * 54.1))
            for dx, dy in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))
        )
        f_no_walk = FrameAnalysis(
            width=866,
            height=487,
            tile_px=54.1,
            has_target=False,
            target_box=None,
            target_dist=None,
            target_hp_pct=None,
            enemies=[blocker],
            player_hp=0.60,
            player_mp=0.90,
            is_black_frame=False,
            hud_present=True,
            walk_points=(),
            blocked_points=blocked_8,
            player_points=ring_players,
            training_sword_equipped=True,
            terrain_sig=(50,) * 160,
        )
        act_nw = eng2.step(f_no_walk, now=10.0)
        self.assertEqual(eng2.action_lock, "breakout")
        self.assertIn("Preso entre mobs", act_nw.reason)

    def test_hud_top_right_rejected_by_is_safe_game_point(self) -> None:
        w, h = 1213, 682
        t = h / 9.0
        self.assertFalse(is_safe_game_point(w * 0.72, h * 0.125, w, h, t, for_walk=False))
        self.assertFalse(is_safe_game_point(w * 0.72, h * 0.125, w, h, t, for_walk=True))
        self.assertTrue(is_safe_game_point(w * 0.72, h * 0.20, w, h, t, for_walk=True))

    def test_overlays_closed_and_death_screen_detected(self) -> None:
        w, h = 866, 487
        t = h / 9.0

        def _draw_arrow(dr: ImageDraw.ImageDraw) -> None:
            x0 = w - round(t * 0.92)
            dr.polygon([
                (x0, 22), (x0 + 18, 6), (x0 + 18, 16), (x0 + 42, 20),
                (x0 + 42, 34), (x0 + 32, 34), (x0 + 30, 26), (x0 + 18, 26), (x0 + 18, 38),
            ], fill=(201, 201, 201))

        # 1) Synthetic minimap overlay with bright white walls right behind arrow
        im_map = Image.new("RGB", (w, h), (20, 24, 30))
        dm = ImageDraw.Draw(im_map)
        for ry in range(10, h - 10, 40):
            dm.rectangle([80, ry, w - 90, ry + 8], fill=(250, 250, 250))
        dm.rectangle([w - 10, 0, w, int(t * 0.95)], fill=(250, 250, 250))
        _draw_arrow(dm)
        res_map = analyze_frame(im_map)
        self.assertFalse(res_map.hud_present)
        self.assertFalse(res_map.is_dead_screen)
        self.assertIsNotNone(res_map.back_button)

        # 2) Synthetic settings/stats menu overlay
        im_cfg = Image.new("RGB", (w, h), (25, 25, 30))
        dc = ImageDraw.Draw(im_cfg)
        for bx in (70, 250, 430, 610):
            dc.rectangle([bx, 20, bx + 130, 62], fill=(245, 245, 245))
            dc.rectangle([bx, 72, bx + 130, 108], fill=(245, 245, 245))
        _draw_arrow(dc)
        res_cfg = analyze_frame(im_cfg)
        self.assertFalse(res_cfg.is_dead_screen)
        self.assertIsNotNone(res_cfg.back_button)

        # 3) Synthetic item Use/Drop modal
        im_item = Image.new("RGB", (w, h), (35, 30, 20))
        di = ImageDraw.Draw(im_item)
        di.rectangle([int(w * 0.27), int(h * 0.64), int(w * 0.46), int(h * 0.77)], fill=(20, 185, 70))
        di.rectangle([int(w * 0.53), int(h * 0.64), int(w * 0.73), int(h * 0.77)], fill=(215, 75, 65))
        _draw_arrow(di)
        res_item = analyze_frame(im_item)
        self.assertFalse(res_item.is_dead_screen)
        self.assertIsNotNone(res_item.back_button)

        # 4) Synthetic death screen ("You are dead" + green "Respawn" button)
        im_dead = Image.new("RGB", (w, h), (30, 35, 42))
        dd = ImageDraw.Draw(im_dead)
        dd.rectangle([int(w * 0.30), int(h * 0.28), int(w * 0.70), int(h * 0.38)], fill=(240, 240, 240))
        dd.rectangle([int(w * 0.40), int(h * 0.60), int(w * 0.60), int(h * 0.73)], fill=(25, 190, 75))
        res_dead = analyze_frame(im_dead)
        self.assertTrue(res_dead.is_dead_screen)
        self.assertIsNone(res_dead.back_button)
        eng = TrainerEngine(MacroConfig())
        eng._migrate_steps_left = 5
        eng._breakout = True
        act_dead = eng.step(res_dead, now=5.0)
        self.assertEqual(act_dead.kind, "none")
        self.assertTrue(act_dead.alert)
        self.assertIn("morreu", act_dead.reason)
        self.assertEqual(eng.action_lock, "")

    def test_is_obstacle_patch_allows_centered_loot_blocks_large_prop(self) -> None:
        from vision import _is_obstacle_patch

        w, h = 864, 486
        t = h / 9.0
        floor = (54, 72, 88)
        im = Image.new("RGB", (w, h), floor)
        dr = ImageDraw.Draw(im)
        # Small centered loot (gold coins) inside tile at (-1, 0)
        lx, ly = int(w / 2 - t), int(h / 2)
        dr.rectangle([lx - 10, ly - 10, lx + 10, ly + 10], fill=(235, 200, 30))
        # Large solid prop filling most of tile at (+1, 0)
        vx, vy = int(w / 2 + t), int(h / 2)
        dr.rectangle([vx - 24, vy - 24, vx + 24, vy + 24], fill=(130, 85, 45))
        px = im.load()
        self.assertFalse(_is_obstacle_patch(px, w, h, lx, ly, t, (floor,), for_walk=True))
        self.assertTrue(_is_obstacle_patch(px, w, h, vx, vy, t, (floor,), for_walk=True))

    def test_exhaust_boxed_by_enemies_triggers_breakout_and_flicker_walk_blocked(self) -> None:
        # 1) walk_box flickering off with zero terrain motion returns 'blocked'
        eng_w = TrainerEngine(MacroConfig())
        f0 = FrameAnalysis(
            width=866, height=487, tile_px=54.1, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None, enemies=[],
            player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=(50,) * 160, walk_box=(400, 200, 450, 250),
        )
        eng_w._begin_walk_track(f0, 600, 243, now=1.0, travel=True)
        eng_w._walk_moving = True
        eng_w._walk_peak_motion = 8.0  # stale noise peak
        self.assertEqual(eng_w._check_walk_state(f0, now=1.10), "walking")
        f1 = FrameAnalysis(
            width=866, height=487, tile_px=54.1, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None, enemies=[],
            player_hp=1.0, player_mp=1.0, is_black_frame=False,
            terrain_sig=(50,) * 160, walk_box=None,
        )
        self.assertEqual(eng_w._check_walk_state(f1, now=1.25), "blocked")

        # 2) Boxed in by wall + East/South adjacent enemies with walk_points=() enters breakout instead of walking through
        eng_b = TrainerEngine(MacroConfig(mode="melee", migrate_on_exhaust=True, strong_sword=True))
        cx, cy, t = 433.0, 243.5, 54.1
        e_south = Enemy(x=int(cx), y=int(cy + t), dist_tiles=1.0, hp_pct=1.0, bar_bbox=(400, 270, 466, 276))
        e_east = Enemy(x=int(cx + t), y=int(cy), dist_tiles=1.0, hp_pct=1.0, bar_bbox=(454, 216, 520, 222))
        blocked_nw = (
            (int(cx), int(cy - t)),
            (int(cx - t), int(cy)),
            (int(cx - t), int(cy - t)),
            (int(cx + t), int(cy - t)),
            (int(cx - t), int(cy + t)),
        )
        f_box = FrameAnalysis(
            width=866, height=487, tile_px=t, has_target=False,
            target_box=None, target_dist=None, target_hp_pct=None,
            enemies=[e_south, e_east], player_hp=1.0, player_mp=1.0,
            is_black_frame=False, hud_present=True, is_exhausted_msg=True,
            walk_points=(), blocked_points=blocked_nw,
            training_sword_equipped=True, terrain_sig=(50,) * 160,
        )
        act_b = eng_b.step(f_box, now=10.0)
        self.assertEqual(eng_b.action_lock, "breakout")
        self.assertIn("Preso entre mobs", act_b.reason)

    def test_alternating_phantom_slots_blacklisted(self) -> None:
        eng = TrainerEngine(MacroConfig(mode="melee", click_cooldown=0.1, same_mob_retry_sec=0.1))
        cx, cy, t = 433, 243, 54.1
        e_up = Enemy(x=cx, y=int(cy - t), dist_tiles=1.0, hp_pct=0.02, bar_bbox=(400, 160, 466, 166))
        e_dn = Enemy(x=cx, y=int(cy + t), dist_tiles=1.0, hp_pct=0.02, bar_bbox=(400, 270, 466, 276))

        def _frame(enemies_list: list[Enemy]) -> FrameAnalysis:
            return FrameAnalysis(
                width=866, height=487, tile_px=t, has_target=False,
                target_box=None, target_dist=None, target_hp_pct=None,
                enemies=enemies_list, player_hp=1.0, player_mp=1.0,
                is_black_frame=False, hud_present=True, terrain_sig=(50,) * 160,
            )

        clicked = []
        ts = 1.0
        for seq in ([e_up], [e_dn], [e_up], [e_dn], [e_up, e_dn]):
            act = eng.step(_frame(seq), now=ts)
            clicked.append((act.kind, act.y, act.reason))
            ts += 0.5
        # After 2 clicks on e_up and 2 clicks on e_dn, both slots must be blacklisted on the 5th step
        self.assertEqual(len(eng._blacklist), 2)
        self.assertNotEqual(clicked[-1][2], "Atacar (1.0t, HP 2%)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
