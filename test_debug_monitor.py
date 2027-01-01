"""Unit tests for debug_log.py and monitor.py."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from PIL import Image, ImageDraw

from debug_log import MacroDebugRecorder, read_json_safe
from monitor import MonitorConfig, MonitorState, evaluate_capture_triggers, frame_thumbnail


def _solid_image(color: tuple[int, int, int], box: tuple[int, int, int, int] | None = None) -> Image.Image:
    im = Image.new("RGB", (320, 180), color)
    if box is not None:
        ImageDraw.Draw(im).rectangle(box, fill=(240, 220, 60))
    return im


class TestDebugLogAndMonitor(unittest.TestCase):
    def test_recorder_logs_decisions_errors_and_repeat_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec = MacroDebugRecorder(logs_dir=tmp)
            rec.record_status(running=True, reason="started", state={"hwnd": 101})
            for _ in range(4):
                rec.record_step(
                    action_kind="click",
                    x=500,
                    y=300,
                    scancode=0,
                    reason="Atacar mob",
                    alert=False,
                    state={"running": True, "action_lock": "", "walk_status": ""},
                )
            rec.record_error("test exception", traceback_str="Traceback: boom", source="unit")

            live = read_json_safe(rec.live_state_path)
            self.assertIsNotNone(live)
            assert live is not None
            self.assertEqual(live["action_repeat_count"], 4)
            self.assertEqual(live["last_action"]["reason"], "Atacar mob")
            self.assertEqual(len(live["recent_errors"]), 1)
            self.assertTrue(os.path.isfile(rec.decisions_path))
            self.assertTrue(os.path.isfile(rec.errors_path))
            with open(rec.decisions_path, "r", encoding="utf-8") as fh:
                lines = [json.loads(line) for line in fh if line.strip()]
            self.assertGreaterEqual(len(lines), 5)

    def test_monitor_triggers_change_stuck_loop_and_exception(self) -> None:
        cfg = MonitorConfig(interval_sec=5.0, stuck_sec=30.0, loop_count=5, only_on_error=False)
        state = MonitorState(last_change_ts=100.0)
        thumb_a = frame_thumbnail(_solid_image((20, 40, 20)))
        thumb_b = frame_thumbnail(_solid_image((20, 40, 20), box=(60, 40, 200, 140)))

        # 1. Initial capture always triggers
        t1, _ = evaluate_capture_triggers(now_mono=100.0, cur_thumb=thumb_a, state=state, cfg=cfg, live_data=None)
        self.assertEqual(t1, ["initial_capture"])
        state.last_saved_thumb = thumb_a

        # 2. Same frame at +10s -> no save
        t2, _ = evaluate_capture_triggers(
            now_mono=110.0,
            cur_thumb=thumb_a,
            state=state,
            cfg=cfg,
            live_data={"internal_state": {"running": True}},
        )
        self.assertEqual(t2, [])

        # 3. Same frame at +31s while running -> stuck_timeout
        t3, metrics3 = evaluate_capture_triggers(
            now_mono=131.0,
            cur_thumb=thumb_a,
            state=state,
            cfg=cfg,
            live_data={"internal_state": {"running": True}},
        )
        self.assertIn("stuck_timeout", t3)
        self.assertGreaterEqual(metrics3["unchanged_sec"], 30.0)
        state.last_stuck_save_ts = 131.0

        # 4. Macro exception + action loop on unchanged frame
        live_err_loop = {
            "internal_state": {"running": True},
            "recent_errors": [{"timestamp": "2026-12-27T01:30:00-03:00", "message": "boom"}],
            "action_repeat_count": 6,
            "action_repeat_sig": ["click", "Caminhar", 10, 8, 0],
        }
        t4, _ = evaluate_capture_triggers(now_mono=136.0, cur_thumb=thumb_a, state=state, cfg=cfg, live_data=live_err_loop)
        self.assertIn("macro_exception", t4)
        self.assertIn("action_loop", t4)

        # 5. Screen changed
        t5, _ = evaluate_capture_triggers(now_mono=140.0, cur_thumb=thumb_b, state=state, cfg=cfg, live_data=None)
        self.assertIn("screen_changed", t5)

    def test_monitor_only_on_error_mode(self) -> None:
        cfg = MonitorConfig(interval_sec=5.0, stuck_sec=30.0, loop_count=5, anomaly_cooldown_sec=30.0, wall_loop_ticks=3)
        self.assertTrue(cfg.only_on_error)
        state = MonitorState(last_change_ts=100.0)
        thumb_a = frame_thumbnail(_solid_image((20, 40, 20)))
        thumb_b = frame_thumbnail(_solid_image((20, 40, 20), box=(60, 40, 200, 140)))

        # Initial frame and normal screen changes must NOT save screenshots
        t1, _ = evaluate_capture_triggers(
            now_mono=100.0,
            cur_thumb=thumb_a,
            state=state,
            cfg=cfg,
            live_data={"internal_state": {"running": True}},
        )
        self.assertEqual(t1, [])
        self.assertIsNotNone(state.last_seen_thumb)

        t2, _ = evaluate_capture_triggers(
            now_mono=105.0,
            cur_thumb=thumb_b,
            state=state,
            cfg=cfg,
            live_data={"internal_state": {"running": True}},
        )
        self.assertEqual(t2, [])

        # Normal melee training (has_target, age < 435s) with static screen for 40s must NOT trigger stuck_timeout
        t_train, _ = evaluate_capture_triggers(
            now_mono=145.0,
            cur_thumb=thumb_b,
            state=state,
            cfg=cfg,
            live_data={
                "internal_state": {
                    "running": True,
                    "has_target": True,
                    "target_age_sec": 60.0,
                    "walk_status": "",
                    "action_lock": "",
                }
            },
        )
        self.assertEqual(t_train, [])

        # Target stuck >= 435s triggers stuck_timeout
        t_stuck_tgt, _ = evaluate_capture_triggers(
            now_mono=150.0,
            cur_thumb=thumb_b,
            state=state,
            cfg=cfg,
            live_data={
                "internal_state": {
                    "running": True,
                    "has_target": True,
                    "target_age_sec": 440.0,
                }
            },
        )
        self.assertIn("stuck_timeout", t_stuck_tgt)
        state.last_stuck_save_ts = 150.0

        # No target + static screen >= 30s triggers stuck_timeout
        t_stuck_no_tgt, _ = evaluate_capture_triggers(
            now_mono=185.0,
            cur_thumb=thumb_b,
            state=state,
            cfg=cfg,
            live_data={"internal_state": {"running": True, "has_target": False}},
        )
        self.assertIn("stuck_timeout", t_stuck_no_tgt)
        state.last_stuck_save_ts = 185.0

        # no_walk_path triggers on 2nd consecutive tick and respects cooldown
        live_nowalk = {
            "internal_state": {"running": True, "has_target": False, "walk_points": []},
            "last_action": {"reason": "Procurando chão livre..."},
        }
        self.assertNotIn("no_walk_path", evaluate_capture_triggers(now_mono=190.0, cur_thumb=thumb_b, state=state, cfg=cfg, live_data=live_nowalk)[0])
        t_nw, _ = evaluate_capture_triggers(now_mono=195.0, cur_thumb=thumb_b, state=state, cfg=cfg, live_data=live_nowalk)
        self.assertIn("no_walk_path", t_nw)
        state.last_anomaly_save_ts["no_walk_path"] = 195.0
        t_nw_cd, _ = evaluate_capture_triggers(now_mono=200.0, cur_thumb=thumb_b, state=state, cfg=cfg, live_data=live_nowalk)
        self.assertNotIn("no_walk_path", t_nw_cd)

        # Normal tick resets both streaks
        self.assertEqual(
            evaluate_capture_triggers(
                now_mono=202.0,
                cur_thumb=thumb_b,
                state=state,
                cfg=cfg,
                live_data={"internal_state": {"running": True, "has_target": True, "target_age_sec": 5.0}},
            )[0],
            [],
        )

        # wall_avoid_loop triggers on 3rd consecutive tick and respects cooldown
        live_wall = {
            "internal_state": {"running": True, "has_target": False, "walk_status": "Parede -> desviando p/ frente/lado"},
            "last_action": {"reason": "Parede -> desviando p/ frente/lado"},
        }
        self.assertNotIn("wall_avoid_loop", evaluate_capture_triggers(now_mono=205.0, cur_thumb=thumb_b, state=state, cfg=cfg, live_data=live_wall)[0])
        self.assertNotIn("wall_avoid_loop", evaluate_capture_triggers(now_mono=210.0, cur_thumb=thumb_b, state=state, cfg=cfg, live_data=live_wall)[0])
        t_wall, _ = evaluate_capture_triggers(now_mono=215.0, cur_thumb=thumb_b, state=state, cfg=cfg, live_data=live_wall)
        self.assertIn("wall_avoid_loop", t_wall)
        state.last_anomaly_save_ts["wall_avoid_loop"] = 215.0
        t_wall_cd, _ = evaluate_capture_triggers(now_mono=220.0, cur_thumb=thumb_b, state=state, cfg=cfg, live_data=live_wall)
        self.assertNotIn("wall_avoid_loop", t_wall_cd)

        # hud_missing triggers and respects cooldown
        live_hud = {"internal_state": {"running": True, "hud_present": False}}
        t_hud, _ = evaluate_capture_triggers(now_mono=225.0, cur_thumb=thumb_b, state=state, cfg=cfg, live_data=live_hud)
        self.assertIn("hud_missing", t_hud)
        state.last_anomaly_save_ts["hud_missing"] = 225.0
        self.assertNotIn("hud_missing", evaluate_capture_triggers(now_mono=230.0, cur_thumb=thumb_b, state=state, cfg=cfg, live_data=live_hud)[0])

        # critical_alert triggers on low HP, danger_pk, or alert=True and respects cooldown
        for i, live_crit in enumerate((
            {"internal_state": {"running": True, "player_hp": 0.40}},
            {"internal_state": {"running": True, "danger_pk": True}},
            {"internal_state": {"running": True}, "last_action": {"alert": True, "reason": "EMERGÊNCIA"}},
        )):
            ts = 240.0 + i * 35.0
            t_c, _ = evaluate_capture_triggers(now_mono=ts, cur_thumb=thumb_b, state=state, cfg=cfg, live_data=live_crit)
            self.assertIn("critical_alert", t_c)
            state.last_anomaly_save_ts["critical_alert"] = ts
            self.assertNotIn("critical_alert", evaluate_capture_triggers(now_mono=ts + 5.0, cur_thumb=thumb_b, state=state, cfg=cfg, live_data=live_crit)[0])

        # macro_exception and action_loop still fire in only_on_error mode
        live_err_loop = {
            "internal_state": {"running": True},
            "recent_errors": [{"timestamp": "2026-12-28T05:35:00-03:00", "message": "boom"}],
            "action_repeat_count": 6,
            "action_repeat_sig": ["click", "Caminhar", 10, 8, 0],
        }
        t_el, _ = evaluate_capture_triggers(now_mono=350.0, cur_thumb=thumb_b, state=state, cfg=cfg, live_data=live_err_loop)
        self.assertIn("macro_exception", t_el)
        self.assertIn("action_loop", t_el)

    def test_colab_batch_packages_captures_logs_and_parses_report(self) -> None:
        import base64
        import io
        import zlib
        from colab_batch import build_pending_batch, encode_batch_zlib_b64, extract_report_from_output, mark_analyzed
        from monitor import _save_capture_pair

        with tempfile.TemporaryDirectory() as tmp:
            caps = os.path.join(tmp, "capturas")
            idx = os.path.join(tmp, "analyzed.json")
            dec = os.path.join(tmp, "decisions.jsonl")
            err = os.path.join(tmp, "errors.jsonl")
            with open(dec, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"event": "step", "action": {"kind": "click", "reason": "Atacar"}}) + "\n")

            _save_capture_pair(
                img=_solid_image((10, 20, 30)),
                triggers=["action_loop"],
                metrics={"mad_vs_last_saved": 0.0},
                window_info={"title": "Rucoy Online"},
                live_data={"internal_state": {"running": True}},
                max_width=640,
                captures_dir=caps,
            )

            batch = build_pending_batch(
                captures_dir=caps,
                index_path=idx,
                decisions_path=dec,
                errors_path=err,
            )
            self.assertEqual(len(batch["items"]), 1)
            self.assertTrue(batch["items"][0]["image_b64"])
            self.assertTrue(batch["code_snippets"])

            # Overlay + compacted metadata: raw PNG stays untouched while JPEG batch item gets overlay & walk_dirs
            _save_capture_pair(
                img=_solid_image((20, 40, 20)),
                triggers=["action_loop"],
                metrics={"mad_vs_last_saved": 0.0},
                window_info={"title": "Rucoy Online"},
                live_data={
                    "internal_state": {
                        "running": True,
                        "walk_points": [[2, 160, 40]],
                        "blocked_points": [[220, 90], [100, 90]],
                        "last_click_xy": [160, 40],
                    }
                },
                max_width=640,
                captures_dir=caps,
            )
            batch_ov = build_pending_batch(
                captures_dir=caps,
                index_path=idx,
                decisions_path=dec,
                errors_path=err,
            )
            ov_item = batch_ov["items"][-1]
            self.assertEqual(ov_item["internal_state"].get("walk_dirs"), [2])
            self.assertEqual(ov_item["internal_state"].get("blocked_count"), 2)
            self.assertNotIn("blocked_points", ov_item["internal_state"])
            ov_img = Image.open(io.BytesIO(base64.b64decode(ov_item["image_b64"])))
            # Overlay drew yellow circle/line near (160, 40) on the encoded copy while raw PNG stayed clean
            self.assertNotEqual(ov_img.getpixel((160, 40)), (20, 40, 20))
            raw_png = Image.open(os.path.join(caps, ov_item["image_file"]))
            self.assertEqual(raw_png.getpixel((160, 40)), (20, 40, 20))

            encoded = encode_batch_zlib_b64(batch)
            decoded = json.loads(zlib.decompress(base64.b64decode(encoded)).decode("utf-8"))
            self.assertEqual(len(decoded["items"]), 1)

            mark_analyzed([it["image_file"] for it in batch_ov["items"]], index_path=idx)
            batch2 = build_pending_batch(
                captures_dir=caps,
                index_path=idx,
                decisions_path=dec,
                errors_path=err,
            )
            self.assertEqual(len(batch2["items"]), 0)

            stdout = 'logs...\n===JSON_REPORT_START===\n[{"timestamp":"t1","erro_detectado":false}]\n===JSON_REPORT_END===\n'
            parsed = extract_report_from_output(stdout)
            self.assertEqual(parsed, [{"timestamp": "t1", "erro_detectado": False}])

    def test_colab_batch_prioritizes_stuck_and_samples_timeline(self) -> None:
        from colab_batch import build_pending_batch

        with tempfile.TemporaryDirectory() as tmp:
            caps = os.path.join(tmp, "capturas")
            os.makedirs(caps, exist_ok=True)
            idx = os.path.join(tmp, "analyzed.json")
            dec = os.path.join(tmp, "decisions.jsonl")
            err = os.path.join(tmp, "errors.jsonl")

            # Create 20 captures: indices 12 and 18 are stuck_timeout, rest are screen_changed
            for i in range(20):
                stem = f"20261228_{i:06d}"
                img_name = f"{stem}.png"
                _solid_image((i * 10, 40, 60)).save(os.path.join(caps, img_name))
                trigs = ["stuck_timeout"] if i in (12, 18) else ["screen_changed"]
                meta = {
                    "image_file": img_name,
                    "timestamp": f"2026-12-28T00:{i:02d}:00-03:00",
                    "trigger_reasons": trigs,
                }
                with open(os.path.join(caps, f"{stem}.json"), "w", encoding="utf-8") as fh:
                    json.dump(meta, fh)

            batch = build_pending_batch(
                captures_dir=caps,
                index_path=idx,
                decisions_path=dec,
                errors_path=err,
                max_items=6,
            )
            names = [it["image_file"] for it in batch["items"]]
            self.assertEqual(len(names), 6)
            self.assertIn("20261228_000012.png", names)
            self.assertIn("20261228_000018.png", names)
            self.assertIn("20261228_000000.png", names)
            self.assertIn("20261228_000019.png", names)
            self.assertEqual(names, sorted(names))

    def test_monitor_target_transition_grace_prevents_false_stuck_timeout(self) -> None:
        cfg = MonitorConfig(
            interval_sec=5.0,
            stuck_sec=30.0,
            target_transition_grace_sec=10.0,
            target_stuck_sec=435.0,
        )
        state = MonitorState(last_change_ts=100.0)
        thumb = frame_thumbnail(_solid_image((25, 45, 25)))
        state.last_seen_thumb = thumb

        # Active normal training at t=140s records last_normal_training_ts
        t_train, _ = evaluate_capture_triggers(
            now_mono=140.0,
            cur_thumb=thumb,
            state=state,
            cfg=cfg,
            live_data={
                "internal_state": {
                    "running": True,
                    "has_target": True,
                    "target_age_sec": 60.0,
                    "walk_status": "",
                    "action_lock": "",
                }
            },
        )
        self.assertEqual(t_train, [])

        # Brief gap without target (+5s after training) -> suppressed by grace window
        t_gap, _ = evaluate_capture_triggers(
            now_mono=145.0,
            cur_thumb=thumb,
            state=state,
            cfg=cfg,
            live_data={
                "internal_state": {
                    "running": True,
                    "has_target": False,
                    "target_age_sec": 0.0,
                    "walk_status": "",
                    "action_lock": "",
                }
            },
        )
        self.assertNotIn("stuck_timeout", t_gap)

        # Past grace window (+15s without target) -> triggers stuck_timeout normally
        t_expired, _ = evaluate_capture_triggers(
            now_mono=155.0,
            cur_thumb=thumb,
            state=state,
            cfg=cfg,
            live_data={
                "internal_state": {
                    "running": True,
                    "has_target": False,
                    "target_age_sec": 0.0,
                    "walk_status": "",
                    "action_lock": "",
                }
            },
        )
        self.assertIn("stuck_timeout", t_expired)

        # Stuck target >= 435s still triggers immediately
        state.last_stuck_save_ts = -1e9
        t_stuck_tgt, _ = evaluate_capture_triggers(
            now_mono=160.0,
            cur_thumb=thumb,
            state=state,
            cfg=cfg,
            live_data={
                "internal_state": {
                    "running": True,
                    "has_target": True,
                    "target_age_sec": 440.0,
                    "walk_status": "",
                    "action_lock": "",
                }
            },
        )
        self.assertIn("stuck_timeout", t_stuck_tgt)

    def test_monitor_suppresses_false_no_walk_wall_and_transition_stuck(self) -> None:
        cfg = MonitorConfig(
            interval_sec=5.0,
            stuck_sec=30.0,
            anomaly_cooldown_sec=30.0,
            wall_loop_ticks=3,
            target_transition_grace_sec=10.0,
            target_stuck_sec=435.0,
        )
        state = MonitorState(last_change_ts=100.0)
        thumb = frame_thumbnail(_solid_image((25, 45, 25)))
        state.last_seen_thumb = thumb

        # 1) Normal training -> immediate transition into sword_swap/migrate within grace window
        evaluate_capture_triggers(
            now_mono=140.0,
            cur_thumb=thumb,
            state=state,
            cfg=cfg,
            live_data={
                "internal_state": {
                    "running": True,
                    "has_target": True,
                    "target_age_sec": 40.0,
                    "walk_status": "",
                    "action_lock": "",
                }
            },
        )
        t_swap, _ = evaluate_capture_triggers(
            now_mono=145.0,
            cur_thumb=thumb,
            state=state,
            cfg=cfg,
            live_data={
                "internal_state": {
                    "running": True,
                    "has_target": False,
                    "target_age_sec": 0.0,
                    "walk_status": "",
                    "action_lock": "sword_swap",
                    "walk_points": [],
                }
            },
        )
        self.assertNotIn("stuck_timeout", t_swap)
        self.assertNotIn("no_walk_path", t_swap)

        # 2) no_walk_path ignores non-walk locks ('', 'sword_swap', 'breakout')
        for lock in ("", "sword_swap", "breakout"):
            for i in range(3):
                t, _ = evaluate_capture_triggers(
                    now_mono=200.0 + i * 5.0,
                    cur_thumb=thumb,
                    state=state,
                    cfg=cfg,
                    live_data={
                        "internal_state": {
                            "running": True,
                            "has_target": False,
                            "action_lock": lock,
                            "walk_points": [],
                        },
                        "last_action": {"reason": "Auto-MP (49%)"},
                    },
                )
                self.assertNotIn("no_walk_path", t)

        # no_walk_path DOES trigger during migrate when walk_points is empty for 2 ticks
        live_mig = {
            "internal_state": {
                "running": True,
                "has_target": False,
                "action_lock": "migrate",
                "walk_points": [],
            },
            "last_action": {"reason": "Migrando de sala (2 passos)"},
        }
        self.assertNotIn("no_walk_path", evaluate_capture_triggers(now_mono=230.0, cur_thumb=thumb, state=state, cfg=cfg, live_data=live_mig)[0])
        self.assertIn("no_walk_path", evaluate_capture_triggers(now_mono=235.0, cur_thumb=thumb, state=state, cfg=cfg, live_data=live_mig)[0])

        # 3) wall_avoid_loop ignores stale last_action.reason during normal training
        for i in range(4):
            t_tr, _ = evaluate_capture_triggers(
                now_mono=260.0 + i * 5.0,
                cur_thumb=thumb,
                state=state,
                cfg=cfg,
                live_data={
                    "internal_state": {
                        "running": True,
                        "has_target": True,
                        "target_age_sec": 30.0,
                        "walk_status": "",
                        "action_lock": "",
                    },
                    "last_action": {"reason": "Parede -> desviando p/ frente/lado"},
                },
            )
            self.assertNotIn("wall_avoid_loop", t_tr)


if __name__ == "__main__":
    unittest.main()
