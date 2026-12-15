"""Comprehensive unit & integration tests for Channel 3b v2 (D1-D4)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.annotator.hindsight import (  # noqa: E402
    build_hindsight_messages,
    parse_hindsight_response,
    sanitize_hindsight_thought,
)
from flywheel.annotator.teacher_client import OpenCodeTeacherClient, TeacherClient  # noqa: E402
from flywheel.annotator.worker import annotate_episode, annotate_episode_batched  # noqa: E402
from flywheel.collectors.bilibili_harvester import (  # noqa: E402
    BilibiliPageInfo,
    build_yt_dlp_command,
    extract_bvid_and_page,
    harvest_bilibili_video,
    normalize_clip_range,
    parse_pages_spec,
)
from flywheel.collectors.video_scene_gate import (  # noqa: E402
    MASK_PROFILES,
    apply_spectator_mask,
    classify_gameplay_frame,
    detect_hearthstone_terminal_outcome,
    filter_gameplay_frames,
    save_mask_comparison,
)
from flywheel.collectors.walkthrough_extractor import extract_walkthrough_video  # noqa: E402
from flywheel.config import (  # noqa: E402
    FlywheelConfig,
    VALID_GENRES,
    load_whitelist_profiles,
)
from flywheel.db import FlywheelDB  # noqa: E402
from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    audit_atomic_sample_m2_6,
    export_walkthrough_db_to_atomic_v32,
)


def _encode_rgb_mp4(path: Path, frames: list[np.ndarray], fps: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"
    for arr in frames:
        fr = av.VideoFrame.from_ndarray(arr, format="rgb24")
        for pkt in stream.encode(fr):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()
    return path


def _make_hs_ob_board_frame(
    *,
    w: int = 320,
    h: int = 180,
    active_turn: bool = True,
    card_slot_present: bool = True,
    played_minion: bool = False,
    draw_red_arrow: bool = False,
) -> np.ndarray:
    """Create a synthetic Hearthstone tournament OB frame with exposed top enemy cards and sidebars."""
    arr = np.full((h, w, 3), 24, dtype=np.uint8)
    # Left webcam sidebar (bright warm skin/red studio cam)
    arr[:, 0:44] = [190, 110, 95]
    # Right dark-navy broadcast score sidebar (B > R)
    arr[:, 278:320] = [28, 36, 52]
    # Warm tan/parchment central board (x=48..272, y=26..135)
    arr[26:135, 48:272] = [148, 112, 82]
    # Exposed top opponent open-hand box (bright magenta/gold leaked enemy cards!)
    arr[0:22, 108:212] = [250, 40, 220]
    # Bottom rich colorful player hand strip (y=136..178)
    arr[136:178, 86:236] = [45, 95, 220]
    arr[140:176, 100:132] = [230, 180, 40]
    if card_slot_present:
        arr[140:176, 148:184] = [40, 235, 110]  # playable highlighted card in hand
    arr[140:176, 194:224] = [210, 70, 220]
    # End Turn button (x=246..270, y=76..89): active yellow vs opponent gray
    arr[76:89, 246:270] = [240, 210, 45] if active_turn else [92, 84, 78]
    if draw_red_arrow:
        # Bright red targeting arrow from hand (166, 156) up to board target (166, 62)
        arr[62:142, 162:170] = [245, 20, 20]
    if played_minion:
        arr[50:78, 148:184] = [235, 225, 120]
    return arr


def _make_hs_split_mulligan_frame(w: int = 320, h: int = 180) -> np.ndarray:
    """Create a synthetic broadcast split-screen dual-mulligan frame with center gold divider."""
    arr = np.full((h, w, 3), 26, dtype=np.uint8)
    arr[:, 0:44] = [180, 95, 75]
    # Bright gold horizontal center divider bar
    arr[88:93, 46:290] = [245, 220, 120]
    # Small card boxes above/below divider
    arr[30:72, 110:145] = [130, 90, 160]
    arr[108:156, 110:145] = [90, 130, 180]
    return arr


def _make_arknights_frame(
    *,
    w: int = 320,
    h: int = 180,
    enemy_x: int = 90,
    green_grid: bool = False,
    orange_tile: tuple[int, int] | None = None,
    facing_wheel: tuple[int, int] | None = None,
    dock_card_present: bool = True,
    operator_placed_at: tuple[int, int] | None = None,
    victory_banner: bool = False,
) -> np.ndarray:
    """Create a synthetic Arknights tactical grid frame."""
    if victory_banner:
        arr = np.full((h, w, 3), 22, dtype=np.uint8)
        # Bright white victory title + 3 bright cyan star hexagons on dark left half
        arr[58:72, 24:108] = [245, 245, 245]
        arr[82:102, 26:46] = [40, 220, 245]
        arr[82:102, 54:74] = [40, 220, 245]
        arr[82:102, 82:102] = [40, 220, 245]
        return arr

    # Isometric slate tactical battlefield
    arr = np.full((h, w, 3), 68, dtype=np.uint8)
    for gy in range(28, 140, 28):
        arr[gy : gy + 2, 20:300] = [42, 46, 54]
    for gx in range(40, 290, 40):
        arr[26:142, gx : gx + 2] = [42, 46, 54]
    # Moving enemy wave + alternating combat projectile FX (auto-combat motion that MUST be gated out)
    ex = max(24, min(250, int(enemy_x)))
    arr[62:96, ex : ex + 26] = [165, 52, 58]
    if (ex // 8) % 2 == 0:
        arr[48:86, max(20, ex - 22) : ex + 36] = [195, 110, 48]
    # Bottom-right operator dock
    arr[146:176, 250:312] = [32, 36, 44]
    if dock_card_present:
        arr[148:174, 282:310] = [215, 225, 238]
    if operator_placed_at is not None:
        ox, oy = operator_placed_at
        arr[oy - 10 : oy + 10, ox - 10 : ox + 10] = [220, 210, 235]
    if green_grid:
        # Left bullet-time operator info panel darkens
        arr[20:136, 0:104] = (arr[20:136, 0:104] * 0.42).astype(np.uint8)
        # Bright emerald deployable tiles
        arr[62:92, 60:250] = [42, 168, 86]
        arr[36:132, 165:205] = [42, 168, 86]
    if orange_tile is not None:
        tx, ty = orange_tile
        arr[ty - 12 : ty + 12, tx - 14 : tx + 14] = [245, 165, 24]
    if facing_wheel is not None:
        wx, wy = facing_wheel
        # Left bullet-time operator panel darkening
        arr[20:136, 0:104] = (arr[20:136, 0:104] * 0.40).astype(np.uint8)
        # Bright white rotated diamond border + red cancel X + orange left-facing cone
        for d in range(-28, 29):
            span = 28 - abs(d)
            for px in (wx - span, wx + span):
                py = wy + d
                if 2 <= py < h - 2 and 2 <= px < w - 2:
                    arr[py - 1 : py + 2, px - 1 : px + 2] = [250, 250, 250]
        # Red cancel X box top-left of wheel
        arr[max(12, wy - 36) : max(24, wy - 20), max(60, wx - 36) : max(76, wx - 16)] = [235, 30, 30]
        # Orange directional cone pointing left from wheel center
        arr[wy - 8 : wy + 8, max(80, wx - 28) : wx - 4] = [245, 155, 25]
    return arr


class Channel3bV2VideoPipelineTests(unittest.TestCase):
    def test_d1_bilibili_harvester_parsing_guardrail_and_manifest(self) -> None:
        bvid, page = extract_bvid_and_page("https://www.bilibili.com/video/BV1bdxt6fEyW/?p=3&vd_source=abc")
        self.assertEqual(bvid, "BV1bdxt6fEyW")
        self.assertEqual(page, 3)

        norm, s, e = normalize_clip_range("00:07:05-00:09:15")
        self.assertEqual(norm, "00:07:05-00:09:15")
        self.assertEqual((s, e), (425.0, 555.0))
        self.assertEqual(parse_pages_spec("1,3-5"), [1, 3, 4, 5])

        cmd = build_yt_dlp_command(
            source_url="https://www.bilibili.com/video/BV1bdxt6fEyW/?p=3",
            output_mp4=Path("out.mp4"),
            clip_range="00:07:05-00:09:15",
            playlist_item=3,
            yt_dlp_bin="yt-dlp",
            ffmpeg_bin="C:/bin/ffmpeg.exe",
        )
        self.assertIn("--download-sections", cmd)
        self.assertIn("*00:07:05-00:09:15", cmd)
        self.assertIn("--force-keyframes-at-cuts", cmd)

        with tempfile.TemporaryDirectory() as td:
            cfg = FlywheelConfig(data_root=Path(td))
            cfg.ensure_dirs()

            def _fake_meta(_bvid: str):
                return (
                    "2026《炉石传说》黄金公开赛",
                    [BilibiliPageInfo(page=3, part_title="64 进 32", duration_sec=3600.0, cid=123)],
                )

            # Disk-safety guardrail: blind full download of 3600s broadcast without clip_range must fail.
            with self.assertRaises(ValueError):
                harvest_bilibili_video(
                    url_or_bvid="BV1bdxt6fEyW",
                    genre="card",
                    game_id="hearthstone",
                    cfg=cfg,
                    pages=[3],
                    clip_range=None,
                    view_mode="tournament_ob",
                    metadata_fetcher=_fake_meta,
                )

            # Mocked targeted slice succeeds and writes structured provenance manifest.
            recorded_cmds: list[list[str]] = []

            def _fake_runner(command, **_kwargs):
                recorded_cmds.append(list(command))
                out_idx = command.index("-o") + 1
                out_mp4 = Path(command[out_idx])
                _encode_rgb_mp4(out_mp4, [_make_hs_ob_board_frame()] * 4, fps=4)
                return SimpleNamespace(returncode=0, stdout="ok", stderr="")

            res = harvest_bilibili_video(
                url_or_bvid="https://www.bilibili.com/video/BV1bdxt6fEyW/?p=3",
                genre="card",
                game_id="hearthstone",
                cfg=cfg,
                clip_range="00:07:05-00:08:35",
                view_mode="tournament_ob",
                runner=_fake_runner,
                metadata_fetcher=_fake_meta,
            )
            self.assertEqual(res["clips_count"], 1)
            self.assertEqual(len(recorded_cmds), 1)
            clip = res["clips"][0]
            self.assertEqual(clip["bvid"], "BV1bdxt6fEyW")
            self.assertEqual(clip["page"], 3)
            self.assertEqual(clip["part_title"], "64 进 32")
            self.assertEqual(clip["view_mode"], "tournament_ob")
            self.assertEqual(clip["mask_profile"], "hearthstone_tournament_ob")
            manifest_path = Path(clip["manifest_file"])
            self.assertTrue(manifest_path.is_file())
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest_data["schema_version"], "channel3b.v2")
            self.assertEqual(manifest_data["clip_range"], "00:07:05-00:08:35")

    def test_d2_scene_gate_and_spectator_anti_leak_masking(self) -> None:
        raw_ob = _make_hs_ob_board_frame()
        # Verify opponent open hand region initially has bright leaked magenta pixels.
        self.assertGreater(float(np.mean(raw_ob[4:18, 120:190, 0])), 200.0)

        masked_ob, m_meta = apply_spectator_mask(raw_ob, view_mode="tournament_ob", game_id="hearthstone")
        self.assertTrue(m_meta["spectator_masked"])
        self.assertEqual(m_meta["mask_profile"], "hearthstone_tournament_ob")
        self.assertEqual(len(m_meta["regions"]), len(MASK_PROFILES["hearthstone_tournament_ob"]))
        # Top opponent open hand must be completely occluded (neutral dark RGB ~18..24).
        self.assertLess(float(np.max(masked_ob[4:18, 120:190])), 40.0)
        # Left webcam sidebar must be completely occluded.
        self.assertLess(float(np.max(masked_ob[30:150, 4:38])), 40.0)
        # Central board & bottom player hand must remain intact.
        self.assertGreater(float(np.mean(masked_ob[50:110, 100:220, 0])), 120.0)
        self.assertGreater(float(np.mean(masked_ob[144:172, 152:180, 1])), 180.0)

        # POV mode must NOT alter pixels.
        pov_out, pov_meta = apply_spectator_mask(raw_ob, view_mode="pov", game_id="hearthstone")
        self.assertFalse(pov_meta["spectator_masked"])
        self.assertTrue(np.array_equal(raw_ob, pov_out))

        # Scene Gate separates split-screen/caster/fade from live OB gameplay.
        split_dec = classify_gameplay_frame(
            _make_hs_split_mulligan_frame(), genre="card", game_id="hearthstone", view_mode="tournament_ob"
        )
        self.assertFalse(split_dec.is_gameplay)
        self.assertEqual(split_dec.scene_label, "split_screen_overlay")

        live_dec = classify_gameplay_frame(
            raw_ob, genre="card", game_id="hearthstone", view_mode="tournament_ob"
        )
        self.assertTrue(live_dec.is_gameplay)

        # Temporal filter keeps contiguous gameplay and drops split-screen & fade.
        samples = [
            (0, np.zeros((180, 320, 3), dtype=np.uint8)),
            (200, _make_hs_split_mulligan_frame()),
            (400, _make_hs_split_mulligan_frame()),
            *[(600 + i * 200, raw_ob) for i in range(12)],
        ]
        kept, _decs, summary = filter_gameplay_frames(
            samples, genre="card", game_id="hearthstone", view_mode="tournament_ob", min_segment_sec=1.0
        )
        self.assertEqual(len(kept), 12)
        self.assertGreater(summary.dropped_frames, 0)

        with tempfile.TemporaryDirectory() as td:
            cmp_p = save_mask_comparison(raw_ob, masked_ob, Path(td) / "cmp.jpg")
            self.assertTrue(cmp_p.is_file())

    def test_d3_d4_arknights_two_phase_drag_hs_ob_hindsight_and_v32_export(self) -> None:
        # D4 config & whitelist checks
        self.assertIn("strategy", VALID_GENRES)
        profiles = {p.game_id: p for p in load_whitelist_profiles()}
        self.assertIn("hearthstone", profiles)
        self.assertEqual(profiles["hearthstone"].genre, "card")
        self.assertIn("arknights", profiles)
        self.assertEqual(profiles["arknights"].genre, "strategy")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = FlywheelConfig(data_root=root / "data")
            cfg.ensure_dirs()
            db = FlywheelDB(cfg.db_path)

            # 1) Synthetic Arknights strategy video: auto-combat motion -> 2-phase deploy/direction drag -> victory banner
            ak_frames: list[np.ndarray] = []
            # 16 frames of pure 2x auto-combat enemy walking (must be gated out)
            for k in range(16):
                ak_frames.append(_make_arknights_frame(enemy_x=50 + k * 8, dock_card_present=True))
            # Bullet-time green deploy grid + orange tile preview at (185, 80)
            ak_frames.append(_make_arknights_frame(enemy_x=178, green_grid=True, orange_tile=(185, 80), dock_card_present=True))
            ak_frames.append(_make_arknights_frame(enemy_x=178, green_grid=True, orange_tile=(185, 80), dock_card_present=True))
            # 4-way facing wheel centered at (185, 80) pointing LEFT
            ak_frames.append(_make_arknights_frame(enemy_x=178, facing_wheel=(185, 80), dock_card_present=True))
            ak_frames.append(_make_arknights_frame(enemy_x=178, facing_wheel=(185, 80), dock_card_present=True))
            # Operator locked in, dock card vanished, more auto-combat
            for k in range(12):
                ak_frames.append(
                    _make_arknights_frame(
                        enemy_x=180 - k * 6,
                        dock_card_present=False,
                        operator_placed_at=(185, 80),
                    )
                )
            # 3-star victory screen
            for _ in range(6):
                ak_frames.append(_make_arknights_frame(victory_banner=True))

            ak_vid = _encode_rgb_mp4(cfg.inbox_videos_dir / "strategy" / "arknights" / "ak_test.mp4", ak_frames, fps=8)
            ak_res = extract_walkthrough_video(
                video_path=ak_vid,
                genre="strategy",
                game_id="arknights",
                cfg=cfg,
                db=db,
                enable_v2=True,
                sample_fps=8.0,
                min_scene_segment_sec=1.0,
                ocr_fn=lambda _p: "DP: 18 | ENEMY 0/33 | DEPLOY",
            )
            self.assertEqual(ak_res["episodes_created"], 1)
            self.assertEqual(ak_res["outcome"], "win")
            self.assertGreater(ak_res["v2_gating_stats"]["dropped_auto_combat_fx"], 0)
            self.assertGreaterEqual(ak_res["v2_gating_stats"]["emitted_deploy_drag"], 1)
            self.assertGreaterEqual(ak_res["v2_gating_stats"]["emitted_direction_drag"], 1)

            ak_ep_id = ak_res["episode_ids"][0]
            ak_evs = db.get_episode_events(ak_ep_id)
            drag_evs = [e for e in ak_evs if str(e["action_dsl"]).startswith("ACT drag=")]
            self.assertGreaterEqual(len(drag_evs), 2)
            # Verify frame_mid & ocr_text persisted cleanly in DB & disk
            ep_dir = Path(db.get_episode(ak_ep_id)["raw_dir"])
            for ev in drag_evs:
                self.assertTrue(bool(ev["frame_mid"]))
                self.assertTrue((ep_dir / ev["frame_mid"]).is_file())
                self.assertIn("DP: 18", str(ev["ocr_text"]))

            # 2) Synthetic Hearthstone Tournament OB clip: split-screen mulligan -> masked live OB card drag
            hs_frames: list[np.ndarray] = []
            hs_frames.extend([_make_hs_split_mulligan_frame()] * 4)
            hs_frames.extend([_make_hs_ob_board_frame(card_slot_present=True)] * 6)
            hs_frames.extend([_make_hs_ob_board_frame(card_slot_present=False, draw_red_arrow=True)] * 3)
            hs_frames.extend([_make_hs_ob_board_frame(card_slot_present=False, played_minion=True)] * 6)
            hs_vid = _encode_rgb_mp4(cfg.inbox_videos_dir / "card" / "hearthstone" / "hs_ob_test.mp4", hs_frames, fps=5)
            hs_res = extract_walkthrough_video(
                video_path=hs_vid,
                genre="card",
                game_id="hearthstone",
                cfg=cfg,
                db=db,
                enable_v2=True,
                view_mode="tournament_ob",
                sample_fps=5.0,
                min_scene_segment_sec=1.0,
                # No victory banner and no outcome_hint -> must stay 'truncated' (blocked by M6 outcome gate!)
            )
            self.assertEqual(hs_res["episodes_created"], 1)
            self.assertTrue(hs_res["spectator_masked"])
            self.assertEqual(hs_res["outcome"], "truncated")
            hs_ep_id = hs_res["episode_ids"][0]
            hs_ep_dir = Path(db.get_episode(hs_ep_id)["raw_dir"])
            self.assertTrue((hs_ep_dir / "mask_audit_compare.jpg").is_file())
            hs_evs = db.get_episode_events(hs_ep_id)
            self.assertTrue(any(str(e["action_dsl"]).startswith("ACT drag=") for e in hs_evs))
            # Confirm saved frame_before has ZERO leaked opponent magenta card pixels in top OB strip!
            saved_hs_arr = np.asarray(Image.open(hs_ep_dir / hs_evs[0]["frame_before"]).convert("RGB"))
            sh, sw = saved_hs_arr.shape[:2]
            top_strip = saved_hs_arr[int(sh * 0.02) : int(sh * 0.10), int(sw * 0.36) : int(sw * 0.64)]
            self.assertLess(float(np.max(top_strip)), 55.0)

            # 3) Test 3-frame Hindsight prompt & teacher refinement + FX rejection via worker
            msgs = build_hindsight_messages(
                genre="strategy",
                game_id="arknights",
                goal="防守中路并三星通关",
                system_hint="二段拖拽部署",
                action_dsl=drag_evs[0]["action_dsl"],
                screen_diff=float(drag_evs[0]["screen_diff"]),
                tags=json.loads(drag_evs[0]["tags_json"]),
                frame_before_path=ep_dir / drag_evs[0]["frame_before"],
                frame_mid_path=ep_dir / drag_evs[0]["frame_mid"],
                frame_after_path=ep_dir / drag_evs[0]["frame_after"],
                ocr_text=drag_evs[0]["ocr_text"],
            )
            img_parts = [p for p in msgs[1]["content"] if p.get("type") == "image_url"]
            self.assertEqual(len(img_parts), 3)
            self.assertIn("weak_inferred_drag", msgs[1]["content"][0]["text"])
            self.assertIn("DP: 18", msgs[1]["content"][0]["text"])

            cleaned_sp, sp_flag = sanitize_hindsight_thought("观察部署费用充足。第三张图显示干员已部署完成。")
            self.assertTrue(sp_flag)
            self.assertNotIn("第三张图", cleaned_sp)

            class _CalibratingTeacher(TeacherClient):
                provider_name = "mock-gemini"
                model_name = "gemini-4-neon-mock"

                def complete(self, *, messages, max_tokens: int = 384, temperature: float = 0.2) -> str:
                    del max_tokens, temperature
                    txt = messages[1]["content"][0]["text"]
                    is_deploy = ",9" in txt or ",8" in txt
                    if is_deploy:
                        return json.dumps(
                            {
                                "thought": "费用已达18，敌方单位正从左侧逼近中路防线，将底部干员拖拽部署到中路高价值近战格拦截。",
                                "expected_outcome": "干员落位进入四向朝向选择",
                                "observed_outcome": "干员落至中路格并弹出朝向轮盘",
                                "action_reasonable": True,
                                "confidence": 0.94,
                                "tags": ["drag_deploy"],
                                "refined_action_dsl": "ACT drag=920,910->578,444",
                            },
                            ensure_ascii=False,
                        )
                    return json.dumps(
                        {
                            "thought": "已选定部署格，向左拖拽四向轮盘使攻击范围覆盖来敌通道。",
                            "expected_outcome": "干员朝左完成部署",
                            "observed_outcome": "干员朝左站定并开始输出",
                            "action_reasonable": True,
                            "confidence": 0.93,
                            "tags": ["drag_direction"],
                            "refined_action_dsl": "ACT drag=578,444->440,444",
                        },
                        ensure_ascii=False,
                    )

            ann_ak = annotate_episode(episode_id=ak_ep_id, db=db, cfg=cfg, teacher=_CalibratingTeacher())
            self.assertEqual(ann_ak["status"], "verified")
            self.assertEqual(ann_ak["reject"], 0)
            ann_hs = annotate_episode(episode_id=hs_ep_id, db=db, cfg=cfg, teacher=_CalibratingTeacher())
            self.assertEqual(ann_hs["status"], "verified")

            # Also insert an UNMASKED tournament_ob win episode to confirm anti-leak export guard rejects it!
            fake_dir = cfg.raw_episodes_dir / "card" / "hearthstone" / "wt_unmasked_bad"
            (fake_dir / "frames").mkdir(parents=True, exist_ok=True)
            Image.fromarray(_make_hs_ob_board_frame()).save(fake_dir / "frames/ev_0000_before.jpg")
            Image.fromarray(_make_hs_ob_board_frame(played_minion=True)).save(fake_dir / "frames/ev_0000_after.jpg")
            db.upsert_episode_with_events(
                episode_id="wt_unmasked_bad",
                source="walkthrough_video",
                genre="card",
                game_id="hearthstone",
                raw_dir=str(fake_dir),
                source_ref="walkthrough:card:hearthstone:unmasked",
                meta={"view_mode": "tournament_ob", "mask_profile": "none", "spectator_masked": False, "outcome": "win", "won": True},
                events=[
                    {
                        "seq": 0,
                        "ts_ms": 1000,
                        "frame_before": "frames/ev_0000_before.jpg",
                        "frame_after": "frames/ev_0000_after.jpg",
                        "action_dsl": "ACT drag=500,900->500,450",
                        "screen_diff": 0.1,
                        "step_mode": "think",
                        "tags": ["walkthrough_video"],
                    }
                ],
            )
            bad_evs = db.get_episode_events("wt_unmasked_bad")
            db.update_event_verification(event_id=int(bad_evs[0]["id"]), verify_status="pass", reasons=["ok"])

            # 4) Export to Pure-Atomic v3.2 with M6 Outcome Gate ON (default coord_space="pixel"!)
            exp_px = export_walkthrough_db_to_atomic_v32(
                db_path=cfg.db_path,
                out_dir=root / "v32_default_px",
                outcome_gate=True,
            )
            self.assertEqual(exp_px["coord_space"], "pixel")
            # Arknights win episode passes; Hearthstone truncated episode blocked by M6 outcome gate; unmasked OB blocked!
            self.assertGreaterEqual(exp_px["total_samples"], 2)
            self.assertGreaterEqual(exp_px["op_counts"].get("drag", 0), 2)
            self.assertEqual(exp_px["stats"]["skipped_unmasked_ob"], 1)
            self.assertEqual(exp_px["stats"]["skipped_outcome_gate_episodes"], 1)

            rows = [
                json.loads(ln)
                for p in (Path(exp_px["train_jsonl"]), Path(exp_px["val_jsonl"]))
                for ln in p.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertGreaterEqual(len(rows), 2)
            for row in rows:
                sys_txt = row["messages"][0]["content"]
                usr_txt = row["messages"][1]["content"]
                ast_txt = row["messages"][2]["content"]
                w_img, h_img = row["sash_meta"]["image_size"]
                # Verify P0-C3B-1: default exported coordinates are true pixel coordinates matching viewport WxH!
                ast_json = json.loads(ast_txt.split("</think>")[-1].strip())
                act = ast_json["action"]
                self.assertEqual(act["op"], "drag")
                self.assertTrue(0 <= act["fromX"] < w_img and 0 <= act["fromY"] < h_img)
                self.assertTrue(0 <= act["toX"] < w_img and 0 <= act["toY"] < h_img)
                # Verify P1-C3B-2A: runtime-aligned `mode=mixed` prompt format (no legacy private visual_pointer header)
                self.assertIn(f"mode=mixed | hash=wt-", usr_txt)
                self.assertIn(f"viewport={w_img}x{h_img} | activeDialog=false | hasCanvas=true", usr_txt)
                self.assertIn("Surface Diff Since Previous Step:", usr_txt)
                self.assertIn("Working Memory:\n(empty)", usr_txt)
                self.assertIn("Visible Text Regions:\n- [screen] DP: 18", usr_txt)
                self.assertIn("Interactive Elements (0 enabled, 0 disabled):", usr_txt)
                self.assertNotIn("mode=visual_pointer", usr_txt)
                self.assertNotIn("coordSpace=", usr_txt)
                # Verify P1-C3B-2B: concise rationale from expected_outcome, zero triple repetition of full thought!
                self.assertLessEqual(len(ast_json["rationale"]), 72)
                think_body = ast_txt.split("</think>")[0].replace("<think>", "").strip()
                check_lines = [ln for ln in think_body.splitlines() if ln.startswith("2) Check:")]
                self.assertEqual(len(check_lines), 1)
                check_text = check_lines[0].replace("2) Check:", "").strip()
                self.assertNotEqual(check_text, ast_json["rationale"])
                self.assertEqual(ast_txt.count(check_text[:28]), 1, f"Repeated full check text in reply: {ast_txt}")
                # Verify 100% I2 purity: no game-specific names and zero decisionAudit in System Prompt or Reply!
                for forbidden_tok in ("decisionAudit", "OPEN DIAGNOSTIC ASSESSMENT", "hearthstone", "arknights", "炉石", "明日方舟"):
                    self.assertNotIn(forbidden_tok.lower(), sys_txt.lower())
                self.assertNotIn("decisionAudit", ast_txt)
                audit = audit_atomic_sample_m2_6(row)
                self.assertTrue(audit["ok"], f"M2-6 v3.2 audit failed: {audit}")
                self.assertFalse(audit["legacy_audit_in_v32"])

            # Verify exact pixel scaling math against known teacher-calibrated norm1000 values (920,910 -> 578,444)
            deploy_rows = [
                r for r in rows
                if "drag_deploy" in (r["sash_meta"].get("tags") or [])
            ]
            self.assertTrue(deploy_rows)
            dw, dh = deploy_rows[0]["sash_meta"]["image_size"]
            dact = json.loads(deploy_rows[0]["messages"][2]["content"].split("</think>")[-1].strip())["action"]
            self.assertEqual(dact["fromX"], round(0.920 * dw))
            self.assertEqual(dact["fromY"], round(0.910 * dh))
            self.assertEqual(dact["toX"], round(0.578 * dw))
            self.assertEqual(dact["toY"], round(0.444 * dh))

            # Verify optional explicit norm1000 mode still works when requested.
            exp_norm = export_walkthrough_db_to_atomic_v32(
                db_path=cfg.db_path,
                out_dir=root / "v32_norm",
                outcome_gate=True,
                coord_space="norm1000",
            )
            self.assertEqual(exp_norm["coord_space"], "norm1000")
            self.assertGreaterEqual(exp_norm["total_samples"], 2)

    def test_opencode_teacher_output_parser(self) -> None:
        ndjson = "\n".join(
            [
                json.dumps({"type": "step_start", "part": {"id": "1"}}),
                json.dumps({"type": "text", "part": {"text": '{"thought":"部署干员防守中路。","expected_outcome":"干员落位","observed_outcome":"部署成功","action_reasonable":true,"confidence":0.9,"tags":["drag_deploy"],"refined_action_dsl":"ACT drag=900,900->520,420"}'}}),
                json.dumps({"type": "step_finish", "part": {"reason": "stop"}}),
            ]
        )
        extracted = OpenCodeTeacherClient._parse_opencode_output(ndjson)
        parsed = parse_hindsight_response(extracted)
        self.assertEqual(parsed.refined_action_dsl, "ACT drag=900,900->520,420")
        self.assertTrue(parsed.action_reasonable)

    def test_hearthstone_terminal_outcome_export_quotas_and_batched_worker(self) -> None:
        # 1) Hearthstone top hero shatter -> 'win'; bottom hero shatter -> 'loss'; calm tail -> None
        base_f = _make_hs_ob_board_frame()
        top_shatter = base_f.copy()
        top_shatter[24:54, 138:182] = [255, 240, 185]
        bot_shatter = base_f.copy()
        bot_shatter[122:154, 138:182] = [255, 240, 185]

        win_samples = [(i * 1000, base_f) for i in range(20)] + [(20000, top_shatter), (21000, top_shatter)]
        out_w, ev_w = detect_hearthstone_terminal_outcome(win_samples, [True] * len(win_samples))
        self.assertEqual(out_w, "win")
        self.assertTrue(any("opponent_hero_shatter" in s for s in ev_w))

        loss_samples = [(i * 1000, base_f) for i in range(20)] + [(20000, bot_shatter), (21000, bot_shatter)]
        out_l, ev_l = detect_hearthstone_terminal_outcome(loss_samples, [True] * len(loss_samples))
        self.assertEqual(out_l, "loss")
        self.assertTrue(any("player_hero_shatter" in s for s in ev_l))

        calm_samples = [(i * 1000, base_f) for i in range(20)]
        out_c, _ = detect_hearthstone_terminal_outcome(calm_samples, [True] * len(calm_samples))
        self.assertIsNone(out_c)

        # 2) Batched hindsight worker + Hearthstone action-mix anti-bias quotas (drag>=75%, end_turn<=12%)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = FlywheelConfig(data_root=root / "data")
            cfg.ensure_dirs()
            db = FlywheelDB(cfg.db_path)

            ep_dir = cfg.raw_episodes_dir / "card" / "hearthstone" / "wt_hs_quota"
            (ep_dir / "frames").mkdir(parents=True, exist_ok=True)
            masked_img, _ = apply_spectator_mask(base_f, view_mode="tournament_ob", game_id="hearthstone")
            events = []
            # 12 drag events + 6 end_turn_click events + 4 hero_power_click events = 22 events
            for seq in range(22):
                fb = f"frames/ev_{seq:04d}_before.jpg"
                fa = f"frames/ev_{seq:04d}_after.jpg"
                Image.fromarray(masked_img).save(ep_dir / fb)
                Image.fromarray(masked_img).save(ep_dir / fa)
                if seq < 12:
                    dsl, tags = "ACT drag=500,900->500,450", ["walkthrough_video", "card_drag_play"]
                elif seq < 18:
                    dsl, tags = "ACT click=805,455", ["walkthrough_video", "end_turn_click"]
                else:
                    dsl, tags = "ACT click=590,740", ["walkthrough_video", "hero_power_click"]
                events.append(
                    {
                        "seq": seq,
                        "ts_ms": seq * 1000,
                        "frame_before": fb,
                        "frame_after": fa,
                        "action_dsl": dsl,
                        "screen_diff": 0.08,
                        "step_mode": "think",
                        "tags": tags,
                    }
                )
            db.upsert_episode_with_events(
                episode_id="wt_hs_quota",
                source="walkthrough_video",
                genre="card",
                game_id="hearthstone",
                raw_dir=str(ep_dir),
                source_ref="walkthrough:card:hearthstone:quota",
                meta={
                    "view_mode": "tournament_ob",
                    "mask_profile": "hearthstone_tournament_ob",
                    "spectator_masked": True,
                    "outcome": "win",
                    "won": True,
                    "objectiveScore": 1.0,
                },
                events=events,
            )

            class _BatchTeacher(TeacherClient):
                provider_name = "mock-batch"
                model_name = "gemini-4-neon-batch"

                def __init__(self) -> None:
                    self.calls = 0

                def complete(self, *, messages, max_tokens: int = 384, temperature: float = 0.2) -> str:
                    del max_tokens, temperature
                    self.calls += 1
                    txt = messages[0]["content"][0]["text"]
                    import re as _re
                    seqs = [int(m) for m in _re.findall(r"- seq=(\d+)", txt)]
                    return json.dumps(
                        {
                            "items": [
                                {
                                    "seq": sq,
                                    "thought": f"当前法力与场面支持第 {sq} 步推进，执行有效对局动作建立优势。",
                                    "expected_outcome": f"完成第 {sq} 步场面推进",
                                    "observed_outcome": "场面已更新",
                                    "action_reasonable": True,
                                    "confidence": 0.92,
                                    "tags": ["card_play"],
                                    "refined_action_dsl": None,
                                }
                                for sq in seqs
                            ]
                        },
                        ensure_ascii=False,
                    )

            bt = _BatchTeacher()
            ann = annotate_episode_batched(episode_id="wt_hs_quota", db=db, cfg=cfg, teacher=bt, batch_size=5)
            self.assertEqual(ann["pass"], 22)
            self.assertLessEqual(bt.calls, 5)

            exp = export_walkthrough_db_to_atomic_v32(
                db_path=cfg.db_path,
                out_dir=root / "exp_quota",
                outcome_gate=True,
                max_end_turn_per_episode=2,
                max_end_turn_ratio_per_game={"hearthstone": 0.12},
                min_drag_ratio_per_game={"hearthstone": 0.75},
                val_ratio=0.0,
            )
            ratios = exp["by_game_ratios"]["hearthstone"]
            self.assertGreaterEqual(ratios["drag_ratio"], 0.75)
            self.assertLessEqual(ratios["click_ratio"], 0.25)
            self.assertLessEqual(ratios["end_turn_ratio"], 0.12)
            self.assertGreater(exp["stats"]["trimmed_end_turn_episode_cap"], 0)


if __name__ == "__main__":
    unittest.main()
