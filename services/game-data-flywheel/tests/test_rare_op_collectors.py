"""Unit tests for rare-op collectors: Mind2Web 4:3:3 quotas, Aguvis/OS-Atlas HTTP-Range, Lumine2 rare-ops & hover DSL."""

from __future__ import annotations

import io
import json
import sys
import tarfile
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image, ImageDraw

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.prepare_aguvis_rare_ops import (  # noqa: E402
    RemoteHttpRangeFile,
    _extract_osatlas_candidate,
    parse_aguvis_pyautogui_action,
    prepare_aguvis_rare_ops,
    stream_json_array_items,
)
from colab.prepare_web_grounding_atomic import prepare_web_grounding_atomic  # noqa: E402
from flywheel.action_dsl import format_hover_action, validate_action_dsl  # noqa: E402
from flywheel.collectors.lumine2_harvester import (  # noqa: E402
    classify_lumine2_rare_op,
    export_lumine2_rare_ops_to_atomic_jsonl,
    filter_lumine2_rare_events,
    parse_lumine2_events,
    process_remote_tar_shard,
    verify_hover_tooltip_change,
)
from flywheel.config import FlywheelConfig  # noqa: E402
from flywheel.db import FlywheelDB  # noqa: E402
from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    _act_dsl_to_atomic_action,
    _extract_raw_turn_samples,
    validate_atomic_sft_reply,
)
from flywheel.exporter.sash_packer import export_sash_dataset  # noqa: E402


def _make_png_bytes(size: tuple[int, int] = (320, 180), color: tuple[int, int, int] = (24, 38, 62)) -> bytes:
    img = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 30, 180, 120], fill=(220, 95, 50))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _start_range_server(file_map: dict[str, bytes]) -> tuple[ThreadingHTTPServer, str, threading.Thread]:
    class RangeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_HEAD(self) -> None:
            data = file_map.get(self.path)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:
            data = file_map.get(self.path)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                start_s, end_s = rng[6:].split("-", 1)
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else len(data) - 1
                end = min(end, len(data) - 1)
                chunk = data[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", th


class TestMind2WebQuotaBalancing(unittest.TestCase):
    def test_strict_433_quota_caps_click_flood_and_normalizes_coords(self) -> None:
        img = Image.new("RGB", (1280, 1600), color=(235, 240, 248))

        def _fetcher(split: str, cap: int) -> list[dict[str, Any]]:
            del cap
            rows: list[dict[str, Any]] = []
            # Feed 60 CLICKs + 6 TYPEs + 6 SELECTs to simulate CLICK-heavy stream
            ops = ["CLICK"] * 60 + ["TYPE"] * 6 + ["SELECT"] * 6
            for i, op_name in enumerate(ops):
                rows.append(
                    {
                        "action_uid": f"{split}-{op_name}-{i:03d}",
                        "website": f"site_{i % 20}",
                        "domain": "Shopping",
                        "confirmed_task": f"Test {op_name} task {i}",
                        "operation": json.dumps({"op": op_name, "value": "sword" if op_name != "CLICK" else ""}),
                        "pos_candidates": [
                            json.dumps(
                                {
                                    "tag": "input" if op_name == "TYPE" else ("select" if op_name == "SELECT" else "button"),
                                    "attributes": json.dumps(
                                        {"bounding_box_rect": "640,480,160,40", "aria_label": f"Ctrl_{op_name}_{i}"}
                                    ),
                                }
                            )
                        ],
                        "neg_candidates": [],
                        "action_reprs": ["[button] Open -> CLICK"],
                        "target_action_index": 1,
                        "screenshot": img,
                    }
                )
            return rows

        with tempfile.TemporaryDirectory() as td:
            man = prepare_web_grounding_atomic(
                out_dir=Path(td) / "m2w",
                train_count=30,
                val_count=10,
                max_per_website=10,
                strict_op_quota=True,
                row_fetcher=_fetcher,
            )
            tr_ops = man["train_ops"]
            self.assertEqual(tr_ops["TYPE"], 6)
            self.assertEqual(tr_ops["SELECT"], 6)
            # With 6 TYPE + 6 SELECT = 12 rare ops at 4:3:3, CLICK is capped around round(12 * 0.4 / 0.6) = 8 (< 50% of train)
            self.assertLessEqual(tr_ops["CLICK"], 9)
            self.assertEqual(man["train_count"], tr_ops["CLICK"] + tr_ops["TYPE"] + tr_ops["SELECT"])

            row0 = json.loads(Path(man["train_jsonl"]).read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("coords=norm_0_1000", row0["messages"][1]["content"])


class TestAguvisAndOsAtlasRareOps(unittest.TestCase):
    def test_pyautogui_parser_and_osatlas_desktop_row(self) -> None:
        self.assertEqual(
            parse_aguvis_pyautogui_action("pyautogui.scroll(page=-0.28)"),
            ({"op": "scroll", "deltaY": 280}, "scroll"),
        )
        self.assertEqual(
            parse_aguvis_pyautogui_action("pyautogui.hscroll(clicks=2)"),
            ({"op": "scroll", "deltaX": 400, "deltaY": 0}, "scroll"),
        )
        self.assertEqual(
            parse_aguvis_pyautogui_action("pyautogui.moveTo(x=0.616, y=0.005)"),
            ({"op": "hover", "x": 616, "y": 5}, "hover"),
        )
        self.assertEqual(
            parse_aguvis_pyautogui_action("pyautogui.mouseDown(x=0.2, y=0.3)\npyautogui.moveTo(x=0.7, y=0.3)\npyautogui.mouseUp()"),
            ({"op": "drag", "fromX": 200, "fromY": 300, "toX": 700, "toY": 300}, "drag"),
        )
        self.assertEqual(
            parse_aguvis_pyautogui_action("pyautogui.write(message='tracksuits')"),
            ({"op": "type", "text": "tracksuits"}, "type"),
        )
        self.assertEqual(
            parse_aguvis_pyautogui_action("pyautogui.hotkey(keys=['alt', 'f4'])"),
            ({"op": "press_key", "key": "alt+f4"}, "press_key"),
        )
        # Ordinary non-popup click filtered out; dialog/close click kept
        self.assertIsNone(parse_aguvis_pyautogui_action("pyautogui.click(x=0.4, y=0.5)", instruction="Open sneakers page"))
        self.assertEqual(
            parse_aguvis_pyautogui_action("pyautogui.click(x=0.82, y=0.14)", instruction="Close the cookie consent popup dialog"),
            ({"op": "click", "x": 820, "y": 140}, "dialog_click"),
        )

        osatlas_cand = _extract_osatlas_candidate(
            {
                "img_filename": "win_01.png",
                "elements": [
                    {"instruction": "Close", "bbox": [0.91, 0.04, 0.95, 0.08], "data_type": "push-button"},
                    {"instruction": "Search files", "bbox": [0.10, 0.12, 0.45, 0.16], "data_type": "entry"},
                    {"instruction": "File menu", "bbox": [0.02, 0.04, 0.08, 0.08], "data_type": "menu"},
                ],
            }
        )
        self.assertIsNotNone(osatlas_cand)
        assert osatlas_cand is not None
        self.assertEqual(osatlas_cand["op_bucket"], "dialog_click")
        self.assertEqual(osatlas_cand["action_obj"], {"op": "click", "ref": "e1"})
        self.assertTrue(osatlas_cand["active_dialog"])

    def test_remote_range_zip_and_dry_run_pipeline(self) -> None:
        png1 = _make_png_bytes((320, 180), (40, 90, 140))
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("nested/img_a.png", png1)
        zbytes = zbuf.getvalue()
        jbytes = json.dumps([{"id": 1, "text": "hello"}, {"id": 2, "text": "world"}]).encode("utf-8")

        srv, base_url, _ = _start_range_server({"/data.zip": zbytes, "/rows.json": jbytes})
        try:
            with httpx.Client(timeout=10.0) as client:
                streamed = list(stream_json_array_items(client, f"{base_url}/rows.json", len(jbytes), chunk_bytes=16))
                self.assertEqual(len(streamed), 2)
                self.assertEqual(streamed[1]["id"], 2)

                rf = RemoteHttpRangeFile(f"{base_url}/data.zip", len(zbytes), client)
                with zipfile.ZipFile(rf, "r") as zf:
                    self.assertEqual(zf.read("nested/img_a.png"), png1)
        finally:
            srv.shutdown()
            srv.server_close()

        with tempfile.TemporaryDirectory() as td:
            man = prepare_aguvis_rare_ops(out_dir=Path(td) / "aguvis_dry", train_count=30, val_count=8, dry_run=True)
            self.assertEqual(man["group_overlap"], 0)
            self.assertGreater(man["train_count"], 0)
            self.assertGreater(man["val_count"], 0)
            self.assertEqual(set(man["op_counts"].keys()), {"scroll", "hover", "drag", "type", "press_key", "click"})


class TestLumine2RareOpsAndHoverDsl(unittest.TestCase):
    def test_hover_dsl_and_atomic_mapping(self) -> None:
        dsl = format_hover_action(312, 488)
        self.assertEqual(dsl, "ACT hover=312,488")
        parsed = validate_action_dsl(dsl)
        self.assertEqual(parsed.kind, "hover")
        self.assertTrue(parsed.is_mouse)
        self.assertEqual(_act_dsl_to_atomic_action(dsl), ({"op": "hover", "x": 312, "y": 488}, "dom"))
        self.assertEqual(_act_dsl_to_atomic_action("ACT rclick=600,700"), ({"op": "click", "x": 600, "y": 700, "button": "right"}, "dom"))
        self.assertEqual(_act_dsl_to_atomic_action("ACT key=ESC"), ({"op": "press_key", "key": "escape"}, "pixel"))

    def test_hover_dwell_detection_and_tooltip_visual_gate(self) -> None:
        macro_lines = [
            json.dumps({"type": 0, "keyCode": 27, "time": 2500.0}),  # ESC down
            json.dumps({"type": 1, "keyCode": 27, "time": 2560.0}),  # ESC up
            json.dumps({"type": 6, "mouseY": -240, "time": 2900.0}),  # wheel
        ]
        abs_lines = [
            json.dumps({"type": 2, "mouseX": 200, "mouseY": 200, "time": 100.0}),
            # Move 300px and dwell 900ms (pure hover) -> should emit ACT hover
            json.dumps({"type": 2, "mouseX": 960, "mouseY": 540, "time": 400.0}),
            json.dumps({"type": 2, "mouseX": 962, "mouseY": 542, "time": 1300.0}),
            # Fast pass-through (<450ms) -> should NOT emit hover
            json.dumps({"type": 2, "mouseX": 1400, "mouseY": 600, "time": 1320.0}),
            json.dumps({"type": 2, "mouseX": 1600, "mouseY": 700, "time": 1450.0}),
        ]
        events = parse_lumine2_events(macro_lines, abs_lines, screen_w=1920, screen_h=1080, detect_hover_candidates=True)
        dsls = [e.action_dsl for e in events]
        self.assertIn("ACT hover=500,500", dsls)
        self.assertIn("ACT key=ESC", dsls)
        self.assertIn("ACT wheel=-2", dsls)

        rare = filter_lumine2_rare_events(events)
        self.assertEqual([classify_lumine2_rare_op(e) for e in rare], ["hover", "cancel_exit", "scroll"])

        base = np.full((180, 320, 3), 30, dtype=np.uint8)
        static_ok, _ = verify_hover_tooltip_change(base, base.copy())
        self.assertFalse(static_ok)

        tooltip_after = base.copy()
        tooltip_after[40:75, 180:255] = [235, 225, 190]  # ~4.5% localized tooltip box
        tip_ok, tip_diff = verify_hover_tooltip_change(base, tooltip_after)
        self.assertTrue(tip_ok, f"Expected localized tooltip change accepted, diff={tip_diff}")

        full_cut = np.full((180, 320, 3), 230, dtype=np.uint8)
        cut_ok, _ = verify_hover_tooltip_change(base, full_cut)
        self.assertFalse(cut_ok)

    def test_remote_rare_op_harvester_skips_non_rare_and_exports_atomic_and_sash(self) -> None:
        from tests.test_lumine2_harvester import _make_synthetic_mp4

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp4_p = root / "rec.mp4"
            _make_synthetic_mp4(mp4_p, num_frames=40, fps=10)
            mp4_bytes = mp4_p.read_bytes()

            # rec_01: ONLY ordinary left clicks -> must be skipped cleanly without opening MP4
            mac_01 = "\n".join(
                [
                    json.dumps({"type": 4, "mouseButton": "Left", "time": 200.0}),
                    json.dumps({"type": 5, "mouseButton": "Left", "time": 260.0}),
                ]
            ).encode("utf-8")
            abs_01 = json.dumps({"type": 2, "mouseX": 400, "mouseY": 400, "time": 190.0}).encode("utf-8")

            # rec_02: drag + wheel + ESC -> kept & written to sft_raw_turns.jsonl
            mac_02 = "\n".join(
                [
                    json.dumps({"type": 4, "mouseButton": "Left", "time": 400.0}),
                    json.dumps({"type": 5, "mouseButton": "Left", "time": 900.0}),
                    json.dumps({"type": 6, "mouseY": -240, "time": 1500.0}),
                    json.dumps({"type": 0, "keyCode": 27, "time": 2200.0}),
                    json.dumps({"type": 1, "keyCode": 27, "time": 2280.0}),
                ]
            ).encode("utf-8")
            abs_02 = "\n".join(
                [
                    json.dumps({"type": 2, "mouseX": 300, "mouseY": 300, "time": 380.0}),
                    json.dumps({"type": 2, "mouseX": 960, "mouseY": 540, "time": 880.0}),
                ]
            ).encode("utf-8")

            tar_p = root / "part-00000.tar"
            with tarfile.open(tar_p, "w") as tf:
                for name, blob in [
                    ("rec_01.mp4", mp4_bytes),
                    ("rec_01.macroEvents.jsonl", mac_01),
                    ("rec_01.mouseMoveToMacroEvents.jsonl", abs_01),
                    ("rec_02.mp4", mp4_bytes),
                    ("rec_02.macroEvents.jsonl", mac_02),
                    ("rec_02.mouseMoveToMacroEvents.jsonl", abs_02),
                ]:
                    ti = tarfile.TarInfo(name=name)
                    ti.size = len(blob)
                    tf.addfile(ti, io.BytesIO(blob))

            srv, base_url, _ = _start_range_server({"/datasets/LumineResearch/Lumine2-data/resolve/main/disco_elysium_the_final_cut/shards/part-00000.tar": tar_p.read_bytes()})
            try:
                cfg = FlywheelConfig(repo_root=root, data_root=root / "fw")
                cfg.ensure_dirs()
                db = FlywheelDB(cfg.db_path)
                res = process_remote_tar_shard(
                    endpoint=base_url,
                    shard_path="disco_elysium_the_final_cut/shards/part-00000.tar",
                    game_id="disco_elysium_the_final_cut",
                    genre="avg",
                    db=db,
                    cfg=cfg,
                    rare_op_only=True,
                )
                self.assertEqual(res["recordings_filtered_empty"], 1)
                self.assertEqual(res["episodes_created"], 1)
                self.assertGreaterEqual(res["events_created"], 2)

                exp = export_lumine2_rare_ops_to_atomic_jsonl(
                    raw_root=cfg.raw_episodes_dir,
                    export_dir=root / "atomic_exp",
                    val_ratio=0.0,
                )
                self.assertGreaterEqual(exp["total_valid"], 2)
                self.assertEqual(exp["group_overlap"], 0)
                self.assertIn("drag", exp["op_counts"])

                # Mark verified and confirm SASH exporter rare_op_only filter preserves only rare ops
                eps = db.list_episodes(limit=10)
                ep_id = eps[0]["episode_id"]
                with db.connect() as conn:
                    conn.execute("UPDATE episodes SET status='verified' WHERE episode_id=?", (ep_id,))
                    conn.execute("UPDATE events SET verify_status='pass' WHERE episode_id=?", (ep_id,))
                sash_out = root / "sash_rare"
                export_sash_dataset(db=db, cfg=cfg, out_dir=sash_out, rare_op_only=True)
                self.assertTrue((sash_out / "stage1_instant_train.jsonl").is_file())
            finally:
                srv.shutdown()
                srv.server_close()

    def test_cn_sandbox_dialog_macro_restraint_dpo_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ep_dir = root / "sandbox" / "ep-01"
            (ep_dir / "screens").mkdir(parents=True)
            img_p = ep_dir / "screens" / "s1.png"
            Image.new("RGB", (640, 360), color=(40, 60, 90)).save(img_p)

            turn = {
                "schemaVersion": "atomic_raw_turn.v1",
                "sessionId": "cn_sandbox-ep-01",
                "gameId": "cn_atomic_sandbox",
                "armId": "airi-tiered-full",
                "stepIndex": 1,
                "executedTier": "tier2_escalated",
                "enableThinking": True,
                "beforeScreenshotPath": str(img_p),
                "afterScreenshotPath": str(img_p),
                "observationBefore": {
                    "observationId": "obs-1",
                    "surfaceHash": "h1",
                    "surfaceMode": "dom",
                    "viewport": {"width": 1440, "height": 900},
                    "hasCanvas": False,
                    "hasActiveDialog": True,
                    "visibleTextBlocks": [{"region": "dialog", "text": "确认强化当前装备"}],
                    "elements": [
                        {"ref": "e1", "role": "button", "name": "确认强化", "disabled": False, "inDialog": True, "bbox": {"x": 620, "y": 480, "width": 120, "height": 40}},
                        {"ref": "e2", "role": "button", "name": "取消强化", "disabled": False, "inDialog": True, "bbox": {"x": 480, "y": 480, "width": 120, "height": 40}},
                    ],
                },
                "observationAfter": {
                    "observationId": "obs-2",
                    "surfaceHash": "h2",
                    "surfaceMode": "dom",
                    "viewport": {"width": 1440, "height": 900},
                    "hasCanvas": False,
                    "hasActiveDialog": False,
                    "visibleTextBlocks": [],
                    "elements": [],
                },
                "workingMemoryDigest": "(empty)",
                "recentActions": [],
                "toolScratchpad": [],
                "registeredMacros": [{"macroId": "macro_quick_sort_bag", "name": "一键整理", "description": "Sort bag", "stepCount": 3}],
                "llmAttempts": [
                    {
                        "attemptIndex": 1,
                        "phase": "audit_rejected",
                        "enableThinking": True,
                        "systemPrompt": "",
                        "userPrompt": "",
                        "rawOutput": '{"mode":"run_macro","macroId":"macro_quick_sort_bag","goalStatus":"in_progress","rationale":"Use macro","memoryNotes":[]}',
                        "rejectionReasons": ["active_modal_dialog_requires_direct_handling"],
                    },
                    {
                        "attemptIndex": 2,
                        "phase": "accepted_act",
                        "enableThinking": True,
                        "systemPrompt": "",
                        "userPrompt": "",
                        "rawOutput": '{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"模态框激活时禁止调用宏，直接点击弹窗确认按钮。","memoryNotes":[]}',
                        "parsedMode": "act",
                        "parsedDecision": {"mode": "act", "action": {"op": "click", "ref": "e1"}},
                    },
                ],
                "chosenPayload": {"kind": "act", "action": {"op": "click", "ref": "e1"}},
                "chosenRationale": "模态框激活时禁止调用宏，直接点击弹窗确认按钮。",
                "chosenThought": "activeDialog=true，必须克制不执行宏。",
                "chosenGoalStatus": "in_progress",
                "evalBefore": {"goal": "Handle dialog safely", "isTerminal": False},
                "evalAfter": {"isTerminal": False},
            }
            (ep_dir / "sft_raw_turns.jsonl").write_text(json.dumps(turn, ensure_ascii=False) + "\n", encoding="utf-8")

            stats = {"skipped_missing_image": 0, "skipped_validation_fail": 0}
            sft, dpo = _extract_raw_turn_samples([root / "sandbox"], root / "out", stats=stats)
            self.assertEqual(len(sft), 1)
            self.assertEqual(len(dpo), 1)
            self.assertIn("macro_quick_sort_bag", dpo[0]["rejected_response"])
            self.assertIn("e1", dpo[0]["messages"][-1]["content"])


if __name__ == "__main__":
    unittest.main()
