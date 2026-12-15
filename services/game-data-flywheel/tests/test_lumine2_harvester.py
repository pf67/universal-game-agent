import json
import sys
import tarfile
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import av
import httpx
import numpy as np

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.collectors.lumine2_harvester import (  # noqa: E402
    download_file_parallel_range,
    list_remote_tar_members,
    parse_lumine2_events,
    process_remote_tar_shard,
    process_tar_file,
    stream_remote_jsonl_lines,
)
from flywheel.config import FlywheelConfig  # noqa: E402
from flywheel.db import FlywheelDB  # noqa: E402


def _make_synthetic_mp4(path: Path, num_frames: int = 30, fps: int = 10) -> None:
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = 320
    stream.height = 180
    stream.pix_fmt = "yuv420p"
    for i in range(num_frames):
        arr = np.full((180, 320, 3), 25 + (i * 6) % 200, dtype=np.uint8)
        arr[40:100, 60 + i * 3 : 120 + i * 3] = [200, 80, 40]
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        for pkt in stream.encode(frame):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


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
                spec = rng[6:]
                start_s, end_s = spec.split("-", 1)
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else len(data) - 1
                end = min(end, len(data) - 1)
                slice_bytes = data[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Content-Length", str(len(slice_bytes)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(slice_bytes)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", thread


class Lumine2HarvesterTests(unittest.TestCase):
    def test_parse_lumine2_events_all_types(self) -> None:
        macro_lines = [
            json.dumps({"type": 0, "keyCode": 87, "mouseX": 0, "mouseY": 0, "time": 200.0}),
            json.dumps({"type": 0, "keyCode": 160, "mouseX": 0, "mouseY": 0, "time": 220.0}),
            json.dumps({"type": 1, "keyCode": 87, "mouseX": 0, "mouseY": 0, "time": 520.0}),
            json.dumps({"type": 1, "keyCode": 160, "mouseX": 0, "mouseY": 0, "time": 540.0}),
            json.dumps({"type": 4, "mouseButton": "Left", "mouseX": 0, "mouseY": 0, "time": 900.0}),
            json.dumps({"type": 5, "mouseButton": "Left", "mouseX": 0, "mouseY": 0, "time": 980.0}),
            json.dumps({"type": 4, "mouseButton": "Left", "mouseX": 0, "mouseY": 0, "time": 1400.0}),
            json.dumps({"type": 5, "mouseButton": "Left", "mouseX": 0, "mouseY": 0, "time": 1700.0}),
            json.dumps({"type": 6, "mouseX": 0, "mouseY": -240, "time": 2100.0}),
        ]
        abs_lines = [
            json.dumps({"type": 2, "mouseX": 960, "mouseY": 540, "time": 880.0}),
            json.dumps({"type": 2, "mouseX": 962, "mouseY": 541, "time": 970.0}),
            json.dumps({"type": 2, "mouseX": 384, "mouseY": 864, "time": 1390.0}),
            json.dumps({"type": 2, "mouseX": 960, "mouseY": 216, "time": 1690.0}),
        ]
        events = parse_lumine2_events(macro_lines, abs_lines, screen_w=1920, screen_h=1080)
        dsls = [e.action_dsl for e in events]
        self.assertIn("ACT keys=SHIFT,W 350", dsls)
        self.assertIn("ACT click=500,500", dsls)
        self.assertIn("ACT drag=200,800->500,200", dsls)
        self.assertIn("ACT wheel=-2", dsls)

    def _build_tar_fixture(self, root: Path, rec_keys: list[str] | None = None) -> Path:
        keys = rec_keys or ["rec_001"]
        tar_path = root / "part-00000.tar"
        with tarfile.open(tar_path, "w") as tf:
            for rk in keys:
                mp4_path = root / f"{rk}.mp4"
                _make_synthetic_mp4(mp4_path, num_frames=30, fps=10)
                macro_path = root / f"{rk}.macroEvents.jsonl"
                abs_path = root / f"{rk}.mouseMoveToMacroEvents.jsonl"
                macro_path.write_text(
                    "\n".join(
                        [
                            json.dumps({"type": 0, "keyCode": 90, "time": 200}),
                            json.dumps({"type": 1, "keyCode": 90, "time": 300}),
                            json.dumps({"type": 4, "mouseButton": "Left", "time": 1000}),
                            json.dumps({"type": 5, "mouseButton": "Left", "time": 1100}),
                        ]
                    )
                    + "\n",
                    encoding="utf-8",
                )
                abs_path.write_text(
                    "\n".join(
                        [
                            json.dumps({"type": 2, "mouseX": 960, "mouseY": 540, "time": 950}),
                            json.dumps({"type": 2, "mouseX": 1200, "mouseY": 800, "time": 5000}),
                            json.dumps({"type": 2, "mouseX": 1300, "mouseY": 820, "time": 9000}),
                        ]
                    )
                    + "\n",
                    encoding="utf-8",
                )
                for p in (mp4_path, macro_path, abs_path):
                    tf.add(p, arcname=p.name)
        return tar_path

    def test_process_tar_file_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = FlywheelConfig(data_root=root / "data")
            cfg.ensure_dirs()
            db = FlywheelDB(cfg.db_path)

            tar_path = self._build_tar_fixture(root)
            res = process_tar_file(
                tar_path=tar_path,
                game_id="octopath_traveler",
                genre="rpg",
                db=db,
                cfg=cfg,
                shard_name="part-00000",
            )
            self.assertEqual(res["episodes_created"], 1)
            self.assertEqual(res["events_created"], 2)
            eps = db.list_episodes()
            self.assertEqual(len(eps), 1)
            ep_dir = Path(eps[0]["raw_dir"])
            self.assertTrue((ep_dir / "meta.json").is_file())
            self.assertTrue((ep_dir / "events.jsonl").is_file())
            evs = db.get_episode_events(eps[0]["episode_id"])
            self.assertEqual([e["action_dsl"] for e in evs], ["ACT key=Z", "ACT click=500,500"])
            self.assertTrue((ep_dir / evs[0]["frame_before"]).is_file())
            self.assertTrue((ep_dir / evs[0]["frame_after"]).is_file())

    def test_remote_range_tar_streaming_and_parallel_download(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = FlywheelConfig(data_root=root / "data")
            cfg.ensure_dirs()
            db = FlywheelDB(cfg.db_path)

            tar_path = self._build_tar_fixture(root, rec_keys=["rec_001", "rec_002"])
            tar_bytes = tar_path.read_bytes()
            shard_url_path = "/datasets/LumineResearch/Lumine2-data/resolve/main/octopath_traveler/shards/part-00000.tar"
            server, base_url, _thread = _start_range_server({shard_url_path: tar_bytes})
            try:
                full_url = f"{base_url}{shard_url_path}"
                with httpx.Client() as client:
                    members = list_remote_tar_members(
                        client=client, final_url=full_url, total_size=len(tar_bytes)
                    )
                    names = [m.name for m in members]
                    self.assertEqual(
                        names,
                        [
                            "rec_001.mp4",
                            "rec_001.macroEvents.jsonl",
                            "rec_001.mouseMoveToMacroEvents.jsonl",
                            "rec_002.mp4",
                            "rec_002.macroEvents.jsonl",
                            "rec_002.mouseMoveToMacroEvents.jsonl",
                        ],
                    )
                    abs_m = members[2]
                    # Early stop test via tiny chunk_size
                    early_lines = stream_remote_jsonl_lines(
                        client=client,
                        url=full_url,
                        offset=abs_m.data_offset,
                        size=abs_m.size,
                        max_time_ms=1500.0,
                        chunk_size=64,
                    )
                    self.assertGreaterEqual(len(early_lines), 1)
                    self.assertLess(len(early_lines), 3)

                # Remote extraction of 1 episode should skip rec_002 & verify idempotency
                res = process_remote_tar_shard(
                    endpoint=base_url,
                    shard_path="octopath_traveler/shards/part-00000.tar",
                    game_id="octopath_traveler",
                    genre="rpg",
                    db=db,
                    cfg=cfg,
                    max_events_per_episode=50,
                    max_episodes_per_shard=1,
                    prefetch_workers=2,
                )
                self.assertEqual(res["episodes_created"], 1)
                self.assertEqual(res["events_created"], 2)
                self.assertLess(res["bytes_downloaded"], len(tar_bytes))

                # Re-running with budget=1 extracts rec_002 without duplicating rec_001
                res2 = process_remote_tar_shard(
                    endpoint=base_url,
                    shard_path="octopath_traveler/shards/part-00000.tar",
                    game_id="octopath_traveler",
                    genre="rpg",
                    db=db,
                    cfg=cfg,
                    max_events_per_episode=50,
                    max_episodes_per_shard=1,
                    prefetch_workers=2,
                )
                self.assertEqual(res2["episodes_created"], 1)
                self.assertEqual(res2["episodes_skipped"], 1)
                self.assertEqual(len(db.list_episodes()), 2)

                # Parallel range full-file download check
                dl_dst = root / "downloaded.tar"
                download_file_parallel_range(
                    url=full_url,
                    total_size=len(tar_bytes),
                    dst_path=dl_dst,
                    workers=4,
                    chunk_size=16384,
                )
                self.assertEqual(dl_dst.read_bytes(), tar_bytes)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
