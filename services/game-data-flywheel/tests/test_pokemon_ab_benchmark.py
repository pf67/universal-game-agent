"""Unit and headless emulator integration tests for the Pokemon A/B benchmark."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.action_dsl import validate_action_dsl  # noqa: E402
from flywheel.benchmark.airi_agent_runner import (  # noqa: E402
    build_airi_scenario_spec,
    parse_airi_run_to_steps,
)
from flywheel.benchmark.compare import compare_benchmark_runs  # noqa: E402
from flywheel.benchmark.policies import (  # noqa: E402
    Lumine2Policy,
    Qwen4SashPolicy,
    parse_lumine2_output,
    parse_qwen4_sash_output,
)
from flywheel.benchmark.runner import load_benchmark_suite, run_pokemon_benchmark  # noqa: E402
from flywheel.benchmark.vbam_env import (  # noqa: E402
    GBA_KEY_BITS,
    VbamHeadlessEnv,
    act_dsl_to_steps,
    keys_to_gba_mask,
    lumine_slices_to_steps,
    win_to_wsl_path,
)
from flywheel.benchmark.video_export import (  # noqa: E402
    export_pokemon_video_assets,
    format_thought_for_overlay,
)
from flywheel.benchmark.tiered_agent import (  # noqa: E402
    PassiveWorldMemory,
    TieredGoalPolicy,
    detect_tiered_escalation,
    parse_tiered_decision_output,
    run_tiered_agent_benchmark,
)
from flywheel.cli import build_parser  # noqa: E402
from flywheel.config import FlywheelConfig  # noqa: E402
from flywheel.exporter.sash_packer import BASE_SYSTEM_PROMPT  # noqa: E402
from flywheel.image_utils import is_frame_healthy  # noqa: E402


def _write_rgb_png(path: Path, shift: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((160, 240, 3), 40, dtype=np.uint8)
    x0 = (20 + shift * 25) % 180
    arr[40:100, x0 : x0 + 40] = [230, (60 + shift * 30) % 255, 80]
    Image.fromarray(arr).save(path, format="PNG")
    return path


class _FakeHeadlessEnv:
    """Fast deterministic in-memory emulator double for runner & dashboard tests."""

    def __init__(self, *, output_dir: Path | str, **_kwargs: Any) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frame_count = 2
        self._step_idx = 0

    def __enter__(self) -> "_FakeHeadlessEnv":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def capture(self, filename: str) -> Path:
        return _write_rgb_png(self.output_dir / Path(filename).name, self._step_idx)

    def execute_steps(self, steps: list[tuple[int, int, int]]) -> int:
        advanced = 0
        moved = False
        for mask, held, gap in steps:
            advanced += held + gap
            if mask != 0 and held > 0:
                moved = True
        self.frame_count += advanced
        if moved:
            self._step_idx += 1
        return advanced


class PokemonBenchmarkTests(unittest.TestCase):
    def test_lumine2_prompt_and_client_config_valid(self) -> None:
        prompt_path = Path(r"G:\AI\Lumine2\repo\client\prompts\games\pokemon_firered_cn.txt")
        config_path = Path(r"G:\AI\Lumine2\repo\client\config.json")
        if not prompt_path.is_file() or not config_path.is_file():
            self.skipTest("External Lumine2 client prompt/config fixtures not present in standalone environment")
        self.assertTrue(prompt_path.is_file())
        self.assertTrue(config_path.is_file())

        prompt_text = prompt_path.read_text(encoding="utf-8")
        self.assertIn("宝可梦 火红/叶绿", prompt_text)
        self.assertIn("完全不使用鼠标", prompt_text)
        self.assertIn("0 0 0", prompt_text)

        cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
        self.assertIn("pokemon_firered_cn", cfg["games"])
        entry = cfg["games"]["pokemon_firered_cn"]
        self.assertEqual(entry["process_name"], "visualboyadvance-m.exe")
        self.assertEqual(entry["handoff_release_keys"], ["Up", "Down", "Left", "Right"])

    def test_win_to_wsl_and_gba_masks(self) -> None:
        self.assertEqual(win_to_wsl_path(r"G:\AI\airi\tmp"), "/mnt/g/AI/airi/tmp")
        self.assertEqual(win_to_wsl_path("/home/user/bin"), "/home/user/bin")

        # Keyboard space: Z=A(1), X=B(2), A=L(0), Up=64, Enter=Start(8)
        self.assertEqual(keys_to_gba_mask(["Up", "Z"]), 65)
        self.assertEqual(keys_to_gba_mask(["a"]), 0)
        self.assertEqual(keys_to_gba_mask(["a"], gba_aliases=True), 1)

        parsed = validate_action_dsl("ACT hold=UP 200")
        steps, is_noop = act_dsl_to_steps(parsed)
        self.assertFalse(is_noop)
        self.assertEqual(steps, [(64, 12, 10)])

        wait_parsed = validate_action_dsl("ACT wait=300")
        w_steps, w_noop = act_dsl_to_steps(wait_parsed)
        self.assertTrue(w_noop)
        self.assertEqual(sum(h + g for _, h, g in w_steps), 18)

    def test_vbam_env_splits_multi_bit_masks_into_single_bit_chunks(self) -> None:
        chunks: list[tuple[int, int, int]] = []
        env = VbamHeadlessEnv(
            vbam_binary="/bin/true",
            rom_path="rom.gba",
            state_path="state.sgm",
            output_dir="out",
        )

        def fake_chunk(mask: int, held: int, gap: int) -> dict[str, Any]:
            self.assertTrue(mask == 0 or (mask & (mask - 1)) == 0, f"non-single-bit mask {mask}")
            chunks.append((mask, held, gap))
            env._frame_count += held + gap
            return {"frames": env._frame_count, "ok": True}

        env._send_step_chunk = fake_chunk  # type: ignore[method-assign]

        env.step(144, 9, 10)
        self.assertEqual(chunks, [(16, 5, 0), (128, 4, 10)])
        self.assertEqual(env.frame_count, 19)

        chunks.clear()
        env._frame_count = 0
        env.step(65, 1, 5)
        self.assertEqual(chunks, [(1, 1, 5)])
        self.assertEqual(env.frame_count, 6)

        chunks.clear()
        env._frame_count = 0
        env.step(144, 0, 10)
        self.assertEqual(chunks, [(0, 0, 10)])
        self.assertEqual(env.frame_count, 10)

    def test_lumine2_protocol_parse_and_coalesce(self) -> None:
        raw = (
            "<|thought_start|>门口就在正上方，持续向上走。<|thought_end|>"
            "<|action_start|>0 0 0"
            "<|action_sep|>Up"
            "<|action_sep|>Up"
            "<|action_sep|>Up"
            "<|action_sep|>Up Z"
            "<|action_sep|>Up Z"
            "<|action_sep|>"
            "<|action_end|>"
        )
        thought, slices = parse_lumine2_output(raw)
        self.assertEqual(thought, "门口就在正上方，持续向上走。")
        self.assertEqual(len(slices), 6)

        steps = lumine_slices_to_steps(slices)
        self.assertEqual(steps, [(64, 6, 0), (65, 4, 0), (0, 0, 2)])
        self.assertEqual(sum(h + g for _, h, g in steps), 12)

    def test_qwen4_sash_memory_and_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img = _write_rgb_png(Path(td) / "frame.png", 0)
            requests_seen: list[dict[str, Any]] = []
            replies = [
                {
                    "choices": [
                        {
                            "message": {
                                "content": "<think>发现上方门洞，向上移动。</think>\nACT hold=UP 200"
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "message": {
                                "reasoning_content": "对话出现，需要确认。",
                                "content": "```ACT key=Z```",
                            }
                        }
                    ]
                },
                {"choices": [{"message": {"content": "ACT key=UP"}}]},
            ]

            def handler(request: httpx.Request) -> httpx.Response:
                if request.url.path.endswith("/v1/models"):
                    return httpx.Response(200, json={"data": [{"id": "Qwen4-35B-A3B-AIRI"}]})
                body = json.loads(request.content.decode("utf-8"))
                requests_seen.append(body)
                return httpx.Response(200, json=replies[len(requests_seen) - 1])

            client = httpx.Client(transport=httpx.MockTransport(handler))
            policy = Qwen4SashPolicy(
                api_url="http://127.0.0.1:18080/v1/chat/completions",
                http_client=client,
            )
            health = policy.health_check()
            self.assertEqual(health["selected_model"], "Qwen4-35B-A3B-AIRI")

            policy.reset("进入宝可梦中心")
            self.assertIn(BASE_SYSTEM_PROMPT, policy._system_prompt)
            self.assertIn("pokemon_leafgreen", policy._system_prompt)
            self.assertIn("进入宝可梦中心", policy._system_prompt)

            d1 = policy.act(img, 0)
            self.assertEqual(d1.parse_mode, "strict")
            self.assertTrue(d1.reasoning_emitted)
            self.assertEqual(d1.action_summary, "ACT hold=UP 200")
            self.assertEqual(len(policy._upper_sash), 1)
            self.assertEqual(len(policy._lower_buf), 0)

            d2 = policy.act(img, 1)
            self.assertEqual(d2.parse_mode, "recovered")
            self.assertEqual(d2.thought, "对话出现，需要确认。")
            self.assertEqual(d2.action_summary, "ACT key=Z")
            self.assertEqual(len(policy._upper_sash), 2)

            d3 = policy.act(img, 2)
            self.assertEqual(d3.parse_mode, "strict")
            self.assertFalse(d3.reasoning_emitted)
            self.assertEqual(len(policy._lower_buf), 1)

            # Turn 3 messages: system + 2 upper sash pairs + current frame.
            msgs3 = requests_seen[2]["messages"]
            self.assertEqual([m["role"] for m in msgs3], ["system", "user", "assistant", "user", "assistant", "user"])
            self.assertIn("[历史关键局面]", msgs3[1]["content"][1]["text"])

            # Bad output triggers error classification safely.
            _, bad_parsed, bad_mode, bad_err = parse_qwen4_sash_output("无法识别的文本")
            self.assertIsNone(bad_parsed)
            self.assertEqual(bad_mode, "error")
            self.assertIsNotNone(bad_err)

    def test_cli_parser_accepts_benchmark_commands(self) -> None:
        parser = build_parser()
        bench_args = parser.parse_args(["bench-pokemon", "--arm", "qwen4-finetuned", "--max-steps", "5"])
        self.assertEqual(bench_args.command, "bench-pokemon")
        self.assertEqual(bench_args.arm, "qwen4-finetuned")
        self.assertEqual(bench_args.max_steps, 5)

        cmp_args = parser.parse_args(["compare-pokemon", "--runs", "run_a", "run_b", "--out", "out_cmp"])
        self.assertEqual(cmp_args.command, "compare-pokemon")
        self.assertEqual(cmp_args.runs, ["run_a", "run_b"])

    def test_real_vbam_headless_all_four_scenarios(self) -> None:
        suite = load_benchmark_suite()
        self.assertEqual(len(suite["scenarios"]), 4)
        vbam_bin = str(suite.get("vbam_binary") or "")
        rom_path = str(suite.get("rom_path") or "")
        if not vbam_bin or not Path(rom_path).exists() or vbam_bin.startswith("/home/user/"):
            self.skipTest("External vbam-headless binary or local ROM fixture not present in standalone environment")
        with tempfile.TemporaryDirectory() as td:
            for sc in suite["scenarios"]:
                sid = sc["scenario_id"]
                with self.subTest(scenario=sid):
                    with VbamHeadlessEnv(
                        vbam_binary=suite["vbam_binary"],
                        rom_path=suite["rom_path"],
                        state_path=sc["state_path"],
                        output_dir=Path(td) / sid,
                        wsl_distro=suite.get("wsl_distro", "Ubuntu-24.04"),
                    ) as env:
                        start_frames = env.frame_count
                        png0 = env.capture("step_0000.png")
                        ok0, reason0 = is_frame_healthy(png0)
                        self.assertTrue(ok0, f"{sid} step_0000 unhealthy: {reason0}")
                        with Image.open(png0) as img0:
                            self.assertEqual(img0.size, (240, 160))

                        advanced = env.execute_steps([(64, 6, 8)])
                        self.assertEqual(advanced, 14)
                        self.assertEqual(env.frame_count, start_frames + 14)

                        if sid == "T1_overworld_center_entry":
                            reply = env.step(64, 30, 80)
                            self.assertEqual(int(reply["frames"]), start_frames + 124)
                            self.assertEqual(env.frame_count, start_frames + 124)

                        png1 = env.capture("step_0001.png")
                        ok1, reason1 = is_frame_healthy(png1)
                        self.assertTrue(ok1, f"{sid} step_0001 unhealthy: {reason1}")

    def test_end_to_end_dual_arm_runner_dashboard_and_compare(self) -> None:
        suite = load_benchmark_suite()

        def lumine_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(
                    200,
                    json={
                        "reasoning": True,
                        "force_thinking_steps": 1,
                        "action_window_frames": 4,
                        "max_len": 32768,
                        "reasoning_history_rounds": 4,
                    },
                )
            if request.url.path == "/reset":
                return httpx.Response(200, json={"ok": True})
            payload = json.loads(request.content.decode("utf-8"))
            self.assertEqual(payload["messages"][-1]["observation_index"] >= 0, True)
            img_val = payload["messages"][-1]["content"][0]["image_url"]
            self.assertTrue(img_val.startswith("data:image/jpeg;base64,"))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "<|thought_start|>向上走一格。<|thought_end|><|action_start|>0 0 0<|action_sep|>Up<|action_sep|>Up<|action_sep|>Up<|action_sep|>Up<|action_sep|>Up<|action_sep|><|action_end|>"
                            }
                        }
                    ],
                    "reasoning_context": {"history": []},
                },
            )

        def qwen4_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/v1/models"):
                return httpx.Response(200, json={"data": [{"id": "Qwen4-35B-A3B-AIRI"}]})
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "<think>向上进入入口。</think>\nACT hold=UP 200"
                            }
                        }
                    ]
                },
            )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = FlywheelConfig(data_root=root / "data", dashboard_runs_root=root / "dash")
            cfg.ensure_dirs()
            bench_root = root / "bench"

            lumine_prompts_dir = root / "lumine_prompts"
            lumine_modes_dir = lumine_prompts_dir / "modes"
            lumine_modes_dir.mkdir(parents=True, exist_ok=True)
            lumine_prompt_path = lumine_prompts_dir / "pokemon_firered_cn.txt"
            lumine_prompt_path.write_text("Task: <instruction>", encoding="utf-8")
            (lumine_modes_dir / "reasoning.txt").write_text("History: <history_rounds>", encoding="utf-8")
            (lumine_modes_dir / "instant.txt").write_text("Instant mode", encoding="utf-8")

            p1 = Lumine2Policy(
                prompt_path=lumine_prompt_path,
                modes_dir=lumine_modes_dir,
                http_client=httpx.Client(transport=httpx.MockTransport(lumine_handler)),
            )
            p1.health_check()
            res1 = run_pokemon_benchmark(
                policy=p1,
                suite=suite,
                cfg=cfg,
                run_id="arm1-lumine2",
                scenario_ids=["T1_overworld_center_entry"],
                out_root=bench_root,
                max_steps_override=3,
                env_factory=_FakeHeadlessEnv,
            )

            p2 = Qwen4SashPolicy(http_client=httpx.Client(transport=httpx.MockTransport(qwen4_handler)))
            p2.health_check()
            res2 = run_pokemon_benchmark(
                policy=p2,
                suite=suite,
                cfg=cfg,
                run_id="arm2-qwen4",
                scenario_ids=["T1_overworld_center_entry"],
                out_root=bench_root,
                max_steps_override=3,
                env_factory=_FakeHeadlessEnv,
            )

            self.assertEqual(res1["overall"]["steps"], 3)
            self.assertEqual(res1["overall"]["parse_ok_rate"], 1.0)
            self.assertEqual(res2["overall"]["steps"], 3)
            self.assertEqual(res2["overall"]["parse_ok_rate"], 1.0)

            dash1 = Path(res1["dashboard"]["dashboard_dir"])
            dash2 = Path(res2["dashboard"]["dashboard_dir"])
            self.assertTrue((dash1 / "visual-evaluation.json").is_file())
            self.assertTrue((dash2 / "visual-evaluation-cases.jsonl").is_file())
            cases2 = [
                json.loads(line)
                for line in (dash2 / "visual-evaluation-cases.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(cases2), 3)
            self.assertTrue((dash2 / cases2[0]["evidence"][0]["image"]["relativePath"]).is_file())

            cmp_res = compare_benchmark_runs([res1["run_dir"], res2["run_dir"]], out_dir=bench_root / "cmp")
            md = Path(cmp_res["report_md"]).read_text(encoding="utf-8")
            self.assertIn("Pokemon GBA 模型对比评测报告", md)
            self.assertIn("lumine2", md)
            self.assertIn("qwen4-finetuned", md)

    def test_airi_agent_spec_and_event_parser(self) -> None:
        suite = load_benchmark_suite()
        scenarios = {sc["scenario_id"]: sc for sc in suite["scenarios"]}

        m1, sp1, cap1 = build_airi_scenario_spec(scenarios["T1_overworld_center_entry"])
        self.assertEqual(m1, "regional")
        self.assertEqual(sp1["objective"], "use-service-return")
        self.assertEqual(sp1["service"]["execution"]["id"], "ab-t1-heal")
        self.assertGreater(cap1, 0)

        m2, sp2, _ = build_airi_scenario_spec(scenarios["T2_indoor_heal_navigation"])
        self.assertEqual(m2, "regional")
        self.assertEqual(sp2["service"]["execution"]["id"], "ab-t2-heal")

        m3, sp3, cap3 = build_airi_scenario_spec(scenarios["T3_wild_battle_combat"])
        self.assertEqual(m3, "battle")
        self.assertEqual(sp3["kind"], "battle")
        self.assertAlmostEqual(sp3["policy"]["switchHpRatio"], 0.3)
        self.assertGreater(cap3, 0)

        m4, sp4, _ = build_airi_scenario_spec(scenarios["T4_overworld_item_forest"])
        self.assertEqual(m4, "regional")
        self.assertTrue(sp4["registerUnmatchedRegion"])
        self.assertGreater(sp4["neighborSteps"], 0)

        parser = build_parser()
        airi_args = parser.parse_args(["bench-pokemon", "--arm", "airi-qwen4-base", "--max-steps", "12"])
        self.assertEqual(airi_args.arm, "airi-qwen4-base")

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "ab-airi-test"
            sc_dir = run_dir / "T3_wild_battle_combat"
            agent_dir = sc_dir / "agent"
            rt_dir = agent_dir / "runtime"
            rt_dir.mkdir(parents=True, exist_ok=True)

            p0 = _write_rgb_png(rt_dir / "headless-1.png", 0)
            p1 = _write_rgb_png(rt_dir / "headless-2.png", 1)
            events = [
                {"at": "t0", "event": {"kind": "capture", "capture": {"imageRef": str(p0)}, "frameNumber": 10}},
                {"at": "t1", "event": {"kind": "input_requested", "action": 1, "input": {"kind": "press", "control": "a"}, "heldFrames": 4, "releasedFrames": 3}},
                {"at": "t2", "event": {"kind": "input_completed", "action": 1, "heldFrames": 4, "releasedFrames": 3, "frameNumber": 17}},
                {"at": "t3", "event": {"kind": "capture", "capture": {"imageRef": str(p1)}, "frameNumber": 47}},
            ]
            (rt_dir / "host-events.jsonl").write_text(
                "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
            )
            (agent_dir / "model-responses.jsonl").write_text(
                json.dumps({"call": 1, "purpose": "gameplay_adventure", "text": "{\"scene\":\"battle_intro\"}"}) + "\n",
                encoding="utf-8",
            )
            steps, cases, metrics = parse_airi_run_to_steps(
                scenario_id="T3_wild_battle_combat",
                run_dir=run_dir,
                agent_dir=agent_dir,
                wall_seconds=1.2,
                bridge_latencies_ms=[320.5],
            )
            self.assertEqual(len(steps), 1)
            self.assertEqual(len(cases), 1)
            self.assertEqual(metrics["model_calls"], 1)
            self.assertEqual(metrics["steps"], 1)
            self.assertEqual(steps[0]["action_summary"], "AIRI control=a (held=4f, gap=3f)")

    def test_video_export_thought_formatting_and_mp4_generation(self) -> None:
        airi_thought = (
            '[gameplay_adventure] ```json { "imageHash": "abc123", '
            '"scene": "battle_intro", "text": "啊！野生的独角虫跳了出来！" } ```'
        )
        formatted_airi = format_thought_for_overlay(airi_thought, "AIRI control=a", None)
        self.assertIn("[gameplay_adventure]", formatted_airi)
        self.assertIn("battle_intro", formatted_airi)
        self.assertIn("啊！野生的独角虫跳了出来！", formatted_airi)
        self.assertNotIn("imageHash", formatted_airi)

        formatted_noop = format_thought_for_overlay("", "slices=[- | - | - | - | - | -]", None)
        self.assertIn("未触发思考", formatted_noop)

        multi_truncated = (
            '[classification] ```json { "scene": "overworld", "reason": "屏幕底部没有弹出任\n'
            '[navigation] ```json {'
        )
        formatted_multi = format_thought_for_overlay(multi_truncated, "AIRI control=up", None)
        self.assertIn("屏幕底部没有弹出任", formatted_multi)
        self.assertNotIn("[navigation]", formatted_multi)
        self.assertNotIn("```", formatted_multi)

        parser = build_parser()
        exp_args = parser.parse_args(
            ["export-pokemon-video", "--runs", "r1", "r2", "--out", "vid_out", "--skip-archive"]
        )
        self.assertEqual(exp_args.command, "export-pokemon-video")
        self.assertTrue(exp_args.skip_archive)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dirs: list[Path] = []
            for run_id, arm_id, label in [
                ("run-lumine", "lumine2", "Lumine2"),
                ("run-airi", "airi-qwen4-base", "qwen4-35b-a3b"),
            ]:
                rdir = root / run_id
                sdir = rdir / "T1_overworld_center_entry"
                emu_dir = sdir / "emu"
                emu_dir.mkdir(parents=True, exist_ok=True)
                p0 = _write_rgb_png(emu_dir / "step_0000.png", 10)
                p1 = _write_rgb_png(emu_dir / "step_0001.png", 60)
                steps = [
                    {
                        "scenario_id": "T1_overworld_center_entry",
                        "step_index": 1,
                        "frame_before": str(p0.relative_to(rdir)),
                        "frame_after": str(p1.relative_to(rdir)),
                        "frames_advanced": 14,
                        "emulated_seconds": 0.23,
                        "action_summary": "AIRI control=up (held=11f, gap=3f)" if arm_id != "lumine2" else "slices=[- | - | - | - | - | -]",
                        "parsed_ok": True,
                        "error": None,
                        "latency_ms": 420.0,
                        "thought": airi_thought if arm_id != "lumine2" else "",
                    }
                ]
                (sdir / "steps.jsonl").write_text(
                    "\n".join(json.dumps(s, ensure_ascii=False) for s in steps) + "\n",
                    encoding="utf-8",
                )
                summary = {
                    "schema_version": 1,
                    "run_id": run_id,
                    "run_dir": str(rdir),
                    "arm_id": arm_id,
                    "model_label": label,
                    "overall": {
                        "steps": 1,
                        "emulated_seconds": 0.23,
                        "parse_ok_rate": 1.0,
                        "non_noop_rate": 1.0 if arm_id != "lumine2" else 0.0,
                        "thinking_rate": 1.0 if arm_id != "lumine2" else 0.0,
                        "effective_change_rate": 1.0,
                        "unique_states": 2,
                        "latency_mean_ms": 420.0,
                        "latency_p95_ms": 420.0,
                        "errors": 0,
                    },
                    "scenarios": {
                        "T1_overworld_center_entry": {
                            "title": "T1 · 宝可梦中心门外导航进门",
                            "goal": "向上移动并进入正门",
                            "metrics": {
                                "steps": 1,
                                "emulated_seconds": 0.23,
                                "parse_ok_rate": 1.0,
                                "effective_change_rate": 1.0,
                                "unique_states": 2,
                                "errors": 0,
                                "task_status": "completed" if arm_id != "lumine2" else None,
                            },
                        }
                    },
                }
                (rdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
                run_dirs.append(rdir)

            out_dir = root / "video_bundle"
            manifest = export_pokemon_video_assets(run_dirs, out_dir)
            self.assertTrue(Path(manifest["manifest_path"]).is_file())
            self.assertTrue(Path(manifest["readme_path"]).is_file())
            self.assertEqual(len(manifest["clean_clips"]), 2)
            self.assertEqual(len(manifest["comparison_videos"]), 2)
            for vc in manifest["comparison_videos"]:
                self.assertTrue(Path(vc["path"]).is_file())
                self.assertEqual((vc.get("width"), vc.get("height")), (1920, 1080))
            for cc in manifest["clean_clips"]:
                self.assertTrue(Path(cc["path"]).is_file())
                self.assertEqual((cc.get("width"), cc.get("height")), (1440, 960))
            self.assertTrue(Path(manifest["raw_data"]["archive_tar_gz"]).is_file())

    def test_tiered_goal_agent_escalation_passive_memory_and_runner(self) -> None:
        thought, parsed, mode, err = parse_tiered_decision_output(
            "<think>先向上移动进门</think>\n"
            '```json\n{"scene":"overworld","goal_status":"in_progress","action":"up","steps":2,"evidence":"门在上方","plan":"接近门口"}\n```'
        )
        self.assertIsNone(err)
        self.assertEqual(mode, "strict")
        self.assertIn("向上移动进门", thought)
        self.assertEqual(parsed, {
            "scene": "overworld",
            "goal_status": "in_progress",
            "action": "up",
            "steps": 2,
            "evidence": "门在上方",
            "plan": "接近门口",
        })

        parser = build_parser()
        t_args = parser.parse_args(["bench-pokemon", "--arm", "airi-tiered-qwen4-base", "--max-steps", "8"])
        self.assertEqual(t_args.arm, "airi-tiered-qwen4-base")

        calls_seen: list[dict[str, Any]] = []

        def mock_handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            calls_seen.append(payload)
            n = len(calls_seen)
            # Call 1: malformed output triggers in-place Tier 2 thinking retry!
            if n == 1:
                return httpx.Response(200, json={"choices": [{"message": {"content": "我准备向上走"}}]})
            # Call 2 (in-place retry with reasoning_effort="medium"): valid JSON moving right
            if n == 2:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "reasoning_content": "修正格式并先向右移动到门口前。",
                                    "content": '{"scene":"overworld","goal_status":"in_progress","action":"right","steps":1,"evidence":"门口在右前","plan":"右移"}',
                                }
                            }
                        ]
                    },
                )
            # Calls 3 & 4: wait (mask=0 => fake env keeps frame identical => no_progress_stall after two moves with 0 diff)
            if n in (3, 4):
                # Trigger move that stalls via fake env subclass below -> we test both Tier 1 & Tier 2
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": '{"scene":"overworld","goal_status":"in_progress","action":"down","steps":1,"evidence":"尝试下移","plan":"探测"}'
                                }
                            }
                        ]
                    },
                )
            # Call 5+: sees escalation warning (reasoning_effort="medium") and marks achieved after progress
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "reasoning_content": "刚才下移受阻，改为向右进门并已进入。",
                                "content": '{"scene":"overworld","goal_status":"achieved","action":"right","steps":1,"evidence":"进入室内","plan":"完成"}',
                            }
                        }
                    ]
                },
            )

        class _StallOnceFakeEnv(_FakeHeadlessEnv):
            def execute_steps(self, steps: list[tuple[int, int, int]]) -> int:
                # Make 'down' (GBA bit 128) produce 0 movement so screen_diff==0 triggers Tier 2 stall!
                total = 0
                moved = False
                for mask, held, gap in steps:
                    total += max(0, int(held)) + max(0, int(gap))
                    if mask > 0 and mask != GBA_KEY_BITS["DOWN"]:
                        moved = True
                self.frame_count += total
                if moved:
                    self._step_idx += 1
                return total

        mem = PassiveWorldMemory()
        self.assertTrue(mem.record_move(direction="right", steps=1, screen_diff=0.05))
        self.assertFalse(mem.record_move(direction="down", steps=1, screen_diff=0.0))
        self.assertIn("受阻", mem.summarize())

        suite = load_benchmark_suite()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = FlywheelConfig(data_root=root / "data", dashboard_runs_root=root / "dash")
            cfg.ensure_dirs()
            client = httpx.Client(transport=httpx.MockTransport(mock_handler))
            policy = TieredGoalPolicy(http_client=client)
            res = run_tiered_agent_benchmark(
                suite=suite,
                cfg=cfg,
                run_id="tiered-test-v1",
                scenario_ids=["T1_overworld_center_entry"],
                out_root=root / "bench",
                max_steps_override=6,
                policy=policy,
                env_factory=_StallOnceFakeEnv,
            )

        t1_metrics = res["scenarios"]["T1_overworld_center_entry"]["metrics"]
        self.assertEqual(t1_metrics["task_status"], "achieved")
        self.assertGreaterEqual(t1_metrics["tier_counts"]["tier2_escalated"], 2)
        self.assertEqual(t1_metrics["parse_ok_rate"], 1.0)
        # Call 2 (in-place retry) and Call 5 (after 2 stalled down moves) must use reasoning_effort="medium".
        self.assertEqual(calls_seen[0]["reasoning_effort"], "none")
        self.assertNotIn("response_format", calls_seen[0])
        self.assertEqual(calls_seen[1]["reasoning_effort"], "medium")
        self.assertIn("response_format", calls_seen[1])
        self.assertEqual(calls_seen[4]["reasoning_effort"], "medium")
        self.assertIn("response_format", calls_seen[4])
        self.assertIn("no_progress_stall", calls_seen[4]["messages"][-1]["content"][1]["text"])

    def test_tiered_spatial_diagnosis_schema_and_4cycle_loop(self) -> None:
        # 4-cycle zero-net-displacement square loop across 8 steps must escalate.
        loop_hist = [
            {"action": act, "steps": 1, "screen_diff": 0.11, "verified_progress": True}
            for act in ["down", "right", "up", "left", "down", "right", "up", "left"]
        ]
        esc = detect_tiered_escalation(loop_hist)
        self.assertIsNotNone(esc)
        self.assertEqual(esc[0], "oscillation_loop")
        self.assertIn("4 步原地绕圈", esc[1])

        calls_seen: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            calls_seen.append(payload)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "spatial_diagnosis": "正上方是白色外墙与P.C牌子，蓝色正门在右方1格。",
                                        "scene": "overworld",
                                        "goal_status": "in_progress",
                                        "action": "right",
                                        "steps": 1,
                                        "evidence": "主角面对P.C牌子",
                                        "plan": "右移1格对准门洞",
                                    },
                                    ensure_ascii=False,
                                )
                            }
                        }
                    ]
                },
            )

        with tempfile.TemporaryDirectory() as td:
            img = _write_rgb_png(Path(td) / "f.png", 0)
            policy = TieredGoalPolicy(http_client=httpx.Client(transport=httpx.MockTransport(handler)))
            res = policy.decide(
                frame_png=img,
                goal="进入宝可梦中心",
                step_index=3,
                tier="tier2_escalated",
                memory=PassiveWorldMemory(),
                history=[],
                escalation=("no_progress_stall", "连续2次up卡墙"),
            )

        self.assertTrue(res["parsed_ok"])
        self.assertTrue(res["thinking_used"])
        self.assertIn("蓝色正门在右方1格", res["thought"])
        self.assertEqual(res["proposal"]["action"], "right")
        schema = calls_seen[0]["response_format"]["json_schema"]["schema"]
        self.assertEqual(list(schema["properties"].keys())[0], "spatial_diagnosis")
        self.assertEqual(schema["required"][0], "spatial_diagnosis")

    def test_qwen4_sash_stall_alert_injection_and_reset(self) -> None:
        calls_seen: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            calls_seen.append(body)
            n = len(calls_seen)
            if n <= 2:
                return httpx.Response(200, json={"choices": [{"message": {"content": "ACT key=UP"}}]})
            if n == 3:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "content": "<think>正上方被柜台挡住，改按Z对话。</think>\nACT key=Z"
                                }
                            }
                        ]
                    },
                )
            return httpx.Response(200, json={"choices": [{"message": {"content": "ACT key=Z"}}]})

        with tempfile.TemporaryDirectory() as td:
            img = _write_rgb_png(Path(td) / "f.png", 0)
            policy = Qwen4SashPolicy(
                model="qwen4-35b-a3b",
                http_client=httpx.Client(transport=httpx.MockTransport(handler)),
                stall_alert_threshold=2,
            )
            policy.reset("与乔伊对话")

            policy.act(img, 0)
            policy.observe_outcome(action_summary="ACT key=UP", screen_diff=0.0, effective_change=False)
            self.assertNotIn("连续停滞告警", calls_seen[0]["messages"][-1]["content"][1]["text"])

            policy.act(img, 1)
            policy.observe_outcome(action_summary="ACT key=UP", screen_diff=0.0, effective_change=False)
            self.assertNotIn("reasoning_effort", calls_seen[1])

            # Turn 3 after 2 no-change steps must inject stall alert + reasoning_effort=medium.
            policy.act(img, 2)
            alert_text = calls_seen[2]["messages"][-1]["content"][1]["text"]
            self.assertIn("连续停滞告警", alert_text)
            self.assertIn("<think>", alert_text)
            self.assertEqual(calls_seen[2].get("reasoning_effort"), "medium")

            # After an effective screen change, turn 4 clears the stall alert.
            policy.observe_outcome(action_summary="ACT key=Z", screen_diff=0.12, effective_change=True)
            policy.act(img, 3)
            self.assertNotIn("连续停滞告警", calls_seen[3]["messages"][-1]["content"][1]["text"])
            self.assertNotIn("reasoning_effort", calls_seen[3])


if __name__ == "__main__":
    unittest.main()
