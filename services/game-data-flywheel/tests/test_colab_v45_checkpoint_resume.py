import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.eval_qwen4_atomic import aggregate_atomic_metrics, score_atomic_val_prediction  # noqa: E402
from colab.run_qwen4_v4_atomic import build_parser, run_v4_atomic_relay  # noqa: E402
from colab.v4_5_autopilot_daemon import (  # noqa: E402
    AutopilotRunner,
    build_parser as build_daemon_parser,
    build_v4_5_launch_command,
    resolve_lineage_id,
    should_auto_regrab_after_preemption,
)
from colab.v4_5_checkpoint_sync import (  # noqa: E402
    READY_FILENAME,
    build_checkpoint_manifest,
    discover_remote_resume_plan,
    is_local_checkpoint_ready,
    pull_completed_artifacts_from_gdrive,
    resolve_remote_resume_plan,
    select_checkpoints_to_prune,
    select_latest_ready_checkpoint,
    sync_directory_atomic,
    upload_basalt_stage_artifacts,
    upload_dpo_stage_artifacts,
    upload_eval_stage_artifacts,
)


def _make_fake_rclone_fs(remote_files: dict[str, bytes]) -> Any:
    """In-memory fake `rclone` runner supporting `lsjson`, `cat`, `copy`, `copyto`, and `purge`."""

    def _runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        op = cmd[1]
        if op == "cat":
            key = cmd[2].rstrip("/")
            if key in remote_files:
                return subprocess.CompletedProcess(cmd, 0, remote_files[key].decode("utf-8", errors="replace"), "")
            return subprocess.CompletedProcess(cmd, 3, "", "object not found")

        if op == "lsjson":
            target = cmd[2].rstrip("/")
            recursive = "--recursive" in cmd
            prefix = target + "/"
            if target in remote_files and not recursive:
                name = target.rsplit("/", 1)[-1]
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    json.dumps([{"Path": name, "Name": name, "Size": len(remote_files[target]), "IsDir": False}]),
                    "",
                )
            seen_dirs: set[str] = set()
            items: list[dict[str, Any]] = []
            for k, v in sorted(remote_files.items()):
                if not k.startswith(prefix):
                    continue
                rel = k[len(prefix) :]
                if "/" in rel and not recursive:
                    dname = rel.split("/", 1)[0]
                    if dname not in seen_dirs:
                        seen_dirs.add(dname)
                        items.append({"Path": dname, "Name": dname, "Size": -1, "IsDir": True})
                    continue
                items.append(
                    {
                        "Path": rel,
                        "Name": rel.rsplit("/", 1)[-1],
                        "Size": len(v),
                        "IsDir": False,
                    }
                )
            return subprocess.CompletedProcess(cmd, 0, json.dumps(items), "")

        if op == "copyto":
            src_raw = cmd[2]
            dst_raw = cmd[3]
            if ":" in src_raw and not Path(src_raw).drive:
                key = src_raw.rstrip("/")
                if key not in remote_files:
                    return subprocess.CompletedProcess(cmd, 3, "", f"object not found: {key}")
                out_p = Path(dst_raw)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(remote_files[key])
                return subprocess.CompletedProcess(cmd, 0, "", "")
            remote_files[dst_raw.rstrip("/")] = Path(src_raw).read_bytes()
            return subprocess.CompletedProcess(cmd, 0, "", "")

        if op == "copy":
            src_raw = cmd[2]
            dst_raw = cmd[3].rstrip("/")
            if Path(src_raw).is_dir():
                src_dir = Path(src_raw)
                for p in sorted(src_dir.rglob("*")):
                    if not p.is_file() or p.name == READY_FILENAME or ".tmp" in p.name:
                        continue
                    rel = p.relative_to(src_dir).as_posix()
                    remote_files[f"{dst_raw}/{rel}"] = p.read_bytes()
            else:
                prefix = src_raw.rstrip("/") + "/"
                dst_dir = Path(dst_raw)
                dst_dir.mkdir(parents=True, exist_ok=True)
                for k, v in remote_files.items():
                    if k.startswith(prefix):
                        rel = k[len(prefix) :]
                        if rel == READY_FILENAME:
                            continue
                        out_p = dst_dir / rel
                        out_p.parent.mkdir(parents=True, exist_ok=True)
                        out_p.write_bytes(v)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        if op == "mkdir":
            return subprocess.CompletedProcess(cmd, 0, "", "")

        if op == "purge":
            prefix = cmd[2].rstrip("/") + "/"
            for k in list(remote_files.keys()):
                if k.startswith(prefix):
                    del remote_files[k]
            return subprocess.CompletedProcess(cmd, 0, "", "")

        raise AssertionError(f"Unexpected rclone command: {cmd}")

    return _runner


class ColabV45CheckpointResumeTests(unittest.TestCase):
    def test_ready_json_atomic_commit_and_incomplete_high_step_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt_100 = root / "checkpoint-100"
            ckpt_200 = root / "checkpoint-200"
            ckpt_300 = root / "checkpoint-300"
            for step, cdir in ((100, ckpt_100), (200, ckpt_200)):
                cdir.mkdir(parents=True)
                (cdir / "adapter_model.safetensors").write_bytes(b"weights-" + str(step).encode())
                (cdir / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
                (cdir / "trainer_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")

            # Incomplete local checkpoint with temp marker must be rejected
            ckpt_300.mkdir(parents=True)
            (ckpt_300 / "adapter_model.safetensors.tmp").write_bytes(b"partial")
            ok_300, reason_300 = is_local_checkpoint_ready(ckpt_300)
            self.assertFalse(ok_300)
            self.assertIn("missing adapter_model", reason_300)

            ok_200, _ = is_local_checkpoint_ready(ckpt_200)
            self.assertTrue(ok_200)

            remote_fs: dict[str, bytes] = {}
            fake_rc = _make_fake_rclone_fs(remote_fs)
            base_remote = "gdrive_rw:airi_flywheel_30tb/v4_5/lineage_test"

            for step, cdir in ((100, ckpt_100), (200, ckpt_200)):
                sync_directory_atomic(
                    "rclone",
                    local_dir=cdir,
                    remote_target_dir=f"{base_remote}/checkpoints/sft/checkpoint-{step}",
                    stage="sft",
                    step=step,
                    lineage_id="lineage_test",
                    settle_sec=0.0,
                    log_fn=lambda _m: None,
                    runner=fake_rc,
                )

            # Simulate interrupted upload of checkpoint-300 (files partially uploaded, NO _READY.json)
            remote_fs[f"{base_remote}/checkpoints/sft/checkpoint-300/adapter_model.safetensors"] = b"truncated"

            plan = discover_remote_resume_plan("rclone", base_remote, runner=fake_rc)
            self.assertEqual(plan["action"], "resume_sft")
            self.assertFalse(plan["skip_sft"])
            self.assertEqual(plan["sft_resume_step"], 200)
            self.assertEqual(plan["verified_sft_steps"], [100, 200])
            self.assertEqual(plan["incomplete_sft_steps"], [300])

            # Pure selector also rejects invalid/corrupt high step even if _READY key exists
            picked = select_latest_ready_checkpoint(
                {
                    100: {"status": "ready", "stage": "sft", "step": 100, "files": [{"name": "a", "bytes": 1}]},
                    200: {"status": "ready", "stage": "sft", "step": 200, "files": [{"name": "a", "bytes": 1}]},
                    300: None,
                    400: {"status": "partial", "stage": "sft", "step": 400, "files": []},
                }
            )
            self.assertEqual(picked, 200)

            # Retention keeps latest 2 complete checkpoints and only prunes strictly older verified steps
            self.assertEqual(select_checkpoints_to_prune([100, 200], keep_latest=2), [])
            self.assertEqual(select_checkpoints_to_prune([100, 200, 300, 400], keep_latest=2), [100, 200])

            # Two-phase abort safety: if remote lsjson detects missing file, _READY.json MUST NOT be committed
            remote_bad: dict[str, bytes] = {}
            def _bad_copy_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                if cmd[1] == "copy":
                    return subprocess.CompletedProcess(cmd, 0, "", "")  # silently skips uploading files
                return _make_fake_rclone_fs(remote_bad)(cmd, **kwargs)

            with self.assertRaises(RuntimeError):
                sync_directory_atomic(
                    "rclone",
                    local_dir=ckpt_100,
                    remote_target_dir=f"{base_remote}/checkpoints/sft/checkpoint-100",
                    stage="sft",
                    step=100,
                    lineage_id="lineage_test",
                    settle_sec=0.0,
                    log_fn=lambda _m: None,
                    runner=_bad_copy_runner,
                )
            self.assertNotIn(f"{base_remote}/checkpoints/sft/checkpoint-100/{READY_FILENAME}", remote_bad)

    def test_sft_merged_skip_sft_and_dpo_checkpoint_resume_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            merged_dir = root / "merged_sft_fp8"
            merged_dir.mkdir()
            (merged_dir / "config.json").write_text('{"model_type": "qwen4_moe"}', encoding="utf-8")
            (merged_dir / "model.safetensors.index.json").write_text('{"weight_map": {}}', encoding="utf-8")

            dpo50 = root / "dpo_50"
            dpo50.mkdir()
            (dpo50 / "adapter_model.safetensors").write_bytes(b"dpo50")
            (dpo50 / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
            (dpo50 / "trainer_state.json").write_text('{"global_step": 50}', encoding="utf-8")

            remote_fs: dict[str, bytes] = {}
            fake_rc = _make_fake_rclone_fs(remote_fs)
            base_remote = "gdrive_rw:airi_flywheel_30tb/v4_5/lineage_dpo"

            # Upload complete sft_merged + _READY.json
            sync_directory_atomic(
                "rclone",
                local_dir=merged_dir,
                remote_target_dir=f"{base_remote}/checkpoints/sft_merged",
                stage="sft_merged",
                step=None,
                lineage_id="lineage_dpo",
                settle_sec=0.0,
                log_fn=lambda _m: None,
                runner=fake_rc,
            )

            # Case A: sft_merged ready, no DPO checkpoints yet -> skip SFT, start DPO from 0
            plan_a = discover_remote_resume_plan("rclone", base_remote, runner=fake_rc)
            self.assertEqual(plan_a["action"], "resume_dpo")
            self.assertTrue(plan_a["skip_sft"])
            self.assertTrue(plan_a["reuse_sft_merged"])
            self.assertIsNone(plan_a["dpo_resume_step"])

            # Upload DPO checkpoint-50 + corrupt checkpoint-75 (manifest tampered -> mismatch size)
            sync_directory_atomic(
                "rclone",
                local_dir=dpo50,
                remote_target_dir=f"{base_remote}/checkpoints/dpo/checkpoint-50",
                stage="dpo",
                step=50,
                lineage_id="lineage_dpo",
                settle_sec=0.0,
                log_fn=lambda _m: None,
                runner=fake_rc,
            )
            bad_manifest = build_checkpoint_manifest(dpo50, stage="dpo", step=75, lineage_id="lineage_dpo")
            remote_fs[f"{base_remote}/checkpoints/dpo/checkpoint-75/{READY_FILENAME}"] = json.dumps(bad_manifest).encode()
            # Missing weight files under checkpoint-75 -> verification must reject 75 and fall back to 50!
            plan_b = discover_remote_resume_plan("rclone", base_remote, runner=fake_rc)
            self.assertEqual(plan_b["action"], "resume_dpo")
            self.assertEqual(plan_b["dpo_resume_step"], 50)
            self.assertEqual(plan_b["verified_dpo_steps"], [50])
            self.assertEqual(plan_b["incomplete_dpo_steps"], [75])

            # Missing eval_ready OR missing adapter_ready MUST NOT short-circuit to already_completed (P1-02 / R3)
            partial_done_plan = resolve_remote_resume_plan({"basalt_ready": True})
            self.assertNotEqual(partial_done_plan["action"], "already_completed")
            partial_no_adapter = resolve_remote_resume_plan({"basalt_ready": True, "eval_ready": True})
            self.assertNotEqual(partial_no_adapter["action"], "already_completed")
            # Completed basalt + adapter + eval completion receipt triggers already_completed
            done_plan = resolve_remote_resume_plan({"basalt_ready": True, "adapter_ready": True, "eval_ready": True})
            self.assertEqual(done_plan["action"], "already_completed")

    def test_cli_resume_injection_and_v32_bundle_relay_compatibility(self) -> None:
        cmd_sft = build_v4_5_launch_command(
            resume_plan={"action": "resume_sft", "sft_resume_path": "/work/checkpoints/atomic_v4/checkpoint-200"}
        )
        self.assertIn("--save-steps", cmd_sft)
        self.assertEqual(cmd_sft[cmd_sft.index("--save-steps") + 1], "100")
        self.assertEqual(cmd_sft[cmd_sft.index("--save-total-limit") + 1], "2")
        self.assertIn("--sft-resume-checkpoint", cmd_sft)
        self.assertEqual(
            cmd_sft[cmd_sft.index("--sft-resume-checkpoint") + 1],
            "/work/checkpoints/atomic_v4/checkpoint-200",
        )
        self.assertNotIn("--skip-sft", cmd_sft)

        cmd_dpo = build_v4_5_launch_command(
            resume_plan={"action": "resume_dpo", "dpo_resume_path": "/work/checkpoints/atomic_v4_dpo/checkpoint-50"}
        )
        self.assertIn("--skip-sft", cmd_dpo)
        self.assertIn("--reuse-sft-merged", cmd_dpo)
        self.assertIn("--dpo-resume-checkpoint", cmd_dpo)
        self.assertEqual(
            cmd_dpo[cmd_dpo.index("--dpo-resume-checkpoint") + 1],
            "/work/checkpoints/atomic_v4_dpo/checkpoint-50",
        )

        # Verify relay CLI injection end-to-end with mocked subprocess + V4.5 (`v3.2`) bundle
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bdir = root / "v45_src"
            bdir.mkdir()
            v32_val_row = {
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": "Current page"}]},
                    {"role": "assistant", "content": '<think></think>{"mode":"act","action":{"op":"click","ref":"e2"},"goalStatus":"in_progress","rationale":"Click primary CTA","memoryNotes":[]}'},
                ],
                "sash_meta": {
                    "category": "tier1_dom",
                    "tier": "tier1_direct",
                    "prompt_format_version": "v3.2",
                    "diagnostic_policy": "advisory_progress",
                    "valid_refs": ["e2"],
                    "element_names_by_ref": {"e2": "确认出牌"},
                },
            }
            (bdir / "atomic_v4_5_train.jsonl").write_text(json.dumps(v32_val_row, ensure_ascii=False) + "\n", encoding="utf-8")
            (bdir / "atomic_v4_5_val.jsonl").write_text(json.dumps(v32_val_row, ensure_ascii=False) + "\n", encoding="utf-8")
            (bdir / "atomic_v4_5_dpo.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
            (bdir / "atomic_v4_5_dpo_val.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
            tar_p = root / "atomic_v4_5_bundle.tar"
            with tarfile.open(tar_p, "w") as tf:
                for fn in ("atomic_v4_5_train.jsonl", "atomic_v4_5_val.jsonl", "atomic_v4_5_dpo.jsonl", "atomic_v4_5_dpo_val.jsonl"):
                    tf.add(bdir / fn, arcname=fn)

            base_dir = root / "base"
            base_dir.mkdir()

            # 1) SFT resume run from checkpoint-200
            work_sft = root / "work_sft"
            sft_ckpt = work_sft / "checkpoints" / "atomic_v4" / "checkpoint-200"
            sft_ckpt.mkdir(parents=True)
            (sft_ckpt / "adapter_model.safetensors").write_bytes(b"w")
            (sft_ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")

            seen_cmds: list[list[str]] = []
            def _fake_sub(cmd: list[str], *, env: dict[str, str], cwd: Path, dry_run: bool) -> None:
                del env, cwd, dry_run
                seen_cmds.append(list(cmd))

            def _fake_merge(**kwargs: Any) -> dict[str, Any]:
                out = Path(kwargs["merged_out_dir"])
                out.mkdir(parents=True, exist_ok=True)
                (out / "config.json").write_text("{}", encoding="utf-8")
                return {"ok": True}

            args_sft = build_parser().parse_args(
                [
                    "--bundle-tar", str(tar_p),
                    "--drive-root", str(root / "drv1"),
                    "--work-root", str(work_sft),
                    "--local-base-dir", str(base_dir),
                    "--sash-replay-count", "0",
                    "--general-replay-count", "0",
                    "--skip-web-grounding",
                    "--save-steps", "100",
                    "--save-total-limit", "2",
                    "--sft-resume-checkpoint", str(sft_ckpt),
                    "--enable-dpo",
                    "--skip-export",
                    "--skip-eval",
                ]
            )
            with (
                mock.patch("colab.run_qwen4_v4_atomic._prepare_base_model", return_value=base_dir),
                mock.patch("colab.run_qwen4_v4_atomic._probe_swift_supported_flags", return_value={"--tuner_type", "--torch_dtype", "--rpo_alpha"}),
                mock.patch("colab.run_qwen4_v4_atomic._run_subprocess", side_effect=_fake_sub),
                mock.patch("colab.run_qwen4_v4_atomic.merge_lora_into_qwen4_checkpoint", side_effect=_fake_merge),
            ):
                res_sft = run_v4_atomic_relay(args_sft)

            sft_cmd = res_sft["train_cmd"]
            self.assertIn("--resume_from_checkpoint", sft_cmd)
            self.assertEqual(sft_cmd[sft_cmd.index("--resume_from_checkpoint") + 1], str(sft_ckpt))
            self.assertEqual(sft_cmd[sft_cmd.index("--save_steps") + 1], "100")
            self.assertEqual(sft_cmd[sft_cmd.index("--save_total_limit") + 1], "2")
            self.assertNotIn("--adapters", sft_cmd)
            self.assertTrue(any("atomic_v4_5_dpo.jsonl" in tok for tok in res_sft["dpo_cmd"]))
            self.assertTrue((work_sft / "ready_sft_merged.json").is_file())

            # 2) Resuming directly into DPO with restored sft_merged skips SFT and skips re-merging sft_merged!
            work_dpo = root / "work_dpo"
            sft_merged = work_dpo / "merged_sft_fp8"
            sft_merged.mkdir(parents=True)
            (sft_merged / "config.json").write_text("{}", encoding="utf-8")
            (work_dpo / "ready_sft_merged.json").write_text('{"status":"ready"}', encoding="utf-8")
            dpo_ckpt = work_dpo / "checkpoints" / "atomic_v4_dpo" / "checkpoint-50"
            dpo_ckpt.mkdir(parents=True)
            (dpo_ckpt / "adapter_model.safetensors").write_bytes(b"dpo")
            (dpo_ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")

            seen_cmds.clear()
            merge_calls: list[str] = []
            def _track_merge(**kwargs: Any) -> dict[str, Any]:
                out = Path(kwargs["merged_out_dir"])
                merge_calls.append(out.name)
                out.mkdir(parents=True, exist_ok=True)
                return {"ok": True}

            args_dpo = build_parser().parse_args(
                [
                    "--bundle-tar", str(tar_p),
                    "--drive-root", str(root / "drv2"),
                    "--work-root", str(work_dpo),
                    "--local-base-dir", str(base_dir),
                    "--sash-replay-count", "0",
                    "--general-replay-count", "0",
                    "--skip-web-grounding",
                    "--skip-sft",
                    "--reuse-sft-merged",
                    "--dpo-resume-checkpoint", str(dpo_ckpt),
                    "--enable-dpo",
                    "--skip-export",
                    "--skip-eval",
                ]
            )
            with (
                mock.patch("colab.run_qwen4_v4_atomic._prepare_base_model", return_value=base_dir),
                mock.patch("colab.run_qwen4_v4_atomic._probe_swift_supported_flags", return_value={"--tuner_type", "--torch_dtype", "--rpo_alpha"}),
                mock.patch("colab.run_qwen4_v4_atomic._run_subprocess", side_effect=_fake_sub),
                mock.patch("colab.run_qwen4_v4_atomic.merge_lora_into_qwen4_checkpoint", side_effect=_track_merge),
            ):
                res_dpo = run_v4_atomic_relay(args_dpo)

            # SFT subprocess skipped; only DPO rlhf ran; merged_sft_fp8 was reused without re-merging
            self.assertTrue(all("sft" != c[2] for c in seen_cmds if len(c) > 2))
            self.assertEqual(len(seen_cmds), 1)
            self.assertEqual(merge_calls, ["merged_qwen4_fp8"])
            dpo_cmd = res_dpo["dpo_cmd"]
            self.assertIn("--resume_from_checkpoint", dpo_cmd)
            self.assertEqual(dpo_cmd[dpo_cmd.index("--resume_from_checkpoint") + 1], str(dpo_ckpt))

            # 3) Verify eval_qwen4_atomic scores V4.5 v3.2 prediction cleanly without decisionAudit gate block
            sc = score_atomic_val_prediction(
                v32_val_row,
                '<think></think>{"mode":"act","action":{"op":"click","ref":"e2"},"goalStatus":"in_progress","rationale":"Click primary CTA","memoryNotes":[]}',
            )
            self.assertIsNone(sc["audit_ok"])
            self.assertTrue(sc["v32_no_legacy_audit_ok"])
            agg = aggregate_atomic_metrics([{"score": sc}])
            self.assertTrue(agg["gate_passed"])

    def test_preemption_lineage_and_regrab_policy(self) -> None:
        self.assertEqual(resolve_lineage_id("lineage_v4_5_g4_fixed", "v4_5_g4"), "lineage_v4_5_g4_fixed")
        self.assertTrue(resolve_lineage_id(None, "v4_5_g4").startswith("lineage_v4_5_g4_"))
        self.assertTrue(
            should_auto_regrab_after_preemption(
                preemption_count=1,
                max_preemptions=20,
                stop_requested=False,
                basalt_verified=False,
                remote_completed=False,
            )
        )
        self.assertFalse(
            should_auto_regrab_after_preemption(
                preemption_count=1,
                max_preemptions=20,
                stop_requested=True,
                basalt_verified=False,
                remote_completed=False,
            )
        )
        self.assertFalse(
            should_auto_regrab_after_preemption(
                preemption_count=20,
                max_preemptions=20,
                stop_requested=False,
                basalt_verified=False,
                remote_completed=False,
            )
        )
        self.assertFalse(
            should_auto_regrab_after_preemption(
                preemption_count=1,
                max_preemptions=20,
                stop_requested=False,
                basalt_verified=True,
                remote_completed=False,
            )
        )

    def test_terminal_upload_order_commits_sentinels_last_and_rejects_partial_basalt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work_root = Path(td) / "work"
            work_root.mkdir(parents=True)
            base_remote = "gdrive_rw:airi_flywheel_30tb/v4_5/lineage_order"
            remote_fs: dict[str, bytes] = {}
            copyto_order: list[str] = []
            base_fake = _make_fake_rclone_fs(remote_fs)

            def _tracking_runner(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                if len(cmd) > 3 and cmd[1] == "copyto":
                    copyto_order.append(cmd[3].rsplit("/", 1)[-1])
                return base_fake(cmd, **kwargs)

            # Prepare Stage-2 DPO adapter + sentinel
            atar = work_root / "v4_adapter_final.tar"
            atar.write_bytes(b"ADAPTER-TAR-BYTES" * 16)
            (work_root / "ready_adapter.json").write_text(
                json.dumps(
                    {
                        "status": "ready",
                        "adapter_tar": str(atar),
                        "adapter_tar_bytes": atar.stat().st_size,
                        "adapter_tar_sha256": hashlib.sha256(atar.read_bytes()).hexdigest(),
                    }
                ),
                encoding="utf-8",
            )
            upload_dpo_stage_artifacts("rclone", work_root, base_remote, log_fn=lambda _m: None, runner=_tracking_runner)
            self.assertEqual(copyto_order, ["v4_adapter_final.tar", "ready_adapter.json"])

            # Prepare .basalt + conversion manifest + sha + sentinel
            copyto_order.clear()
            basalt_p = work_root / "Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt"
            basalt_p.write_bytes(b"NVFP4-BASALT-STREAM" * 128)
            basalt_sha = hashlib.sha256(basalt_p.read_bytes()).hexdigest()
            conv_p = work_root / f"{basalt_p.name}.conversion.json"
            conv_p.write_text('{"ok": true}', encoding="utf-8")
            (work_root / "ready_basalt.json").write_text(
                json.dumps(
                    {
                        "status": "ready",
                        "out_basalt": str(basalt_p),
                        "manifest_path": str(conv_p),
                        "bytes": basalt_p.stat().st_size,
                        "sha256": basalt_sha,
                    }
                ),
                encoding="utf-8",
            )
            upload_basalt_stage_artifacts("rclone", work_root, base_remote, log_fn=lambda _m: None, runner=_tracking_runner)
            self.assertEqual(copyto_order[-1], "ready_basalt.json")
            self.assertLess(copyto_order.index(basalt_p.name), copyto_order.index("ready_basalt.json"))

            # Verify discover_remote_resume_plan accepts basalt_ready metadata BEFORE eval completes without prematurely marking already_completed
            plan_ok = discover_remote_resume_plan("rclone", base_remote, runner=base_fake)
            self.assertNotEqual(plan_ok["action"], "already_completed")
            self.assertIsNotNone(plan_ok["basalt_ready_payload"])
            self.assertFalse(plan_ok["eval_ready"])

            # Simulate truncated upload (different byte size even if >1GiB metadata claimed)
            partial_remote = "gdrive_rw:airi_flywheel_30tb/v4_5/lineage_partial"
            partial_fs = {
                f"{partial_remote}/basalt/ready_basalt.json": json.dumps(
                    {
                        "status": "ready",
                        "out_basalt": "/content/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt",
                        "bytes": 34384266402,
                        "sha256": basalt_sha,
                    }
                ).encode(),
                f"{partial_remote}/basalt/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt": b"x" * 1024,
            }
            fake_partial = _make_fake_rclone_fs(partial_fs)

            # Even if lsjson claims Size = 1_073_741_825 (>1 GiB) != 34_384_266_402, must reject!
            def _big_partial_lsjson(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                if cmd[1] == "lsjson" and cmd[2].rstrip("/").endswith("/basalt"):
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        json.dumps(
                            [
                                {"Path": "ready_basalt.json", "Name": "ready_basalt.json", "Size": 120, "IsDir": False},
                                {
                                    "Path": "Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt",
                                    "Name": "Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt",
                                    "Size": 1_073_741_825,
                                    "IsDir": False,
                                },
                            ]
                        ),
                        "",
                    )
                return fake_partial(cmd, **kwargs)

            plan_partial = discover_remote_resume_plan("rclone", partial_remote, runner=_big_partial_lsjson)
            self.assertNotEqual(plan_partial["action"], "already_completed")
            self.assertIsNone(plan_partial["basalt_ready_payload"])

            # Eval artifacts also commit ready_eval.json strictly last
            copyto_order.clear()
            eval_dir = work_root / "eval"
            eval_dir.mkdir()
            (eval_dir / "qwen4_v4_atomic_eval.md").write_text("# eval", encoding="utf-8")
            (eval_dir / "qwen4_v4_atomic_eval.json").write_text("{}", encoding="utf-8")
            run_log = work_root / "v4_5_run.log"
            run_log.write_text("eval ok\n", encoding="utf-8")
            (work_root / "ready_eval.json").write_text('{"status":"ok"}', encoding="utf-8")
            upload_eval_stage_artifacts(
                "rclone", work_root, base_remote, run_log=run_log, log_fn=lambda _m: None, runner=_tracking_runner
            )
            self.assertEqual(copyto_order[-1], "ready_eval.json")
            self.assertLess(copyto_order.index("qwen4_v4_atomic_eval.md"), copyto_order.index("ready_eval.json"))

    def test_p0_drive_recovery_pull_and_already_completed_call_sites(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "src"
            src.mkdir()
            basalt_bytes = b"VERIFIED-NVFP4-BASALT" * 64
            basalt_sha = hashlib.sha256(basalt_bytes).hexdigest()
            atar_bytes = b"VERIFIED-ADAPTER-TAR" * 16
            atar_sha = hashlib.sha256(atar_bytes).hexdigest()

            base_remote = "gdrive_rw:airi_flywheel_30tb/v4_5/lineage_pull"
            remote_fs: dict[str, bytes] = {
                f"{base_remote}/basalt/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt": basalt_bytes,
                f"{base_remote}/basalt/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt.conversion.json": b'{"ok":true}',
                f"{base_remote}/basalt/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt.sha256": f"{basalt_sha}  Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt\n".encode(),
                f"{base_remote}/basalt/ready_basalt.json": json.dumps(
                    {
                        "status": "ready",
                        "out_basalt": "/content/train_work_qwen4_v4_5/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt",
                        "manifest_path": "/content/train_work_qwen4_v4_5/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt.conversion.json",
                        "bytes": len(basalt_bytes),
                        "sha256": basalt_sha,
                    }
                ).encode(),
                f"{base_remote}/stage2_dpo/v4_adapter_final.tar": atar_bytes,
                f"{base_remote}/stage2_dpo/ready_adapter.json": json.dumps(
                    {
                        "status": "ready",
                        "adapter_tar": "/content/v4_adapter_final.tar",
                        "adapter_tar_bytes": len(atar_bytes),
                        "adapter_tar_sha256": atar_sha,
                    }
                ).encode(),
                f"{base_remote}/eval/qwen4_v4_atomic_eval.md": b"# passed",
                f"{base_remote}/eval/ready_eval.json": b'{"status":"ok"}',
            }
            fake_rc = _make_fake_rclone_fs(remote_fs)

            # 1) Direct Drive pull populates export_dir and verifies byte size & SHA-256
            out_dir = tmp / "export_direct"
            pull_res = pull_completed_artifacts_from_gdrive(
                "rclone", base_remote, out_dir, log_fn=lambda _m: None, runner=fake_rc
            )
            self.assertTrue(pull_res["pulled"])
            self.assertTrue(pull_res["basalt_verified"])
            self.assertTrue(pull_res["adapter_verified"])
            self.assertTrue(pull_res["eval_pulled"])
            self.assertEqual((out_dir / "Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt").read_bytes(), basalt_bytes)
            self.assertEqual((out_dir / "v4_adapter_final.tar").read_bytes(), atar_bytes)
            self.assertEqual((out_dir / "eval" / "qwen4_v4_atomic_eval.md").read_bytes(), b"# passed")

            # Corrupted remote .basalt bytes fail strict SHA-256 check
            bad_fs = dict(remote_fs)
            bad_fs[f"{base_remote}/basalt/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt"] = b"X" * len(basalt_bytes)
            with self.assertRaises(RuntimeError):
                pull_completed_artifacts_from_gdrive(
                    "rclone", base_remote, tmp / "export_bad", log_fn=lambda _m: None, runner=_make_fake_rclone_fs(bad_fs)
                )

            def _make_isolated_runner(tag: str) -> AutopilotRunner:
                args = build_daemon_parser().parse_args(
                    ["--state-tag", tag, "--lineage-id", "lineage_pull", "--max-preemptions", "3", "--preempt-cooldown-sec", "1"]
                )
                r = AutopilotRunner(args)
                r.pid_file = tmp / f"{tag}.pid"
                r.state_file = tmp / f"{tag}_state.json"
                r.log_file = tmp / f"{tag}.log"
                r.stop_file = tmp / f"{tag}.stop"
                r.latest_ptr = tmp / f"LATEST_{tag}.json"
                r.export_dir = tmp / f"export_{tag}"
                return r

            # 2) Call Site A: VM preempted after Drive .basalt + adapter + eval finished -> pulls from Drive without re-grabbing G4
            exp_sha = hashlib.sha256(basalt_bytes + atar_bytes).hexdigest()
            remote_fs[f"{base_remote}/_LINEAGE_META.json"] = json.dumps(
                {"lineage_id": "lineage_pull", "bundle_sha256": exp_sha}
            ).encode()
            r_a = _make_isolated_runner("call_site_a")
            grab_calls_a = 0
            def _grab_once() -> int:
                nonlocal grab_calls_a
                grab_calls_a += 1
                return 0
            def _ka_preempt() -> None:
                r_a.vm_lost_event.set()
            with (
                mock.patch("colab.v4_5_autopilot_daemon.run_preflight_checks", return_value={"ok": True, "bundle_sha256": exp_sha}),
                mock.patch.object(r_a, "phase_grab_gpu", side_effect=_grab_once),
                mock.patch.object(r_a, "_keepalive_loop", side_effect=_ka_preempt),
                mock.patch.object(r_a, "_wait_for_first_hb"),
                mock.patch.object(r_a, "_launch_gpu_warmer_on_vm"),
                mock.patch.object(r_a, "_stop_gpu_warmer_on_vm"),
                mock.patch.object(r_a, "_launch_parallel_bundle_pull_on_vm"),
                mock.patch.object(r_a, "_launch_pip_on_vm"),
                mock.patch.object(r_a, "_push_code_and_tools_to_vm"),
                mock.patch.object(r_a, "_wait_for_pip"),
                mock.patch.object(r_a, "_run_hf_prestage"),
                mock.patch.object(r_a, "_stage_bundle_and_restore_checkpoints", return_value={"action": "fresh_start"}),
                mock.patch.object(r_a, "phase_launch_v4"),
                mock.patch.object(r_a, "phase_monitor_and_auto_pull", return_value=False),
                mock.patch("colab.v4_5_autopilot_daemon.find_host_rclone", return_value=("rclone", [])),
                mock.patch(
                    "colab.v4_5_autopilot_daemon.pull_completed_artifacts_from_gdrive",
                    side_effect=lambda rc, rd, ed, **kw: pull_completed_artifacts_from_gdrive(
                        rc,
                        rd,
                        ed,
                        expected_bundle_sha256=kw.get("expected_bundle_sha256"),
                        expected_lineage_id=kw.get("expected_lineage_id"),
                        log_fn=lambda _m: None,
                        runner=fake_rc,
                    ),
                ),
            ):
                rc_a = r_a.run()
            self.assertEqual(rc_a, 0)
            self.assertEqual(grab_calls_a, 1)  # Never grabbed a second GPU!
            self.assertEqual(r_a.state["phase"], "COMPLETED_FROM_DRIVE")
            self.assertTrue(r_a.state["pulled"]["basalt_verified"])
            self.assertTrue(r_a.state["pulled"]["adapter_verified"])
            self.assertTrue(r_a.state["pulled"]["eval_pulled"])
            self.assertTrue((r_a.export_dir / "Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt").is_file())

            # 3) Call Site B: already_completed resume plan MUST pull verified artifacts into export_dir
            r_b = _make_isolated_runner("call_site_b")
            with (
                mock.patch("colab.v4_5_autopilot_daemon.run_preflight_checks", return_value={"ok": True, "bundle_sha256": exp_sha}),
                mock.patch.object(r_b, "phase_grab_gpu", return_value=0),
                mock.patch.object(r_b, "_keepalive_loop", return_value=None),
                mock.patch.object(r_b, "_wait_for_first_hb"),
                mock.patch.object(r_b, "_launch_gpu_warmer_on_vm"),
                mock.patch.object(r_b, "_stop_gpu_warmer_on_vm"),
                mock.patch.object(r_b, "_launch_parallel_bundle_pull_on_vm"),
                mock.patch.object(r_b, "_launch_pip_on_vm"),
                mock.patch.object(r_b, "_push_code_and_tools_to_vm"),
                mock.patch.object(r_b, "_wait_for_pip"),
                mock.patch.object(r_b, "_run_hf_prestage"),
                mock.patch.object(r_b, "_stage_bundle_and_restore_checkpoints", return_value={"action": "already_completed"}),
                mock.patch.object(r_b, "phase_hold_alive", return_value=None),
                mock.patch("colab.v4_5_autopilot_daemon.find_host_rclone", return_value=("rclone", [])),
                mock.patch(
                    "colab.v4_5_autopilot_daemon.pull_completed_artifacts_from_gdrive",
                    side_effect=lambda rc, rd, ed, **kw: pull_completed_artifacts_from_gdrive(
                        rc,
                        rd,
                        ed,
                        expected_bundle_sha256=kw.get("expected_bundle_sha256"),
                        expected_lineage_id=kw.get("expected_lineage_id"),
                        log_fn=lambda _m: None,
                        runner=fake_rc,
                    ),
                ),
            ):
                rc_b = r_b.run()
            self.assertEqual(rc_b, 0)
            self.assertEqual(r_b.state["phase"], "COMPLETED_HOLD_ALIVE")
            self.assertTrue(r_b.state["pulled"]["basalt_verified"])
            self.assertTrue((r_b.export_dir / "Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt").is_file())
            self.assertTrue((r_b.export_dir / "eval" / "qwen4_v4_atomic_eval.md").is_file())

    def test_p0_g4_3_safe_is_terminal_error_ignores_uuid_substrings(self) -> None:
        from colab.safe_colab_exec import install_safe_colab_patches, safe_is_terminal_error

        class _FakeResp:
            def __init__(self, code: int) -> None:
                self.status_code = code

        class _FakeErr(Exception):
            def __init__(self, msg: str, *, status_code=None, response=None) -> None:
                super().__init__(msg)
                if status_code is not None:
                    self.status_code = status_code
                if response is not None:
                    self.response = response

        # UUID/hex strings containing "404" and "401" must NEVER trigger terminal error
        uuid_err = _FakeErr(
            "SSLError: Max retries exceeded with url: "
            "/api/kernels/ab8dd397-0d86-404b-b1c8-048be94f0f7a/channels (401a)"
        )
        self.assertFalse(safe_is_terminal_error(uuid_err))

        # HTTP 502/503 transient proxy errors must return False even if message contains "404"
        proxy_502 = _FakeErr("502 Bad Gateway for /api/kernels/0404dead/channels", response=_FakeResp(502))
        self.assertFalse(safe_is_terminal_error(proxy_502))

        # Real HTTP 404 / 401 (direct or chained) must return True
        real_404 = _FakeErr("Not Found", response=_FakeResp(404))
        real_401 = _FakeErr("Unauthorized", status_code=401)
        self.assertTrue(safe_is_terminal_error(real_404))
        self.assertTrue(safe_is_terminal_error(real_401))

        outer = RuntimeError("wrapper")
        outer.__cause__ = real_404
        self.assertTrue(safe_is_terminal_error(outer))

        # Cycle safety in exception chain
        c1 = _FakeErr("loop 404 in text only")
        c2 = _FakeErr("loop 2")
        c1.__cause__ = c2
        c2.__cause__ = c1
        self.assertFalse(safe_is_terminal_error(c1))

        # Verify install_safe_colab_patches replaces by-value imports & disables prune_session
        import types

        fake_utils = types.ModuleType("colab_cli.utils")
        fake_utils.get_status_code = lambda _e: None
        fake_utils.is_terminal_error = lambda _e: True
        fake_exec = types.ModuleType("colab_cli.commands.execution")
        fake_exec.is_terminal_error = fake_utils.is_terminal_error
        fake_run = types.ModuleType("colab_cli.commands.run")
        fake_run.is_terminal_error = fake_utils.is_terminal_error
        prune_calls: list[str] = []
        fake_state = types.SimpleNamespace(prune_session=lambda name: prune_calls.append(name))
        fake_common = types.ModuleType("colab_cli.common")
        fake_common.state = fake_state
        fake_pkg = types.ModuleType("colab_cli")
        fake_cmds = types.ModuleType("colab_cli.commands")

        with mock.patch.dict(
            sys.modules,
            {
                "colab_cli": fake_pkg,
                "colab_cli.utils": fake_utils,
                "colab_cli.commands": fake_cmds,
                "colab_cli.commands.execution": fake_exec,
                "colab_cli.commands.run": fake_run,
                "colab_cli.common": fake_common,
            },
        ):
            res = install_safe_colab_patches(disable_prune=True, log_fn=lambda _m: None)
            self.assertTrue(all(res.values()))
            self.assertFalse(fake_exec.is_terminal_error(uuid_err))
            self.assertTrue(fake_exec.is_terminal_error(real_404))
            self.assertFalse(fake_run.is_terminal_error(uuid_err))
            fake_state.prune_session("g4_session")
            self.assertEqual(prune_calls, [])

    def test_p0_g4_3_assignment_selection_and_heartbeat_rebind(self) -> None:
        import types
        from colab.safe_colab_exec import select_matching_assignment
        from colab.v4_5_autopilot_daemon import evaluate_heartbeat_loss_signal

        a_t4 = types.SimpleNamespace(endpoint="m-s-t4", accelerator=types.SimpleNamespace(value="T4"))
        a_g4 = types.SimpleNamespace(endpoint="m-s-g4-xyz", accelerator=types.SimpleNamespace(value="NVIDIA_RTX_PRO_6000"))

        self.assertIs(select_matching_assignment([a_t4, a_g4], endpoint="m-s-g4-xyz"), a_g4)
        self.assertIsNone(select_matching_assignment([a_t4, a_g4], endpoint="m-s-missing"))
        self.assertIs(select_matching_assignment([a_t4, a_g4], accelerator="RTX_PRO"), a_g4)

        # Transient error preserves lost_streak without invoking rebind
        called = 0

        def _should_not_run():
            nonlocal called
            called += 1
            return {"status": "rebound"}

        sig_tr = evaluate_heartbeat_loss_signal(
            "SSLEOFError timeout",
            session_name="g4_v45",
            lost_streak=2,
            rebind_fn=_should_not_run,
        )
        self.assertEqual(called, 0)
        self.assertEqual(sig_tr["kind"], "transient_error")
        self.assertEqual(sig_tr["lost_streak"], 2)
        self.assertFalse(sig_tr["vm_lost"])

        # Rebound local session resets lost_streak to 0 and never trips VM_LOST_EXTERNALLY
        sig_rb = evaluate_heartbeat_loss_signal(
            "[colab] Error: Session 'g4_v45' not found.",
            session_name="g4_v45",
            lost_streak=3,
            rebind_fn=lambda: {"status": "rebound", "endpoint": "m-s-g4-xyz"},
        )
        self.assertEqual(sig_rb["kind"], "rebound")
        self.assertEqual(sig_rb["lost_streak"], 0)
        self.assertFalse(sig_rb["vm_lost"])

        # Server RPC error preserves lost_streak without incrementing toward VM_LOST_EXTERNALLY
        sig_se = evaluate_heartbeat_loss_signal(
            "Runtime appears to be lost",
            session_name="g4_v45",
            lost_streak=2,
            rebind_fn=lambda: {"status": "server_error"},
        )
        self.assertEqual(sig_se["kind"], "server_error")
        self.assertEqual(sig_se["lost_streak"], 2)
        self.assertFalse(sig_se["vm_lost"])

        # 4 consecutive confirmed_absent signals trip vm_lost=True
        streak = 0
        for step in range(1, 5):
            sig_abs = evaluate_heartbeat_loss_signal(
                "[colab] Error: No active sessions found.",
                session_name="g4_v45",
                lost_streak=streak,
                rebind_fn=lambda: {"status": "confirmed_absent"},
                threshold=4,
            )
            streak = sig_abs["lost_streak"]
            self.assertEqual(sig_abs["kind"], "confirmed_absent")
            self.assertEqual(streak, step)
            self.assertEqual(sig_abs["vm_lost"], step == 4)

    def test_p0_g4_3_top_of_hour_guard_window(self) -> None:
        import datetime
        from colab.v4_5_autopilot_daemon import seconds_to_wait_for_top_of_hour

        dt_in_0 = datetime.datetime(2026, 12, 12, 8, 0, 0, tzinfo=datetime.timezone.utc)
        dt_in_15 = datetime.datetime(2026, 12, 12, 8, 0, 15, tzinfo=datetime.timezone.utc)
        dt_in_22 = datetime.datetime(2026, 12, 12, 8, 0, 22, tzinfo=datetime.timezone.utc)
        dt_out_23 = datetime.datetime(2026, 12, 12, 8, 0, 23, tzinfo=datetime.timezone.utc)
        dt_out_mid = datetime.datetime(2026, 12, 12, 8, 17, 5, tzinfo=datetime.timezone.utc)

        self.assertEqual(seconds_to_wait_for_top_of_hour(dt_in_0), 23.0)
        self.assertEqual(seconds_to_wait_for_top_of_hour(dt_in_15), 8.0)
        self.assertEqual(seconds_to_wait_for_top_of_hour(dt_in_22), 1.0)
        self.assertEqual(seconds_to_wait_for_top_of_hour(dt_out_23), 0.0)
        self.assertEqual(seconds_to_wait_for_top_of_hour(dt_out_mid), 0.0)

    def test_wait_for_bundle_sidecar_gate_and_prewarm_flow(self) -> None:
        from colab.v4_5_autopilot_daemon import (
            AutopilotRunner,
            build_parser as build_daemon_parser,
            is_bundle_ready_with_sidecar,
        )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bundle = tmp / "atomic_v4_5_bundle.tar"
            sidecar = tmp / "atomic_v4_5_bundle.tar.sha256"

            # 1) Direct sidecar gate checks
            ok, reason = is_bundle_ready_with_sidecar(bundle, min_bytes=16)
            self.assertFalse(ok)
            self.assertEqual(reason, "missing_bundle")

            payload = b"WAIT-FOR-BUNDLE-TEST-TAR" * 4
            bundle.write_bytes(payload)
            ok, reason = is_bundle_ready_with_sidecar(bundle, min_bytes=16)
            self.assertFalse(ok)
            self.assertEqual(reason, "missing_sidecar")

            sidecar.write_text("0" * 64 + "  atomic_v4_5_bundle.tar\n", encoding="utf-8")
            ok, reason = is_bundle_ready_with_sidecar(bundle, min_bytes=16)
            self.assertFalse(ok)
            self.assertTrue(reason.startswith("sha_mismatch:"))
            sidecar.unlink()

            expected_sha = hashlib.sha256(payload).hexdigest()
            sidecar.write_text(f"{expected_sha}  atomic_v4_5_bundle.tar\n", encoding="utf-8")
            ok, actual_sha = is_bundle_ready_with_sidecar(bundle, min_bytes=16)
            self.assertTrue(ok)
            self.assertEqual(actual_sha, expected_sha)

            # 2) Prewarm flow with --wait-for-bundle: require_bundle=False, prewarm runs,
            # enters WAITING_FOR_BUNDLE while sidecar is absent, then stages once sidecar appears.
            sidecar.unlink()
            args = build_daemon_parser().parse_args(
                [
                    "--wait-for-bundle",
                    "--bundle-tar",
                    str(bundle),
                    "--state-tag",
                    "wait_test",
                    "--lineage-id",
                    "lineage_wait",
                ]
            )
            r = AutopilotRunner(args)
            r.pid_file = tmp / "wait_test.pid"
            r.state_file = tmp / "wait_test_state.json"
            r.log_file = tmp / "wait_test.log"
            r.stop_file = tmp / "wait_test.stop"
            r.latest_ptr = tmp / "LATEST_wait_test.json"
            r.export_dir = tmp / "export_wait_test"

            call_order: list[str] = []
            seen_phases: list[str] = []
            real_save_state = r.save_state

            def _record_save_state(**updates):
                if "phase" in updates:
                    seen_phases.append(str(updates["phase"]))
                return real_save_state(**updates)

            real_gate = is_bundle_ready_with_sidecar
            check_count = 0

            def _gate_writes_sidecar(p: Path, **_kw):
                nonlocal check_count
                check_count += 1
                if check_count == 2:
                    sidecar.write_text(f"{expected_sha}  atomic_v4_5_bundle.tar\n", encoding="utf-8")
                return real_gate(p, min_bytes=16)

            def _preflight_spy(*, bundle_tar, remote_drive_bundle, require_bundle=True):
                call_order.append(f"preflight:require_bundle={require_bundle}")
                return {"ok": True, "bundle_present": bundle_tar.is_file()}

            def _stage_stub():
                call_order.append("stage_bundle")
                return {"action": "fresh_start"}

            with (
                mock.patch("colab.v4_5_autopilot_daemon.EXPORTS_BASE", tmp),
                mock.patch("colab.v4_5_autopilot_daemon.run_preflight_checks", side_effect=_preflight_spy),
                mock.patch("colab.v4_5_autopilot_daemon.is_bundle_ready_with_sidecar", side_effect=_gate_writes_sidecar),
                mock.patch.object(r, "save_state", side_effect=_record_save_state),
                mock.patch.object(r, "phase_grab_gpu", side_effect=lambda: (call_order.append("grab"), 0)[1]),
                mock.patch.object(r, "_keepalive_loop", return_value=None),
                mock.patch.object(r, "_wait_for_first_hb", side_effect=lambda **_kw: call_order.append("hb1")),
                mock.patch.object(r, "_launch_gpu_warmer_on_vm", side_effect=lambda: call_order.append("warmer_on")),
                mock.patch.object(r, "_stop_gpu_warmer_on_vm", side_effect=lambda: call_order.append("warmer_off")),
                mock.patch.object(r, "_launch_parallel_bundle_pull_on_vm"),
                mock.patch.object(r, "_launch_pip_on_vm", side_effect=lambda: call_order.append("pip")),
                mock.patch.object(r, "_push_code_and_tools_to_vm", side_effect=lambda: call_order.append("push")),
                mock.patch.object(r, "_wait_for_pip", side_effect=lambda: call_order.append("wait_pip")),
                mock.patch.object(r, "_run_hf_prestage", side_effect=lambda: call_order.append("hf_prestage")),
                mock.patch.object(r, "_stage_bundle_and_restore_checkpoints", side_effect=_stage_stub),
                mock.patch.object(r, "phase_launch_v4", side_effect=lambda _plan: call_order.append("launch_v4")),
                mock.patch.object(r, "phase_monitor_and_auto_pull", return_value=True),
                mock.patch.object(r, "phase_hold_alive", return_value=None),
                mock.patch("colab.v4_5_autopilot_daemon.time.sleep", return_value=None),
            ):
                rc = r.run()

            self.assertEqual(rc, 0)
            self.assertIn("preflight:require_bundle=False", call_order)
            self.assertIn("WAITING_FOR_BUNDLE", seen_phases)
            self.assertLess(call_order.index("warmer_on"), call_order.index("pip"))
            self.assertLess(call_order.index("hf_prestage"), call_order.index("stage_bundle"))
            self.assertLess(call_order.index("stage_bundle"), call_order.index("warmer_off"))
            self.assertLess(call_order.index("warmer_off"), call_order.index("launch_v4"))

    def test_p0_g4_4_pipeline_error_followed_by_vm_lost_triggers_regrab(self) -> None:
        from colab.v4_5_autopilot_daemon import AutopilotRunner, build_parser as build_daemon_parser

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            args = build_daemon_parser().parse_args(
                ["--state-tag", "p0_g4_4", "--lineage-id", "lineage_p0g44", "--max-preemptions", "3", "--preempt-cooldown-sec", "1"]
            )
            r = AutopilotRunner(args)
            r.pid_file = tmp / "p0_g4_4.pid"
            r.state_file = tmp / "p0_g4_4_state.json"
            r.log_file = tmp / "p0_g4_4.log"
            r.stop_file = tmp / "p0_g4_4.stop"
            r.latest_ptr = tmp / "LATEST_p0_g4_4.json"
            r.export_dir = tmp / "export_p0_g4_4"

            grab_calls = 0
            cleanup_calls = 0

            def _grab_twice() -> int:
                nonlocal grab_calls
                grab_calls += 1
                return 0

            def _stage_side_effect():
                if grab_calls == 1:
                    raise RuntimeError("exec_vm_code(stage_and_restore) failed: Session appears to be lost")
                return {"action": "fresh_start"}

            def _hold_side_effect() -> None:
                if grab_calls == 1:
                    # Simulate keepalive thread hitting 4/4 confirmed_absent while holding
                    r.vm_lost_event.set()

            def _cleanup_spy() -> None:
                nonlocal cleanup_calls
                cleanup_calls += 1

            with (
                mock.patch("colab.v4_5_autopilot_daemon.EXPORTS_BASE", tmp),
                mock.patch("colab.v4_5_autopilot_daemon.run_preflight_checks", return_value={"ok": True}),
                mock.patch.object(r, "phase_grab_gpu", side_effect=_grab_twice),
                mock.patch.object(r, "_keepalive_loop", return_value=None),
                mock.patch.object(r, "_wait_for_first_hb"),
                mock.patch.object(r, "_launch_gpu_warmer_on_vm"),
                mock.patch.object(r, "_stop_gpu_warmer_on_vm"),
                mock.patch.object(r, "_launch_parallel_bundle_pull_on_vm"),
                mock.patch.object(r, "_launch_pip_on_vm"),
                mock.patch.object(r, "_push_code_and_tools_to_vm"),
                mock.patch.object(r, "_wait_for_pip"),
                mock.patch.object(r, "_run_hf_prestage"),
                mock.patch.object(r, "_stage_bundle_and_restore_checkpoints", side_effect=_stage_side_effect),
                mock.patch.object(r, "phase_launch_v4"),
                mock.patch.object(r, "phase_monitor_and_auto_pull", return_value=True),
                mock.patch.object(r, "phase_hold_alive", side_effect=_hold_side_effect),
                mock.patch.object(r, "_cleanup_stale_session_store", side_effect=_cleanup_spy),
                mock.patch.object(r, "_try_pull_completed_from_gdrive", return_value=False),
                mock.patch("colab.v4_5_autopilot_daemon.time.sleep", return_value=None),
            ):
                rc = r.run()

            self.assertEqual(rc, 0)
            self.assertEqual(grab_calls, 2)
            self.assertEqual(cleanup_calls, 1)
            self.assertEqual(r.state["preemption_count"], 1)

    def test_p0_g4_5_gdrive_rest_client_and_runner_zero_rclone(self) -> None:
        import re
        from colab.gdrive_rest_client import (
            FOLDER_MIME,
            GOOGLE_DRIVE_REST_TOKEN,
            GDriveRestClient,
            extract_oauth_json_from_rclone_conf,
            make_gdrive_rest_runner,
        )
        from colab.v4_5_checkpoint_sync import (
            discover_remote_resume_plan,
            prune_remote_old_checkpoints_async,
            restore_remote_resume_plan,
            sync_directory_atomic,
        )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            conf_p = tmp / "rclone.conf"
            conf_p.write_text(
                "[gdrive_rw]\n"
                "type = drive\n"
                "client_id = cid-test\n"
                "client_secret = csec-test\n"
                "scope = drive\n"
                'token = {"access_token":"expired_tok","token_type":"Bearer","refresh_token":"rtok-test","expiry":"2020-01-01T00:00:00Z"}\n',
                encoding="utf-8",
            )
            creds = extract_oauth_json_from_rclone_conf(conf_p, "gdrive_rw")
            self.assertEqual(creds["client_id"], "cid-test")
            self.assertEqual(creds["refresh_token"], "rtok-test")

            class _FakeResp:
                def __init__(self, status_code: int, *, json_data=None, content: bytes = b"", headers=None) -> None:
                    self.status_code = status_code
                    self._json = json_data
                    self.content = content
                    self.headers = dict(headers or {})
                    self.text = content.decode("utf-8", errors="replace") if content else (json.dumps(json_data) if json_data is not None else "")

                def json(self):
                    return self._json

                def iter_content(self, chunk_size=1024):
                    for i in range(0, len(self.content), chunk_size):
                        yield self.content[i : i + chunk_size]

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

            class _FakeDriveSession:
                def __init__(self) -> None:
                    self.nodes: dict[str, dict] = {
                        "root": {"id": "root", "name": "", "mimeType": FOLDER_MIME, "parents": [], "data": b""}
                    }
                    self.seq = 0
                    self.upload_sessions: dict[str, dict] = {}
                    self.refresh_calls = 0

                def _next_id(self) -> str:
                    self.seq += 1
                    return f"id_{self.seq}"

                def post(self, url, data=None, **_kw):
                    if "oauth2.googleapis.com/token" in url:
                        self.refresh_calls += 1
                        return _FakeResp(200, json_data={"access_token": f"fresh_{self.refresh_calls}", "expires_in": 3600})
                    return self.request("POST", url, **_kw)

                def get(self, url, headers=None, params=None, **_kw):
                    return self.request("GET", url, headers=headers, params=params, **_kw)

                def request(self, method: str, url: str, headers=None, params=None, json=None, data=None, **_kw):
                    headers = headers or {}
                    params = params or {}
                    auth = headers.get("Authorization", "")
                    if not auth.startswith("Bearer fresh_"):
                        return _FakeResp(401, json_data={"error": "unauthorized"})

                    if url.startswith("https://upload.session/"):
                        sess = self.upload_sessions[url]
                        rng = headers.get("Content-Range", "")
                        if rng.startswith("bytes */"):
                            got = len(sess["buf"])
                            return _FakeResp(308, headers={"Range": f"bytes=0-{got - 1}"} if got > 0 else {})
                        if rng:
                            m = re.match(r"bytes (\d+)-(\d+)/(\d+)", rng)
                            assert m
                            start, end, total = int(m.group(1)), int(m.group(2)), int(m.group(3))
                            chunk = data or b""
                            sess["buf"][start : end + 1] = chunk
                            if end + 1 < total:
                                return _FakeResp(308, headers={"Range": f"bytes=0-{end}"})
                        raw_bytes = bytes(sess["buf"])
                        fid = sess["existing_id"] or self._next_id()
                        self.nodes[fid] = {
                            "id": fid,
                            "name": sess["name"],
                            "mimeType": "application/octet-stream",
                            "parents": [sess["parent_id"]],
                            "data": raw_bytes,
                        }
                        return _FakeResp(200, json_data={"id": fid, "name": sess["name"], "size": str(len(raw_bytes))})

                    if "upload/drive/v3/files" in url and method in ("POST", "PATCH"):
                        existing_id = url.rsplit("/", 1)[-1] if method == "PATCH" else None
                        meta = json or {}
                        sess_url = f"https://upload.session/{self._next_id()}"
                        parent_id = (meta.get("parents") or [self.nodes[existing_id]["parents"][0] if existing_id else "root"])[0]
                        name = meta.get("name") or (self.nodes[existing_id]["name"] if existing_id else "file")
                        self.upload_sessions[sess_url] = {
                            "existing_id": existing_id,
                            "parent_id": parent_id,
                            "name": name,
                            "buf": bytearray(),
                        }
                        return _FakeResp(200, json_data={}, headers={"Location": sess_url})

                    if url == "https://www.googleapis.com/drive/v3/files" and method == "GET":
                        q = params.get("q", "")
                        pm = re.search(r"'([^']+)' in parents", q)
                        parent_id = pm.group(1) if pm else "root"
                        nm = re.search(r"name = '([^']*)'", q)
                        target_name = nm.group(1).replace("\\'", "'").replace("\\\\", "\\") if nm else None
                        found = []
                        for n in self.nodes.values():
                            if parent_id in n["parents"]:
                                if target_name is None or n["name"] == target_name:
                                    found.append(
                                        {
                                            "id": n["id"],
                                            "name": n["name"],
                                            "mimeType": n["mimeType"],
                                            "size": str(len(n["data"])),
                                        }
                                    )
                        return _FakeResp(200, json_data={"files": found})

                    if url == "https://www.googleapis.com/drive/v3/files" and method == "POST":
                        meta = json or {}
                        fid = self._next_id()
                        node = {
                            "id": fid,
                            "name": meta["name"],
                            "mimeType": meta["mimeType"],
                            "parents": list(meta.get("parents") or ["root"]),
                            "data": b"",
                        }
                        self.nodes[fid] = node
                        return _FakeResp(201, json_data={"id": fid, "name": node["name"], "mimeType": node["mimeType"], "size": "0"})

                    if url.startswith("https://www.googleapis.com/drive/v3/files/"):
                        fid = url.rsplit("/", 1)[-1]
                        node = self.nodes.get(fid)
                        if node is None:
                            return _FakeResp(404, json_data={"error": "not found"})
                        if method == "GET" and params.get("alt") == "media":
                            raw_bytes = node["data"]
                            rng = headers.get("Range", "")
                            if rng.startswith("bytes="):
                                start = int(rng.split("=", 1)[1].split("-", 1)[0])
                                return _FakeResp(206, content=raw_bytes[start:])
                            return _FakeResp(200, content=raw_bytes)
                        if method == "DELETE":
                            to_del = [fid]
                            while to_del:
                                cur = to_del.pop()
                                self.nodes.pop(cur, None)
                                for k, v in list(self.nodes.items()):
                                    if cur in v["parents"]:
                                        to_del.append(k)
                            return _FakeResp(204)
                    raise AssertionError(f"Unhandled fake Drive request: {method} {url}")

            fake_sess = _FakeDriveSession()
            client = GDriveRestClient(creds, session=fake_sess, chunk_size=256 * 1024, timeout=30)
            rest_runner = make_gdrive_rest_runner(client)

            big_blob = b"QWEN4-V45-WEIGHTS-" * 20000  # 360 KB -> spans 2 resumable chunks (308 then 200)
            ckpt1 = tmp / "ckpt_src" / "checkpoint-100"
            ckpt2 = tmp / "ckpt_src" / "checkpoint-200"
            for step, cdir in ((100, ckpt1), (200, ckpt2)):
                cdir.mkdir(parents=True, exist_ok=True)
                (cdir / "adapter_model.safetensors").write_bytes(big_blob + f"-{step}".encode())
                (cdir / "adapter_config.json").write_text('{"r":16}', encoding="utf-8")
                (cdir / "trainer_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")
                (cdir / "empty.flag").write_bytes(b"")

            remote_base = "gdrive_rw:airi_flywheel_30tb/v4_5/lineage_rest_test"
            with mock.patch("subprocess.run", side_effect=AssertionError("VM Drive path must NEVER spawn rclone")):
                sync_directory_atomic(
                    GOOGLE_DRIVE_REST_TOKEN,
                    local_dir=ckpt1,
                    remote_target_dir=f"{remote_base}/checkpoints/sft/checkpoint-100",
                    stage="sft",
                    step=100,
                    lineage_id="lineage_rest_test",
                    settle_sec=0,
                    log_fn=lambda _m: None,
                    runner=rest_runner,
                )
                sync_directory_atomic(
                    GOOGLE_DRIVE_REST_TOKEN,
                    local_dir=ckpt2,
                    remote_target_dir=f"{remote_base}/checkpoints/sft/checkpoint-200",
                    stage="sft",
                    step=200,
                    lineage_id="lineage_rest_test",
                    settle_sec=0,
                    log_fn=lambda _m: None,
                    runner=rest_runner,
                )

                plan = discover_remote_resume_plan(GOOGLE_DRIVE_REST_TOKEN, remote_base, runner=rest_runner)
                self.assertEqual(plan["action"], "resume_sft")
                self.assertEqual(plan["sft_resume_step"], 200)

                work_restore = tmp / "work_restore"
                resumed = restore_remote_resume_plan(
                    GOOGLE_DRIVE_REST_TOKEN,
                    remote_base,
                    work_restore,
                    runner=rest_runner,
                )
                restored_dir = Path(str(resumed["sft_resume_path"]))
                self.assertEqual((restored_dir / "adapter_model.safetensors").read_bytes(), big_blob + b"-200")
                self.assertEqual((restored_dir / "empty.flag").read_bytes(), b"")
                self.assertFalse((restored_dir / "_READY.json").exists())

                th = prune_remote_old_checkpoints_async(
                    GOOGLE_DRIVE_REST_TOKEN,
                    stage_remote_dir=f"{remote_base}/checkpoints/sft",
                    expected_stage="sft",
                    keep_latest=1,
                    log_fn=lambda _m: None,
                    runner=rest_runner,
                )
                th.join(timeout=5.0)
                plan_after = discover_remote_resume_plan(GOOGLE_DRIVE_REST_TOKEN, remote_base, runner=rest_runner)
                self.assertEqual(plan_after["verified_sft_steps"], [200])
                self.assertGreaterEqual(fake_sess.refresh_calls, 1)

    def test_p0_g4_5_daemon_vm_code_has_zero_rclone_references(self) -> None:
        daemon_src = (
            Path(__file__).resolve().parent.parent / "colab" / "v4_5_autopilot_daemon.py"
        ).read_text(encoding="utf-8")
        for forbidden in ("/root/.config/rclone", "ensure_rclone", "downloads.rclone.org"):
            self.assertNotIn(forbidden, daemon_src)

    def test_eval_qwen4_atomic_tier_bucketing_conflict_and_dual_band(self) -> None:
        from colab.eval_qwen4_atomic import (
            evaluate_atomic_single_model,
            render_atomic_comparison_markdown,
            resolve_sample_eval_tier,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img = root / "frame.png"
            # Minimal valid 1x1 PNG
            import zlib, struct

            def _png_chunk(tag: bytes, data: bytes) -> bytes:
                return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

            img.write_bytes(
                b"\x89PNG\r\n\x1a\n"
                + _png_chunk(b"IHDR", struct.pack("!IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
                + _png_chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
                + _png_chunk(b"IEND", b"")
            )

            rows = [
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "<image>Move east"},
                        {"role": "assistant", "content": '{"mode":"act","action":{"op":"press_key","key":"right"},"goalStatus":"in_progress","rationale":"Move","memoryNotes":[]}', "loss": True},
                    ],
                    "images": ["frame.png"],
                    "sash_meta": {"category": "tier1_pixel", "tier": "tier2_escalated", "prompt_format_version": "v3.2"},
                },
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "<image>Dialog click"},
                        {"role": "assistant", "content": "<think>" + ("c" * 250) + '</think>{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"Confirm","memoryNotes":[]}', "loss": True},
                    ],
                    "images": ["frame.png"],
                    "sash_meta": {"category": "tier2_dom", "tier": "tier2_escalated", "prompt_format_version": "v3.2"},
                },
                {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "<image>Boss tactical analysis"},
                        {"role": "assistant", "content": "<think>" + ("t" * 1800) + '</think>{"mode":"tool_call","capability":"memory.search_narrative","input":{"query":"boss"}}', "loss": True},
                    ],
                    "images": ["frame.png"],
                    "sash_meta": {
                        "category": "strategic_depth",
                        "subkind": "strategic_depth_v1",
                        "tier": "tier2_escalated",
                        "prompt_format_version": "v3.2",
                    },
                },
            ]
            t0 = resolve_sample_eval_tier(rows[0])
            self.assertEqual(t0["tier"], "tier1_direct")
            self.assertTrue(t0["tier_conflict"])
            self.assertEqual(resolve_sample_eval_tier(rows[1])["tier2_band"], "fast_concise")
            self.assertEqual(resolve_sample_eval_tier(rows[2])["tier2_band"], "deep_tactical")

            val_jsonl = root / "val.jsonl"
            val_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

            class _ClientStub:
                def __init__(self) -> None:
                    self.reasoning_effort = "off"
                    self.calls: list[dict[str, Any]] = []

                def complete_hf(
                    self,
                    *,
                    hf_messages: Any,
                    images: Any,
                    max_tokens: int,
                    temperature: float,
                    preserve_think_tokens: bool,
                    enable_thinking: bool | None = None,
                ) -> str:
                    idx = len(self.calls)
                    self.calls.append(
                        {
                            "effort": self.reasoning_effort,
                            "enable_thinking": enable_thinking,
                            "max_tokens": max_tokens,
                        }
                    )
                    return rows[idx]["messages"][-1]["content"]

            stub = _ClientStub()
            res = evaluate_atomic_single_model(
                model_dir=root / "v4_6",
                val_jsonl=val_jsonl,
                image_root=root,
                label="v4_6_model",
                client=stub,
            )
            self.assertEqual([c["effort"] for c in stub.calls], ["off", "low", "high"])
            self.assertEqual([c["enable_thinking"] for c in stub.calls], [False, True, True])
            m = res["metrics"]
            self.assertEqual(m["tier1_count"], 1)
            self.assertEqual(m["tier1_direct_rate"], 1.0)
            self.assertEqual(m["tier2_count"], 2)
            self.assertEqual(m["tier2_fast_concise_count"], 1)
            self.assertEqual(m["tier2_fast_concise_rate"], 1.0)
            self.assertEqual(m["tier2_deep_tactical_count"], 1)
            self.assertEqual(m["tier2_deep_tactical_rate"], 1.0)
            self.assertEqual(m["tier_conflict_count"], 1)
            self.assertTrue(m["gate_passed"], m)

            md = render_atomic_comparison_markdown({"models": [res]})
            self.assertIn("Tier 2 Fast-Concise Rate", md)
            self.assertIn("Tier 2 Deep-Tactical Rate", md)

    def test_local_vlm_complete_hf_prefers_pretokenized_apply_chat_template(self) -> None:
        import contextlib
        from types import SimpleNamespace
        from PIL import Image
        from colab.annotate_with_local_vlm import LocalTransformersTeacherClient

        class _TensorStub:
            def __init__(self, shape: tuple[int, int], tail: list[int] | None = None) -> None:
                self.shape = shape
                self._tail = tail or []

            def to(self, _device: Any) -> "_TensorStub":
                return self

            def __getitem__(self, _item: Any) -> "_TensorStub":
                return self

            def tolist(self) -> list[int]:
                return list(self._tail)

        class _PretokProcessorStub:
            def __init__(self, tail_text: str) -> None:
                self.call_count = 0
                self.seen_inline_msgs: list[Any] = []
                self.tail_text = tail_text

            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                del ids, skip_special_tokens
                return self.tail_text

            def apply_chat_template(self, msgs: Any, **kw: Any) -> dict[str, Any]:
                self.seen_inline_msgs = msgs
                assert kw.get("tokenize") is True
                assert kw.get("return_dict") is True
                assert kw.get("return_tensors") == "pt"
                return {
                    "input_ids": _TensorStub((1, 10), tail=[1, 2, 3]),
                    "pixel_values": _TensorStub((1, 3)),
                }

            def __call__(self, **_kw: Any) -> dict[str, Any]:
                self.call_count += 1
                raise AssertionError("processor.__call__ should not run when pre-tokenized apply_chat_template works")

            def batch_decode(self, _ids: Any, skip_special_tokens: bool = False) -> list[str]:
                del skip_special_tokens
                return ['step reasoning</think>{"mode":"act"}']

        class _ModelStub:
            device = "cpu"

            def parameters(self) -> list[Any]:
                return []

            def generate(self, **_kw: Any) -> _TensorStub:
                return _TensorStub((1, 12))

        client = LocalTransformersTeacherClient.__new__(LocalTransformersTeacherClient)
        client.model_name = "Qwen4-35B-A3B-FP8"
        client.reasoning_effort = "low"
        client._torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
        pretok_proc = _PretokProcessorStub("<|im_start|>assistant\n<think>")
        client.processor = pretok_proc
        client.model = _ModelStub()

        img = Image.new("RGB", (8, 8))
        orig_msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "go"}]}]
        out_open = client.complete_hf(
            hf_messages=orig_msgs,
            images=[img],
            preserve_think_tokens=True,
            enable_thinking=True,
        )
        self.assertEqual(pretok_proc.call_count, 0)
        self.assertIs(pretok_proc.seen_inline_msgs[0]["content"][0]["image"], img)
        self.assertNotIn("image", orig_msgs[0]["content"][0])
        self.assertTrue(out_open.startswith("<think>step reasoning</think>"))

        # Verify fallback when return_dict=True raises TypeError
        class _LegacyProcessorStub:
            def __init__(self) -> None:
                self.legacy_called = False

            def apply_chat_template(self, msgs: Any, **kw: Any) -> str:
                del msgs
                if kw.get("return_dict"):
                    raise TypeError("unexpected keyword argument 'return_dict'")
                return "<|im_start|>assistant\n"

            def __call__(self, **_kw: Any) -> dict[str, Any]:
                self.legacy_called = True
                return {"input_ids": _TensorStub((1, 4)), "pixel_values": _TensorStub((1, 3))}

            def batch_decode(self, _ids: Any, skip_special_tokens: bool = False) -> list[str]:
                del skip_special_tokens
                return ['{"mode":"act"}']

        leg = _LegacyProcessorStub()
        client.processor = leg
        out_leg = client.complete_hf(hf_messages=orig_msgs, images=[img])
        self.assertTrue(leg.legacy_called)
        self.assertEqual(out_leg, '{"mode":"act"}')

    def test_v4_6_hotstart_commands_and_bundle_discovery(self) -> None:
        from types import SimpleNamespace
        from colab.launch_v4_6_hotstart import (
            V4_6_DEFAULT_WORK_ROOT,
            build_v4_6_daemon_command,
            build_v4_6_hotstart_relay_command,
            run_v4_6_self_test,
        )
        from colab.run_qwen4_v4_atomic import run_v4_atomic_relay

        dcmd = build_v4_6_daemon_command(lineage_id="lineage_v4_6_g4_test", wait_for_bundle=True)
        self.assertIn("--work-root", dcmd)
        self.assertIn(V4_6_DEFAULT_WORK_ROOT, dcmd)
        self.assertIn("--wait-for-bundle", dcmd)
        self.assertIn("V4.6-v3.2", dcmd)

        rcmd = build_v4_6_hotstart_relay_command()
        self.assertIn("--local-dmtp-dir", rcmd)
        self.assertIn("/content/hf_models/Qwen4-35B-A3B-dmtp", rcmd)
        self.assertIn(V4_6_DEFAULT_WORK_ROOT, rcmd)

        st = run_v4_6_self_test()
        self.assertEqual(st["status"], "V4_6_HOTSTART_SELF_TEST_OK")

        # Verify atomic_v4_6_train.jsonl and atomic_v4_6_dpo.jsonl discovery without breaking dry_run
        with tempfile.TemporaryDirectory() as td:
            work_root = Path(td) / "work"
            atomic_dir = work_root / "atomic_export"
            atomic_dir.mkdir(parents=True)
            (atomic_dir / "atomic_v4_6_train.jsonl").write_text("{}\n", encoding="utf-8")
            (atomic_dir / "atomic_v4_6_val.jsonl").write_text("{}\n", encoding="utf-8")
            (atomic_dir / "atomic_v4_6_dpo.jsonl").write_text("{}\n", encoding="utf-8")
            ns = SimpleNamespace(
                work_root=str(work_root),
                drive_root=str(work_root / "drive"),
                bundle_tar=None,
                sash_dir=None,
                sash_replay_count=0,
                general_mix_jsonl=None,
                general_replay_count=0,
                skip_web_grounding=True,
                web_grounding_count=0,
                web_grounding_val_count=0,
                base_model="Qwen/Qwen4-35B-A3B-FP8",
                local_base_dir="/content/hf_models/Qwen4-35B-A3B-FP8",
                local_dflash2_dir="/content/hf_models/Qwen4-35B-A3B-Dflash2",
                local_dmtp_dir="/content/hf_models/Qwen4-35B-A3B-dmtp",
                basalt_kit_dir="/content/basalt_kit",
                sft_resume_checkpoint=None,
                init_adapter=None,
                experts_impl="auto",
                max_init_loss=3.0,
                min_init_token_acc=0.55,
                lora_rank=32,
                lora_alpha=64,
                epochs=2.0,
                lr=2.5e-5,
                max_length=6144,
                save_steps=100,
                save_total_limit=2,
                train_reasoning_effort="low",
                skip_train=True,
                skip_sft=False,
                enable_dpo=True,
                dpo_jsonl=None,
                dpo_val_jsonl=None,
                dpo_eval_steps=25,
                dpo_save_steps=25,
                dpo_load_best_model_at_end=True,
                dpo_resume_checkpoint=None,
                dpo_merge_sft_before_dpo=True,
                reuse_sft_merged=False,
                dpo_lora_rank=16,
                dpo_lora_alpha=32,
                dpo_beta=0.1,
                dpo_rpo_alpha=0.2,
                dpo_epochs=1.0,
                dpo_lr=2.5e-6,
                max_init_dpo_abs_margin=1.5,
                min_init_dpo_loss=0.45,
                max_init_dpo_loss=1.25,
                skip_merge=True,
                skip_export=True,
                basalt_ple_q="iq4_nl",
                basalt_expert_device="cuda",
                model_name="AIRI Qwen4-35B-A3B V4.6 Atomic v3.2 NVFP4",
                skip_eval=True,
                eval_max_samples=32,
                v3_merged_dir=None,
                fail_on_eval_error=False,
                seed=42,
                dry_run=True,
            )
            res = run_v4_atomic_relay(ns)
            self.assertIn("32", res["eval_cmd"])
            self.assertIn("--local-dmtp-dir", res["export_cmd"])
            self.assertIn("atomic_v4_6_train.jsonl", " ".join(str(x) for x in res["train_cmd"]))
            self.assertIn("atomic_v4_6_val.jsonl", str(res["eval_val_jsonl"]))
            self.assertIn("atomic_v4_6_dpo.jsonl", str(res["dpo_jsonl"]))

    def test_v4_6_cross_vm_24h_preemption_checkpoint_resume_relay(self) -> None:
        import os

        from colab import v4_5_checkpoint_sync as csync
        from colab.gdrive_rest_client import GOOGLE_DRIVE_REST_TOKEN, GDriveRestClient, make_gdrive_rest_runner
        from colab.launch_v4_6_hotstart import (
            V4_6_DEFAULT_WORK_ROOT,
            build_v4_6_hotstart_relay_command,
            build_v4_6_warm_adopt_commands,
        )

        # 1) AIRI_V4_WORK_ROOT env var propagates to checkpoint sync watcher CLI defaults
        with mock.patch.dict(os.environ, {"AIRI_V4_WORK_ROOT": V4_6_DEFAULT_WORK_ROOT}):
            parsed = csync.build_parser().parse_args([])
            self.assertEqual(parsed.work_root, V4_6_DEFAULT_WORK_ROOT)

        # 2) Daemon passes explicit --work-root/--remote-dir/--lineage-id to watcher and cleans stale lineage watcher
        daemon_src = (
            Path(__file__).resolve().parent.parent / "colab" / "v4_5_autopilot_daemon.py"
        ).read_text(encoding="utf-8")
        for tok in ('"--work-root"', '"--remote-dir"', '"--lineage-id"', '"lineage_handoff"', "AIRI_V4_WORK_ROOT"):
            self.assertIn(tok, daemon_src)

        warm = build_v4_6_warm_adopt_commands(lineage_id="lineage_v4_6_drill", wait_for_bundle=False)
        self.assertIn("--session", warm["launch_v4_6_daemon_cmd"])
        self.assertIn("g4_v45", warm["launch_v4_6_daemon_cmd"])
        self.assertIn(V4_6_DEFAULT_WORK_ROOT, warm["launch_v4_6_daemon_cmd"])

        # 3) Simulate VM #1 -> 100-step Drive sync -> 24h preemption -> VM #2 discovery/restore/relay cmd
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            remote_fs: dict[str, bytes] = {}
            fake_rc = _make_fake_rclone_fs(remote_fs)
            vm1_work = tmp / "vm1_v46_work"
            vm2_work = tmp / "vm2_v46_work"
            ckpt1 = vm1_work / "checkpoints" / "atomic_v4" / "v0-test" / "checkpoint-100"
            ckpt2 = vm1_work / "checkpoints" / "atomic_v4" / "v0-test" / "checkpoint-200"
            payload_200 = b"V46-STEP200-WEIGHTS-" * 128
            for step, cdir, blob in ((100, ckpt1, b"step100"), (200, ckpt2, payload_200)):
                cdir.mkdir(parents=True, exist_ok=True)
                (cdir / "adapter_model.safetensors").write_bytes(blob)
                (cdir / "adapter_config.json").write_text('{"r":32}', encoding="utf-8")
                (cdir / "trainer_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")

            remote_base = "gdrive_rw:airi_flywheel_30tb/v4_6/lineage_v4_6_drill"
            sync_directory_atomic(
                "rclone",
                local_dir=ckpt1,
                remote_target_dir=f"{remote_base}/checkpoints/sft/checkpoint-100",
                stage="sft",
                step=100,
                lineage_id="lineage_v4_6_drill",
                settle_sec=0,
                log_fn=lambda _m: None,
                runner=fake_rc,
            )
            sync_directory_atomic(
                "rclone",
                local_dir=ckpt2,
                remote_target_dir=f"{remote_base}/checkpoints/sft/checkpoint-200",
                stage="sft",
                step=200,
                lineage_id="lineage_v4_6_drill",
                settle_sec=0,
                log_fn=lambda _m: None,
                runner=fake_rc,
            )

            # Simulate 24h VM #1 loss -> fresh VM #2 restores into vm2_work
            plan = csync.restore_remote_resume_plan("rclone", remote_base, vm2_work, runner=fake_rc)
            self.assertEqual(plan["action"], "resume_sft")
            self.assertEqual(plan["sft_resume_step"], 200)
            restored_ckpt = Path(str(plan["sft_resume_path"]))
            self.assertEqual((restored_ckpt / "adapter_model.safetensors").read_bytes(), payload_200)
            self.assertFalse((restored_ckpt / "_READY.json").exists())

            resume_cmd = build_v4_6_hotstart_relay_command(
                work_root=V4_6_DEFAULT_WORK_ROOT,
                resume_plan=plan,
            )
            self.assertIn("--sft-resume-checkpoint", resume_cmd)
            self.assertIn(str(restored_ckpt), resume_cmd)
            self.assertIn("--work-root", resume_cmd)
            self.assertIn(V4_6_DEFAULT_WORK_ROOT, resume_cmd)
            self.assertIn("--local-dmtp-dir", resume_cmd)

    def test_p1_01_02_08_lineage_isolation_heartbeat_nonce_and_bundle_binding(self) -> None:
        from colab.launch_v4_6_hotstart import build_v4_6_daemon_command
        from colab.v4_5_autopilot_daemon import (
            AutopilotRunner,
            build_parser as build_daemon_parser,
            is_matching_run_heartbeat,
        )
        from colab.v4_5_checkpoint_sync import verify_or_bind_remote_lineage_bundle

        # P1-08: Default V4.6 daemon CLI must generate unique timestamped lineage ID
        dcmd = build_v4_6_daemon_command(lineage_id=None)
        gen_lineage = dcmd[dcmd.index("--lineage-id") + 1]
        self.assertTrue(gen_lineage.startswith("lineage_v4_6_g4_"))
        self.assertNotEqual(gen_lineage, "lineage_v4_6_g4")

        # P1-08: Remote Drive lineage-bundle SHA-256 binding rejects collision
        remote_fs: dict[str, bytes] = {}
        fake_rc = _make_fake_rclone_fs(remote_fs)
        remote_base = "gdrive_rw:airi_flywheel_30tb/v4_6/lineage_bind_test"
        meta1 = verify_or_bind_remote_lineage_bundle(
            "rclone",
            remote_base,
            lineage_id="lineage_bind_test",
            bundle_name="atomic_v4_6_bundle.tar",
            bundle_sha256="a" * 64,
            bundle_bytes=1234,
            work_root="/content/train_work_qwen4_v4_6",
            runner=fake_rc,
        )
        self.assertEqual(meta1["bundle_sha256"], "a" * 64)
        # Resuming with identical SHA-256 succeeds
        meta2 = verify_or_bind_remote_lineage_bundle(
            "rclone",
            remote_base,
            lineage_id="lineage_bind_test",
            bundle_name="atomic_v4_6_bundle.tar",
            bundle_sha256="a" * 64,
            bundle_bytes=1234,
            work_root="/content/train_work_qwen4_v4_6",
            runner=fake_rc,
        )
        self.assertEqual(meta2["bundle_sha256"], "a" * 64)
        # Reusing same lineage with a different bundle SHA-256 raises RuntimeError
        with self.assertRaises(RuntimeError):
            verify_or_bind_remote_lineage_bundle(
                "rclone",
                remote_base,
                lineage_id="lineage_bind_test",
                bundle_name="atomic_v4_6_bundle_v2.tar",
                bundle_sha256="b" * 64,
                bundle_bytes=1234,
                work_root="/content/train_work_qwen4_v4_6",
                runner=fake_rc,
            )

        # P1-02: Heartbeat matcher rejects mismatched work_root, lineage_id, or run_nonce
        self.assertFalse(
            is_matching_run_heartbeat(
                {"work_root": "/content/train_work_qwen4_v4_5", "lineage_id": "l1", "run_nonce": "n1"},
                work_root="/content/train_work_qwen4_v4_6",
                lineage_id="l1",
                run_nonce="n1",
            )
        )
        self.assertFalse(
            is_matching_run_heartbeat(
                {"work_root": "/content/train_work_qwen4_v4_6", "lineage_id": "l1", "run_nonce": "old"},
                work_root="/content/train_work_qwen4_v4_6",
                lineage_id="l1",
                run_nonce="new",
            )
        )
        self.assertTrue(
            is_matching_run_heartbeat(
                {"work_root": "/content/train_work_qwen4_v4_6", "lineage_id": "l1", "run_nonce": "new"},
                work_root="/content/train_work_qwen4_v4_6",
                lineage_id="l1",
                run_nonce="new",
            )
        )

        # P1-01 & P1-02: Runner uses lineage-isolated watcher paths and re-grabs if VM lost while holding incomplete run
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            args = build_daemon_parser().parse_args(
                ["--state-tag", "p1_02", "--lineage-id", "lineage_p1_02", "--max-preemptions", "2", "--preempt-cooldown-sec", "1"]
            )
            r = AutopilotRunner(args)
            self.assertIn("lineage_p1_02", r.vm_sync_pid)
            self.assertIn("lineage_p1_02", r.vm_sync_state)
            self.assertIn("lineage_p1_02", r.vm_run_rc)
            r.pid_file = tmp / "p1_02.pid"
            r.state_file = tmp / "p1_02_state.json"
            r.log_file = tmp / "p1_02.log"
            r.stop_file = tmp / "p1_02.stop"
            r.latest_ptr = tmp / "LATEST_p1_02.json"
            r.export_dir = tmp / "export_p1_02"

            grab_calls = 0

            def _grab() -> int:
                nonlocal grab_calls
                grab_calls += 1
                return 0

            def _monitor() -> bool:
                return grab_calls >= 2

            def _hold() -> None:
                if grab_calls == 1:
                    r.vm_lost_event.set()

            with (
                mock.patch("colab.v4_5_autopilot_daemon.EXPORTS_BASE", tmp),
                mock.patch("colab.v4_5_autopilot_daemon.run_preflight_checks", return_value={"ok": True}),
                mock.patch.object(r, "phase_grab_gpu", side_effect=_grab),
                mock.patch.object(r, "_keepalive_loop", return_value=None),
                mock.patch.object(r, "_wait_for_first_hb"),
                mock.patch.object(r, "_launch_gpu_warmer_on_vm"),
                mock.patch.object(r, "_stop_gpu_warmer_on_vm"),
                mock.patch.object(r, "_launch_parallel_bundle_pull_on_vm"),
                mock.patch.object(r, "_launch_pip_on_vm"),
                mock.patch.object(r, "_push_code_and_tools_to_vm"),
                mock.patch.object(r, "_wait_for_pip"),
                mock.patch.object(r, "_run_hf_prestage"),
                mock.patch.object(r, "_stage_bundle_and_restore_checkpoints", return_value={"action": "fresh_start"}),
                mock.patch.object(r, "phase_launch_v4"),
                mock.patch.object(r, "phase_monitor_and_auto_pull", side_effect=_monitor),
                mock.patch.object(r, "phase_hold_alive", side_effect=_hold),
                mock.patch.object(r, "_cleanup_stale_session_store"),
                mock.patch.object(r, "_try_pull_completed_from_gdrive", return_value=False),
                mock.patch("colab.v4_5_autopilot_daemon.time.sleep", return_value=None),
            ):
                rc = r.run()

            self.assertEqual(rc, 0)
            self.assertEqual(grab_calls, 2)
            self.assertEqual(r.state["preemption_count"], 1)

    def test_p1_03_07_version_locked_datasets_and_lineage_drive_isolation(self) -> None:
        from colab.run_qwen4_v4_atomic import (
            _sanitize_lineage_token,
            _unpack_bundle_tar,
            resolve_atomic_dataset_files,
            resolve_effective_drive_root,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # P1-03: explicit drive root and fallback local stage isolate under hashed lineage_id token
            iso_explicit = resolve_effective_drive_root(str(root / "drive"), lineage_id="lineage_v4_6_iso")
            self.assertEqual(iso_explicit, root / "drive" / _sanitize_lineage_token("lineage_v4_6_iso"))
            self.assertTrue(iso_explicit.name.startswith("lineage_v4_6_iso_"))
            # No lineage keeps exact legacy path compatibility
            legacy_explicit = resolve_effective_drive_root(str(root / "drive"), lineage_id=None)
            self.assertEqual(legacy_explicit, root / "drive")

            # P1-07: unpack removes stale atomic_v4*.jsonl and version lock refuses SFT/DPO mismatch
            atomic_dir = root / "atomic_dir"
            atomic_dir.mkdir()
            (atomic_dir / "atomic_v4_train.jsonl").write_text('{"stale":true}\n', encoding="utf-8")
            (atomic_dir / "atomic_v4_6_train.jsonl").write_text('{"v46":true}\n', encoding="utf-8")
            (atomic_dir / "atomic_v4_6_val.jsonl").write_text('{"v46val":true}\n', encoding="utf-8")
            (atomic_dir / "atomic_v4_5_dpo.jsonl").write_text('{"old_dpo":true}\n', encoding="utf-8")
            with self.assertRaises(RuntimeError):
                resolve_atomic_dataset_files(atomic_dir, enable_dpo=True)

            (atomic_dir / "atomic_v4_6_dpo.jsonl").write_text('{"v46dpo":true}\n', encoding="utf-8")
            ds = resolve_atomic_dataset_files(atomic_dir, enable_dpo=True)
            self.assertEqual(ds["dataset_version"], "v4_6")
            self.assertEqual(ds["train_jsonl"].name, "atomic_v4_6_train.jsonl")
            self.assertEqual(ds["val_jsonl"].name, "atomic_v4_6_val.jsonl")
            self.assertEqual(ds["dpo_jsonl"].name, "atomic_v4_6_dpo.jsonl")

            # Verify _unpack_bundle_tar strips stale atomic_v4*.jsonl first
            tar_src = root / "new_bundle_src"
            tar_src.mkdir()
            (tar_src / "atomic_v4_6_train.jsonl").write_text("{}\n", encoding="utf-8")
            bundle_p = root / "b.tar"
            with tarfile.open(bundle_p, "w") as tf:
                tf.add(tar_src / "atomic_v4_6_train.jsonl", arcname="atomic_v4_6_train.jsonl")
            _unpack_bundle_tar(bundle_p, atomic_dir)
            self.assertFalse((atomic_dir / "atomic_v4_train.jsonl").exists())
            self.assertFalse((atomic_dir / "atomic_v4_5_dpo.jsonl").exists())
            self.assertTrue((atomic_dir / "atomic_v4_6_train.jsonl").is_file())

    def test_p1_04_05_p2_03_multimodal_1to1_alignment_and_strict_thinking_control(self) -> None:
        import contextlib
        import io
        from types import SimpleNamespace
        from PIL import Image
        from colab.annotate_with_local_vlm import (
            LocalTransformersTeacherClient,
            _prompt_ends_with_open_think,
            normalize_hf_multimodal_messages_and_images,
            openai_messages_to_hf_multimodal,
        )

        img1 = Image.new("RGB", (6, 6), color=(10, 20, 30))
        img2 = Image.new("RGB", (6, 6), color=(40, 50, 60))

        # P1-04: string "<image>step" + 1 PIL image converts and attaches 1:1
        in_msgs, leg_msgs, all_imgs, cnt = normalize_hf_multimodal_messages_and_images(
            [{"role": "user", "content": "<image>step"}],
            [img1],
        )
        self.assertEqual(cnt, 1)
        self.assertEqual(len(all_imgs), 1)
        self.assertIs(in_msgs[0]["content"][0]["image"], img1)
        self.assertNotIn("image", leg_msgs[0]["content"][0])

        # P1-04: mismatch raises ValueError (too few or too many images)
        with self.assertRaises(ValueError):
            normalize_hf_multimodal_messages_and_images(
                [{"role": "user", "content": "<image>a<image>b"}],
                [img1],
            )
        with self.assertRaises(ValueError):
            normalize_hf_multimodal_messages_and_images(
                [{"role": "user", "content": "<image>a"}],
                [img1, img2],
            )

        # P1-04: mixed inline image(A) + image_url(B) preserves exact order via openai_messages_to_hf_multimodal
        b_buf = io.BytesIO()
        img2.save(b_buf, format="PNG")
        import base64

        b64_url = "data:image/png;base64," + base64.b64encode(b_buf.getvalue()).decode("ascii")
        hf_m, oai_imgs = openai_messages_to_hf_multimodal(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img1},
                        {"type": "image_url", "image_url": {"url": b64_url}},
                    ],
                }
            ]
        )
        self.assertEqual(len(oai_imgs), 2)
        self.assertEqual(oai_imgs[0].getpixel((0, 0)), (10, 20, 30))
        self.assertEqual(oai_imgs[1].getpixel((0, 0)), (40, 50, 60))
        self.assertEqual(len(hf_m[0]["content"]), 2)

        # P2-03: _prompt_ends_with_open_think supports nested lists and 16-token tails
        class _TokTail:
            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                del skip_special_tokens
                self.seen_len = len(ids)
                return "<|im_start|>assistant\n<think>"

        tok = _TokTail()
        self.assertTrue(_prompt_ends_with_open_think([list(range(20))], tok))
        self.assertEqual(tok.seen_len, 16)

        # P1-05: explicit enable_thinking=False MUST NOT downgrade to {} on ValueError
        class _TensorStub:
            def __init__(self, shape: tuple[int, int]) -> None:
                self.shape = shape

            def to(self, _d: Any) -> "_TensorStub":
                return self

        class _StrictRejectProc:
            def __init__(self) -> None:
                self.seen: list[dict[str, Any]] = []

            def apply_chat_template(self, _msgs: Any, **kw: Any) -> Any:
                self.seen.append(dict(kw))
                if kw.get("enable_thinking") is False or kw.get("reasoning_effort") == "off":
                    raise ValueError("rejected explicit off")
                return "<default-think-on-prompt>"

            def __call__(self, **_kw: Any) -> dict[str, Any]:
                return {"input_ids": _TensorStub((1, 2))}

            def batch_decode(self, _ids: Any, skip_special_tokens: bool = False) -> list[str]:
                del skip_special_tokens
                return ["{}"]

        class _ModelStub:
            device = "cpu"

            def parameters(self) -> list[Any]:
                return []

            def generate(self, **_kw: Any) -> _TensorStub:
                return _TensorStub((1, 4))

        client = LocalTransformersTeacherClient.__new__(LocalTransformersTeacherClient)
        client.model_name = "Qwen4-35B-A3B-FP8"
        client.reasoning_effort = "off"
        client._torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
        strict_proc = _StrictRejectProc()
        client.processor = strict_proc
        client.model = _ModelStub()

        with self.assertRaises(RuntimeError):
            client.complete_hf(
                hf_messages=[{"role": "user", "content": "hi"}],
                images=[],
                enable_thinking=False,
            )
        # Ensure empty-kwarg fallback `{}` was never attempted!
        for kw in strict_proc.seen:
            self.assertTrue("reasoning_effort" in kw or "enable_thinking" in kw, kw)

    def test_p1_06_p2_01_02_04_eval_dual_band_gates_symmetric_tier_and_empty_none(self) -> None:
        from colab.eval_qwen4_atomic import (
            aggregate_atomic_metrics,
            render_atomic_comparison_markdown,
            resolve_sample_eval_tier,
            score_atomic_val_prediction,
        )

        # P2-01: Symmetric category prefix authority
        sym_t2 = resolve_sample_eval_tier({"sash_meta": {"category": "tier2_dom", "tier": "tier1_direct"}})
        self.assertEqual(sym_t2["tier"], "tier2_escalated")
        self.assertTrue(sym_t2["tier_conflict"])
        sym_t1 = resolve_sample_eval_tier({"sash_meta": {"category": "tier1_pixel", "tier": "tier2_escalated"}})
        self.assertEqual(sym_t1["tier"], "tier1_direct")
        self.assertTrue(sym_t1["tier_conflict"])

        # P1-06: Fast-Concise 0/1 + Deep-Tactical 4/4 (merged 80%) must FAIL gate!
        fast_bad = score_atomic_val_prediction(
            {"messages": [{"role": "user", "content": "<image>dom"}], "sash_meta": {"category": "tier2_dom", "tier": "tier2_escalated", "prompt_format_version": "v3.2"}},
            '<think></think>{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"skip","memoryNotes":[]}',
        )
        deep_good = score_atomic_val_prediction(
            {"messages": [{"role": "user", "content": "<image>boss"}], "sash_meta": {"category": "strategic_depth", "subkind": "strategic_depth_v1", "tier": "tier2_escalated", "prompt_format_version": "v3.2"}},
            "<think>" + ("t" * 1600) + '</think>{"mode":"tool_call","capability":"memory.search_narrative","input":{"query":"boss"}}',
        )
        agg = aggregate_atomic_metrics(
            [{"score": fast_bad}] + [{"score": deep_good} for _ in range(4)]
        )
        self.assertEqual(agg["tier2_concise_think_rate"], 0.8)
        self.assertEqual(agg["tier2_fast_concise_rate"], 0.0)
        self.assertEqual(agg["tier2_deep_tactical_rate"], 1.0)
        self.assertFalse(agg["gate_passed"])

        # P2-02: Empty Tier-1 bucket returns None and renders "N/A"
        self.assertIsNone(agg["tier1_direct_rate"])
        md = render_atomic_comparison_markdown({"models": [{"label": "v4_6", "metrics": agg}]})
        self.assertIn("| Tier 1 Direct (0-think) Rate | N/A |", md)

    def test_p1_01_watcher_pid_state_binding_and_stale_cleanup(self) -> None:
        import os
        from colab.v4_5_checkpoint_sync import run_sync_watcher

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            work_root = tmp / "work"
            work_root.mkdir(parents=True)
            state_f = tmp / "watcher_state.json"
            stop_f = tmp / "watcher.stop"
            run_log = tmp / "run.log"
            # Pre-seed stale watcher state with matching lineage but different PID
            state_f.write_text(
                json.dumps(
                    {
                        "pid": 999999,
                        "lineage_id": "lin_pid_test",
                        "work_root": str(work_root),
                        "remote_dir": "gdrive_rw:airi_flywheel_30tb/v4_6/lin_pid_test",
                    }
                ),
                encoding="utf-8",
            )
            stop_f.write_text("stop_after_init", encoding="utf-8")
            fake_rc = _make_fake_rclone_fs({})
            with mock.patch("colab.v4_5_checkpoint_sync.resolve_vm_drive_backend", return_value=("rclone", fake_rc)):
                rc = run_sync_watcher(
                    work_root=work_root,
                    remote_dir="gdrive_rw:airi_flywheel_30tb/v4_6/lin_pid_test",
                    lineage_id="lin_pid_test",
                    run_log=run_log,
                    state_file=state_f,
                    stop_file=stop_f,
                )
            self.assertEqual(rc, 0)
            saved = json.loads(state_f.read_text(encoding="utf-8"))
            self.assertEqual(saved["pid"], os.getpid())
            self.assertEqual(saved["lineage_id"], "lin_pid_test")

    def test_p1_02_strict_heartbeat_work_root_guard_and_incomplete_preemption_regrab(self) -> None:
        from colab.run_qwen4_v4_atomic import _guard_work_root_lineage, build_parser, run_v4_atomic_relay
        from colab.v4_5_autopilot_daemon import (
            AutopilotRunner,
            build_parser as build_daemon_parser,
            is_matching_run_heartbeat,
        )

        # Missing/empty work_root, lineage_id, or run_nonce must be rejected
        for bad_hb in (
            {"lineage_id": "l1", "run_nonce": "n1"},
            {"work_root": "", "lineage_id": "l1", "run_nonce": "n1"},
            {"work_root": "/w", "run_nonce": "n1"},
            {"work_root": "/w", "lineage_id": "", "run_nonce": "n1"},
            {"work_root": "/w", "lineage_id": "l1"},
            {"work_root": "/w", "lineage_id": "l1", "run_nonce": ""},
        ):
            self.assertFalse(
                is_matching_run_heartbeat(bad_hb, work_root="/w", lineage_id="l1", run_nonce="n1"),
                bad_hb,
            )

        # Policy: basalt_verified=True alone still allows regrab when run_completed=False
        self.assertTrue(
            should_auto_regrab_after_preemption(
                preemption_count=1,
                max_preemptions=5,
                stop_requested=False,
                basalt_verified=True,
                remote_completed=False,
                run_completed=False,
            )
        )
        self.assertFalse(
            should_auto_regrab_after_preemption(
                preemption_count=1,
                max_preemptions=5,
                stop_requested=False,
                basalt_verified=True,
                remote_completed=False,
                run_completed=True,
            )
        )

        # Runner re-grabs when basalt was already verified but eval/adapter remain incomplete on VM loss
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            args = build_daemon_parser().parse_args(
                ["--state-tag", "p1_02_inc", "--lineage-id", "lin_inc", "--max-preemptions", "2", "--preempt-cooldown-sec", "1"]
            )
            r = AutopilotRunner(args)
            r.pid_file = tmp / "p.pid"
            r.state_file = tmp / "s.json"
            r.log_file = tmp / "l.log"
            r.stop_file = tmp / "stop"
            r.latest_ptr = tmp / "latest.json"
            r.export_dir = tmp / "export"
            grab_calls = 0

            def _grab() -> int:
                nonlocal grab_calls
                grab_calls += 1
                return 0

            def _monitor() -> bool:
                if grab_calls == 1:
                    r.state["pulled"]["basalt_verified"] = True
                    r.state["pulled"]["adapter_verified"] = True
                    r.state["pulled"]["eval_pulled"] = False
                    r.vm_lost_event.set()
                    return False
                # Run 2 MUST start with clean reset pulled flags (no stale Run 1 basalt/adapter reused!)
                self.assertFalse(r.state["pulled"]["basalt_verified"])
                self.assertFalse(r.state["pulled"]["adapter_verified"])
                r.state["pulled"]["basalt_verified"] = True
                r.state["pulled"]["adapter_verified"] = True
                r.state["pulled"]["eval_pulled"] = True
                return True

            with (
                mock.patch("colab.v4_5_autopilot_daemon.EXPORTS_BASE", tmp),
                mock.patch("colab.v4_5_autopilot_daemon.run_preflight_checks", return_value={"ok": True}),
                mock.patch.object(r, "phase_grab_gpu", side_effect=_grab),
                mock.patch.object(r, "_keepalive_loop", return_value=None),
                mock.patch.object(r, "_wait_for_first_hb"),
                mock.patch.object(r, "_launch_gpu_warmer_on_vm"),
                mock.patch.object(r, "_stop_gpu_warmer_on_vm"),
                mock.patch.object(r, "_launch_parallel_bundle_pull_on_vm"),
                mock.patch.object(r, "_launch_pip_on_vm"),
                mock.patch.object(r, "_push_code_and_tools_to_vm"),
                mock.patch.object(r, "_wait_for_pip"),
                mock.patch.object(r, "_run_hf_prestage"),
                mock.patch.object(r, "_stage_bundle_and_restore_checkpoints", return_value={"action": "fresh_start"}),
                mock.patch.object(r, "phase_launch_v4"),
                mock.patch.object(r, "phase_monitor_and_auto_pull", side_effect=_monitor),
                mock.patch.object(r, "phase_hold_alive"),
                mock.patch.object(r, "_cleanup_stale_session_store"),
                mock.patch.object(r, "_try_pull_completed_from_gdrive", return_value=False),
                mock.patch("colab.v4_5_autopilot_daemon.time.sleep", return_value=None),
            ):
                rc = r.run()
            self.assertEqual(rc, 0)
            self.assertEqual(grab_calls, 2)

            # Work root lineage guard clears stale checkpoints/sentinels when switching lineage
            work = tmp / "shared_work"
            old_ckpt = work / "checkpoints" / "atomic_v4" / "checkpoint-100"
            old_ckpt.mkdir(parents=True)
            (old_ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
            (work / "ready_basalt.json").write_text('{"status":"ready"}', encoding="utf-8")
            (work / ".lineage_owner.json").write_text(json.dumps({"lineage_id": "lin_old"}), encoding="utf-8")

            with self.assertRaises(RuntimeError):
                _guard_work_root_lineage(
                    work,
                    "lin_new",
                    dry_run=False,
                    explicit_resume_paths=[old_ckpt],
                )
            _guard_work_root_lineage(work, "lin_new", dry_run=False, explicit_resume_paths=[])
            self.assertFalse(old_ckpt.exists())
            self.assertFalse((work / "ready_basalt.json").exists())
            self.assertEqual(json.loads((work / ".lineage_owner.json").read_text(encoding="utf-8"))["lineage_id"], "lin_new")

            # Same lineage preserves checkpoints on resume
            resume_ckpt = work / "checkpoints" / "atomic_v4" / "checkpoint-50"
            resume_ckpt.mkdir(parents=True)
            (resume_ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
            _guard_work_root_lineage(work, "lin_new", dry_run=False, explicit_resume_paths=[])
            self.assertTrue(resume_ckpt.is_dir())

    def test_p1_03_08_lineage_hash_suffix_microsecond_id_and_fail_closed_meta(self) -> None:
        from colab.run_qwen4_v4_atomic import _sanitize_lineage_token, resolve_effective_drive_root
        from colab.v4_5_autopilot_daemon import resolve_lineage_id, sanitize_lineage_slug
        from colab.v4_5_checkpoint_sync import verify_or_bind_remote_lineage_bundle

        # P1-03: run1 vs _run1 must never collapse
        self.assertNotEqual(_sanitize_lineage_token("run1"), _sanitize_lineage_token("_run1"))
        self.assertNotEqual(sanitize_lineage_slug("run1"), sanitize_lineage_slug("_run1"))
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "drive"
            d1 = resolve_effective_drive_root(str(base), lineage_id="run1")
            d2 = resolve_effective_drive_root(str(base), lineage_id="_run1")
            self.assertNotEqual(d1, d2)

        # P1-08: Rapid consecutive default lineage generation stays unique
        ids = {resolve_lineage_id(None, "v4_6_g4") for _ in range(10)}
        self.assertEqual(len(ids), 10)

        # P1-08: Fail closed on transport errors / corrupt JSON / empty response
        base_remote = "gdrive_rw:airi_flywheel_30tb/v4_6/lin_fail_closed"
        meta_path = f"{base_remote}/_LINEAGE_META.json"

        def _err_runner(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
            if cmd[1] == "cat":
                return subprocess.CompletedProcess(cmd, 1, "", "HTTP 503 Service Unavailable timeout")
            raise AssertionError(f"Unexpected mutating rclone op on read failure: {cmd}")

        with self.assertRaises(RuntimeError):
            verify_or_bind_remote_lineage_bundle(
                "rclone",
                base_remote,
                lineage_id="lin_fail_closed",
                bundle_name="b.tar",
                bundle_sha256="a" * 64,
                bundle_bytes=100,
                work_root="/w",
                runner=_err_runner,
            )

        for bad_stdout in ("", "{corrupt-json", json.dumps(["not-a-dict"]), json.dumps({"lineage_id": "lin_fail_closed"})):
            def _corrupt_runner(cmd: list[str], _out: str = bad_stdout, **_kw: Any) -> subprocess.CompletedProcess[str]:
                if cmd[1] == "cat" and cmd[2] == meta_path:
                    return subprocess.CompletedProcess(cmd, 0, _out, "")
                raise AssertionError(f"Unexpected mutating rclone op on corrupt metadata: {cmd}")

            with self.assertRaises(RuntimeError):
                verify_or_bind_remote_lineage_bundle(
                    "rclone",
                    base_remote,
                    lineage_id="lin_fail_closed",
                    bundle_name="b.tar",
                    bundle_sha256="a" * 64,
                    bundle_bytes=100,
                    work_root="/w",
                    runner=_corrupt_runner,
                )

    def test_p1_04_pretokenized_requires_nonempty_pixel_values(self) -> None:
        import contextlib
        from types import SimpleNamespace
        from PIL import Image
        from colab.annotate_with_local_vlm import LocalTransformersTeacherClient

        class _TensorStub:
            def __init__(self, shape: tuple[int, ...]) -> None:
                self.shape = shape

            def numel(self) -> int:
                prod = 1
                for d in self.shape:
                    prod *= int(d)
                return prod

            def to(self, _d: Any) -> "_TensorStub":
                return self

        class _BadVisionProc:
            def __init__(self, payload: dict[str, Any]) -> None:
                self.payload = payload

            def apply_chat_template(self, _msgs: Any, **kw: Any) -> Any:
                if kw.get("tokenize"):
                    return dict(self.payload)
                raise ValueError("legacy disabled")

            def batch_decode(self, _ids: Any, skip_special_tokens: bool = False) -> list[str]:
                del skip_special_tokens
                return ["{}"]

        class _ModelStub:
            device = "cpu"

            def parameters(self) -> list[Any]:
                return []

            def generate(self, **_kw: Any) -> _TensorStub:
                return _TensorStub((1, 4))

        img = Image.new("RGB", (4, 4), color=(1, 2, 3))
        for bad_payload in (
            {"input_ids": _TensorStub((1, 2)), "image_grid_thw": _TensorStub((1, 3))},
            {"input_ids": _TensorStub((1, 2)), "pixel_values": None},
            {"input_ids": _TensorStub((1, 2)), "pixel_values": _TensorStub((0, 3))},
        ):
            client = LocalTransformersTeacherClient.__new__(LocalTransformersTeacherClient)
            client.model_name = "Qwen4-35B-A3B-FP8"
            client.reasoning_effort = "off"
            client._torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
            client.processor = _BadVisionProc(bad_payload)
            client.model = _ModelStub()
            with self.assertRaises(RuntimeError):
                client.complete_hf(
                    hf_messages=[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "go"}]}],
                    images=[img],
                    enable_thinking=False,
                )

    def test_p1_07_explicit_and_generic_dpo_version_locking(self) -> None:
        from colab.run_qwen4_v4_atomic import resolve_atomic_dataset_files

        with tempfile.TemporaryDirectory() as td:
            adir = Path(td)
            (adir / "atomic_v4_6_train.jsonl").write_text("{}\n", encoding="utf-8")
            (adir / "atomic_v4_6_val.jsonl").write_text("{}\n", encoding="utf-8")
            (adir / "atomic_v4_6_dpo.jsonl").write_text("{}\n", encoding="utf-8")
            (adir / "atomic_v4_5_dpo.jsonl").write_text("{}\n", encoding="utf-8")
            (adir / "atomic_v4_2_dpo_val.jsonl").write_text("{}\n", encoding="utf-8")

            # Explicit DPO path from V4.5 must fail against V4.6 SFT
            with self.assertRaises(RuntimeError):
                resolve_atomic_dataset_files(adir, explicit_dpo=str(adir / "atomic_v4_5_dpo.jsonl"), enable_dpo=True)

            # Auto-matched V4.6 DPO with only mismatched V4.2 dpo_val must fail
            with self.assertRaises(RuntimeError):
                resolve_atomic_dataset_files(adir, enable_dpo=True)

            # Explicit mismatched dpo_val must fail
            with self.assertRaises(RuntimeError):
                resolve_atomic_dataset_files(
                    adir,
                    explicit_dpo=str(adir / "atomic_v4_6_dpo.jsonl"),
                    explicit_dpo_val=str(adir / "atomic_v4_2_dpo_val.jsonl"),
                    enable_dpo=True,
                )

            (adir / "atomic_v4_6_dpo_val.jsonl").write_text("{}\n", encoding="utf-8")
            ok_ds = resolve_atomic_dataset_files(adir, enable_dpo=True)
            self.assertEqual(ok_ds["dpo_val_jsonl"].name, "atomic_v4_6_dpo_val.jsonl")

            # Generic branch strictly rejects versioned DPO and versioned val, allowing only atomic_v4_{train,val,dpo,dpo_val}.jsonl
            gen = Path(td) / "gen"
            gen.mkdir()
            (gen / "atomic_v4_train.jsonl").write_text("{}\n", encoding="utf-8")
            (gen / "atomic_v4_val.jsonl").write_text("{}\n", encoding="utf-8")
            (gen / "atomic_v4_5_dpo.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                resolve_atomic_dataset_files(gen, enable_dpo=True)
            with self.assertRaises(RuntimeError):
                resolve_atomic_dataset_files(gen, explicit_dpo=str(gen / "atomic_v4_5_dpo.jsonl"), enable_dpo=True)
            (gen / "atomic_v4_5_dpo.jsonl").unlink()
            (gen / "atomic_v4_dpo.jsonl").write_text("{}\n", encoding="utf-8")
            (gen / "atomic_v4_2_dpo_val.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                resolve_atomic_dataset_files(gen, enable_dpo=True)
            (gen / "atomic_v4_2_dpo_val.jsonl").unlink()
            (gen / "atomic_v4_dpo_val.jsonl").write_text("{}\n", encoding="utf-8")
            gen_ok = resolve_atomic_dataset_files(gen, enable_dpo=True)
            self.assertEqual(gen_ok["dpo_jsonl"].name, "atomic_v4_dpo.jsonl")
            self.assertEqual(gen_ok["dpo_val_jsonl"].name, "atomic_v4_dpo_val.jsonl")

            # Versioned v4_6 SFT must refuse generic atomic_v4_val.jsonl fallback
            v46_no_val = Path(td) / "v46_no_val"
            v46_no_val.mkdir()
            (v46_no_val / "atomic_v4_6_train.jsonl").write_text("{}\n", encoding="utf-8")
            (v46_no_val / "atomic_v4_val.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                resolve_atomic_dataset_files(v46_no_val, enable_dpo=False)

    def test_p2_04_drive_recovery_backfills_eval_gate_status(self) -> None:
        from colab.v4_5_autopilot_daemon import AutopilotRunner, build_parser as build_daemon_parser
        from colab.v4_5_checkpoint_sync import pull_completed_artifacts_from_gdrive

        for expected_pass, expected_status in ((False, "FAILED_QUALITY_GATE"), (True, "PASSED")):
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                remote_dir = "gdrive_rw:airi_flywheel_30tb/v4_6/lin_p204"
                basalt_bytes = b"BASALT-P204" * 64
                basalt_sha = hashlib.sha256(basalt_bytes).hexdigest()
                atar_bytes = b"ADAPTER-P204" * 32
                atar_sha = hashlib.sha256(atar_bytes).hexdigest()
                bundle_sha = hashlib.sha256(b"bundle-p204").hexdigest()
                remote_fs: dict[str, bytes] = {
                    f"{remote_dir}/_LINEAGE_META.json": json.dumps(
                        {"lineage_id": "lin_p204", "bundle_sha256": bundle_sha}
                    ).encode("utf-8"),
                    f"{remote_dir}/stage2_dpo/v4_adapter_final.tar": atar_bytes,
                    f"{remote_dir}/stage2_dpo/ready_adapter.json": json.dumps(
                        {
                            "status": "ready",
                            "adapter_tar": "/content/w/v4_adapter_final.tar",
                            "adapter_tar_bytes": len(atar_bytes),
                            "adapter_tar_sha256": atar_sha,
                        }
                    ).encode("utf-8"),
                    f"{remote_dir}/basalt/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt": basalt_bytes,
                    f"{remote_dir}/basalt/ready_basalt.json": json.dumps(
                        {
                            "status": "ready",
                            "out_basalt": "/content/w/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt",
                            "bytes": len(basalt_bytes),
                            "sha256": basalt_sha,
                        }
                    ).encode("utf-8"),
                    f"{remote_dir}/eval/ready_eval.json": json.dumps(
                        {"status": "passed" if expected_pass else "failed_gate", "eval_gate_passed": expected_pass}
                    ).encode("utf-8"),
                    f"{remote_dir}/eval/qwen4_v4_atomic_eval.json": json.dumps(
                        {"gate_passed": expected_pass}
                    ).encode("utf-8"),
                }
                fake_rc = _make_fake_rclone_fs(remote_fs)
                exp_dir = tmp / "export"
                pulled = pull_completed_artifacts_from_gdrive(
                    "rclone",
                    remote_dir,
                    exp_dir,
                    expected_bundle_sha256=bundle_sha,
                    expected_lineage_id="lin_p204",
                    runner=fake_rc,
                )
                self.assertEqual(pulled["eval_gate_passed"], expected_pass)
                self.assertEqual(pulled["quality_gate_status"], expected_status)

                args = build_daemon_parser().parse_args(["--state-tag", "p204", "--lineage-id", "lin_p204"])
                r = AutopilotRunner(args)
                r.export_dir = exp_dir
                r.state_file = tmp / "state.json"
                r.latest_ptr = tmp / "latest.json"
                r.state["preflight"] = {"ok": True, "bundle_sha256": bundle_sha}
                with (
                    mock.patch("colab.v4_5_autopilot_daemon.find_host_rclone", return_value=("rclone", [])),
                    mock.patch(
                        "colab.v4_5_autopilot_daemon.pull_completed_artifacts_from_gdrive",
                        return_value=pulled,
                    ),
                ):
                    ok = r._try_pull_completed_from_gdrive()
                self.assertTrue(ok)
                self.assertEqual(r.state["eval_gate_passed"], expected_pass)
                self.assertEqual(r.state["quality_gate_status"], expected_status)

    def test_final_5_p1_closures_order_eval_receipt_fallback_and_sha_bypass(self) -> None:
        import contextlib
        import inspect
        from types import SimpleNamespace
        from PIL import Image
        from colab.annotate_with_local_vlm import LocalTransformersTeacherClient
        from colab.v4_5_autopilot_daemon import AutopilotRunner, build_parser as build_daemon_parser
        from colab.v4_5_checkpoint_sync import pull_completed_artifacts_from_gdrive

        # P1-01: Old watcher shutdown runs inside restore_code BEFORE _purge_work_root_training_state and restore_remote_resume_plan
        stage_src = inspect.getsource(AutopilotRunner._stage_bundle_and_restore_checkpoints)
        self.assertLess(stage_src.index("_kill_pid(old_p)"), stage_src.index("_purge_work_root_training_state(work_root_p)"))
        self.assertLess(stage_src.index("_kill_pid(old_p)"), stage_src.index("restore_remote_resume_plan("))

        # P1-04: Fallback self.processor(...) path missing pixel_values raises RuntimeError
        class _TensorStub:
            def __init__(self, shape: tuple[int, ...]) -> None:
                self.shape = shape

            def numel(self) -> int:
                prod = 1
                for d in self.shape:
                    prod *= int(d)
                return prod

            def to(self, _d: Any) -> "_TensorStub":
                return self

        class _FallbackBadVisionProc:
            def apply_chat_template(self, _msgs: Any, **kw: Any) -> Any:
                if kw.get("tokenize"):
                    raise ValueError("pretok unsupported")
                return "<rendered-prompt>"

            def __call__(self, **_kw: Any) -> dict[str, Any]:
                return {"input_ids": _TensorStub((1, 2)), "pixel_values": None}

        class _ModelStub:
            device = "cpu"

            def parameters(self) -> list[Any]:
                return []

        client = LocalTransformersTeacherClient.__new__(LocalTransformersTeacherClient)
        client.model_name = "Qwen4-35B-A3B-FP8"
        client.reasoning_effort = "off"
        client._torch = SimpleNamespace(inference_mode=contextlib.nullcontext)
        client.processor = _FallbackBadVisionProc()
        client.model = _ModelStub()
        with self.assertRaises(RuntimeError):
            client.complete_hf(
                hf_messages=[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "go"}]}],
                images=[Image.new("RGB", (4, 4), color=(9, 8, 7))],
                enable_thinking=False,
            )

        # P1-08: Direct Drive pull rejects mismatched/missing _LINEAGE_META.json bundle_sha256 fail-closed
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rdir = "gdrive_rw:airi_flywheel_30tb/v4_6/lin_sha_bypass"
            b_bytes = b"BASALT" * 32
            b_sha = hashlib.sha256(b_bytes).hexdigest()
            exp_bundle_sha = "1" * 64
            wrong_bundle_sha = "2" * 64
            remote_fs: dict[str, bytes] = {
                f"{rdir}/_LINEAGE_META.json": json.dumps(
                    {"lineage_id": "lin_sha_bypass", "bundle_sha256": wrong_bundle_sha}
                ).encode("utf-8"),
                f"{rdir}/basalt/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt": b_bytes,
                f"{rdir}/basalt/ready_basalt.json": json.dumps(
                    {"status": "ready", "out_basalt": "Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt", "bytes": len(b_bytes), "sha256": b_sha}
                ).encode("utf-8"),
                f"{rdir}/eval/ready_eval.json": json.dumps({"status": "ok"}).encode("utf-8"),
            }
            fake_rc = _make_fake_rclone_fs(remote_fs)
            with self.assertRaises(RuntimeError):
                pull_completed_artifacts_from_gdrive(
                    "rclone",
                    rdir,
                    tmp / "out1",
                    expected_bundle_sha256=exp_bundle_sha,
                    expected_lineage_id="lin_sha_bypass",
                    runner=fake_rc,
                )

            args = build_daemon_parser().parse_args(["--state-tag", "p108_pull", "--lineage-id", "lin_sha_bypass"])
            runner_obj = AutopilotRunner(args)
            runner_obj.export_dir = tmp / "out2"
            runner_obj.state_file = tmp / "s.json"
            runner_obj.latest_ptr = tmp / "l.json"
            runner_obj.state["preflight"] = {"ok": True, "bundle_sha256": exp_bundle_sha}
            with (
                mock.patch("colab.v4_5_autopilot_daemon.find_host_rclone", return_value=("rclone", [])),
                mock.patch(
                    "colab.v4_5_autopilot_daemon.pull_completed_artifacts_from_gdrive",
                    side_effect=lambda rc, rd, ed, **kw: pull_completed_artifacts_from_gdrive(
                        rc,
                        rd,
                        ed,
                        expected_bundle_sha256=kw.get("expected_bundle_sha256"),
                        expected_lineage_id=kw.get("expected_lineage_id"),
                        log_fn=lambda _m: None,
                        runner=fake_rc,
                    ),
                ),
            ):
                self.assertFalse(runner_obj._try_pull_completed_from_gdrive())

            # P1-02: Missing ready_eval.json on Drive when only basalt is ready must NOT allow Drive recovery skip
            remote_fs[f"{rdir}/_LINEAGE_META.json"] = json.dumps(
                {"lineage_id": "lin_sha_bypass", "bundle_sha256": exp_bundle_sha}
            ).encode("utf-8")
            del remote_fs[f"{rdir}/eval/ready_eval.json"]
            no_eval_res = pull_completed_artifacts_from_gdrive(
                "rclone",
                rdir,
                tmp / "out3",
                expected_bundle_sha256=exp_bundle_sha,
                expected_lineage_id="lin_sha_bypass",
                runner=_make_fake_rclone_fs(remote_fs),
            )
            self.assertFalse(no_eval_res["pulled"])

    def test_final_2_p1_guards_pull_eval_receipt_and_nonempty_legacy_bind(self) -> None:
        from colab.v4_5_autopilot_daemon import AutopilotRunner, build_parser as build_daemon_parser
        from colab.v4_5_checkpoint_sync import verify_or_bind_remote_lineage_bundle

        # P1-02: _pull_eval_and_logs must keep eval_pulled=False on transfer failure, missing file, or lineage mismatch
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            args = build_daemon_parser().parse_args(["--state-tag", "p102_eval", "--lineage-id", "lin_eval_ok"])
            r = AutopilotRunner(args)
            r.export_dir = tmp / "export"
            r.state_file = tmp / "state.json"
            r.latest_ptr = tmp / "latest.json"

            # Case 1: rsync failure on ready_eval.json leaves eval_pulled=False
            def _fail_ready_rsync(*, srcs: list[str], dst: str, label: str, **_kw: Any) -> None:
                del dst
                if label == "pull:ready_eval":
                    raise RuntimeError("transient rsync failure")

            with mock.patch.object(r, "rsync_transfer", side_effect=_fail_ready_rsync):
                self.assertFalse(r._pull_eval_and_logs())
            self.assertFalse(r.state["pulled"]["eval_pulled"])

            # Case 2: pulled ready_eval.json belongs to a different lineage -> rejected
            def _wrong_lin_rsync(*, srcs: list[str], dst: str, label: str, **_kw: Any) -> None:
                del srcs
                if label == "pull:ready_eval":
                    Path(dst).mkdir(parents=True, exist_ok=True)
                    (Path(dst) / "ready_eval.json").write_text(
                        json.dumps({"status": "ok", "lineage_id": "lin_other"}),
                        encoding="utf-8",
                    )

            with mock.patch.object(r, "rsync_transfer", side_effect=_wrong_lin_rsync):
                self.assertFalse(r._pull_eval_and_logs())
            self.assertFalse(r.state["pulled"]["eval_pulled"])

            # Case 3: phase_monitor_and_auto_pull refuses COMPLETED_HOLD_ALIVE when basalt+adapter ok but eval_pulled=False
            r.run_nonce = "nonce1"
            r.state["pulled"]["basalt_verified"] = True
            r.state["pulled"]["adapter_verified"] = True
            r.latest_hb = {
                "work_root": r.work_root,
                "lineage_id": r.lineage_id,
                "run_nonce": "nonce1",
                "v4_rc": "0",
                "v4_alive": False,
                "ready_eval": {"status": "ok"},
            }
            with mock.patch.object(r, "_pull_eval_and_logs", return_value=False):
                self.assertFalse(r.phase_monitor_and_auto_pull())
            self.assertEqual(r.state["phase"], "FAILED_HOLD_ALIVE")

            # Case 4: valid matching ready_eval.json sets eval_pulled=True
            def _ok_rsync(*, srcs: list[str], dst: str, label: str, **_kw: Any) -> None:
                del srcs
                if label == "pull:ready_eval":
                    Path(dst).mkdir(parents=True, exist_ok=True)
                    (Path(dst) / "ready_eval.json").write_text(
                        json.dumps({"status": "ok", "lineage_id": "lin_eval_ok", "eval_gate_passed": False}),
                        encoding="utf-8",
                    )

            with mock.patch.object(r, "rsync_transfer", side_effect=_ok_rsync):
                self.assertTrue(r._pull_eval_and_logs())
            self.assertTrue(r.state["pulled"]["eval_pulled"])

        # P1-08: Refusing to bind new _LINEAGE_META.json to non-empty legacy dir without metadata
        legacy_remote = "gdrive_rw:airi_flywheel_30tb/v4_6/legacy_no_meta"
        legacy_fs: dict[str, bytes] = {
            f"{legacy_remote}/checkpoints/sft/checkpoint-100/adapter_config.json": b"{}",
        }
        legacy_rc = _make_fake_rclone_fs(legacy_fs)
        with self.assertRaises(RuntimeError):
            verify_or_bind_remote_lineage_bundle(
                "rclone",
                legacy_remote,
                lineage_id="legacy_no_meta",
                bundle_name="atomic_v4_6_bundle.tar",
                bundle_sha256="a" * 64,
                bundle_bytes=1024,
                work_root="/content/w",
                runner=legacy_rc,
            )
        self.assertNotIn(f"{legacy_remote}/_LINEAGE_META.json", legacy_fs)

        # Transient error on lsjson also fails closed without binding
        def _lsjson_err_runner(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
            if cmd[1] == "cat":
                return subprocess.CompletedProcess(cmd, 3, "", "object not found")
            if cmd[1] == "lsjson":
                return subprocess.CompletedProcess(cmd, 1, "", "HTTP 503 network timeout")
            raise AssertionError(f"Unexpected mutating op after lsjson error: {cmd}")

        with self.assertRaises(RuntimeError):
            verify_or_bind_remote_lineage_bundle(
                "rclone",
                legacy_remote,
                lineage_id="legacy_no_meta",
                bundle_name="atomic_v4_6_bundle.tar",
                bundle_sha256="a" * 64,
                bundle_bytes=1024,
                work_root="/content/w",
                runner=_lsjson_err_runner,
            )

    def test_p1_02_phase_launch_v4_resets_pulled_state_on_new_run_nonce(self) -> None:
        from colab.v4_5_autopilot_daemon import AutopilotRunner, build_parser as build_daemon_parser

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            args = build_daemon_parser().parse_args(["--state-tag", "p102_reset", "--lineage-id", "lin_reset"])
            r = AutopilotRunner(args)
            r.state_file = tmp / "state.json"
            r.latest_ptr = tmp / "latest.json"
            r.state["pulled"].update(
                {
                    "adapter_verified": True,
                    "adapter_sha256": "old_adapter_sha",
                    "basalt_verified": True,
                    "basalt_sha256": "old_basalt_sha",
                    "basalt_bytes": 123,
                    "eval_pulled": False,
                }
            )
            r.state["eval_gate_passed"] = False
            r.state["quality_gate_status"] = "FAILED_QUALITY_GATE"
            with mock.patch.object(r, "exec_vm_code", return_value="V4_LAUNCHED pid=1234"):
                r.phase_launch_v4({"action": "resume_dpo", "dpo_resume_path": "/w/ckpt-25"})
            self.assertFalse(r.state["pulled"]["adapter_verified"])
            self.assertIsNone(r.state["pulled"]["adapter_sha256"])
            self.assertFalse(r.state["pulled"]["basalt_verified"])
            self.assertIsNone(r.state["pulled"]["basalt_sha256"])
            self.assertFalse(r.state["pulled"]["eval_pulled"])
            self.assertIsNone(r.state["eval_gate_passed"])
            self.assertIsNone(r.state["quality_gate_status"])

    def test_r1_to_r4_kill_fail_closed_stale_sentinel_nonce_3artifact_and_strict_enable_dpo(self) -> None:
        import inspect
        from types import SimpleNamespace
        from colab.run_qwen4_v4_atomic import resolve_atomic_dataset_files, run_v4_atomic_relay
        from colab.v4_5_autopilot_daemon import AutopilotRunner, build_parser as build_daemon_parser
        from colab.v4_5_checkpoint_sync import discover_remote_resume_plan, pull_completed_artifacts_from_gdrive

        # R1: _kill_pid in both restore_code and sync_code fails closed when process survives SIGKILL
        stage_src = inspect.getsource(AutopilotRunner._stage_bundle_and_restore_checkpoints)
        self.assertGreaterEqual(stage_src.count("Failed to terminate stale sync watcher"), 2)

        # R2: launch_code cleans stale sentinels and injects AIRI_V4_RUN_NONCE; heartbeat ignores old run_nonce sentinels
        launch_src = inspect.getsource(AutopilotRunner.phase_launch_v4)
        self.assertIn("AIRI_V4_RUN_NONCE", launch_src)
        self.assertIn("ready_basalt.json", launch_src)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            args = build_daemon_parser().parse_args(["--state-tag", "r2_nonce", "--lineage-id", "lin_r2"])
            r = AutopilotRunner(args)
            r.export_dir = tmp / "export"
            r.state_file = tmp / "state.json"
            r.latest_ptr = tmp / "latest.json"
            r.run_nonce = "new_nonce"
            # Heartbeat with stale ready_basalt/ready_eval carrying old_nonce MUST be ignored!
            r.latest_hb = {
                "work_root": r.work_root,
                "lineage_id": r.lineage_id,
                "run_nonce": "new_nonce",
                "v4_rc": "1",
                "v4_alive": False,
                "ready_adapter": {"status": "ready", "run_nonce": "old_nonce"},
                "ready_basalt": {"status": "ready", "run_nonce": "old_nonce"},
                "ready_eval": {"status": "ok", "run_nonce": "old_nonce"},
            }
            with (
                mock.patch.object(r, "_pull_adapter") as m_adp,
                mock.patch.object(r, "_pull_basalt") as m_bas,
                mock.patch.object(r, "_pull_eval_and_logs", return_value=False),
            ):
                self.assertFalse(r.phase_monitor_and_auto_pull())
                m_adp.assert_not_called()
                m_bas.assert_not_called()

            # _pull_eval_and_logs also rejects ready_eval.json carrying stale run_nonce
            def _stale_eval_rsync(*, srcs: list[str], dst: str, label: str, **_kw: Any) -> None:
                del srcs
                if label == "pull:ready_eval":
                    Path(dst).mkdir(parents=True, exist_ok=True)
                    (Path(dst) / "ready_eval.json").write_text(
                        json.dumps({"status": "ok", "lineage_id": "lin_r2", "run_nonce": "old_nonce"}),
                        encoding="utf-8",
                    )

            with mock.patch.object(r, "rsync_transfer", side_effect=_stale_eval_rsync):
                self.assertFalse(r._pull_eval_and_logs())
            self.assertFalse(r.state["pulled"]["eval_pulled"])

        # R3: Drive discover_remote_resume_plan requires all 3 (basalt + adapter + eval) for already_completed
        with tempfile.TemporaryDirectory() as td:
            rdir = "gdrive_rw:airi_flywheel_30tb/v4_6/lin_r3"
            b_bytes = b"BASALT-R3" * 32
            b_sha = hashlib.sha256(b_bytes).hexdigest()
            a_bytes = b"ADAPTER-R3" * 16
            a_sha = hashlib.sha256(a_bytes).hexdigest()
            rfs: dict[str, bytes] = {
                f"{rdir}/basalt/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt": b_bytes,
                f"{rdir}/basalt/ready_basalt.json": json.dumps(
                    {"status": "ready", "out_basalt": "Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt", "bytes": len(b_bytes), "sha256": b_sha}
                ).encode("utf-8"),
                f"{rdir}/eval/ready_eval.json": json.dumps({"status": "ok"}).encode("utf-8"),
            }
            plan_no_adp = discover_remote_resume_plan("rclone", rdir, runner=_make_fake_rclone_fs(rfs))
            self.assertNotEqual(plan_no_adp["action"], "already_completed")
            self.assertFalse(plan_no_adp["adapter_ready"])
            res_no_adp = pull_completed_artifacts_from_gdrive(
                "rclone", rdir, Path(td) / "out_no_adp", runner=_make_fake_rclone_fs(rfs)
            )
            self.assertFalse(res_no_adp["pulled"])

            rfs[f"{rdir}/stage2_dpo/v4_adapter_final.tar"] = a_bytes
            rfs[f"{rdir}/stage2_dpo/ready_adapter.json"] = json.dumps(
                {"status": "ready", "adapter_tar": "v4_adapter_final.tar", "adapter_tar_bytes": len(a_bytes), "adapter_tar_sha256": a_sha}
            ).encode("utf-8")
            plan_all3 = discover_remote_resume_plan("rclone", rdir, runner=_make_fake_rclone_fs(rfs))
            self.assertEqual(plan_all3["action"], "already_completed")
            self.assertTrue(plan_all3["adapter_ready"])

        # R4: enable_dpo=True refuses missing DPO dataset instead of silently skipping DPO and shipping SFT adapter
        with tempfile.TemporaryDirectory() as td:
            v46_no_dpo = Path(td) / "v46_no_dpo"
            v46_no_dpo.mkdir()
            (v46_no_dpo / "atomic_v4_6_train.jsonl").write_text("{}\n", encoding="utf-8")
            (v46_no_dpo / "atomic_v4_6_val.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                resolve_atomic_dataset_files(v46_no_dpo, enable_dpo=True, dry_run=False)

            gen_no_dpo = Path(td) / "gen_no_dpo"
            gen_no_dpo.mkdir()
            (gen_no_dpo / "atomic_v4_train.jsonl").write_text("{}\n", encoding="utf-8")
            (gen_no_dpo / "atomic_v4_val.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                resolve_atomic_dataset_files(gen_no_dpo, enable_dpo=True, dry_run=False)

            # Full relay with --enable-dpo and missing DPO fails closed before exporting
            work_no_dpo = Path(td) / "work_no_dpo"
            (work_no_dpo / "atomic_export").mkdir(parents=True)
            (work_no_dpo / "atomic_export" / "atomic_v4_6_train.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
            (work_no_dpo / "atomic_export" / "atomic_v4_6_val.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
            ns = SimpleNamespace(
                work_root=str(work_no_dpo),
                drive_root=str(work_no_dpo / "drv"),
                bundle_tar=None,
                sash_dir=None,
                sash_replay_count=0,
                general_mix_jsonl=None,
                general_replay_count=0,
                skip_web_grounding=True,
                enable_dpo=True,
                dry_run=False,
                lineage_id="lin_r4",
            )
            with self.assertRaises(RuntimeError):
                run_v4_atomic_relay(ns)

    def test_p2_04_05_eval_archive_isolation_and_rc_running_grace_wait(self) -> None:
        from colab.run_qwen4_v4_atomic import build_parser as build_relay_parser, run_v4_atomic_relay
        from colab.v4_5_autopilot_daemon import AutopilotRunner, build_parser as build_daemon_parser

        # P2-04: eval passed (`gate_passed: true`), archive copy failure must NOT flip eval_gate_passed to False
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work = root / "work"
            adir = work / "atomic_export"
            adir.mkdir(parents=True)
            (adir / "atomic_v4_6_train.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
            (adir / "atomic_v4_6_val.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
            (adir / "atomic_v4_6_dpo.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
            ckpt_out = work / "checkpoints" / "atomic_v4" / "checkpoint-10"
            ckpt_out.mkdir(parents=True)
            (ckpt_out / "adapter_config.json").write_text("{}", encoding="utf-8")
            base_dir = root / "base"
            base_dir.mkdir()
            (base_dir / "config.json").write_text("{}", encoding="utf-8")

            def _fake_eval_sub(cmd: list[str], **_kw: Any) -> None:
                if "eval_qwen4_atomic.py" in " ".join(cmd):
                    ej = work / "eval" / "qwen4_v4_atomic_eval.json"
                    ej.parent.mkdir(parents=True, exist_ok=True)
                    ej.write_text(json.dumps({"models": [{"metrics": {"gate_passed": True}}]}), encoding="utf-8")
                    (work / "eval" / "qwen4_v4_atomic_eval.md").write_text("# pass", encoding="utf-8")

            def _failing_copy(src: Path, dst: Path) -> None:
                if src.name in ("qwen4_v4_atomic_eval.json", "qwen4_v4_atomic_eval.md"):
                    raise OSError("disk full on drive_eval_dir")
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src.read_bytes())

            ns = build_relay_parser().parse_args(
                [
                    "--work-root", str(work),
                    "--drive-root", str(root / "drv"),
                    "--bundle-tar", "",
                    "--sash-dir", "",
                    "--sash-replay-count", "0",
                    "--general-replay-count", "0",
                    "--skip-web-grounding",
                    "--skip-train",
                    "--skip-sft",
                    "--skip-merge",
                    "--skip-export",
                    "--local-base-dir", str(base_dir),
                    "--local-dflash2-dir", str(base_dir),
                    "--local-dmtp-dir", str(base_dir),
                    "--basalt-kit-dir", str(base_dir),
                    "--eval-max-samples", "8",
                    "--lineage-id", "lin_p204_iso",
                ]
            )
            with (
                mock.patch("colab.run_qwen4_v4_atomic._prepare_base_model", return_value=base_dir),
                mock.patch("colab.run_qwen4_v4_atomic._probe_swift_supported_flags", return_value=set()),
                mock.patch("colab.run_qwen4_v4_atomic._run_subprocess", side_effect=_fake_eval_sub),
                mock.patch("colab.run_qwen4_v4_atomic._atomic_copy_file", side_effect=_failing_copy),
            ):
                res = run_v4_atomic_relay(ns)
            self.assertEqual(res["eval_status"], "ok")
            self.assertIs(res["eval_gate_passed"], True)
            self.assertIn("disk full", str(res["eval_archive_error"]))

        # P2-05: ready_eval arrives while v4_rc=='RUNNING'; short poll waits for v4_rc=='0' and finishes COMPLETED_HOLD_ALIVE
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            args = build_daemon_parser().parse_args(["--state-tag", "p205_rc", "--lineage-id", "lin_p205"])
            r = AutopilotRunner(args)
            r.export_dir = tmp / "export"
            r.state_file = tmp / "state.json"
            r.latest_ptr = tmp / "latest.json"
            r.run_nonce = "nonce_p205"
            r.state["pulled"]["basalt_verified"] = True
            r.state["pulled"]["adapter_verified"] = True
            r.latest_hb = {
                "work_root": r.work_root,
                "lineage_id": r.lineage_id,
                "run_nonce": "nonce_p205",
                "v4_rc": "RUNNING",
                "v4_alive": True,
                "ready_eval": {"status": "ok", "eval_gate_passed": True, "run_nonce": "nonce_p205"},
            }
            sleeps = 0

            def _advance_hb(_sec: float) -> None:
                nonlocal sleeps
                sleeps += 1
                if sleeps >= 1:
                    r.latest_hb["v4_rc"] = "0"
                    r.latest_hb["v4_alive"] = False

            def _ok_pull_eval() -> bool:
                r.state["pulled"]["eval_pulled"] = True
                return True

            with (
                mock.patch("colab.v4_5_autopilot_daemon.time.sleep", side_effect=_advance_hb),
                mock.patch.object(r, "_pull_eval_and_logs", side_effect=_ok_pull_eval),
            ):
                ok = r.phase_monitor_and_auto_pull()
            self.assertTrue(ok)
            self.assertEqual(r.state["phase"], "COMPLETED_HOLD_ALIVE")
            self.assertTrue(r.state["eval_gate_passed"])

    def test_stage_and_restore_evicts_stale_ipykernel_colab_modules(self) -> None:
        import importlib
        import inspect
        import types
        from colab.v4_5_autopilot_daemon import AutopilotRunner

        src = inspect.getsource(AutopilotRunner._stage_bundle_and_restore_checkpoints)
        self.assertGreaterEqual(src.count('sys.modules.pop(_mod_name, None)'), 2)
        self.assertGreaterEqual(src.count('importlib.invalidate_caches()'), 2)
        first_pop = src.index('sys.modules.pop(_mod_name, None)')
        self.assertLess(first_pop, src.index('from colab.gdrive_rest_client import GDriveRestClient'))
        second_pop = src.index('sys.modules.pop(_mod_name, None)', first_pop + 1)
        self.assertLess(second_pop, src.index('from colab.v4_5_checkpoint_sync import restore_remote_resume_plan, verify_or_bind_remote_lineage_bundle'))

        stale_sync = types.ModuleType('colab.v4_5_checkpoint_sync')
        saved = {
            k: v
            for k, v in sys.modules.items()
            if k == 'colab.v4_5_checkpoint_sync' or k.startswith('colab.v4_5_checkpoint_sync.')
        }
        try:
            sys.modules['colab.v4_5_checkpoint_sync'] = stale_sync
            with self.assertRaises(ImportError):
                from colab.v4_5_checkpoint_sync import verify_or_bind_remote_lineage_bundle  # noqa: F401
            for _mod_name in [m for m in list(sys.modules) if m == 'colab.v4_5_checkpoint_sync' or m.startswith('colab.v4_5_checkpoint_sync.')]:
                sys.modules.pop(_mod_name, None)
            importlib.invalidate_caches()
            from colab.v4_5_checkpoint_sync import verify_or_bind_remote_lineage_bundle as fresh_fn
            self.assertTrue(callable(fresh_fn))
        finally:
            sys.modules.update(saved)

    def test_can_adopt_running_v4_job_and_non_destructive_run_reattach(self) -> None:
        from colab.v4_5_autopilot_daemon import (
            AutopilotRunner,
            build_parser as build_daemon_parser,
            can_adopt_running_v4_job,
        )

        valid_hb = {
            "work_root": "/content/train_work_qwen4_v4_6",
            "lineage_id": "lin_adopt_1",
            "run_nonce": "run_adopt_1_deadbeef",
            "v4_pid": "4536",
            "v4_alive": True,
            "v4_rc": "RUNNING",
        }
        self.assertEqual(
            can_adopt_running_v4_job(valid_hb, work_root="/content/train_work_qwen4_v4_6", lineage_id="lin_adopt_1"),
            (True, "run_adopt_1_deadbeef"),
        )
        self.assertEqual(
            can_adopt_running_v4_job(valid_hb, work_root="/content/train_work_qwen4_v4_6", lineage_id="other_lin"),
            (False, ""),
        )
        self.assertEqual(
            can_adopt_running_v4_job(valid_hb, work_root="/content/other_root", lineage_id="lin_adopt_1"),
            (False, ""),
        )
        self.assertEqual(
            can_adopt_running_v4_job({**valid_hb, "run_nonce": ""}, work_root="/content/train_work_qwen4_v4_6", lineage_id="lin_adopt_1"),
            (False, ""),
        )
        self.assertEqual(
            can_adopt_running_v4_job({**valid_hb, "v4_alive": False, "v4_rc": "0"}, work_root="/content/train_work_qwen4_v4_6", lineage_id="lin_adopt_1"),
            (False, ""),
        )
        # P1-1: string "false" / "0" must never coerce truthy via bool(...)
        self.assertEqual(
            can_adopt_running_v4_job({**valid_hb, "v4_alive": "false"}, work_root="/content/train_work_qwen4_v4_6", lineage_id="lin_adopt_1"),
            (False, ""),
        )
        self.assertEqual(
            can_adopt_running_v4_job({**valid_hb, "v4_alive": "0"}, work_root="/content/train_work_qwen4_v4_6", lineage_id="lin_adopt_1"),
            (False, ""),
        )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            args = build_daemon_parser().parse_args(
                [
                    "--state-tag", "adopt_test",
                    "--lineage-id", "lin_adopt_1",
                    "--run-id", "run_adopt_1",
                    "--work-root", "/content/train_work_qwen4_v4_6",
                ]
            )
            r = AutopilotRunner(args)
            self.assertEqual(r.run_id, "run_adopt_1")
            r.pid_file = tmp / "daemon.pid"
            r.state_file = tmp / "state.json"
            r.log_file = tmp / "daemon.log"
            r.stop_file = tmp / "daemon.stop"
            r.latest_ptr = tmp / "latest.json"
            r.export_dir = tmp / "export"

            def _fake_first_hb(timeout_s: float = 120.0) -> None:
                r.latest_hb = dict(valid_hb)

            def _fake_monitor() -> bool:
                r.stop_event.set()
                return True

            with (
                mock.patch("colab.v4_5_autopilot_daemon.run_preflight_checks", return_value={"ok": True}),
                mock.patch.object(r, "phase_grab_gpu", return_value=0),
                mock.patch.object(r, "_keepalive_loop", return_value=None),
                mock.patch.object(r, "_wait_for_first_hb", side_effect=_fake_first_hb),
                mock.patch.object(r, "_launch_gpu_warmer_on_vm") as m_warmer,
                mock.patch.object(r, "_push_code_and_tools_to_vm") as m_push,
                mock.patch.object(r, "_stage_bundle_and_restore_checkpoints") as m_stage,
                mock.patch.object(r, "phase_launch_v4") as m_launch,
                mock.patch.object(r, "phase_monitor_and_auto_pull", side_effect=_fake_monitor) as m_mon,
                mock.patch.object(r, "phase_hold_alive", return_value=None) as m_hold,
            ):
                rc = r.run()

            self.assertEqual(rc, 0)
            self.assertEqual(r.run_nonce, "run_adopt_1_deadbeef")
            m_warmer.assert_not_called()
            m_push.assert_not_called()
            m_stage.assert_not_called()
            m_launch.assert_not_called()
            m_mon.assert_called_once()
            m_hold.assert_called_once()
            self.assertIn("[adopt] Attached to already-running V4 job pid=4536", r.log_file.read_text(encoding="utf-8"))

    def test_p1_run_id_traversal_and_reattach_fail_closed_guards(self) -> None:
        from colab.v4_5_autopilot_daemon import (
            AutopilotRunner,
            ReattachSafetyError,
            build_parser as build_daemon_parser,
            validate_run_id,
        )

        # P1-2: --run-id rejects path traversal, empty string, and absolute paths
        for bad_run_id in ("", "../escape", "/abs/path", "foo/bar", r"foo\bar", "..", ".", "   "):
            with self.assertRaises(ValueError, msg=f"Should reject {bad_run_id!r}"):
                validate_run_id(bad_run_id)
            bad_args = build_daemon_parser().parse_args(
                ["--state-tag", "p12_bad", "--lineage-id", "lin_p12", "--run-id", bad_run_id]
            )
            with self.assertRaises(ValueError, msg=f"Runner should reject {bad_run_id!r}"):
                AutopilotRunner(bad_args)

        def _make_runner(tmp: Path, extra_args: list[str]) -> AutopilotRunner:
            args = build_daemon_parser().parse_args(
                [
                    "--state-tag", "p13_guard",
                    "--lineage-id", "lin_expected",
                    "--work-root", "/content/train_work_qwen4_v4_6",
                    *extra_args,
                ]
            )
            r = AutopilotRunner(args)
            r.pid_file = tmp / "daemon.pid"
            r.state_file = tmp / "state.json"
            r.log_file = tmp / "daemon.log"
            r.stop_file = tmp / "daemon.stop"
            r.latest_ptr = tmp / "latest.json"
            r.export_dir = tmp / "export"
            return r

        # P1-3a: active foreign-lineage job on VM must fail closed and never overwrite/relaunch
        with tempfile.TemporaryDirectory() as td:
            r = _make_runner(Path(td), ["--run-id", "run_reattach_foreign"])
            foreign_hb = {
                "work_root": "/content/train_work_qwen4_v4_6",
                "lineage_id": "lin_other_active_job",
                "run_nonce": "nonce_other",
                "v4_pid": "9999",
                "v4_alive": True,
                "v4_rc": "RUNNING",
            }
            with (
                mock.patch("colab.v4_5_autopilot_daemon.run_preflight_checks", return_value={"ok": True}),
                mock.patch.object(r, "phase_grab_gpu", return_value=0),
                mock.patch.object(r, "_keepalive_loop", return_value=None),
                mock.patch.object(r, "_wait_for_first_hb", side_effect=lambda **_kw: setattr(r, "latest_hb", dict(foreign_hb))),
                mock.patch.object(r, "_launch_gpu_warmer_on_vm") as m_warmer,
                mock.patch.object(r, "_stage_bundle_and_restore_checkpoints") as m_stage,
                mock.patch.object(r, "phase_launch_v4") as m_launch,
            ):
                with self.assertRaises(ReattachSafetyError):
                    r.run()
            m_warmer.assert_not_called()
            m_stage.assert_not_called()
            m_launch.assert_not_called()
            self.assertEqual(r.state["phase"], "FAILED_REATTACH_GUARD")

        # P1-3b: explicit re-attach (--run-id / --require-adopt) with 3 empty/timeout heartbeats must fail closed
        for extra in (["--run-id", "run_timeout_reattach"], ["--require-adopt"]):
            with tempfile.TemporaryDirectory() as td:
                r = _make_runner(Path(td), extra)
                hb_calls = 0

                def _timeout_hb(**_kw: Any) -> None:
                    nonlocal hb_calls
                    hb_calls += 1
                    r.latest_hb = {}

                with (
                    mock.patch("colab.v4_5_autopilot_daemon.run_preflight_checks", return_value={"ok": True}),
                    mock.patch.object(r, "phase_grab_gpu", return_value=0),
                    mock.patch.object(r, "_keepalive_loop", return_value=None),
                    mock.patch.object(r, "_wait_for_first_hb", side_effect=_timeout_hb),
                    mock.patch.object(r, "_launch_gpu_warmer_on_vm") as m_warmer,
                    mock.patch.object(r, "_stage_bundle_and_restore_checkpoints") as m_stage,
                    mock.patch.object(r, "phase_launch_v4") as m_launch,
                ):
                    with self.assertRaises(ReattachSafetyError):
                        r.run()
                self.assertEqual(hb_calls, 3)
                m_warmer.assert_not_called()
                m_stage.assert_not_called()
                m_launch.assert_not_called()

        # P1-3c: explicit --run-id with valid heartbeat confirming v4_alive is False is allowed to run Drive resume
        with tempfile.TemporaryDirectory() as td:
            r = _make_runner(Path(td), ["--run-id", "run_drive_resume"])
            stopped_hb = {
                "work_root": "/content/train_work_qwen4_v4_6",
                "lineage_id": "lin_expected",
                "run_nonce": "",
                "v4_pid": "",
                "v4_alive": False,
                "v4_rc": "0",
            }
            resume_plan = {"action": "resume_sft", "sft_resume_path": "/content/train_work_qwen4_v4_6/checkpoints/checkpoint-600"}
            with (
                mock.patch("colab.v4_5_autopilot_daemon.run_preflight_checks", return_value={"ok": True}),
                mock.patch.object(r, "phase_grab_gpu", return_value=0),
                mock.patch.object(r, "_keepalive_loop", return_value=None),
                mock.patch.object(r, "_wait_for_first_hb", side_effect=lambda **_kw: setattr(r, "latest_hb", dict(stopped_hb))),
                mock.patch.object(r, "_launch_gpu_warmer_on_vm"),
                mock.patch.object(r, "_stop_gpu_warmer_on_vm"),
                mock.patch.object(r, "_launch_pip_on_vm"),
                mock.patch.object(r, "_push_code_and_tools_to_vm"),
                mock.patch.object(r, "_launch_parallel_bundle_pull_on_vm"),
                mock.patch.object(r, "_wait_for_pip"),
                mock.patch.object(r, "_run_hf_prestage"),
                mock.patch.object(r, "_stage_bundle_and_restore_checkpoints", return_value=resume_plan) as m_stage,
                mock.patch.object(r, "phase_launch_v4") as m_launch,
                mock.patch.object(r, "phase_monitor_and_auto_pull", return_value=True) as m_mon,
                mock.patch.object(r, "phase_hold_alive", return_value=None),
            ):
                rc = r.run()
            self.assertEqual(rc, 0)
            m_stage.assert_called_once()
            m_launch.assert_called_once_with(resume_plan)
            m_mon.assert_called_once()

        # P1-3d: implicit adoption of existing live Colab session (even WITHOUT --run-id/--require-adopt)
        # must also fail closed on 3 empty/timeout heartbeats instead of overwriting remote jobs
        with tempfile.TemporaryDirectory() as td:
            r = _make_runner(Path(td), [])
            hb_calls = 0

            def _implicit_timeout_hb(**_kw: Any) -> None:
                nonlocal hb_calls
                hb_calls += 1
                r.latest_hb = {}

            with (
                mock.patch("colab.v4_5_autopilot_daemon.run_preflight_checks", return_value={"ok": True}),
                mock.patch.object(r, "check_existing_session", return_value=True),
                mock.patch.object(r, "_keepalive_loop", return_value=None),
                mock.patch.object(r, "_wait_for_first_hb", side_effect=_implicit_timeout_hb),
                mock.patch.object(r, "_launch_gpu_warmer_on_vm") as m_warmer,
                mock.patch.object(r, "_stage_bundle_and_restore_checkpoints") as m_stage,
                mock.patch.object(r, "phase_launch_v4") as m_launch,
            ):
                with self.assertRaises(ReattachSafetyError):
                    r.run()
            self.assertTrue(r.adopted_existing_session)
            self.assertEqual(hb_calls, 3)
            m_warmer.assert_not_called()
            m_stage.assert_not_called()
            m_launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
