#!/usr/bin/env python3
"""V4.6 Colab G4 Hot-Start Launcher, Parameter Template, and Protocol Gate Self-Test."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

COLAB_DIR = Path(__file__).resolve().parent
SERVICE_DIR = COLAB_DIR.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.eval_qwen4_atomic import (  # noqa: E402
    aggregate_atomic_metrics,
    resolve_sample_eval_tier,
    score_atomic_val_prediction,
)
from colab.export_qwen4_to_basalt import (  # noqa: E402
    build_basalt_attach_dmtp_command,
    normalize_qwen4_dmtp_model_name,
)
from colab.v4_5_autopilot_daemon import (  # noqa: E402
    build_v4_5_launch_command,
    resolve_lineage_id,
)

V4_6_DEFAULT_BUNDLE_TAR = PurePosixPath("/mnt/g/AI/airi/tmp/game-data-flywheel/atomic_v4_6_bundle.tar")
V4_6_DEFAULT_REMOTE_BASE = "gdrive_rw:airi_flywheel_30tb/v4_6"
V4_6_DEFAULT_REMOTE_BUNDLE = "gdrive_rw:airi_flywheel_30tb/v4_6/bundles/atomic_v4_6_bundle.tar"
V4_6_DEFAULT_WORK_ROOT = "/content/train_work_qwen4_v4_6"
V4_6_DEFAULT_MODEL_NAME = "AIRI Qwen4-35B-A3B V4.6 Atomic v3.2 NVFP4"
V4_6_DEFAULT_STATE_TAG = "v4_6_g4"


def build_v4_6_daemon_command(
    *,
    session: str = "g4_v46",
    state_tag: str = V4_6_DEFAULT_STATE_TAG,
    lineage_id: str | None = None,
    bundle_tar: str | Path | PurePosixPath = V4_6_DEFAULT_BUNDLE_TAR,
    remote_bundle: str = V4_6_DEFAULT_REMOTE_BUNDLE,
    remote_base: str = V4_6_DEFAULT_REMOTE_BASE,
    work_root: str = V4_6_DEFAULT_WORK_ROOT,
    model_name: str = V4_6_DEFAULT_MODEL_NAME,
    gpu_list: str = "G4",
    eval_max_samples: int = 32,
    wait_for_bundle: bool = False,
    python_exe: str = "python3",
) -> list[str]:
    """Construct the `v4_5_autopilot_daemon.py` command configured for `V4.6` (`lineage_v4_6_g4`)."""
    resolved_lineage = resolve_lineage_id(lineage_id, state_tag)
    cmd = [
        python_exe,
        "-u",
        str(COLAB_DIR / "v4_5_autopilot_daemon.py"),
        "--session",
        session,
        "--state-tag",
        state_tag,
        "--lineage-id",
        resolved_lineage,
        "--bundle-tar",
        str(bundle_tar),
        "--remote-bundle",
        remote_bundle,
        "--remote-base",
        remote_base,
        "--work-root",
        work_root,
        "--model-name",
        model_name,
        "--version-label",
        "V4.6-v3.2",
        "--gpu-list",
        gpu_list,
        "--interval",
        "360",
        "--max-attempts",
        "240",
        "--min-vram-mib",
        "70000",
        "--eval-max-samples",
        str(int(eval_max_samples)),
    ]
    if wait_for_bundle:
        cmd.append("--wait-for-bundle")
    return cmd


def build_v4_6_hotstart_relay_command(
    *,
    bundle_tar: str = "/content/atomic_v4_6_bundle.tar",
    work_root: str = V4_6_DEFAULT_WORK_ROOT,
    basalt_kit_dir: str = "/content/basalt_kit",
    local_base_dir: str = "/content/hf_models/Qwen4-35B-A3B-FP8",
    local_dflash2_dir: str = "/content/hf_models/Qwen4-35B-A3B-Dflash2",
    local_dmtp_dir: str = "/content/hf_models/Qwen4-35B-A3B-dmtp",
    model_name: str = V4_6_DEFAULT_MODEL_NAME,
    eval_max_samples: int = 32,
    lineage_id: str | None = None,
    resume_plan: dict[str, Any] | None = None,
    python_exe: str = "/usr/bin/python3",
) -> list[str]:
    """Construct zero-cold-start `run_qwen4_v4_atomic.py` CLI reusing warm G4 HF & Basalt 0.7.3 caches."""
    cmd = build_v4_5_launch_command(
        bundle_tar=bundle_tar,
        work_root=work_root,
        basalt_kit_dir=basalt_kit_dir,
        local_base_dir=local_base_dir,
        local_dflash2_dir=local_dflash2_dir,
        eval_max_samples=eval_max_samples,
        model_name=model_name,
        lineage_id=lineage_id,
        resume_plan=resume_plan,
        python_exe=python_exe,
    )
    cmd.extend(["--local-dmtp-dir", local_dmtp_dir])
    return cmd


def build_v4_6_warm_adopt_commands(
    *,
    warm_session: str = "g4_v45",
    state_tag: str = V4_6_DEFAULT_STATE_TAG,
    lineage_id: str | None = None,
    bundle_tar: str | Path | PurePosixPath = V4_6_DEFAULT_BUNDLE_TAR,
    remote_bundle: str = V4_6_DEFAULT_REMOTE_BUNDLE,
    remote_base: str = V4_6_DEFAULT_REMOTE_BASE,
    work_root: str = V4_6_DEFAULT_WORK_ROOT,
    model_name: str = V4_6_DEFAULT_MODEL_NAME,
    eval_max_samples: int = 32,
    wait_for_bundle: bool = False,
) -> dict[str, Any]:
    """Build exact handoff commands to adopt a warm G4 session with 24h auto-regrab relay."""
    daemon_cmd = build_v4_6_daemon_command(
        session=warm_session,
        state_tag=state_tag,
        lineage_id=lineage_id,
        bundle_tar=bundle_tar,
        remote_bundle=remote_bundle,
        remote_base=remote_base,
        work_root=work_root,
        model_name=model_name,
        eval_max_samples=eval_max_samples,
        wait_for_bundle=wait_for_bundle,
        python_exe="python3",
    )
    return {
        "stop_previous_daemon_cmd": ["touch", "/tmp/v4_autopilot_v4_5_g4.stop"],
        "launch_v4_6_daemon_cmd": daemon_cmd,
        "relay_note": (
            "Adopts live G4 session -> runs initial SFT with 100-step GDrive checkpoints -> "
            "if 24h runtime reclaims VM, daemon auto-re-grabs fresh G4 and resumes same lineage_id."
        ),
    }


def run_v4_6_self_test() -> dict[str, Any]:
    """Run local gate, Basalt 0.7.3 DMTP contract, and V4.6 launcher sanity self-tests."""
    daemon_cmd = build_v4_6_daemon_command(lineage_id=None, wait_for_bundle=True)
    assert "--lineage-id" in daemon_cmd
    gen_lineage = daemon_cmd[daemon_cmd.index("--lineage-id") + 1]
    assert gen_lineage.startswith("lineage_v4_6_g4_") and gen_lineage != "lineage_v4_6_g4", gen_lineage
    relay_cmd = build_v4_6_hotstart_relay_command(lineage_id=gen_lineage)
    warm_handoff = build_v4_6_warm_adopt_commands(lineage_id="lineage_v4_6_g4_selftest", wait_for_bundle=True)
    assert "--session" in warm_handoff["launch_v4_6_daemon_cmd"] and "g4_v45" in warm_handoff["launch_v4_6_daemon_cmd"]
    assert "--lineage-id" in relay_cmd and gen_lineage in relay_cmd
    assert "--wait-for-bundle" in daemon_cmd
    assert V4_6_DEFAULT_WORK_ROOT in daemon_cmd
    assert "--local-dmtp-dir" in relay_cmd
    assert "iq4_nl" in relay_cmd

    eff_name = normalize_qwen4_dmtp_model_name(V4_6_DEFAULT_MODEL_NAME)
    assert eff_name.split(" (")[0] == "Qwen4-35B-A3B", f"Unexpected normalized name: {eff_name}"
    attach_cmd = build_basalt_attach_dmtp_command(
        basalt_kit_dir=Path("/content/basalt_kit"),
        dmtp_dir=Path("/content/hf_models/Qwen4-35B-A3B-dmtp"),
        out_basalt=Path(f"{V4_6_DEFAULT_WORK_ROOT}/Qwen4-35B-A3B-AIRI-V4-NVFP4.basalt"),
        undo_dir=Path(f"{V4_6_DEFAULT_WORK_ROOT}/dmtp_undo"),
    )
    assert "--dmtp" in attach_cmd

    t1_conflict_sample = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "<image>step"},
        ],
        "sash_meta": {
            "category": "tier1_pixel",
            "tier": "tier2_escalated",
            "prompt_format_version": "v3.2",
        },
    }
    t1_info = resolve_sample_eval_tier(t1_conflict_sample)
    assert t1_info["tier"] == "tier1_direct" and t1_info["tier_conflict"] is True

    t2_fast_sample = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "<image>dom dialog"},
        ],
        "sash_meta": {"category": "tier2_dom", "tier": "tier2_escalated", "prompt_format_version": "v3.2"},
    }
    t2_deep_sample = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "<image>deep battle narrative"},
        ],
        "sash_meta": {
            "category": "strategic_depth_battle",
            "subkind": "strategic_depth_v1",
            "tier": "tier2_escalated",
            "prompt_format_version": "v3.2",
        },
    }
    s1 = score_atomic_val_prediction(
        t1_conflict_sample,
        '{"mode":"act","action":{"op":"press_key","key":"right"},"goalStatus":"in_progress","rationale":"Go","memoryNotes":[]}',
    )
    s2 = score_atomic_val_prediction(
        t2_fast_sample,
        "<think>" + ("a" * 240) + '</think>{"mode":"act","action":{"op":"click","ref":"e1"},"goalStatus":"in_progress","rationale":"Act","memoryNotes":[]}',
    )
    s3 = score_atomic_val_prediction(
        t2_deep_sample,
        "<think>" + ("d" * 1800) + '</think>{"mode":"tool_call","capability":"memory.search_narrative","input":{"query":"boss"}}',
    )
    agg = aggregate_atomic_metrics([{"score": s1}, {"score": s2}, {"score": s3}])
    assert agg["tier1_count"] == 1 and agg["tier1_direct_rate"] == 1.0
    assert agg["tier2_fast_concise_count"] == 1 and agg["tier2_fast_concise_rate"] == 1.0
    assert agg["tier2_deep_tactical_count"] == 1 and agg["tier2_deep_tactical_rate"] == 1.0
    assert agg["tier_conflict_count"] == 1
    assert agg["gate_passed"] is True, agg

    return {
        "status": "V4_6_HOTSTART_SELF_TEST_OK",
        "effective_model_name": eff_name,
        "daemon_cmd": daemon_cmd,
        "relay_cmd": relay_cmd,
        "metrics_sample": agg,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="V4.6 Colab G4 Hot-Start Launcher & Self-Test")
    p.add_argument("--session", default="g4_v46")
    p.add_argument("--state-tag", default=V4_6_DEFAULT_STATE_TAG)
    p.add_argument("--lineage-id", default=None, help="Stable lineage ID (auto-generated timestamped ID when omitted for new run)")
    p.add_argument("--bundle-tar", default=str(V4_6_DEFAULT_BUNDLE_TAR))
    p.add_argument("--remote-bundle", default=V4_6_DEFAULT_REMOTE_BUNDLE)
    p.add_argument("--remote-base", default=V4_6_DEFAULT_REMOTE_BASE)
    p.add_argument("--work-root", default=V4_6_DEFAULT_WORK_ROOT)
    p.add_argument("--model-name", default=V4_6_DEFAULT_MODEL_NAME)
    p.add_argument("--eval-max-samples", type=int, default=32)
    p.add_argument("--wait-for-bundle", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        res = run_v4_6_self_test()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    resolved_lineage = resolve_lineage_id(args.lineage_id, args.state_tag)
    payload = {
        "dry_run": bool(args.dry_run),
        "lineage_id": resolved_lineage,
        "daemon_cmd": build_v4_6_daemon_command(
            session=args.session,
            state_tag=args.state_tag,
            lineage_id=resolved_lineage,
            bundle_tar=args.bundle_tar,
            remote_bundle=args.remote_bundle,
            remote_base=args.remote_base,
            work_root=args.work_root,
            model_name=args.model_name,
            eval_max_samples=args.eval_max_samples,
            wait_for_bundle=bool(args.wait_for_bundle),
        ),
        "hotstart_relay_cmd": build_v4_6_hotstart_relay_command(
            work_root=args.work_root,
            model_name=args.model_name,
            lineage_id=resolved_lineage,
            eval_max_samples=args.eval_max_samples,
        ),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
