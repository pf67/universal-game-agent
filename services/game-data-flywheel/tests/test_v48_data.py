"""CPU-only assembly and supervisor contract tests with temporary synthetic inputs."""

from __future__ import annotations

import copy
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from test_v47_bundle_assembler import _make_v32_sample, _write_unique_png

from flywheel.epistemic_activation_seed import build_v47_epistemic_activation_seed_pack
from flywheel.epistemic_routes import audit_route_coverage, valid_two_hop_target
from flywheel.exporter.v47_bundle_assembler import V47BundleConfig, _cli_main, assemble_v47_bundle

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parents[1]
RESERVED = ("staffer_case", "touhou_monster_td", "sky_and_earth")


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class TestV48Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        pack = build_v47_epistemic_activation_seed_pack(tmp.name)
        cls.seed_path = Path(pack["seed_jsonl"])
        cls.seed = _rows(cls.seed_path)
        cls.hops = [r for r in cls.seed if "gate5" in r.get("sash_meta", {})]

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "base"
        self.out = self.root / "out"
        self.manifest = self.out / "v4_7_manifest.json"
        for i, split in enumerate(("train", "val", "val_full", "dpo", "dpo_val"), 1):
            rel = f"images/anchor-{i}.png"
            _write_unique_png(self.base / rel, (i, 100, 60))
            row = _make_v32_sample(
                img_rel=rel, game_id="generic", group_key=f"anchor-{i}:ep", tier="tier1_direct",
                step_idx=i, is_dpo=split.startswith("dpo"),
            )
            _write(self.base / f"atomic_v4_6_{split}.jsonl", [row])

    def test_default_and_explicit_holdout_reuse_atomic_split(self) -> None:
        self.assertEqual(V47BundleConfig().new_event_val_ratio, 0.15)
        self.assertEqual(V47BundleConfig.load_default().new_event_val_ratio, 0.15)
        self.assertEqual(V47BundleConfig.from_dict({}).new_event_val_ratio, 0.15)
        for ratio, n in ((0.15, 1), (0.25, 2)):
            with self.subTest(ratio=ratio):
                cfg = None if ratio == 0.15 else V47BundleConfig.from_dict({"new_event_val_ratio": ratio})
                report = assemble_v47_bundle(
                    out_dir=self.out, v46_base_dir=self.base, epistemic_seed_jsonl=self.seed_path, cfg=cfg,
                )
                self.assertEqual(len(report["anti_leakage"]["new_heldout_val_events"]), n)
                self.assertTrue(report["anti_leakage"]["zero_leakage_verified"])
                for split in ("val_fast", "val_full"):
                    evidence = report["route_coverage"][split]
                    self.assertEqual(evidence["status"], "PASS")
                    self.assertEqual(evidence["denominators"], {
                        "activation_recall": 3 * n, "exact_capability_accuracy": 3 * n,
                        "restraint_specificity": n, "post_tool_act_rate": n,
                        "two_hop_authorized_recall": n, "unauthorized_escalation_rate": 2 * n,
                    })
                def events(split: str) -> set[str]:
                    return {
                        (r.get("sash_meta") or r["dpo_meta"])["run_id"]
                        for r in _rows(self.out / f"atomic_v4_7_{split}.jsonl")
                        if (r.get("sash_meta") or r["dpo_meta"])["run_id"].startswith("v47_seed_")
                    }
                held = events("val")
                self.assertEqual(len(held), n)
                self.assertEqual(held, events("val_full"))
                self.assertEqual(held, events("dpo_val"))
                self.assertFalse(held & (events("train") | events("dpo")))
                self.assertEqual(len(events("train")), 8 - n)

    def test_cli_zero_overrides_config_and_training_cannot_fill_validation_gaps(self) -> None:
        caps = self.root / "caps.json"
        caps.write_text('{"new_event_val_ratio":0.25}', encoding="utf-8")
        archive = self.root / "bundle.tar"
        args = ["--out-dir", str(self.out), "--v46-base-dir", str(self.base), "--epistemic-seed-jsonl",
                str(self.seed_path), "--cap-config-json", str(caps), "--pack-tar", str(archive)]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(_cli_main(args), 0)
        self.assertTrue(archive.is_file())
        with self.assertRaisesRegex(RuntimeError, "INSUFFICIENT_EVIDENCE:val_fast"):
            _cli_main([*args, "--new-event-val-ratio", "0"])
        report = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertFalse(report["gate_passed"])
        self.assertEqual(report["config"]["new_event_val_ratio"], 0)
        self.assertEqual(report["anti_leakage"]["new_heldout_val_events"], [])
        self.assertFalse(archive.exists())
        self.assertFalse(list(self.out.glob("*.jsonl")))
        for split in ("val_fast", "val_full"):
            evidence = report["route_coverage"][split]
            self.assertEqual(evidence["status"], "INSUFFICIENT_EVIDENCE")
            self.assertEqual(set(evidence["denominators"].values()), {0})

    def test_validation_splits_and_each_route_are_independent(self) -> None:
        # A complete full split must not rescue a fast split missing just the legal hop.
        event = [r for r in self.seed if r.get("sash_meta", {}).get("run_id") == "v47_seed_s01"]
        shutil.copytree(self.seed_path.parent, self.base, dirs_exist_ok=True)
        _write(self.base / "atomic_v4_6_val_full.jsonl", event)
        _write(self.base / "atomic_v4_6_val.jsonl", [r for r in event if not r["sash_meta"].get("two_hop_authorized")])
        with self.assertRaisesRegex(RuntimeError, "INSUFFICIENT_EVIDENCE:val_fast:two_hop_authorized_recall"):
            assemble_v47_bundle(out_dir=self.out, v46_base_dir=self.base)
        report = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(report["route_coverage"]["val_full"]["status"], "PASS")
        self.assertEqual(report["route_coverage"]["val_fast"]["missing"], ["two_hop_authorized_recall"])
        self.assertEqual(audit_route_coverage([r for r in self.seed if "rejected_response" in r])["status"],
                         "INSUFFICIENT_EVIDENCE")
        without_search = [r for r in event if r["sash_meta"].get("expected_capability") != "epistemic.search"]
        self.assertEqual(audit_route_coverage(without_search)["missing"], ["epistemic.search"])

    def test_mandatory_denylist_across_base_staging_seed_and_extra(self) -> None:
        staging = self.root / "staging"
        staging.mkdir()
        extra = self.root / "extra.jsonl"
        sources = [
            (self.base / "atomic_v4_6_train.jsonl", "game_id"),
            (self.base / "atomic_v4_6_dpo.jsonl", "game"),
            (staging / "v47_trials_courtroom_candidates.jsonl", "group_key"),
            (staging / "v47_m12_400_breakthrough_candidates.jsonl", "run_id"),
            (staging / "v47_unified_m13_m14_candidates.jsonl", "trajectory_id"),
            (staging / self.seed_path.name, "images"),
            (extra, "gameId"),
        ]
        for source, field in sources:
            rows = _rows(source) if source.is_file() else []
            for i, slug in enumerate(RESERVED):
                for dpo in ([source.name.endswith("_dpo.jsonl")] if source.parent == self.base else [False, True]):
                    row = _make_v32_sample(
                        img_rel="images/anchor-1.png", game_id="unknown" if field == "group_key" else "other",
                        group_key=f"new-{i}:ep", tier="tier1_direct", step_idx=20 + i, is_dpo=dpo,
                    )
                    alias = slug.upper().replace("_", "-")
                    if field == "images":
                        row["images"].append(f"images\\v47_{alias}\\frame.png")
                    elif field == "gameId":
                        row[field] = slug
                    else:
                        meta = row.get("sash_meta") or row["dpo_meta"]
                        meta[field] = slug if field == "game_id" else f"desktop_{alias}:match-01"
                    rows.append(row)
            _write(source, rows)
        # A replacement caps file, including an empty denylist, cannot weaken isolation.
        cfg = V47BundleConfig.from_dict({"family_cap_rules": [], "zero_shot_holdouts": [], "new_event_val_ratio": 0})
        with self.assertRaisesRegex(RuntimeError, "zero_shot_training_denied"):
            assemble_v47_bundle(out_dir=self.out, v46_base_dir=self.base, v47_staging_dir=staging,
                                extra_harvest_jsonls=[extra], cfg=cfg)
        report = json.loads(self.manifest.read_text(encoding="utf-8"))
        denied = report["zero_shot_training_denied"]
        self.assertEqual(denied, {
            "v46_base_train": 3, "v46_base_dpo": 3, "v47_m10_courtroom": 6, "v47_m12_breakthrough": 6,
            "v47_m13_m14_unified": 6, "v47_epistemic_seed": 6, "extra_harvest_01_extra": 6,
        })
        self.assertFalse(report["gate_passed"])
        self.assertFalse(list(self.out.glob("*.jsonl")))

    def test_only_immutable_validation_may_contain_reserved_games(self) -> None:
        for name, game in zip(("val", "val_full", "dpo_val"), RESERVED):
            path = self.base / f"atomic_v4_6_{name}.jsonl"
            row, = _rows(path)
            (row.get("sash_meta") or row["dpo_meta"])["game_id"] = game
            _write(path, [row])
        path = self.base / "atomic_v4_6_train.jsonl"
        row, = _rows(path)
        row["sash_meta"]["game_id"] = "sky_and_earthquake"
        _write(path, [row])
        report = assemble_v47_bundle(out_dir=self.out, v46_base_dir=self.base, epistemic_seed_jsonl=self.seed_path)
        self.assertEqual(report["zero_shot_training_denied"], {})
        self.assertTrue(report["gate_passed"])
        for name, game in zip(("val", "val_full", "dpo_val"), RESERVED):
            first = _rows(self.out / f"atomic_v4_7_{name}.jsonl")[0]
            self.assertEqual((first.get("sash_meta") or first["dpo_meta"])["game_id"], game)

    def test_conflicting_metadata_and_source_path_fail_an_otherwise_valid_bundle(self) -> None:
        dpo_path = self.base / "atomic_v4_6_dpo.jsonl"
        original, = _rows(dpo_path)
        conflict = copy.deepcopy(original)
        conflict["sash_meta"] = {"game_id": RESERVED[0]}
        _write(dpo_path, [original, conflict])
        extra = self.root / f"export_{RESERVED[1]}.jsonl"
        _write(extra, [original])
        with self.assertRaisesRegex(RuntimeError, "zero_shot_training_denied"):
            assemble_v47_bundle(out_dir=self.out, v46_base_dir=self.base, epistemic_seed_jsonl=self.seed_path,
                                extra_harvest_jsonls=[extra])
        report = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.assertEqual(len(report["gate_failures"]), 1)
        self.assertEqual(sorted(report["zero_shot_training_denied"].values()), [1, 1])
        self.assertFalse(list(self.out.glob("*.jsonl")))

    def test_untrusted_labels_and_tampered_gate5_evidence_are_rejected(self) -> None:
        positive, early, repeat = self.hops[:3]
        self.assertEqual(len(self.hops), 24)
        self.assertTrue(all(valid_two_hop_target(r) for r in self.hops))
        for update in (
            {"two_hop_authorized": "true"}, {"two_hop_authorized": False}, {"two_hop_authorized": None},
            {"epistemic_route": "two_hop_unauthorized"}, {"gate5": {}},
        ):
            row = copy.deepcopy(positive)
            row["sash_meta"].update(update)
            self.assertFalse(valid_two_hop_target(row))
            self.assertIn("two_hop_authorized_recall", audit_route_coverage([row])["missing"])
        for update in (
            {"settled": False}, {"hypotheses": ["testing"]}, {"hasMentorAdapter": False},
            {"attemptedLocalProbes": []},
            {"current": early["sash_meta"]["gate5"]["current"]}, {"current": repeat["sash_meta"]["gate5"]["current"]},
        ):
            row = copy.deepcopy(positive)
            row["sash_meta"]["gate5"].update(update)
            self.assertFalse(valid_two_hop_target(row))
        for sample, wrong in ((early, positive), (repeat, positive), (positive, early)):
            row = copy.deepcopy(sample)
            row["messages"][-1] = wrong["messages"][-1]
            self.assertFalse(valid_two_hop_target(row))
        swapped = copy.deepcopy(positive)
        swapped["messages"][1] = early["messages"][1]
        self.assertFalse(valid_two_hop_target(swapped))
        bad = copy.deepcopy(positive)
        bad["sash_meta"]["two_hop_authorized"] = False
        bad["images"] = ["images/anchor-1.png"]
        _write(self.base / "atomic_v4_6_train.jsonl", [bad])
        with self.assertRaisesRegex(RuntimeError, "invalid_two_hop_target:train_sft"):
            assemble_v47_bundle(out_dir=self.out, v46_base_dir=self.base)

    @unittest.skipUnless(shutil.which("node") and (REPO / "node_modules/tsx").is_dir()
                         and (REPO / "packages/game-agent-core/node_modules/valibot").is_dir(),
                         "requires local Node, tsx and game-agent-core dependencies")
    def test_replay_all_follow_ups_through_real_gate5(self) -> None:
        subprocess.run(
            ["node", "--import", "tsx", "tests/replay_gate5.ts"], cwd=SERVICE,
            input=json.dumps([row["sash_meta"] for row in self.hops]), text=True, check=True,
        )
