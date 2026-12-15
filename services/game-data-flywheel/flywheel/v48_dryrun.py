"""Offline, image-reference-only rehearsal of the existing event-level assembly."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from colab.eval_qwen4_atomic import aggregate_epistemic_metrics, score_epistemic_route
from flywheel.epistemic_activation_seed import build_v47_epistemic_activation_seed_pack
from flywheel.epistemic_routes import GATE5_CASES, audit_route_coverage, valid_two_hop_target
from flywheel.exporter.atomic_sft_packer import audit_atomic_sample_m2_6, validate_atomic_sft_reply
from flywheel.exporter.v46_bundle_assembler import (
    _extract_meta,
    _read_jsonl,
    _sha256_file,
    _write_jsonl,
    verify_v46_cross_split_zero_leakage,
)
from flywheel.exporter.v47_bundle_assembler import (
    V47BundleConfig,
    _is_held_out,
    assemble_v47_bundle,
    blank_color,
    classify_primary_capability,
    holdout_patterns,
    recover_game_id_from_metadata,
)
from flywheel.harvest_m13_v47_campaigns import scan_secret_leaks
from flywheel.harvest_waves import Row, harvest_waves

_SPLITS = {"train_sft": "train", "dpo_train": "dpo", "val_fast": "val",
           "val_full": "val_full", "dpo_val": "dpo_val"}
_STAGING = ("v47_trials_courtroom_candidates", "v47_m12_400_breakthrough_candidates",
            "v47_unified_m13_m14_candidates")


def _historical_extras(bundle: Path) -> list[Row]:
    """Recover only previously admitted extra harvests, never old seeds or boosts."""
    unique: dict[str, Row] = {}
    for split in ("train", "dpo"):
        path = bundle / f"atomic_v4_7_{split}.jsonl"
        if not path.is_file():
            raise ValueError("Missing historical split")
        for row in _read_jsonl(path):
            if not str(_extract_meta(row).get("v4_7_source_tag")).startswith("extra_harvest_"):
                continue
            if scan_secret_leaks(row):
                raise ValueError("Historical extra failed secret scan")
            for i, rel in enumerate(row["images"]):
                frame = (bundle / rel).resolve()
                if not frame.is_relative_to(bundle) or not frame.is_file():
                    raise ValueError("Historical extra missing local image")
                row["images"][i] = str(frame)
            if unique.setdefault(row["sample_id"], row) != row:
                raise ValueError("Conflicting historical sample IDs")
    if not unique:
        raise ValueError("No historical extra harvests found")
    return list(unique.values())


def _gold_metrics(rows: list[Row]) -> Row:
    # Feed the parsed assistant target itself to the existing offline evaluator.
    # Neither an inference client nor a model is constructed here.
    records = []
    for row in rows:
        parsed = validate_atomic_sft_reply(row["messages"][-1]["content"], strict_json=True)
        records.append({"score": {"epistemic_routing": score_epistemic_route(row, parsed)}})
    return aggregate_epistemic_metrics(records)


def _distribution(rows: list[Row]) -> Row:
    games, genres, capabilities = Counter(), Counter(), Counter()
    for row in rows:
        game = recover_game_id_from_metadata(row)[0]
        genre = _extract_meta(row).get("genre")
        if not genre:
            tokens = re.split(r"[-_]", game.lower())
            genre = next((k for k in ("jrpg", "rpg", "deckbuilder", "avg", "td", "card", "puzzle")
                          if k in tokens), "unclassified")
        games[game] += 1
        genres[genre] += 1
        capabilities[classify_primary_capability(row)] += 1

    def ratios(counts: Counter) -> Row:
        return {k: {"count": n, "pct": round(100 * n / len(rows), 3)} for k, n in counts.most_common()}

    return {"game": ratios(games), "genre": ratios(genres), "capability": ratios(capabilities)}


def _audit_wave_evidence(splits: dict[str, list[Row]], hashes: dict[str, str], candidates: list[Row]) -> Row:
    evidence = {"train": set(), "val": set()}
    original = {r["sample_id"]: r for r in candidates}
    contexts = set()
    invalid = 0
    for name, rows in splits.items():
        keys = evidence["train" if name in ("train_sft", "dpo_train") else "val"]
        for r in rows:
            keys.update(hashes[im] for im in r["images"])
            meta = _extract_meta(r)
            if meta.get("source") not in ("wave_raw_turn", "wave_preference"):
                continue
            source = original.get(r["sample_id"])
            keys.update(meta["wave_evidence"])
            if (not source or _extract_meta(source)["wave_evidence"] != meta["wave_evidence"]
                    or hashes[r["images"][0]] not in meta["wave_evidence"]):
                invalid += 1
                continue
            if meta["source"] != "wave_preference":
                continue
            context = meta["decision_context"]
            if (context in contexts or name not in ("dpo_train", "dpo_val")
                    or source["messages"] != r["messages"] or source["rejected_response"] != r["rejected_response"]
                    or not audit_atomic_sample_m2_6(r, expect_dpo=True)["ok"]):
                invalid += 1
            contexts.add(context)
            for side, reply in (("chosen", r["messages"][-1]["content"]), ("rejected", r["rejected_response"])):
                proof = meta[side]
                if (proof != source["dpo_meta"][side] or proof["episode"] != meta["run_id"]
                        or proof["canonical_progress"] is not (side == "chosen")
                        or proof["reply_sha256"] != hashlib.sha256(reply.encode()).hexdigest()
                        or not {proof["before_sha256"], proof["after_sha256"]} <= keys):
                    invalid += 1
    return {"evidence_overlap": len(evidence["train"] & evidence["val"]), "invalid_wave_rows": invalid}


def _blank_frames(splits: dict[str, list[Row]], sources: dict[str, Path], hashes: dict[str, str]) -> Row:
    """Reopen referenced images once per file hash, including inherited splits."""
    checked = {}
    hits = Counter()
    for name, rows in splits.items():
        for row in rows:
            for im in row["images"]:
                key = hashes[im]
                if key not in checked:
                    with Image.open(sources[im]) as image:
                        checked[key] = blank_color(image.convert("RGB"))
                if checked[key]:
                    hits[f"{name}:{checked[key]}"] += 1
    return {"unique_checked": len(checked), "hits": dict(hits)}


def _readback(bundle: Path, manifest: Row, sources: dict[str, Path], matches: list[Row],
              seed_rows: list[Row]) -> Row:
    splits = {key: _read_jsonl(bundle / f"atomic_v4_7_{name}.jsonl") for key, name in _SPLITS.items()}
    counts = manifest["counts"]
    expected = ("train_sft_exposure", "dpo_train_exposure", "val_fast_total", "val_full_total", "dpo_val_total")
    if any(len(rows) != counts[key] or not rows for rows, key in zip(splits.values(), expected)):
        raise ValueError("Disk split counts disagree with assembly")
    cache: dict[Path, str] = {}
    hashes = {im: _sha256_file(sources[im], cache) for rows in splits.values() for r in rows for im in r["images"]}
    wave_audit = _audit_wave_evidence(splits, hashes, _read_jsonl(bundle.parent / "wave_candidates.jsonl"))
    blanks = _blank_frames(splits, sources, hashes)
    isolation = verify_v46_cross_split_zero_leakage(**splits, img_plan=sources, img_plan_sha=hashes, sha_cache=cache)
    training = splits["train_sft"] + splits["dpo_train"]
    leaks = {game: sum(_is_held_out(row, bundle, pattern) for row in training)
             for game, pattern in holdout_patterns().items()}
    secrets = {k: sum(bool(scan_secret_leaks(r)) for r in rs) for k, rs in splits.items()}
    coverage = {k: audit_route_coverage(splits[k]) for k in ("val_fast", "val_full")}
    gold = {k: _gold_metrics(splits[k]) for k in coverage}
    by_episode = defaultdict(list)
    seed_ids = {r["sample_id"] for r in seed_rows}
    seed_exposures = {}
    seed_unique = {}
    for name, rows in splits.items():
        seed_exposures[name] = sum(r["sample_id"] in seed_ids for r in rows)
        seed_unique[name] = len({r["sample_id"] for r in rows if r["sample_id"] in seed_ids})
        for row in rows:
            meta = _extract_meta(row)
            if meta.get("source") in ("wave_raw_turn", "wave_preference"):
                by_episode[meta.get("capture_id", meta["run_id"])].append((name, row))
    for m in matches:
        emitted = by_episode[m.get("capture_id", m["episode"])]
        m["split_exposures"] = {k: sum(s == k for s, r in emitted) for k in splits}
        unique = {r["sample_id"]: _extract_meta(r) for _, r in emitted if "sash_meta" in r}
        stats = m["dpo"]
        stats["train"] = m["split_exposures"]["dpo_train"]
        stats["val"] = m["split_exposures"]["dpo_val"]
        stats["discarded"] = stats["discovered"] - stats["train"] - stats["val"]
        filtered = stats["candidates"] - stats["train"] - stats["val"]
        if filtered:
            stats["pair_drops"]["assembly_filter"] = filtered
        m["emitted_unique"] = len(unique)
        m["emitted_reasons"] = dict(Counter(meta["selection_reason"] for meta in unique.values()))
        m["emitted_steps"] = sorted({meta["step_index"] for meta in unique.values()})
        if m["quarantine"] and m.get("game_id"):
            m["same_game_training_rows"] = sum(recover_game_id_from_metadata(r)[0] == m["game_id"] for r in training)
    quarantine_leaks = sum(sum(m["split_exposures"].values()) for m in matches if m["quarantine"])
    stalled_leaks = sum(len(set(m["emitted_steps"]).intersection(m.get("stalled_steps", []))) for m in matches)
    passed = (manifest["gate_passed"] and isolation["zero_leakage_verified"]
              and not any(wave_audit.values()) and not blanks["hits"]
              and all(valid_two_hop_target(r) for rows in splits.values() for r in rows)
              and all(metrics["two_hop_authorized_recall"]["denominator"] >= 4
                      and metrics["unauthorized_escalation_rate"]["denominator"] >= 8
                      and metrics["unauthorized_escalation_rate"]["numerator"] == 0 for metrics in gold.values())
              and manifest["anti_leakage"]["zero_leakage_verified"]
              and coverage == manifest["route_coverage"] and not any(leaks.values())
              and not any(secrets.values()) and not quarantine_leaks and not stalled_leaks
              and all(v["denominator"] == coverage[split]["denominators"][metric] > 0
                      for split, metrics in gold.items() for metric, v in metrics.items()))
    return {
        "gate_passed": passed, "zero_leakage_verified": isolation["zero_leakage_verified"],
        "readback": isolation, "zero_shot_training_leaks": leaks, "secret_leaks_by_split": secrets,
        "quarantine_leaks": quarantine_leaks, "stalled_step_leaks": stalled_leaks,
        "quarantined_matches": sum(bool(m["quarantine"]) for m in matches),
        "route_coverage": coverage, "gold_self_score": gold, "model_inference": False,
        "seed_exposures": seed_exposures, "seed_unique": seed_unique, "wave_audit": wave_audit,
        "blank_frames": blanks,
        "wave_dpo": {k: sum(m["dpo"][k] for m in matches)
                     for k in ("discovered", "candidates", "train", "val", "discarded")},
        "distribution": {name: _distribution(rows) for name, rows in splits.items()},
    }


def run_dryrun(*, waves: list[Path], base: Path, staging: Path, out: Path,
               historical_bundle: Path | None = None, previous: Path | None = None,
               completed_matches: tuple[Path, ...] = ()) -> Row:
    out = out.resolve()
    roots = [base, staging, *waves, *completed_matches] + ([historical_bundle] if historical_bundle else [])
    if previous:
        roots.append(previous.parent)
    if any(out.is_relative_to(p.resolve()) or p.resolve().is_relative_to(out) for p in roots):
        raise ValueError("Output overlaps a read-only input")
    inputs = [base / f"atomic_v4_6_{s}.jsonl" for s in _SPLITS.values()]
    inputs.extend(staging / f"{s}.jsonl" for s in _STAGING)
    if not all(p.is_file() and p.stat().st_size for p in inputs):
        raise ValueError("Incomplete baseline or staging set")
    candidates, matches = harvest_waves(waves, completed_matches=completed_matches)
    extras, historical = [], []
    if historical_bundle:
        historical = _historical_extras(historical_bundle.resolve())
        extras.append(out / "historical_extras.jsonl")
        _write_jsonl(extras[-1], historical)
    extras.append(out / "wave_candidates.jsonl")
    _write_jsonl(extras[-1], candidates)
    audit = build_v47_epistemic_activation_seed_pack(out / "seed")
    seed = Path(audit["seed_jsonl"])
    seed_rows = _read_jsonl(seed)
    cases = defaultdict(Counter)
    for row in seed_rows:
        meta = _extract_meta(row)
        if "gate5" in meta:
            cases[meta["run_id"]][meta["gate5"]["case"]] += 1
    if (not audit["all_gates_passed"] or len(seed_rows) != audit["total_emitted"] or scan_secret_leaks(seed_rows)
            or len(cases) != audit["scenario_count"] or not 24 <= len(cases) <= 32
            or any(group != Counter(GATE5_CASES.keys()) for group in cases.values())):
        raise ValueError("Invalid activation seed pack")
    cfg = V47BundleConfig.load_default()
    cfg.materialize_images = False
    cfg.filter_blank_images = True
    cfg.new_event_val_ratio = 0.15
    cfg.stratify_seed_events = True
    sources: dict[str, Path] = {}
    bundle = out / "splits"
    report = {
        "schema": "v48_dryrun.v2", "new_event_val_ratio": cfg.new_event_val_ratio,
        "stratify_seed_events": cfg.stratify_seed_events,
        "matches": matches, "wave_candidates": len(candidates), "seed_rows": len(seed_rows),
        "additional_completed_matches": len(completed_matches),
        "seed_scenarios": len(cases), "seed_cases": dict(sum(cases.values(), Counter())),
        "seed_domains": dict(Counter(s["domain_kind"] for s in audit["per_scenario_audits"])),
        "historical_input_rows": {p.stem: len(_read_jsonl(p)) for p in inputs},
        "historical_extra_unique": len(historical),
        "gate_passed": False, "training_budget_met": False,
    }
    try:
        assemble_v47_bundle(out_dir=bundle, v46_base_dir=base, v47_staging_dir=staging, extra_harvest_jsonls=extras,
                            epistemic_seed_jsonl=seed, cfg=cfg, image_sources=sources)
    except RuntimeError as exc:
        if "fail-closed gate rejected assembly" not in str(exc):
            raise
    manifest = json.loads((bundle / "v4_7_manifest.json").read_text(encoding="utf-8"))
    counts = manifest["counts"]
    report.update(counts=counts, gate_failures=manifest["gate_failures"], drop_stats=manifest["drop_stats"],
                  assembler_gate_passed=manifest["gate_passed"], route_coverage=manifest["route_coverage"],
                  held_out_events=len(manifest["anti_leakage"]["new_heldout_val_events"]),
                  by_tier={k: v["by_tier"] for k, v in manifest["five_dimensional_distributions"].items()},
                  cap_drop_stats=manifest["cap_drop_stats"],
                  sources=[{k: v for k, v in source.items() if k != "path"}
                           for source in manifest["ingested_new_sources"]])
    if manifest["gate_passed"]:
        report.update(_readback(bundle, manifest, sources, matches, seed_rows))
        if previous:
            old = json.loads(previous.read_text(encoding="utf-8-sig"))
            report["previous"] = {k: old[k] for k in ("counts", "seed_exposures", "gold_self_score")}
            report["previous"]["wave_dpo"] = sum(m["split_exposures"]["dpo_train"] for m in old["matches"])
        report["training_budget_met"] = (counts["train_sft_exposure"] == cfg.sft_exposure_target
                                         and counts["dpo_train_exposure"] == cfg.dpo_exposure_target)
    if scan_secret_leaks(report):
        raise ValueError("Report secret gate failed")
    (out / "v48_dryrun_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "v48_dryrun_summary.md").write_text(_summary(report), encoding="utf-8")
    return report


def _summary(report: Row) -> str:
    counts = report["counts"]
    matches = report["matches"]
    summary = [
        "# V4.8 离线试组装", "",
        f"组装器门禁 **{report['assembler_gate_passed']}**，回读门禁 **{report['gate_passed']}**。"
        "未运行模型，未复制历史图片，未生成归档。", "",
        f"V4.6 共 {sum(v for k, v in report['historical_input_rows'].items() if k.startswith('atomic_'))} 行"
        "（五个文件含重叠留出）。V4.7 使用三份标准候选，不重复导入 Phase 5 或旧种子。"
        f"从历史包按来源回收 {report['historical_extra_unique']} 条去重额外样本，仅覆盖历史已入选部分。"
        f"本次加入 {report['wave_candidates']} 条实采候选与 {report['seed_rows']} 条种子。"
        f"另行指定的已结束局为 {report['additional_completed_matches']} 局。", "",
        f"事件按来源分层，种子和其他事件沿用同一固定随机序列，整事件留出 15%，共 {report['held_out_events']} 个。"
        "按来源分配名额，不按得分抽样。", "",
    ]
    if not report["assembler_gate_passed"]:
        return "\n".join(summary + ["组装器拒绝落盘，无法回读。" + "、".join(report["gate_failures"]), ""])
    old = report.get("previous")
    if old:
        summary += ["## 与上次试组装对比", "",
                    "|训练口径|旧值|本次|变化|", "|---|---:|---:|---:|"]
        for prefix, label in (("train_sft", "SFT"), ("dpo_train", "DPO")):
            for field, title in (("exposure", "曝光"), ("unique", "唯一"), ("gap", "预算缺口")):
                a, b = [(c[f"{prefix}_budget_target"] - c[f"{prefix}_exposure"] if field == "gap"
                         else c[f"{prefix}_{field}"]) for c in (old["counts"], counts)]
                summary.append(f"|{label} {title}|{a}|{b}|{b-a:+}|")
        for label, a, b in (
            ("实采同上下文 DPO", old["wave_dpo"], report["wave_dpo"]["train"]),
            ("本批种子 DPO", old["seed_exposures"]["dpo_train"], report["seed_exposures"]["dpo_train"]),
            ("其他历史 DPO", old["counts"]["dpo_train_exposure"] - old["seed_exposures"]["dpo_train"] - old["wave_dpo"],
             counts["dpo_train_exposure"] - report["seed_exposures"]["dpo_train"] - report["wave_dpo"]["train"]),
        ):
            summary.append(f"|{label} 曝光|{a}|{b}|{b-a:+}|")
        summary += ["", "实采只计本轮从原始轨迹中确认的偏好对。历史来源按差额统计，不能推断其中有多少是真实同上下文对。"
                    "新增事件改变了固定随机序列中的留出成员，历史行的去重、碰撞过滤及加权曝光也会变化。", ""]
    summary += [
        "## 收割与去向", "",
        "|局|原始步|过滤或隔离步|候选行|入选唯一样本|训练曝光|快速留出|完整留出|入选 consult|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in matches:
        splits = m["split_exposures"]
        summary.append(f"|{m['tag']}|{m['steps']}|{m['steps']-m['kept_steps']}|{m['candidates']}|"
                       f"{m['emitted_unique']}|{splits['train_sft']}|{splits['val_fast']}|{splits['val_full']}|"
                       f"{m['emitted_reasons'].get('epistemic.consult', 0)}|")
    summary += ["", "动作按步过滤，工具请求另计。入选按 sample_id 去重，训练曝光含加权副本。快速、完整留出有重叠。"
                "只收有执行回执的首次场景调用，不把建议内容或无效后续动作作为答案。", ""]
    for m in matches:
        details = m["quarantine"] or "，".join(f"{k} {v}" for k, v in m["action_drops"].items()) or "无动作剔除"
        summary.append(f"- {m['tag']}（{m['summary_source']}）{details}。"
                       f"候选至入选减少 {m['candidates'] - m['emitted_unique']} 行。")
    summary += ["", "### 实采同上下文偏好对", "",
                "发现数按同时有合格正负响应的决策上下文去重，每个上下文最多一对。各侧淘汰按步计，未配对不算已发现对。", "",
                "|局|合格正侧|合格负侧|发现|训练|留出|对淘汰|淘汰原因和次数|",
                "|---|---:|---:|---:|---:|---:|---:|---|"]
    for m in matches:
        d = m["dpo"]
        sides = d.get("eligible_sides", {})
        reasons = "、".join(f"{k} {v}" for kind in ("side_drops", "pair_drops") for k, v in d[kind].items())
        summary.append(f"|{m['tag']}|{sides.get('chosen', 0)}|{sides.get('rejected', 0)}|{d['discovered']}|"
                       f"{d['train']}|{d['val']}|{d['discarded']}|{reasons}|")
    summary += ["", f"合成场景共 {report['seed_scenarios']} 个。"
                + "、".join(f"{k} {n}" for k, n in report["seed_domains"].items()) + "。",
                "各分支计数为 " + "、".join(f"{k} {n}" for k, n in report["seed_cases"].items()) + "。"
                "缺导师适配器时仍可降级到文本检索，单列为不可咨询，未计入全面拒绝的分母。",
                f"本批合成 DPO 唯一训练对 {report['seed_unique']['dpo_train']}，留出 {report['seed_unique']['dpo_val']}。"]
    drops = [f"{k} {v}" for k, v in report["drop_stats"].items() if ":blank_" in k]
    if drops:
        summary.append("训练候选的黑白屏过滤结果为 " + "、".join(drops) + "。历史固定留出不作改写。")
    summary += [
        "", "## 回读与金标证据", "",
        f"五个文件回读后重新计算 30 项交叉检查，零泄漏 **{report['zero_leakage_verified']}**。"
        f"隔离 {report['quarantined_matches']} 局，隔离局泄漏 {report['quarantine_leaks']}，"
        f"停滞步泄漏 {report['stalled_step_leaks']}，五份文件密钥命中 {sum(report['secret_leaks_by_split'].values())}。"
        "训练集零样本命中为 " + "、".join(f"{k} {v}" for k, v in report["zero_shot_training_leaks"].items()) + "。", "",
        f"复核图片 {report['blank_frames']['unique_checked']} 张，黑白屏命中 {report['blank_frames']['hits']}。"
        f"训练与留出证据交集 {report['wave_audit']['evidence_overlap']}，实采溯源错误 {report['wave_audit']['invalid_wave_rows']}。", "",
        "逐条解析验证集 SFT 的金标回复，以自身为预测，按离线路由评分器计算符合条件的分子与分母。"
        "未授权升级的分子为违规调用数。MEASURED 表示有金标证据，不代表模型准确率。", "",
        "|路由指标|val_fast 旧 → 新|val_full 旧 → 新|", "|---|---:|---:|",
    ]
    for metric in report["gold_self_score"]["val_fast"]:
        values = []
        for k in ("val_fast", "val_full"):
            v = report["gold_self_score"][k][metric]
            prior = old["gold_self_score"][k][metric] if old else None
            prefix = f"{prior['numerator']}/{prior['denominator']} → " if prior else ""
            values.append(f"{prefix}{v['numerator']}/{v['denominator']} {v['status']}")
        summary.append("|" + metric + "|" + "|".join(values) + "|")
    summary += ["", "## 训练数据规模", ""]
    for prefix, title in (("train_sft", "SFT"), ("dpo_train", "DPO")):
        actual, target = counts[prefix + "_exposure"], counts[prefix + "_budget_target"]
        summary.append(f"- {title} 曝光 {actual}/{target}，唯一 {counts[prefix + '_unique']}，缺 {target-actual}。")
    tiers = report["by_tier"]["train_sft"]
    summary += [f"- SFT 直接动作 {tiers.get('tier1_direct', {}).get('count', 0)} 行，深思 {tiers.get('tier2_escalated', {}).get('count', 0)} 行。",
                f"- 快速留出 {counts['val_fast_total']}，完整留出 {counts['val_full_total']}，"
                f"DPO 留出 {counts['dpo_val_total']}。", "",
                "游戏按恢复后的 game_id 统计，可能包含场景或数据源别名。品类优先使用 genre，缺失时按 ID 中的品类词归类，"
                "其余保留为 unclassified。百分比按各训练文件的曝光数计算。清单包含五份文件的完整分布。", ""]
    for dimension, title in (("game", "游戏（按 SFT 前十）"), ("genre", "品类")):
        left, right = [report["distribution"][s][dimension] for s in ("train_sft", "dpo_train")]
        keys = list(left)[:10] if dimension == "game" else list(dict.fromkeys([*left, *right]))
        summary += [f"|{title}|SFT 行数及占比|DPO 对数及占比|", "|---|---:|---:|"]
        for key in keys:
            cells = [d.get(key, {"count": 0, "pct": 0}) for d in (left, right)]
            summary.append(f"|{key}|" + "|".join(f"{v['count']} ({v['pct']}%)" for v in cells) + "|")
        summary.append("")
    if not report["gate_passed"] or not report["training_budget_met"]:
        genres = report["distribution"]["train_sft"]["genre"]
        scarce = [g for g in ("deckbuilder", "puzzle") if genres.get(g, {}).get("pct", 0) < 1]
        focus = "、".join(scarce) if scarce else "低占比品类"
        summary.append(f"暂不建议上卡。建议从 {focus} 补采 1–2 款非留出游戏，优先多局独立的直接动作和同上下文偏好对。"
                       "二跳场景为合成金标，仍需补采真实授权和拒绝事件。")
    return "\n".join(summary) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave", action="append", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--staging", required=True, type=Path)
    parser.add_argument("--historical-bundle", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--completed-match", action="append", default=[], type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = run_dryrun(waves=args.wave, base=args.base, staging=args.staging,
                        historical_bundle=args.historical_bundle, out=args.out, previous=args.previous,
                        completed_matches=tuple(args.completed_match))
    print(json.dumps({k: report[k] for k in ("gate_passed", "training_budget_met", "wave_candidates")}))
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
