"""V4.6 RC1 Bundle Assembler & Hard-Gate Auditor.

Pure-CPU, game-agnostic fusion assembler that merges:
1. Clean `V4.5` baseline splits (`atomic_v4_train.jsonl`, `atomic_v4_val.jsonl`,
   `atomic_v4_val_full.jsonl`, `atomic_v4_5_dpo.jsonl`, `atomic_v4_5_dpo_val.jsonl`)
2. `F1` live `v3.2` MRS harvest (`detoxed_recovery_sft.jsonl`, `repetition_guard_sft.jsonl`,
   `same_context_dpo.jsonl`)
3. `F2` strategic depth & active narrative retrieval staging (`narrative_retrieval_sft.jsonl`,
   `narrative_retrieval_dpo.jsonl`, `tactical_depth_sft.jsonl`, `tactical_depth_dpo.jsonl`)
4. Optional extra `M8.3.x` / future live harvest directories

Guarantees:
- 100% `audit_atomic_sample_m2_6` pass rate across every emitted SFT & DPO split
- Zero `decisionAudit` / legacy audit residuals and zero MRS directive leakage in SFT
- Three-level train/val anti-leakage gate (`group_key`, canonical episode/session ID, and exact
  image byte SHA-256 overlap == 0 across `train` vs `val_full` and `dpo_train` vs `val_full`/`dpo_val`)
- Content-verified independent image materialization (no symlinks, no hardlinks) + optional `.tar` packing
- Never modifies or overwrites upstream `V4.5` files (`atomic_v4_5_bundle.tar*`, `v4_5_atomic_staging/`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import tarfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

SERVICE_DIR = Path(__file__).resolve().parent.parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    _link_or_copy,
    audit_atomic_sample_m2_6,
)
from flywheel.exporter.meta_recovery_pipeline import find_mrs_directive_leaks  # noqa: E402

_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.I)
_ESCALATED_CATEGORY_PREFIXES = ("tier2_", "strategic_depth", "narrative_retrieval", "meta_recovery")


def check_tier_category_think_conflict(row: dict[str, Any]) -> dict[str, Any]:
    """Verify strict 3-way consistency among NON-EMPTY `meta.category`, `meta.tier`, and assistant `<think>` presence."""
    meta = _extract_meta(row)
    cat = str(meta.get("category") or "").strip().lower()
    tier = str(meta.get("tier") or "").strip().lower()
    msgs = row.get("messages") or []
    ast = str(msgs[2].get("content") or "") if len(msgs) >= 3 else ""
    ast_low = ast.lower()
    has_any_tag = ("<think>" in ast_low) or ("</think>" in ast_low)
    m = _THINK_RE.search(ast)
    has_nonempty_think = bool(m and m.group(1).strip())

    reasons: list[str] = []
    if not cat:
        reasons.append("missing_category")
    if has_any_tag and not has_nonempty_think:
        reasons.append("empty_or_dangling_think")
    expected_tier = "tier2_escalated" if has_nonempty_think else "tier1_direct"
    if tier != expected_tier:
        reasons.append(f"tier_mismatch:{tier or '<empty>'}!={expected_tier}")
    if cat.startswith("tier1_"):
        if tier != "tier1_direct" or has_any_tag:
            reasons.append(f"tier1_cat_conflict:{cat}:{tier}:think={has_any_tag}")
    elif any(cat.startswith(pref) for pref in _ESCALATED_CATEGORY_PREFIXES):
        if tier != "tier2_escalated" or not has_nonempty_think:
            reasons.append(f"tier2_cat_conflict:{cat}:{tier}:think={has_nonempty_think}")
    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "category": cat,
        "tier": tier,
        "has_nonempty_think": has_nonempty_think,
    }


def normalize_and_enforce_tier_consistency(
    row: dict[str, Any],
    *,
    allow_backfill_legacy_empty_category: bool = False,
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Sanitize legacy `category <-> meta.tier <-> <think>` drift or hard-reject broken/missing-category rows.

    Returns `(cleaned_row_or_None, drop_reason_or_None, was_repaired)`.
    """
    out = json.loads(json.dumps(row))
    meta_key = "sash_meta" if isinstance(out.get("sash_meta"), dict) else ("dpo_meta" if isinstance(out.get("dpo_meta"), dict) else None)
    if meta_key is None:
        out["sash_meta"] = {}
        meta_key = "sash_meta"
    meta = out[meta_key]

    msgs = out.get("messages") or []
    ast = str(msgs[2].get("content") or "") if len(msgs) >= 3 else ""
    ast_low = ast.lower()
    has_any_tag = ("<think>" in ast_low) or ("</think>" in ast_low)
    m = _THINK_RE.search(ast)
    has_nonempty_think = bool(m and m.group(1).strip())

    if has_any_tag and not has_nonempty_think:
        return None, "tier_conflict_empty_think", False

    canonical_tier = "tier2_escalated" if has_nonempty_think else "tier1_direct"
    raw_tier = str(meta.get("tier") or "").strip().lower()
    raw_cat = str(meta.get("category") or "").strip()
    cat_low = raw_cat.lower()

    tier_alias_map = {
        "1": "tier1_direct",
        "tier1": "tier1_direct",
        "tier1_direct": "tier1_direct",
        "2": "tier2_escalated",
        "tier2": "tier2_escalated",
        "tier2_deep": "tier2_escalated",
        "tier2_escalated": "tier2_escalated",
    }
    norm_old_tier = tier_alias_map.get(raw_tier, raw_tier)

    # Inherently escalated categories MUST have non-empty `<think>`
    if any(cat_low.startswith(pref) for pref in ("strategic_depth", "narrative_retrieval", "meta_recovery")):
        if not has_nonempty_think:
            return None, "tier_conflict_escalated_zero_think", False

    # Genuine corruption: tier label explicitly contradicts `<think>` presence
    if norm_old_tier == "tier2_escalated" and not has_nonempty_think:
        return None, "tier_conflict_tier2_zero_think", False
    if norm_old_tier == "tier1_direct" and has_nonempty_think:
        return None, "tier_conflict_tier1_has_think", False

    repaired = False
    if raw_tier != canonical_tier:
        meta["tier"] = canonical_tier
        repaired = True

    if not raw_cat:
        if not allow_backfill_legacy_empty_category:
            return None, "tier_conflict_missing_category", False
        surf = re.sub(r"[^a-z0-9_]+", "_", str(meta.get("surface") or "dom").strip().lower()).strip("_") or "dom"
        prefix = "tier2" if canonical_tier == "tier2_escalated" else "tier1"
        meta["category"] = f"{prefix}_{surf}"
        raw_cat = meta["category"]
        cat_low = raw_cat.lower()
        repaired = True

    # Repair stale V4.5 `apply_thinking_budget` category prefix drift where `meta.tier` already matched `<think>`
    if cat_low.startswith("tier1_") and canonical_tier == "tier2_escalated":
        meta["category"] = "tier2_" + raw_cat[len("tier1_") :]
        repaired = True
    elif cat_low.startswith("tier2_") and canonical_tier == "tier1_direct":
        meta["category"] = "tier1_" + raw_cat[len("tier2_") :]
        repaired = True

    chk = check_tier_category_think_conflict(out)
    if not chk["ok"]:
        return None, f"tier_conflict_post_check:{','.join(chk['reasons'])[:40]}", False
    return out, None, repaired


@dataclass
class V46BundleConfig:
    """Configurable, reproducible mixing and anti-leakage settings for `atomic_v4_6_bundle_rc1`."""

    seed: int = 20261213
    holdout_val_ratio: float = 0.10
    f1_detoxed_sft_weight: int = 3
    f1_guard_sft_weight: int = 1
    f1_same_ctx_dpo_weight: int = 3
    f2_narrative_tool_sft_weight: int = 4
    f2_narrative_post_sft_weight: int = 2
    f2_parser_sft_weight: int = 2
    f2_tactical_live_sft_weight: int = 2
    f2_tactical_dataset_sft_weight: int = 1
    f2_narrative_dpo_weight: int = 1
    f2_tactical_dpo_weight: int = 1
    materialize_images: bool = True
    verify_existing_images_sha256: bool = True
    shuffle_train: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "V46BundleConfig":
        if not isinstance(raw, dict):
            return cls()
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in raw.items() if k in known})


def _sha256_file(path: Path, cache: dict[Path, str]) -> str:
    resolved = path.resolve()
    cached = cache.get(resolved)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with resolved.open("rb") as fh:
        while True:
            chunk = fh.read(131072)
            if not chunk:
                break
            h.update(chunk)
    dig = h.hexdigest()
    cache[resolved] = dig
    return dig


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _extract_meta(row: dict[str, Any]) -> dict[str, Any]:
    m = row.get("sash_meta") if isinstance(row.get("sash_meta"), dict) else row.get("dpo_meta")
    return m if isinstance(m, dict) else {}


def _extract_group_key(row: dict[str, Any]) -> str:
    return str(_extract_meta(row).get("group_key") or "").strip()


def _normalize_episode_token(raw: str) -> str:
    """Normalize `raw:R:S`, `R:S`, `R/S`, `R\\S`, trailing `:e0` into one unified lowercase `r/s` canonical key."""
    s = str(raw or "").strip()
    if not s:
        return ""
    s = re.sub(r"^(?:raw|narr|tact|tact_ds|mrs|wt_v2|v46|v45|v44|v43|sash|human|dpo)[:/\\]+", "", s, flags=re.I)
    s = re.sub(r"[:/\\]e(?:\d+|legacy)$", "", s, flags=re.I)
    s = re.sub(r"[:\\/]+", "/", s).strip("/")
    return s.lower()


def _extract_canonical_episode_keys(row: dict[str, Any]) -> set[str]:
    """Extract ALL independent canonical episode keys for `row` without letting `group_key` shadow `(run_id, scenario_id)` / `episode_id` / `trajectory_id` (Astra P0).

    If two rows from the same episode carry `(run_id="R1", scenario_id="S1")` with different explicit
    `group_key` values (`"g1"` vs `"g2"`), BOTH emit `"r1/s1"` in their episode-key set so every
    anti-leakage filter and the 30-cell zero-leakage matrix catch the collision immediately!
    """
    m = _extract_meta(row)
    keys: set[str] = set()

    rid = str(m.get("run_id") or "").strip()
    sc = str(m.get("scenario_id") or "").strip()
    if rid:
        tok = _normalize_episode_token(f"{rid}/{sc}" if sc else rid)
        if tok:
            keys.add(tok)

    for field_name in ("episode_id", "trajectory_id", "session_id"):
        raw_v = str(m.get(field_name) or "").strip()
        if raw_v:
            tok = _normalize_episode_token(raw_v)
            if tok:
                keys.add(tok)

    gk = str(m.get("group_key") or "").strip()
    if gk:
        tok = _normalize_episode_token(gk)
        if tok:
            keys.add(tok)

    return keys


def _extract_canonical_episode_key(row: dict[str, Any]) -> str:
    """Return primary canonical episode key, prioritizing structural `(run_id, scenario_id)`/`episode_id`/`trajectory_id`/`session_id` over `group_key`."""
    m = _extract_meta(row)
    rid = str(m.get("run_id") or "").strip()
    sc = str(m.get("scenario_id") or "").strip()
    if rid:
        tok = _normalize_episode_token(f"{rid}/{sc}" if sc else rid)
        if tok:
            return tok
    for field_name in ("episode_id", "trajectory_id", "session_id"):
        raw_v = str(m.get(field_name) or "").strip()
        if raw_v:
            tok = _normalize_episode_token(raw_v)
            if tok:
                return tok
    gk = str(m.get("group_key") or "").strip()
    if gk:
        return _normalize_episode_token(gk)
    return ""


def _resolve_image_path(rel_img: str, roots: Sequence[Path]) -> Path | None:
    p = Path(rel_img)
    if p.is_file():
        return p
    for rt in roots:
        cand = rt / rel_img
        if cand.is_file():
            return cand
    return None


def _row_image_hashes(row: dict[str, Any], roots: Sequence[Path], sha_cache: dict[Path, str]) -> tuple[list[tuple[str, Path, str]], bool]:
    """Resolve and SHA-256 hash every image in `row`; returns `(list[(rel, src_path, sha256)], all_found)`."""
    imgs = [str(im).strip() for im in (row.get("images") or []) if str(im).strip()]
    resolved: list[tuple[str, Path, str]] = []
    for im in imgs:
        src = _resolve_image_path(im, roots)
        if src is None:
            return [], False
        resolved.append((im, src, _sha256_file(src, sha_cache)))
    return resolved, True


def _extract_reply_stats(row: dict[str, Any]) -> tuple[int, str, str]:
    msgs = row.get("messages") or []
    ast = str(msgs[2].get("content") or "") if len(msgs) >= 3 else ""
    m = _THINK_RE.search(ast)
    th_len = len(m.group(1).strip()) if m else 0
    body = _THINK_RE.sub("", ast).strip()
    mode = "unknown"
    cap = ""
    if body.startswith("{") and body.endswith("}"):
        try:
            rec = json.loads(body)
            if isinstance(rec, dict):
                mode = str(rec.get("mode") or "unknown")
                if mode == "tool_call":
                    cap = str(rec.get("capability") or "")
        except ValueError:
            mode = "parse_error"
    return th_len, mode, cap


def _has_decision_audit_residual(row: dict[str, Any]) -> bool:
    msgs = row.get("messages") or []
    usr = str(msgs[1].get("content") or "") if len(msgs) >= 2 else ""
    ast = str(msgs[2].get("content") or "") if len(msgs) >= 3 else ""
    rej = str(row.get("rejected_response") or "")
    if "OPEN DIAGNOSTIC ASSESSMENT:" in usr:
        return True
    if '"decisionAudit"' in ast or '"decisionAudit"' in rej:
        return True
    return False


def _deterministic_holdout_groups(
    group_keys: Sequence[str],
    *,
    ratio: float,
    seed: int,
    protected_train_groups: set[str] | None = None,
) -> set[str]:
    """Deterministically hold out a clean fraction of distinct group keys for validation."""
    uniq = sorted({g for g in group_keys if g and (not protected_train_groups or g not in protected_train_groups)})
    if len(uniq) < 2 or ratio <= 0.0:
        return set()
    n_hold = max(1, int(round(len(uniq) * min(0.4, max(0.0, ratio)))))
    if n_hold >= len(uniq):
        n_hold = len(uniq) - 1
    rng = random.Random(int(seed))
    shuffled = list(uniq)
    rng.shuffle(shuffled)
    return set(shuffled[:n_hold])


def _tag_row_source(row: dict[str, Any], tag: str) -> dict[str, Any]:
    out = json.loads(json.dumps(row))
    if isinstance(out.get("sash_meta"), dict):
        out["sash_meta"]["v4_6_source"] = tag
    elif isinstance(out.get("dpo_meta"), dict):
        out["dpo_meta"]["v4_6_source"] = tag
    return out


def _prompt_reply_dedup_sig(row: dict[str, Any], img_shas: Sequence[str]) -> str:
    msgs = row.get("messages") or []
    usr = str(msgs[1].get("content") or "") if len(msgs) >= 2 else ""
    ast = str(msgs[2].get("content") or "") if len(msgs) >= 3 else ""
    rej = str(row.get("rejected_response") or "")
    payload = "|".join([",".join(img_shas), hashlib.sha256(usr.encode("utf-8")).hexdigest()[:16], hashlib.sha256(ast.encode("utf-8")).hexdigest()[:16], hashlib.sha256(rej.encode("utf-8")).hexdigest()[:16]])
    return payload


def _extract_sample_id(row: dict[str, Any]) -> str:
    """Extract strictly canonical `sample_id` only (no fallback to legacy aliases like `id`/`sampleId`/`example_id`)."""
    meta = _extract_meta(row)
    return str(row.get("sample_id") or meta.get("sample_id") or "").strip()


def _ensure_canonical_sample_id(row: dict[str, Any], img_shas: Sequence[str]) -> dict[str, Any]:
    """Ensure every row physically carries non-empty canonical `sample_id` (both top-level and meta) so zero rows skip `sample_id`!"""
    meta = _extract_meta(row)
    canonical = str(row.get("sample_id") or meta.get("sample_id") or "").strip()
    if not canonical:
        for legacy_k in ("sampleId", "id", "example_id"):
            v = str(row.get(legacy_k) or meta.get(legacy_k) or "").strip()
            if v:
                canonical = v
                break
    if not canonical:
        ek = _extract_canonical_episode_key(row)
        sig = _prompt_reply_dedup_sig(row, img_shas)
        canonical = "sha:" + hashlib.sha256(f"{ek}|{sig}".encode("utf-8")).hexdigest()[:24]
    row["sample_id"] = canonical
    if isinstance(row.get("sash_meta"), dict):
        row["sash_meta"]["sample_id"] = canonical
    if isinstance(row.get("dpo_meta"), dict):
        row["dpo_meta"]["sample_id"] = canonical
    return row


def verify_v46_cross_split_zero_leakage(
    *,
    train_sft: Sequence[dict[str, Any]],
    dpo_train: Sequence[dict[str, Any]],
    val_fast: Sequence[dict[str, Any]],
    val_full: Sequence[dict[str, Any]],
    dpo_val: Sequence[dict[str, Any]],
    img_plan: dict[str, Path],
    img_plan_sha: dict[str, str],
    sha_cache: dict[Path, str],
) -> dict[str, Any]:
    """Verify full `{SFT train, DPO train} x {val_fast, val_full, DPO val}` zero-leakage matrix across 5 keys (Astra P0)."""
    def _collect(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        sids: set[str] = set()
        gks: set[str] = set()
        eks: set[str] = set()
        rels: set[str] = set()
        shas: set[str] = set()
        missing_sid = 0
        missing_gk = 0
        missing_ek = 0
        for r in rows:
            sid = _extract_sample_id(r)
            if sid:
                sids.add(sid)
            else:
                missing_sid += 1
            gk = _extract_group_key(r)
            if gk:
                gks.add(gk)
            else:
                missing_gk += 1
            row_eks = _extract_canonical_episode_keys(r)
            if row_eks:
                eks.update(row_eks)
            else:
                missing_ek += 1
            for im in (r.get("images") or []):
                rel = str(im).strip()
                if not rel:
                    continue
                rels.add(rel)
                dig = img_plan_sha.get(rel)
                if not dig:
                    src = img_plan.get(rel)
                    if src is not None and src.is_file():
                        dig = _sha256_file(src, sha_cache)
                if dig:
                    shas.add(dig)
        return {
            "sample_id": sids,
            "group_key": gks,
            "episode_key": eks,
            "image_rel_path": rels,
            "image_sha256": shas,
            "missing_sid": missing_sid,
            "missing_gk": missing_gk,
            "missing_ek": missing_ek,
        }

    split_sets = {
        "train_sft": _collect(train_sft),
        "dpo_train": _collect(dpo_train),
        "val_fast": _collect(val_fast),
        "val_full": _collect(val_full),
        "dpo_val": _collect(dpo_val),
    }

    missing_sample_id_total = sum(int(s["missing_sid"]) for s in split_sets.values())
    missing_group_key_total = sum(int(s["missing_gk"]) for s in split_sets.values())
    missing_episode_key_total = sum(int(s["missing_ek"]) for s in split_sets.values())

    matrix: dict[str, dict[str, int]] = {}
    any_overlap = (missing_sample_id_total > 0) or (missing_group_key_total > 0) or (missing_episode_key_total > 0)
    for tr_name in ("train_sft", "dpo_train"):
        for va_name in ("val_fast", "val_full", "dpo_val"):
            pair_k = f"{tr_name}_x_{va_name}"
            pair_ov: dict[str, int] = {}
            for dim in ("sample_id", "group_key", "episode_key", "image_rel_path", "image_sha256"):
                cnt = len(split_sets[tr_name][dim] & split_sets[va_name][dim])
                pair_ov[dim] = cnt
                if cnt > 0:
                    any_overlap = True
            matrix[pair_k] = pair_ov

    return {
        "matrix": matrix,
        "missing_sample_id_total": missing_sample_id_total,
        "missing_group_key_total": missing_group_key_total,
        "missing_episode_key_total": missing_episode_key_total,
        "train_val_group_overlap": matrix["train_sft_x_val_full"]["group_key"],
        "train_val_episode_overlap": matrix["train_sft_x_val_full"]["episode_key"],
        "train_val_image_sha256_overlap": matrix["train_sft_x_val_full"]["image_sha256"],
        "train_val_fast_group_overlap": matrix["train_sft_x_val_fast"]["group_key"],
        "train_val_fast_image_sha256_overlap": matrix["train_sft_x_val_fast"]["image_sha256"],
        "train_dpo_val_group_overlap": matrix["train_sft_x_dpo_val"]["group_key"],
        "train_dpo_val_episode_overlap": matrix["train_sft_x_dpo_val"]["episode_key"],
        "train_dpo_val_image_rel_path_overlap": matrix["train_sft_x_dpo_val"]["image_rel_path"],
        "train_dpo_val_image_sha256_overlap": matrix["train_sft_x_dpo_val"]["image_sha256"],
        "dpo_train_val_sft_group_overlap": matrix["dpo_train_x_val_full"]["group_key"],
        "dpo_train_val_sft_image_sha256_overlap": matrix["dpo_train_x_val_full"]["image_sha256"],
        "dpo_train_val_fast_image_sha256_overlap": matrix["dpo_train_x_val_fast"]["image_sha256"],
        "dpo_train_dpo_val_group_overlap": matrix["dpo_train_x_dpo_val"]["group_key"],
        "dpo_train_dpo_val_episode_overlap": matrix["dpo_train_x_dpo_val"]["episode_key"],
        "dpo_train_dpo_val_image_rel_path_overlap": matrix["dpo_train_x_dpo_val"]["image_rel_path"],
        "dpo_train_dpo_val_image_sha256_overlap": matrix["dpo_train_x_dpo_val"]["image_sha256"],
        "zero_leakage_verified": not any_overlap,
    }


def _pack_directory_to_tar(src_dir: Path, tar_path: Path) -> dict[str, Any]:
    """Pack a verified RC1 staging directory into a self-contained `.tar` + `.tar.sha256`."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = tar_path.with_suffix(tar_path.suffix + ".tmp")
    files_packed = 0
    with tarfile.open(tmp_tar, "w") as tf:
        for p in sorted(src_dir.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(src_dir).as_posix()
            tf.add(p, arcname=rel, recursive=False)
            files_packed += 1
    tmp_tar.replace(tar_path)
    h = hashlib.sha256()
    with tar_path.open("rb") as fh:
        while True:
            chunk = fh.read(1048576)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    sha_path = tar_path.with_name(tar_path.name + ".sha256")
    sha_path.write_text(f"{digest}  {tar_path.name}\n", encoding="utf-8")
    return {
        "tar_path": str(tar_path),
        "sha256_path": str(sha_path),
        "sha256": digest,
        "files_packed": files_packed,
        "tar_bytes": tar_path.stat().st_size,
    }


def assemble_v46_rc1_bundle(
    *,
    out_dir: Path | str,
    v45_staging_dir: Path | str,
    f1_live_harvest_dirs: Sequence[Path | str] = (),
    f2_strategic_depth_dirs: Sequence[Path | str] = (),
    cfg: V46BundleConfig | None = None,
    pack_tar_path: Path | str | None = None,
) -> dict[str, Any]:
    """Assemble and hard-gate audit `atomic_v4_6_bundle_rc1` into `out_dir` without modifying `V4.5`."""
    c = cfg or V46BundleConfig()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    v45_p = Path(v45_staging_dir)

    drop_stats: Counter[str] = Counter()
    sha_cache: dict[Path, str] = {}
    img_plan: dict[str, Path] = {}  # rel_path -> resolved source path
    img_plan_sha: dict[str, str] = {}  # rel_path -> verified content SHA-256 (never silently overwritten!)
    image_path_conflicts_rekeyed = 0

    def _validate_and_register(
        rows: Sequence[dict[str, Any]],
        *,
        img_roots: Sequence[Path],
        is_sft: bool,
        tag: str,
    ) -> list[tuple[dict[str, Any], list[tuple[str, Path, str]]]]:
        valid: list[tuple[dict[str, Any], list[tuple[str, Path, str]]]] = []
        for r in rows:
            if _has_decision_audit_residual(r):
                drop_stats[f"{tag}:decision_audit_residual"] += 1
                continue
            if is_sft:
                msgs = r.get("messages") or []
                all_msg_txt = "\n".join(str(m.get("content") or "") for m in msgs if isinstance(m, dict))
                if len(msgs) != 3 or find_mrs_directive_leaks(all_msg_txt):
                    drop_stats[f"{tag}:mrs_directive_leak"] += 1
                    continue
            norm_r, tier_drop_reason, tier_repaired = normalize_and_enforce_tier_consistency(
                r,
                allow_backfill_legacy_empty_category=tag.startswith("v45_baseline"),
            )
            if norm_r is None:
                drop_stats[f"{tag}:{tier_drop_reason or 'tier_conflict'}"] += 1
                continue
            if tier_repaired:
                drop_stats[f"{tag}:tier_category_repaired"] += 1
            # Enforce non-empty canonical group_key / episode_keys (NEVER allow keyless rows to bypass anti-leakage!)
            if not _extract_group_key(norm_r) or not _extract_canonical_episode_keys(norm_r):
                drop_stats[f"{tag}:missing_group_or_episode_key"] += 1
                continue
            chk = audit_atomic_sample_m2_6(norm_r, expect_dpo=not is_sft)
            if not chk.get("ok"):
                drop_stats[f"{tag}:m2_6_fail:{str(chk.get('error') or 'unknown')[:48]}"] += 1
                continue
            img_info, ok_img = _row_image_hashes(norm_r, img_roots, sha_cache)
            if not ok_img:
                drop_stats[f"{tag}:missing_image"] += 1
                continue
            tagged = _ensure_canonical_sample_id(_tag_row_source(norm_r, tag), [d for _, _, d in img_info])
            if not _extract_sample_id(tagged):
                drop_stats[f"{tag}:missing_sample_id"] += 1
                continue
            valid.append((tagged, img_info))
        return valid

    # --- 1. Load & verify clean V4.5 baseline splits ---
    v45_train = _validate_and_register(_read_jsonl(v45_p / "atomic_v4_train.jsonl"), img_roots=[v45_p], is_sft=True, tag="v45_baseline_train")
    v45_val = _validate_and_register(_read_jsonl(v45_p / "atomic_v4_val.jsonl"), img_roots=[v45_p], is_sft=True, tag="v45_baseline_val")
    v45_val_full = _validate_and_register(_read_jsonl(v45_p / "atomic_v4_val_full.jsonl"), img_roots=[v45_p], is_sft=True, tag="v45_baseline_val_full")
    v45_dpo_train = _validate_and_register(_read_jsonl(v45_p / "atomic_v4_5_dpo.jsonl"), img_roots=[v45_p], is_sft=False, tag="v45_baseline_dpo")
    v45_dpo_val = _validate_and_register(_read_jsonl(v45_p / "atomic_v4_5_dpo_val.jsonl"), img_roots=[v45_p], is_sft=False, tag="v45_baseline_dpo_val")

    # Build strict baseline VAL exclusion sets across ALL 3 val splits (sample_id, group_key, canonical episode key, image SHA-256)
    val_sample_ids: set[str] = set()
    val_group_keys: set[str] = set()
    val_episode_keys: set[str] = set()
    val_image_shas: set[str] = set()
    for split_rows in (v45_val, v45_val_full, v45_dpo_val):
        for r, imgs in split_rows:
            sid = _extract_sample_id(r)
            if sid:
                val_sample_ids.add(sid)
            gk = _extract_group_key(r)
            if gk:
                val_group_keys.add(gk)
            val_episode_keys.update(_extract_canonical_episode_keys(r))
            for _, _, dig in imgs:
                val_image_shas.add(dig)

    # Track baseline TRAIN episode/image sets so we don't leak baseline train episodes into new val splits
    base_train_group_keys: set[str] = set()
    base_train_episode_keys: set[str] = set()
    base_train_image_shas: set[str] = set()
    for split_rows in (v45_train, v45_dpo_train):
        for r, imgs in split_rows:
            gk = _extract_group_key(r)
            if gk:
                base_train_group_keys.add(gk)
            base_train_episode_keys.update(_extract_canonical_episode_keys(r))
            for _, _, dig in imgs:
                base_train_image_shas.add(dig)

    def _collides_with_val(row: dict[str, Any], imgs: Sequence[tuple[str, Path, str]]) -> str | None:
        sid = _extract_sample_id(row)
        if sid and sid in val_sample_ids:
            return "val_sample_id_collision"
        gk = _extract_group_key(row)
        if gk and gk in val_group_keys:
            return "val_group_key_collision"
        row_eks = _extract_canonical_episode_keys(row)
        if row_eks and (row_eks & val_episode_keys):
            return "val_episode_key_collision"
        for _, _, dig in imgs:
            if dig in val_image_shas:
                return "val_image_sha256_collision"
        return None

    # --- 2. Load & filter F1 live MRS harvest streams ---
    f1_detoxed_all: list[tuple[dict[str, Any], list[tuple[str, Path, str]]]] = []
    f1_guard_all: list[tuple[dict[str, Any], list[tuple[str, Path, str]]]] = []
    f1_dpo_all: list[tuple[dict[str, Any], list[tuple[str, Path, str]]]] = []
    for raw_d in f1_live_harvest_dirs:
        d = Path(raw_d)
        if not d.is_dir():
            continue
        f1_detoxed_all.extend(_validate_and_register(_read_jsonl(d / "detoxed_recovery_sft.jsonl"), img_roots=[d], is_sft=True, tag="f1_detoxed_recovery_sft"))
        f1_guard_all.extend(_validate_and_register(_read_jsonl(d / "repetition_guard_sft.jsonl"), img_roots=[d], is_sft=True, tag="f1_repetition_guard_sft"))
        f1_dpo_all.extend(_validate_and_register(_read_jsonl(d / "same_context_dpo.jsonl"), img_roots=[d], is_sft=False, tag="f1_same_context_dpo"))

    # --- 3. Load & filter F2 strategic depth & active narrative retrieval streams ---
    f2_narr_sft_all: list[tuple[dict[str, Any], list[tuple[str, Path, str]]]] = []
    f2_narr_dpo_all: list[tuple[dict[str, Any], list[tuple[str, Path, str]]]] = []
    f2_tact_sft_all: list[tuple[dict[str, Any], list[tuple[str, Path, str]]]] = []
    f2_tact_dpo_all: list[tuple[dict[str, Any], list[tuple[str, Path, str]]]] = []
    for raw_d in f2_strategic_depth_dirs:
        d = Path(raw_d)
        if not d.is_dir():
            continue
        f2_narr_sft_all.extend(_validate_and_register(_read_jsonl(d / "narrative_retrieval_sft.jsonl"), img_roots=[d], is_sft=True, tag="f2_narrative_retrieval_sft"))
        f2_narr_dpo_all.extend(_validate_and_register(_read_jsonl(d / "narrative_retrieval_dpo.jsonl"), img_roots=[d], is_sft=False, tag="f2_narrative_retrieval_dpo"))
        f2_tact_sft_all.extend(_validate_and_register(_read_jsonl(d / "tactical_depth_sft.jsonl"), img_roots=[d], is_sft=True, tag="f2_tactical_depth_sft"))
        f2_tact_dpo_all.extend(_validate_and_register(_read_jsonl(d / "tactical_depth_dpo.jsonl"), img_roots=[d], is_sft=False, tag="f2_tactical_depth_dpo"))

    # --- 4. Determine clean held-out RC1 validation groups from NEW F2 items that do NOT touch V4.5 train ---
    eligible_new_val_eps: list[str] = []
    for bucket in (f2_narr_sft_all, f2_narr_dpo_all, f2_tact_sft_all, f2_tact_dpo_all):
        for r, imgs in bucket:
            if _collides_with_val(r, imgs) is not None:
                continue
            ek = _extract_canonical_episode_key(r)
            row_eks = _extract_canonical_episode_keys(r)
            gk = _extract_group_key(r)
            img_hit_base_tr = any(dig in base_train_image_shas for _, _, dig in imgs)
            if ek and not (row_eks & base_train_episode_keys) and gk not in base_train_group_keys and not img_hit_base_tr:
                eligible_new_val_eps.append(ek)

    new_val_episodes = _deterministic_holdout_groups(
        eligible_new_val_eps,
        ratio=c.holdout_val_ratio,
        seed=c.seed,
    )
    # Register ALL held-out episode keys & images into val exclusion sets so ZERO train row can collide with them
    for bucket in (f2_narr_sft_all, f2_narr_dpo_all, f2_tact_sft_all, f2_tact_dpo_all):
        for r, imgs in bucket:
            row_eks = _extract_canonical_episode_keys(r)
            if row_eks and (row_eks & new_val_episodes):
                sid = _extract_sample_id(r)
                if sid:
                    val_sample_ids.add(sid)
                val_episode_keys.update(row_eks)
                gk = _extract_group_key(r)
                if gk:
                    val_group_keys.add(gk)
                for _, _, dig in imgs:
                    val_image_shas.add(dig)

    # --- 5. Merge splits with deduplication, anti-leakage checks, and calibrated weights ---
    final_train_sft: list[dict[str, Any]] = []
    final_val_fast: list[dict[str, Any]] = []
    final_val_full: list[dict[str, Any]] = []
    final_dpo_train: list[dict[str, Any]] = []
    final_dpo_val: list[dict[str, Any]] = []

    seen_train_sft_sigs: set[str] = set()
    seen_dpo_train_sigs: set[str] = set()
    seen_val_sigs: set[str] = set()
    seen_dpo_val_sigs: set[str] = set()

    def _register_imgs(row: dict[str, Any], imgs: Sequence[tuple[str, Path, str]]) -> None:
        """Register images with strict content-SHA conflict detection (`Astra P0`): NEVER silently alias a path to a different file!"""
        nonlocal image_path_conflicts_rekeyed
        new_rel_list: list[str] = []
        changed = False
        for rel, src, dig in imgs:
            existing_sha = img_plan_sha.get(rel)
            if existing_sha is None:
                img_plan[rel] = src
                img_plan_sha[rel] = dig
                new_rel_list.append(rel)
            elif existing_sha == dig:
                new_rel_list.append(rel)
            else:
                # Same relative path but DIFFERENT image bytes! Disambiguate cleanly by SHA-256 content namespace so
                # train can NEVER silently alias or overwrite a val image!
                safe_name = Path(rel).name
                rekey_rel = f"images/content_addressed/{dig[:16]}_{safe_name}"
                if rekey_rel in img_plan_sha and img_plan_sha[rekey_rel] != dig:
                    raise RuntimeError(f"Unresolvable SHA-256 image namespace collision for {rekey_rel}")
                img_plan[rekey_rel] = src
                img_plan_sha[rekey_rel] = dig
                new_rel_list.append(rekey_rel)
                image_path_conflicts_rekeyed += 1
                changed = True
        if changed:
            row["images"] = new_rel_list

    # 5a. V4.5 Baseline splits (preserve baseline counts cleanly; verify zero leak against val)
    for r, imgs in v45_val:
        _register_imgs(r, imgs)
        final_val_fast.append(r)
    for r, imgs in v45_val_full:
        _register_imgs(r, imgs)
        sig = _prompt_reply_dedup_sig(r, [d for _, _, d in imgs])
        seen_val_sigs.add(sig)
        final_val_full.append(r)
    for r, imgs in v45_dpo_val:
        _register_imgs(r, imgs)
        sig = _prompt_reply_dedup_sig(r, [d for _, _, d in imgs])
        seen_dpo_val_sigs.add(sig)
        final_dpo_val.append(r)

    for r, imgs in v45_train:
        col = _collides_with_val(r, imgs)
        if col is not None:
            drop_stats[f"v45_train:{col}"] += 1
            continue
        _register_imgs(r, imgs)
        sig = _prompt_reply_dedup_sig(r, [d for _, _, d in imgs])
        seen_train_sft_sigs.add(sig)
        final_train_sft.append(r)

    for r, imgs in v45_dpo_train:
        col = _collides_with_val(r, imgs)
        if col is not None:
            drop_stats[f"v45_dpo_train:{col}"] += 1
            continue
        _register_imgs(r, imgs)
        sig = _prompt_reply_dedup_sig(r, [d for _, _, d in imgs])
        seen_dpo_train_sigs.add(sig)
        final_dpo_train.append(r)

    # 5b. F1 live harvest admission (train only — blocked if collides with val)
    f1_counts = Counter()
    for rows_src, weight, label in (
        (f1_detoxed_all, max(1, int(c.f1_detoxed_sft_weight)), "f1_detoxed_sft"),
        (f1_guard_all, max(1, int(c.f1_guard_sft_weight)), "f1_guard_sft"),
    ):
        for r, imgs in rows_src:
            col = _collides_with_val(r, imgs)
            if col is not None:
                drop_stats[f"{label}:{col}"] += 1
                continue
            sig = _prompt_reply_dedup_sig(r, [d for _, _, d in imgs])
            if sig in seen_train_sft_sigs:
                drop_stats[f"{label}:dedup"] += 1
                continue
            seen_train_sft_sigs.add(sig)
            _register_imgs(r, imgs)
            f1_counts[f"{label}_unique"] += 1
            for _ in range(weight):
                final_train_sft.append(r)
                f1_counts[f"{label}_emitted"] += 1

    for r, imgs in f1_dpo_all:
        col = _collides_with_val(r, imgs)
        if col is not None:
            drop_stats[f"f1_dpo:{col}"] += 1
            continue
        sig = _prompt_reply_dedup_sig(r, [d for _, _, d in imgs])
        if sig in seen_dpo_train_sigs:
            drop_stats["f1_dpo:dedup"] += 1
            continue
        seen_dpo_train_sigs.add(sig)
        _register_imgs(r, imgs)
        f1_counts["f1_same_ctx_dpo_unique"] += 1
        for _ in range(max(1, int(c.f1_same_ctx_dpo_weight))):
            final_dpo_train.append(r)
            f1_counts["f1_same_ctx_dpo_emitted"] += 1

    # 5c. F2 strategic depth & active narrative retrieval admission (train + clean held-out val)
    f2_counts = Counter()

    def _f2_sft_weight(row: dict[str, Any]) -> int:
        sk = str(_extract_meta(row).get("subkind") or "").strip().lower()
        if sk == "narrative_retrieval_tool_call":
            return max(1, int(c.f2_narrative_tool_sft_weight))
        if sk == "narrative_retrieval_post_tool_act":
            return max(1, int(c.f2_narrative_post_sft_weight))
        if sk == "parser_if_puzzle_deep_think_sft":
            return max(1, int(c.f2_parser_sft_weight))
        if sk == "tactical_depth_live_sft":
            return max(1, int(c.f2_tactical_live_sft_weight))
        return max(1, int(c.f2_tactical_dataset_sft_weight))

    for bucket, label in ((f2_narr_sft_all, "f2_narr_sft"), (f2_tact_sft_all, "f2_tact_sft")):
        for r, imgs in bucket:
            row_eks = _extract_canonical_episode_keys(r)
            sig = _prompt_reply_dedup_sig(r, [d for _, _, d in imgs])
            if row_eks and (row_eks & new_val_episodes):
                if sig not in seen_val_sigs:
                    seen_val_sigs.add(sig)
                    _register_imgs(r, imgs)
                    final_val_full.append(r)
                    final_val_fast.append(r)
                    f2_counts[f"{label}_val"] += 1
                continue
            col = _collides_with_val(r, imgs)
            if col is not None:
                drop_stats[f"{label}:{col}"] += 1
                continue
            if sig in seen_train_sft_sigs:
                drop_stats[f"{label}:dedup"] += 1
                continue
            seen_train_sft_sigs.add(sig)
            _register_imgs(r, imgs)
            w = _f2_sft_weight(r)
            f2_counts[f"{label}_train_unique"] += 1
            for _ in range(w):
                final_train_sft.append(r)
                f2_counts[f"{label}_train_emitted"] += 1

    for bucket, weight, label in (
        (f2_narr_dpo_all, max(1, int(c.f2_narrative_dpo_weight)), "f2_narr_dpo"),
        (f2_tact_dpo_all, max(1, int(c.f2_tactical_dpo_weight)), "f2_tact_dpo"),
    ):
        for r, imgs in bucket:
            row_eks = _extract_canonical_episode_keys(r)
            sig = _prompt_reply_dedup_sig(r, [d for _, _, d in imgs])
            if row_eks and (row_eks & new_val_episodes):
                if sig not in seen_dpo_val_sigs:
                    seen_dpo_val_sigs.add(sig)
                    _register_imgs(r, imgs)
                    final_dpo_val.append(r)
                    f2_counts[f"{label}_val"] += 1
                continue
            col = _collides_with_val(r, imgs)
            if col is not None:
                drop_stats[f"{label}:{col}"] += 1
                continue
            if sig in seen_dpo_train_sigs:
                drop_stats[f"{label}:dedup"] += 1
                continue
            seen_dpo_train_sigs.add(sig)
            _register_imgs(r, imgs)
            f2_counts[f"{label}_train_unique"] += 1
            for _ in range(weight):
                final_dpo_train.append(r)
                f2_counts[f"{label}_train_emitted"] += 1

    if c.shuffle_train:
        rng = random.Random(int(c.seed))
        rng.shuffle(final_train_sft)
        rng.shuffle(final_dpo_train)

    # --- 6. Materialize verified independent image copies (no symlinks / hardlinks) ---
    images_materialized = 0
    if c.materialize_images:
        for rel_img, src_p in sorted(img_plan.items()):
            dst_p = out_p / rel_img
            exp_sha = _sha256_file(src_p, sha_cache)
            if dst_p.is_file() and not dst_p.is_symlink():
                if not c.verify_existing_images_sha256 or _sha256_file(dst_p, sha_cache) == exp_sha:
                    images_materialized += 1
                    continue
            _link_or_copy(src_p, dst_p)
            if dst_p.is_symlink() or not dst_p.is_file() or _sha256_file(dst_p, sha_cache) != exp_sha:
                raise RuntimeError(f"Image materialization integrity failed for {rel_img}")
            images_materialized += 1

    # --- 7. Independent post-merge FULL cross-split zero-leakage matrix & M2-6 verification (`Astra P0`) ---
    anti_leakage_res = verify_v46_cross_split_zero_leakage(
        train_sft=final_train_sft,
        dpo_train=final_dpo_train,
        val_fast=final_val_fast,
        val_full=final_val_full,
        dpo_val=final_dpo_val,
        img_plan=img_plan,
        img_plan_sha=img_plan_sha,
        sha_cache=sha_cache,
    )
    anti_leakage_res["image_path_conflicts_rekeyed"] = image_path_conflicts_rekeyed
    anti_leakage_res["new_f2_heldout_val_episodes"] = sorted(new_val_episodes)

    # Compute final quality stats
    sft_think_lens: list[int] = []
    sft_modes: Counter[str] = Counter()
    sft_caps: Counter[str] = Counter()
    sft_sources: Counter[str] = Counter()
    sft_games: Counter[str] = Counter()
    sft_m26_pass = 0
    sft_mrs_leaks = 0
    decision_audit_residuals = 0
    v32_count = 0

    for r in final_train_sft:
        if audit_atomic_sample_m2_6(r).get("ok"):
            sft_m26_pass += 1
        if _has_decision_audit_residual(r):
            decision_audit_residuals += 1
        usr = str((r.get("messages") or [{}, {}])[1].get("content") or "")
        if find_mrs_directive_leaks(usr):
            sft_mrs_leaks += 1
        m = _extract_meta(r)
        if str(m.get("prompt_format_version") or "").lower() == "v3.2":
            v32_count += 1
        sft_sources[str(m.get("v4_6_source") or m.get("source") or "unknown")] += 1
        sft_games[str(m.get("game_id") or "unknown")] += 1
        th_len, mode, cap = _extract_reply_stats(r)
        if th_len > 0:
            sft_think_lens.append(th_len)
        sft_modes[mode] += 1
        if cap:
            sft_caps[cap] += 1

    # Explicitly check bidirectional `<think>` structural parity AND non-empty distinct `rejected_response` across ALL emitted DPO pairs (`P1-2`)!
    def _dpo_think_parity_ok(row: dict[str, Any]) -> bool:
        msgs = row.get("messages") or []
        ast = str(msgs[2].get("content") or "") if len(msgs) >= 3 else ""
        rej = str(row.get("rejected_response") or "").strip()
        if not rej or rej == ast.strip():
            return False
        m_ch = _THINK_RE.search(ast)
        m_rj = _THINK_RE.search(rej)
        ch_has = bool(m_ch and m_ch.group(1).strip())
        rj_has = bool(m_rj and m_rj.group(1).strip())
        rj_any_tag = ("<think>" in rej.lower()) or ("</think>" in rej.lower())
        if ch_has:
            return rj_has
        return not rj_any_tag

    dpo_think_parity_mismatch_train = sum(1 for r in final_dpo_train if not _dpo_think_parity_ok(r))
    dpo_think_parity_mismatch_val = sum(1 for r in final_dpo_val if not _dpo_think_parity_ok(r))
    dpo_think_parity_mismatch_total = dpo_think_parity_mismatch_train + dpo_think_parity_mismatch_val
    dpo_mrs_leaks = sum(
        1
        for r in (*final_dpo_train, *final_dpo_val)
        if audit_atomic_sample_m2_6(r, expect_dpo=True).get("mrs_directive_leak")
    )

    val_m26_pass = sum(1 for r in final_val_fast if audit_atomic_sample_m2_6(r).get("ok"))
    val_full_m26_pass = sum(1 for r in final_val_full if audit_atomic_sample_m2_6(r).get("ok"))
    dpo_train_m26_pass = sum(1 for r in final_dpo_train if audit_atomic_sample_m2_6(r, expect_dpo=True).get("ok"))
    dpo_val_m26_pass = sum(1 for r in final_dpo_val if audit_atomic_sample_m2_6(r, expect_dpo=True).get("ok"))
    tier_conflicts_by_split = {
        "train": sum(1 for r in final_train_sft if not check_tier_category_think_conflict(r)["ok"]),
        "val_fast": sum(1 for r in final_val_fast if not check_tier_category_think_conflict(r)["ok"]),
        "val_full": sum(1 for r in final_val_full if not check_tier_category_think_conflict(r)["ok"]),
        "dpo_train": sum(1 for r in final_dpo_train if not check_tier_category_think_conflict(r)["ok"]),
        "dpo_val": sum(1 for r in final_dpo_val if not check_tier_category_think_conflict(r)["ok"]),
    }
    total_tier_conflicts = sum(tier_conflicts_by_split.values())
    tier_repaired_total = sum(v for k, v in drop_stats.items() if k.endswith(":tier_category_repaired"))
    tier_dropped_total = sum(v for k, v in drop_stats.items() if ":tier_conflict_" in k)
    dpo_narr_cnt = sum(
        1
        for r in final_dpo_train
        if _extract_reply_stats(r)[2] == "memory.search_narrative"
    )

    p_train = out_p / "atomic_v4_6_train.jsonl"
    p_val = out_p / "atomic_v4_6_val.jsonl"
    p_val_full = out_p / "atomic_v4_6_val_full.jsonl"
    p_dpo = out_p / "atomic_v4_6_dpo.jsonl"
    p_dpo_val = out_p / "atomic_v4_6_dpo_val.jsonl"
    p_manifest = out_p / "v4_6_rc1_manifest.json"

    sn_sft_cnt = int(sft_caps.get("memory.search_narrative", 0))
    sn_sft_pct = round(sn_sft_cnt / max(1, len(final_train_sft)) * 100.0, 3)

    manifest = {
        "schemaVersion": "atomic_v4_6_rc1_bundle.v1",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "promptFormatVersion": "v3.2",
        "diagnosticPolicy": "advisory_progress",
        "datasetVersionFamily": "v4_6",
        "compatible_with": (
            "run_qwen4_v4_atomic.py --bundle-tar atomic_v4_6_bundle.tar "
            "--enable-dpo --dpo-merge-sft-before-dpo --dpo-rpo-alpha 0.2 --dpo-lr 2.5e-6 "
            "--dpo-save-steps 25 --dpo-eval-steps 25 --dpo-load-best-model-at-end"
        ),
        "config": asdict(c),
        "counts": {
            "train_total": len(final_train_sft),
            "train_v3_2_pct": round(v32_count / max(1, len(final_train_sft)) * 100.0, 2),
            "val_fast_total": len(final_val_fast),
            "val_full_total": len(final_val_full),
            "dpo_train_total": len(final_dpo_train),
            "dpo_val_total": len(final_dpo_val),
            "memory_search_narrative_sft_count": sn_sft_cnt,
            "memory_search_narrative_sft_pct": sn_sft_pct,
            "memory_search_narrative_dpo_train_count": dpo_narr_cnt,
            "sft_non_empty_think_count": len(sft_think_lens),
            "sft_non_empty_think_mean": round(sum(sft_think_lens) / max(1, len(sft_think_lens)), 2),
            "total_unique_referenced_images": len(img_plan),
            "images_materialized": images_materialized,
            "decision_audit_residuals": decision_audit_residuals,
            "mrs_directive_leaks_sft": sft_mrs_leaks,
            "mrs_directive_leaks_dpo": dpo_mrs_leaks,
            "dpo_think_parity_mismatch_count": dpo_think_parity_mismatch_total,
            "dpo_think_parity_verified": dpo_think_parity_mismatch_total == 0,
            "m2_6_train_pass": f"{sft_m26_pass}/{len(final_train_sft)}",
            "m2_6_val_fast_pass": f"{val_m26_pass}/{len(final_val_fast)}",
            "m2_6_val_full_pass": f"{val_full_m26_pass}/{len(final_val_full)}",
            "m2_6_dpo_train_pass": f"{dpo_train_m26_pass}/{len(final_dpo_train)}",
            "m2_6_dpo_val_pass": f"{dpo_val_m26_pass}/{len(final_dpo_val)}",
            "all_m2_6_passed": (
                sft_m26_pass == len(final_train_sft)
                and val_m26_pass == len(final_val_fast)
                and val_full_m26_pass == len(final_val_full)
                and dpo_train_m26_pass == len(final_dpo_train)
                and dpo_val_m26_pass == len(final_dpo_val)
            ),
            "tier_conflict_count": total_tier_conflicts,
            "tier_conflicts_by_split": tier_conflicts_by_split,
            "tier_category_repaired_total": tier_repaired_total,
            "tier_conflicts_dropped_total": tier_dropped_total,
            "all_tier_consistent": total_tier_conflicts == 0,
        },
        "anti_leakage": anti_leakage_res,
        "ingestion_breakdown": {
            "v45_baseline": {
                "train": len(v45_train),
                "val_fast": len(v45_val),
                "val_full": len(v45_val_full),
                "dpo_train": len(v45_dpo_train),
                "dpo_val": len(v45_dpo_val),
            },
            "f1_live_harvest": dict(f1_counts),
            "f2_strategic_depth": dict(f2_counts),
        },
        "distributions": {
            "train_by_v46_source": dict(sft_sources.most_common()),
            "train_by_mode": dict(sft_modes.most_common()),
            "train_tool_capabilities": dict(sft_caps.most_common()),
            "train_by_game_top20": dict(sft_games.most_common(20)),
        },
        "drop_stats": dict(drop_stats),
        "outputs": {
            "train_jsonl": str(p_train),
            "val_fast_jsonl": str(p_val),
            "val_full_jsonl": str(p_val_full),
            "dpo_train_jsonl": str(p_dpo),
            "dpo_val_jsonl": str(p_dpo_val),
            "manifest_json": str(p_manifest),
        },
        "archive": None,
    }
    # Fail-closed hard gate (`Astra P0`): refuse to emit tar or return success if ANY split is empty or ANY zero-leakage, tier, or M2-6 gate failed!
    gate_failures: list[str] = []
    for split_name, split_rows in (
        ("train_sft", final_train_sft),
        ("val_fast", final_val_fast),
        ("val_full", final_val_full),
        ("dpo_train", final_dpo_train),
        ("dpo_val", final_dpo_val),
    ):
        if len(split_rows) == 0:
            gate_failures.append(f"empty_split:{split_name}")
        if any(not str(r.get("sample_id") or "").strip() for r in split_rows):
            gate_failures.append(f"missing_top_level_sample_id:{split_name}")
    if not manifest["anti_leakage"]["zero_leakage_verified"]:
        gate_failures.append("zero_leakage_verified=False")
    if not manifest["counts"]["all_tier_consistent"] or manifest["counts"]["tier_conflict_count"] != 0:
        gate_failures.append(f"tier_conflict_count={manifest['counts']['tier_conflict_count']}")
    if not manifest["counts"]["all_m2_6_passed"]:
        gate_failures.append("all_m2_6_passed=False")
    if manifest["counts"]["decision_audit_residuals"] != 0:
        gate_failures.append(f"decision_audit_residuals={manifest['counts']['decision_audit_residuals']}")
    if manifest["counts"]["mrs_directive_leaks_sft"] != 0:
        gate_failures.append(f"mrs_directive_leaks_sft={manifest['counts']['mrs_directive_leaks_sft']}")
    if manifest["counts"]["mrs_directive_leaks_dpo"] != 0:
        gate_failures.append(f"mrs_directive_leaks_dpo={manifest['counts']['mrs_directive_leaks_dpo']}")
    if manifest["counts"]["dpo_think_parity_mismatch_count"] != 0:
        gate_failures.append(f"dpo_think_parity_mismatch_count={manifest['counts']['dpo_think_parity_mismatch_count']}")

    manifest["gate_passed"] = len(gate_failures) == 0
    manifest["gate_failures"] = gate_failures

    if gate_failures:
        # Fail-closed atomic disk discipline: NEVER emit unverified JSONL splits or tar archive on gate failure!
        for stale_p in (p_train, p_val, p_val_full, p_dpo, p_dpo_val):
            if stale_p.exists():
                stale_p.unlink()
        if pack_tar_path is not None and Path(pack_tar_path).exists():
            Path(pack_tar_path).unlink()
        p_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(f"V4.6 bundle fail-closed gate rejected assembly: {', '.join(gate_failures)}")

    # Strictly AFTER all hard gates pass 100%, write all 5 JSONLs, manifest, and optional tar archive!
    _write_jsonl(p_train, final_train_sft)
    _write_jsonl(p_val, final_val_fast)
    _write_jsonl(p_val_full, final_val_full)
    _write_jsonl(p_dpo, final_dpo_train)
    _write_jsonl(p_dpo_val, final_dpo_val)
    p_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if pack_tar_path is not None:
        manifest["archive"] = _pack_directory_to_tar(out_p, Path(pack_tar_path))
        p_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assemble & audit atomic_v4_6_bundle_rc1 staging bundle.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--v45-staging-dir", required=True)
    parser.add_argument("--f1-dir", action="append", default=[])
    parser.add_argument("--f2-dir", action="append", default=[])
    parser.add_argument("--config-json", default=None)
    parser.add_argument("--no-materialize-images", action="store_true")
    parser.add_argument("--pack-tar", default=None, help="Optional output .tar path to pack immediately.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = V46BundleConfig()
    if args.config_json:
        cfg = V46BundleConfig.from_dict(json.loads(Path(args.config_json).read_text(encoding="utf-8")))
    if args.no_materialize_images:
        cfg.materialize_images = False

    manifest = assemble_v46_rc1_bundle(
        out_dir=args.out_dir,
        v45_staging_dir=args.v45_staging_dir,
        f1_live_harvest_dirs=args.f1_dir,
        f2_strategic_depth_dirs=args.f2_dir,
        cfg=cfg,
        pack_tar_path=args.pack_tar,
    )
    print(json.dumps({"counts": manifest["counts"], "anti_leakage": manifest["anti_leakage"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
