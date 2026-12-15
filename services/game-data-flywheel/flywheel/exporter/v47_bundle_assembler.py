"""V4.7 Unified Bundle Assembler & Five-Dimensional Exposure Gate Auditor (I2 = 0).

Pure-CPU, strictly domain-agnostic (`I2 = 0`) fusion assembler that unifies:
1. Clean `V4.6` baseline splits (`atomic_v4_6_train.jsonl`, `atomic_v4_6_val.jsonl`,
   `atomic_v4_6_val_full.jsonl`, `atomic_v4_6_dpo.jsonl`, `atomic_v4_6_dpo_val.jsonl`)
2. Curated `V4.7` staging harvests (`M10`, `M12`, repaired `M13+M14` unified candidates —
   explicitly refusing standalone `v47_phase5_campaign_candidates.jsonl` to prevent Phase 5 double-counting!)
3. Upgraded `I2 = 0` epistemic 6-stream + 1:1 restraint + 5-axis direct routing seed pack
4. Arbitrary `--extra-harvest-jsonl` real-screenshot packages (e.g. Step B multi-capability harvests)

Key Guarantees:
- Data-driven exposure budget (`8,000` SFT = `60%` Tier 1 / `40%` Tier 2 + `1,600` DPO) & hard family/slice caps
  loaded from `config/v47_bundle_caps.json` (or `--cap-config-json`), NEVER exceeding oversampling ceilings
  (`<= 4x` real epistemic/recovery, `<= 3x` real RPG logistics, `<= 2x` synthetic seed, `1x` normal op)
- Metadata-driven `game_id` recovery from `group_key`, `run_id`, and `images[0]` before cap enforcement
- Strict `provenance` separation (`autonomous` / `teacher_forced` / `synthetic`)
- Automatic remediation of the `V4.6` Tier-2 collapse root causes across ALL 5 splits:
  * 100% `<= 3` bullets (`fourth_bullet_count == 0`, zero 4th-bullet contract violation)
  * 100% canonical `system`-tail `Thinking Mode: ENABLED` / `Fast Mode: Tier 1` placement (`mode_placement_fail == 0`)
  * 100% epistemic tool whitelist verification (`epistemic_whitelist_conflicts == 0`)
  * Multimodal token budget check (`max_est_tokens`) preventing silent `truncation_strategy=delete` drops
- Full 30-cell zero-leakage cross-split verification (same-event 6-stream + routing + restraint rows stay
  atomically in one split; zero `group_key`, canonical episode ID, or image SHA-256 overlap across train/val/dpo)
- Five-dimensional distribution reporting (capability, game/family, tool, tier, source/provenance).

Domain Purity (`I2 = 0`): Zero hardcoded game titles, slugs, character names, or place proper nouns in Python code;
all game-family cap rules are loaded externally from JSON configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parent.parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.epistemic_routes import audit_route_coverage, valid_two_hop_target  # noqa: E402
from flywheel.exporter.atomic_sft_packer import (  # noqa: E402
    _link_or_copy,
    audit_atomic_sample_m2_6,
    canonicalize_v32_prompt_mode_signals,
    has_fourth_bullet_in_think,
    normalize_tier2_think_max_3_bullets,
)
from flywheel.exporter.meta_recovery_pipeline import find_mrs_directive_leaks  # noqa: E402
from flywheel.exporter.v46_bundle_assembler import (  # noqa: E402
    _THINK_RE,
    _extract_canonical_episode_key,
    _extract_canonical_episode_keys,
    _extract_group_key,
    _extract_meta,
    _extract_reply_stats,
    _has_decision_audit_residual,
    _pack_directory_to_tar,
    _prompt_reply_dedup_sig,
    _read_jsonl,
    _row_image_hashes,
    _sha256_file,
    _write_jsonl,
    check_tier_category_think_conflict,
    normalize_and_enforce_tier_consistency,
    verify_v46_cross_split_zero_leakage,
)
from flywheel.harvest_m13_v47_campaigns import (  # noqa: E402
    check_dpo_heading_and_think_parity,
    scan_secret_leaks,
)

DEFAULT_V47_CAPS_PATH = SERVICE_DIR / "config" / "v47_bundle_caps.json"
_HOLDOUTS_PATH = SERVICE_DIR / "config" / "zero_shot_holdouts.json"
_TOOL_CAP_UNION_EXTRACT_RE = re.compile(r'\{"mode":"tool_call","capability":"([^"]+)"')
_VALID_PROVENANCES = ("autonomous", "teacher_forced", "synthetic")
_DEFAULT_EXCLUDED_DUP_FILENAMES = ("v47_phase5_campaign_candidates.jsonl",)


@dataclass
class V47BundleConfig:
    """Configurable V4.7 exposure budget, cap rules, anti-leakage & materialization settings."""

    seed: int = 20261214
    sft_exposure_target: int = 8000
    sft_tier1_ratio: float = 0.60
    sft_tier2_ratio: float = 0.40
    dpo_exposure_target: int = 1600
    max_new_courtroom_sft: int = 140
    new_event_val_ratio: float = 0.15
    stratify_seed_events: bool = False
    filter_blank_images: bool = False
    max_est_tokens: int = 8192
    filter_over_max_est_tokens: bool = True
    oversampling_ceilings: dict[str, int] = field(
        default_factory=lambda: {
            "real_epistemic_or_recovery": 4,
            "real_rpg_logistics": 3,
            "synthetic_seed": 2,
            "normal_operation": 1,
        }
    )
    default_weights: dict[str, int] = field(
        default_factory=lambda: {
            "real_epistemic_or_recovery": 2,
            "real_rpg_logistics": 2,
            "synthetic_seed": 1,
            "normal_operation": 1,
        }
    )
    family_cap_rules: list[dict[str, Any]] = field(default_factory=list)
    max_single_synthetic_template_sft_ratio: float = 0.005
    max_single_synthetic_template_dpo_ratio: float = 0.015
    excluded_duplicate_filenames: list[str] = field(default_factory=lambda: list(_DEFAULT_EXCLUDED_DUP_FILENAMES))
    materialize_images: bool = True
    verify_existing_images_sha256: bool = True
    shuffle_train: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "V47BundleConfig":
        if not isinstance(raw, dict):
            return cls()
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in raw.items() if k in known})

    @classmethod
    def load_default(cls, cap_config_path: Path | str | None = None) -> "V47BundleConfig":
        p = Path(cap_config_path) if cap_config_path else DEFAULT_V47_CAPS_PATH
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            return cls.from_dict(raw)
        return cls()


def holdout_patterns() -> dict[str, re.Pattern[str]]:
    """The mandatory benchmark policy is independent of all caller-supplied caps."""
    ids = json.loads(_HOLDOUTS_PATH.read_text(encoding="utf-8"))
    if not isinstance(ids, list) or not ids or not all(isinstance(x, str) and re.fullmatch(r"[a-z0-9_]+", x) for x in ids):
        raise ValueError("Invalid zero-shot holdout policy")
    return {x: re.compile(r"(?<![a-z0-9])" + x.replace("_", "[^a-z0-9]*") + r"(?![a-z0-9])") for x in ids}


def _holdout_pattern() -> re.Pattern[str]:
    return re.compile("|".join(p.pattern for p in holdout_patterns().values()))


def _is_held_out(row: dict[str, Any], source: Path, pattern: re.Pattern[str]) -> bool:
    # Check every independent identifier before recovery or image rebasing. A benign
    # primary ID must never mask a conflicting run, secondary metadata or frame.
    fields = [str(source), *map(str, row.get("images") or ())]
    for data in (row, row.get("sash_meta"), row.get("dpo_meta"), row.get("metadata"), row.get("meta")):
        if isinstance(data, dict):
            fields.extend(str(value) for key, value in data.items() if key.replace("_", "").lower() in {
                "game", "gameid", "gamekey", "gameslug", "groupkey", "runid", "scenarioid",
                "episodeid", "trajectoryid", "sessionid", "source", "sourcetag", "sampleid",
            })
    return any(pattern.search(unicodedata.normalize("NFKC", value).casefold()) for value in fields)


def recover_game_id_from_metadata(row: dict[str, Any]) -> tuple[str, bool]:
    """Recover canonical `game_id` when missing/`unknown` using `group_key`, `run_id`, and `images[0]` folder prefix.

    Strictly generic (`I2 = 0`): parses structural identifiers without hardcoding domain titles.
    Returns `(recovered_game_id, was_recovered)`.
    """
    meta = _extract_meta(row)
    for k in ("game_id", "game"):
        raw = str(meta.get(k) or "").strip()
        if raw and raw.lower() not in ("unknown", "none", "null", "n/a"):
            return raw, False

    # 1. Recover from `group_key` (e.g. `m5_r1:desktop_xyz` -> `desktop_xyz`, `wt_tag:sub:p1` -> `sub`)
    gk = str(meta.get("group_key") or "").strip()
    if gk:
        parts = [p.strip() for p in re.split(r"[:/\\]+", gk) if p.strip()]
        filtered = [
            p
            for p in parts
            if not re.fullmatch(r"(?:v\d+(?:_\d+)?|m\d+(?:_\d+)?|r\d+|s\d+|p\d+|ep\d+|match-\d+|e\d+|b\d+|raw|dpo|sft|sash)", p, flags=re.I)
        ]
        if filtered:
            # Prefer a descriptive non-prefix token (e.g. `desktop_...`, `parser_if`, `long_avg_...`)
            best = filtered[-1] if len(filtered) == 1 else (filtered[1] if len(filtered[0]) <= 8 else filtered[0])
            cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", best).strip("._").lower()
            if cleaned and cleaned not in ("unknown", "none", "null", "general", "default"):
                return cleaned, True

    # 2. Recover from `run_id`
    rid = str(meta.get("run_id") or "").strip()
    if rid:
        cleaned_r = re.sub(r"[^A-Za-z0-9._-]+", "_", rid).strip("._").lower()
        if cleaned_r and cleaned_r not in ("unknown", "none", "null", "match-01"):
            return cleaned_r, True

    # 3. Recover from `images[0]` directory tag (e.g. `images/v31_<dataset_tag>/frame.png`)
    imgs = row.get("images") or []
    if imgs:
        img_parts = [p for p in Path(str(imgs[0])).parts if p and p not in ("images", "frames", "content_addressed")]
        if len(img_parts) >= 2:
            folder = re.sub(r"^v\d+(?:_\d+)?_", "", img_parts[0], flags=re.I)
            folder = re.sub(r"[^A-Za-z0-9._-]+", "_", folder).strip("._").lower()
            if folder and folder not in ("unknown", "none", "epistemic_seeds"):
                return folder, True

    return "unknown", False


def resolve_row_provenance(row: dict[str, Any], *, default_provenance: str | None = None) -> str:
    """Classify strict provenance in `{'autonomous', 'teacher_forced', 'synthetic'}` (never conflating them!)."""
    meta = _extract_meta(row)
    explicit = str(meta.get("provenance") or "").strip().lower()
    if explicit in _VALID_PROVENANCES:
        return explicit
    src = str(meta.get("source") or "").strip().lower()
    stage = str(meta.get("stage") or "").strip().lower()
    stream = str(meta.get("stream") or "").strip().lower()
    stream_sch = str(meta.get("stream_schema") or "").strip().lower()
    rid = str(meta.get("run_id") or "").strip().lower()
    blob = f"{src} {stage} {stream} {stream_sch} {rid}"

    if any(tok in blob for tok in ("synthetic", "epistemic_activation_seed", "v47_seed_", "seed_pack")):
        return "synthetic"
    if any(
        tok in blob
        for tok in (
            "teacher_forced",
            "teacher_pixel",
            "walkthrough_video",
            "hindsight",
            "human_emulator",
            "human_targets",
            "strategic_depth_augmenter",
            "mind2web",
            "guiact",
            "osatlas",
            "miniwob",
            "sash_replay",
            "distill",
        )
    ):
        return "teacher_forced"
    if default_provenance in _VALID_PROVENANCES:
        return str(default_provenance)
    return "autonomous"


def classify_primary_capability(row: dict[str, Any]) -> str:
    """Assign ONE mutually-exclusive primary capability label matching Astra 6.3 High's 7 capability buckets."""
    meta = _extract_meta(row)
    _th_len, mode, cap = _extract_reply_stats(row)
    cat = str(meta.get("category") or "").strip().lower()
    subkind = str(meta.get("subkind") or meta.get("dpo_kind") or "").strip().lower()
    stream_sch = str(meta.get("stream_schema") or "").strip().lower()
    stage = str(meta.get("stage") or "").strip().lower()
    sys_txt = str((row.get("messages") or [{}])[0].get("content") or "").lower()
    usr_txt = str((row.get("messages") or [{}, {}])[1].get("content") or "").lower()
    meta_blob = f"{cat} {subkind} {stream_sch} {stage}"

    # 1. Epistemic research, verification & restraint
    if (
        cap in ("epistemic.consult", "epistemic.search")
        or stream_sch.startswith("epistemic_")
        or "epistemic" in meta_blob
    ):
        return "epistemic_research_restraint"

    # 2. Checkpoint / restore / meta-recovery
    if (
        cap in ("session.checkpoint", "session.restore")
        or "checkpoint" in meta_blob
        or "restore" in meta_blob
        or "meta_recovery" in meta_blob
        or "recovery" in subkind
        or "blocked_pivot" in cat
    ):
        return "checkpoint_restore_recovery"

    # 3. Narrative memory retrieval & evidence synthesis
    if (
        cap == "memory.search_narrative"
        or "narrative_retrieval" in meta_blob
        or "search_narrative" in meta_blob
        or "courtroom" in meta_blob
        or "forced_submission_modal" in usr_txt
    ):
        return "narrative_memory_retrieval"

    # 4. Homeostatic logistics & RPG town/frontier navigation
    if (
        stream_sch == "logistics_homeostatic_dpo.v1"
        or "logistics" in meta_blob
        or "[homeostatic logistics]" in usr_txt
        or (str(meta.get("surface") or "").lower() == "pixel" and any(k in usr_txt for k in ("resupply", "heal", "shop", "补给", "治疗", "入口", "前沿", "门")))
    ):
        return "rpg_navigation_logistics"

    # 5. Multi-lane tactical defense & resource allocation
    if any(k in f"{meta.get('game_id') or ''} {meta_blob} {sys_txt[:300]}" for k in ("tactical-grid", "tactical_grid", "tower_defense", "multilane", "dp ", "部署", "阻挡")):
        return "multilane_td_resources"

    # 6. Strategic planning & complex Tier-2 deliberation
    if _th_len > 0 or "strategic_depth" in meta_blob or "tactical_depth" in meta_blob or mode == "tool_call":
        return "strategic_planning_complex"

    # 7. General visual grounding, atomic ops & exploration
    return "general_grounding_atomic"


def classify_oversampling_bucket(row: dict[str, Any], *, provenance: str, primary_capability: str) -> str:
    """Map row to Astra 6.3 High's 4 oversampling ceiling buckets (`<=4x`, `<=3x`, `<=2x`, `1x`)."""
    if provenance == "synthetic":
        return "synthetic_seed"
    meta = _extract_meta(row)
    sel_reason = str(meta.get("selection_reason") or "").strip().lower()
    _th_len, _mode, cap = _extract_reply_stats(row)
    if (
        primary_capability in ("epistemic_research_restraint", "checkpoint_restore_recovery")
        or cap in ("epistemic.consult", "epistemic.search", "session.restore", "session.checkpoint")
        or sel_reason in ("verified_recovery_breakthrough", "post_restore_breakthrough")
    ):
        return "real_epistemic_or_recovery"
    if primary_capability == "rpg_navigation_logistics":
        return "real_rpg_logistics"
    return "normal_operation"


def match_family_caps(row: dict[str, Any], game_id: str, cap_rules: Sequence[dict[str, Any]]) -> list[str]:
    """Return all configured cap-rule `family_id`s matching `row` (supports hierarchical caps like series + slice)."""
    meta = _extract_meta(row)
    g_low = game_id.strip().lower()
    gk_low = str(meta.get("group_key") or "").strip().lower()
    rid_low = str(meta.get("run_id") or "").strip().lower()
    src_low = str(meta.get("source") or "").strip().lower()
    # Only inspect basename (for absolute paths) or last 2 relative segments so host staging folder names
    # (e.g. `pack-b3-recovery-and-hegemony`) never falsely trigger unrelated family caps!
    img_tokens: list[str] = []
    for raw_img in (row.get("images") or ()):
        s_img = str(raw_img or "").replace("\\", "/").strip()
        p_img = Path(s_img)
        if p_img.is_absolute() or s_img.startswith("/") or bool(re.match(r"^[A-Za-z]:", s_img)):
            img_tokens.append(p_img.name.lower())
        else:
            parts = [pt.lower() for pt in p_img.parts if pt not in ("images", "frames", "content_addressed", "v47_harvest")]
            img_tokens.append("/".join(parts[-2:]))
    img_low = " ".join(img_tokens)
    haystack = f"{g_low} {gk_low} {rid_low} {src_low} {img_low}"

    matched: list[str] = []
    for rule in cap_rules:
        fid = str(rule.get("family_id") or "").strip()
        if not fid:
            continue
        exact_ids = {str(x).strip().lower() for x in (rule.get("match_exact_game_ids") or ()) if str(x).strip()}
        if exact_ids and g_low in exact_ids:
            matched.append(fid)
            continue
        tokens = [str(x).strip().lower() for x in (rule.get("match_tokens") or ()) if str(x).strip()]
        if tokens and any(tok in haystack for tok in tokens):
            matched.append(fid)
    return matched


def check_epistemic_tool_whitelist_consistency(row: dict[str, Any]) -> tuple[bool, str | None]:
    """Verify any `epistemic.consult`/`epistemic.search` call is explicitly declared in `Registered Tools`,
    `mode:"tool_call"` capability union, and `allowed_capabilities` (`whitelist_conflict == 0` gate)."""
    msgs = row.get("messages") or []
    if len(msgs) < 3:
        return True, None
    sys_txt = str(msgs[0].get("content") or "")
    ast_txt = str(msgs[2].get("content") or "")
    rej_txt = str(row.get("rejected_response") or "")
    meta = _extract_meta(row)
    allowed_caps = {str(c).strip() for c in (meta.get("allowed_capabilities") or ()) if str(c).strip()}

    m_union = _TOOL_CAP_UNION_EXTRACT_RE.search(sys_txt)
    union_caps = {x.strip() for x in m_union.group(1).split("|") if x.strip()} if m_union else set()

    called_ep_caps: set[str] = set()
    for txt in (ast_txt, rej_txt):
        if not txt.strip():
            continue
        body = _THINK_RE.sub("", txt).strip()
        if body.startswith("{") and body.endswith("}"):
            try:
                obj = json.loads(body)
            except ValueError:
                continue
            if isinstance(obj, dict) and obj.get("mode") == "tool_call":
                cap = str(obj.get("capability") or "").strip()
                if cap in ("epistemic.consult", "epistemic.search"):
                    called_ep_caps.add(cap)

    for cap in sorted(called_ep_caps):
        if cap not in sys_txt:
            return False, f"missing_from_system_prompt:{cap}"
        if union_caps and cap not in union_caps:
            return False, f"missing_from_tool_call_union:{cap}"
        if allowed_caps and cap not in allowed_caps:
            return False, f"missing_from_allowed_capabilities:{cap}"
    return True, None


def estimate_multimodal_tokens(row: dict[str, Any], resolved_imgs: Sequence[tuple[str, Path, str]], size_cache: dict[Path, tuple[int, int]]) -> int:
    """Conservative multimodal token estimate (Qwen4 32x32 visual patch-merge + ~0.55 tokens/char mixed CN/EN)."""
    img_toks = 0
    for _rel, src_p, _dig in resolved_imgs:
        rp = src_p.resolve()
        dims = size_cache.get(rp)
        if dims is None:
            try:
                with Image.open(rp) as im:
                    dims = (int(im.size[0]), int(im.size[1]))
            except Exception:
                dims = (1280, 800)
            size_cache[rp] = dims
        w, h = dims
        img_toks += max(1, ((w + 31) // 32) * ((h + 31) // 32))
    text_chars = sum(len(str(m.get("content") or "")) for m in (row.get("messages") or ()) if isinstance(m, dict))
    if "rejected_response" in row:
        text_chars += len(str(row.get("rejected_response") or ""))
    return img_toks + int(text_chars * 0.55)


def _ensure_top_sample_id(row: dict[str, Any], img_digests: Sequence[str], tag: str) -> dict[str, Any]:
    if str(row.get("sample_id") or "").strip():
        return row
    sig = _prompt_reply_dedup_sig(row, img_digests)
    row["sample_id"] = f"{tag}:{sig[:20]}"
    return row


def _dpo_parity_strict_ok(row: dict[str, Any]) -> bool:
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
    if ch_has != rj_has:
        return False
    if not ch_has and rj_any_tag:
        return False
    if has_fourth_bullet_in_think(ast) or has_fourth_bullet_in_think(rej):
        return False
    return True


def _courtroom_priority_score(row: dict[str, Any]) -> int:
    """Rank high-value courtroom samples (dual-card breakthrough, retrieval, forced submission, recovery) ahead of routine advance."""
    meta = _extract_meta(row)
    _th_len, _mode, cap = _extract_reply_stats(row)
    sub = str(meta.get("subkind") or meta.get("selection_reason") or "").lower()
    usr = str((row.get("messages") or [{}, {}])[1].get("content") or "").lower()
    score = 0
    if cap == "memory.search_narrative":
        score += 50
    if "forced_submission_modal" in usr:
        score += 40
    if any(k in sub for k in ("breakthrough", "recovery", "contradiction", "present", "dual", "restore")):
        score += 35
    if _th_len > 0:
        score += 10
    return score


def _prepare_and_validate_row(
    raw_row: dict[str, Any],
    *,
    roots: Sequence[Path],
    sha_cache: dict[Path, str],
    size_cache: dict[Path, tuple[int, int]],
    is_dpo: bool,
    source_tag: str,
    default_provenance: str | None,
    allow_legacy_cat_backfill: bool,
    max_est_tokens: int,
    filter_over_tokens: bool,
    drop_stats: Counter[str],
) -> tuple[dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]] | None:
    """Clean, canonicalize, and gate-verify one SFT or DPO candidate row."""
    row = json.loads(json.dumps(raw_row))
    msgs = row.get("messages") or []
    if len(msgs) != 3:
        drop_stats[f"{source_tag}:malformed_messages"] += 1
        return None

    # 1. Strip any 4th bullet in Tier-2 `<think>` (both chosen & rejected) BEFORE tier/M2-6 check
    ast = str(msgs[2].get("content") or "")
    new_ast, mod_a = normalize_tier2_think_max_3_bullets(ast)
    if mod_a:
        row["messages"][2]["content"] = new_ast
        drop_stats[f"{source_tag}:folded_4th_bullet_chosen"] += 1
    if is_dpo:
        rj = str(row.get("rejected_response") or "")
        new_rj, mod_r = normalize_tier2_think_max_3_bullets(rj)
        if mod_r:
            row["rejected_response"] = new_rj
            drop_stats[f"{source_tag}:folded_4th_bullet_rejected"] += 1

    # 2. Unify Tier-1 / Tier-2 prompt mode signal placement to `system` tail (live `prompt-composer.ts` contract!)
    row, mod_m = canonicalize_v32_prompt_mode_signals(row)
    if mod_m:
        drop_stats[f"{source_tag}:canonicalized_mode_signal"] += 1

    # 3. Tier-category-think consistency check & legacy repair
    norm_row, drop_reason, repaired = normalize_and_enforce_tier_consistency(
        row,
        allow_backfill_legacy_empty_category=allow_legacy_cat_backfill,
    )
    if norm_row is None:
        drop_stats[f"{source_tag}:{drop_reason}"] += 1
        return None
    row = norm_row
    if repaired:
        drop_stats[f"{source_tag}:tier_repaired"] += 1

    # 4. Recover `game_id` if missing/`unknown`, and assign explicit `provenance` & `primary_capability`
    meta_key = "dpo_meta" if is_dpo and isinstance(row.get("dpo_meta"), dict) else ("sash_meta" if isinstance(row.get("sash_meta"), dict) else ("dpo_meta" if is_dpo else "sash_meta"))
    if not isinstance(row.get(meta_key), dict):
        row[meta_key] = {}
    rec_gid, was_rec = recover_game_id_from_metadata(row)
    if was_rec:
        drop_stats[f"{source_tag}:recovered_unknown_game_id"] += 1
    prov = resolve_row_provenance(row, default_provenance=default_provenance)
    prim_cap = classify_primary_capability(row)

    # Preserve closed M13-4 stream schemas intact (only backfill game_id/provenance on non-closed rows)
    stream_sch = str(row[meta_key].get("stream_schema") or "")
    is_closed_m13 = stream_sch in (
        "epistemic_assisted_sft.v1",
        "epistemic_assisted_dpo.v1",
        "epistemic_detached_sft.v1",
        "epistemic_detached_dpo.v1",
        "epistemic_unassisted_reproduction_sft.v1",
        "logistics_homeostatic_dpo.v1",
    )
    if not is_closed_m13:
        if was_rec or not str(row[meta_key].get("game_id") or "").strip():
            row[meta_key]["game_id"] = rec_gid
        row[meta_key]["provenance"] = prov
        row[meta_key]["v4_7_primary_capability"] = prim_cap
        row[meta_key]["v4_7_source_tag"] = source_tag

    # 5. Image resolution & SHA-256
    resolved_imgs, imgs_ok = _row_image_hashes(row, roots, sha_cache)
    if not imgs_ok:
        drop_stats[f"{source_tag}:missing_image"] += 1
        return None

    # 6. Hard safety / hygiene / whitelist / parity gates
    if scan_secret_leaks(row):
        drop_stats[f"{source_tag}:secret_leak"] += 1
        return None
    if _has_decision_audit_residual(row):
        drop_stats[f"{source_tag}:decision_audit_residual"] += 1
        return None
    if find_mrs_directive_leaks(str(row["messages"][1].get("content") or "")):
        drop_stats[f"{source_tag}:mrs_directive_leak"] += 1
        return None
    wl_ok, wl_err = check_epistemic_tool_whitelist_consistency(row)
    if not wl_ok:
        drop_stats[f"{source_tag}:epistemic_whitelist:{wl_err}"] += 1
        return None
    if not audit_atomic_sample_m2_6(row, expect_dpo=is_dpo).get("ok"):
        drop_stats[f"{source_tag}:m2_6_fail"] += 1
        return None
    if not check_tier_category_think_conflict(row).get("ok"):
        drop_stats[f"{source_tag}:tier_conflict"] += 1
        return None
    if is_dpo and not _dpo_parity_strict_ok(row):
        drop_stats[f"{source_tag}:dpo_parity_fail"] += 1
        return None
    if has_fourth_bullet_in_think(str(row["messages"][2].get("content") or "")):
        drop_stats[f"{source_tag}:fourth_bullet_residual"] += 1
        return None

    est_toks = estimate_multimodal_tokens(row, resolved_imgs, size_cache)
    if filter_over_tokens and max_est_tokens > 0 and est_toks > max_est_tokens:
        drop_stats[f"{source_tag}:over_max_est_tokens"] += 1
        return None

    img_digs = [d for _, _, d in resolved_imgs]
    row = _ensure_top_sample_id(row, img_digs, source_tag)
    th_len, mode, cap = _extract_reply_stats(row)
    info = {
        "source_tag": source_tag,
        "game_id": rec_gid,
        "provenance": prov,
        "primary_capability": prim_cap,
        "tier": "tier2_escalated" if th_len > 0 else "tier1_direct",
        "think_chars": th_len,
        "mode": mode,
        "capability": cap,
        "est_tokens": est_toks,
        "is_dpo": is_dpo,
        "sig": _prompt_reply_dedup_sig(row, img_digs),
        "img_digs": img_digs,
        "oversampling_bucket": classify_oversampling_bucket(row, provenance=prov, primary_capability=prim_cap),
        "template_key": (
            f"{row[meta_key].get('run_id') or ''}:{row[meta_key].get('stream_schema') or row[meta_key].get('subkind') or ''}"
            if prov == "synthetic"
            else ""
        ),
    }
    return row, resolved_imgs, info


def blank_color(rgb: Image.Image) -> str | None:
    extrema = rgb.getextrema()
    if min(lo for lo, hi in extrema) >= 250:
        return "white"
    if max(hi for lo, hi in extrema) <= 5:
        return "black"
    return None


def assemble_v47_bundle(
    *,
    out_dir: Path | str,
    v46_base_dir: Path | str,
    v47_staging_dir: Path | str | None = None,
    extra_harvest_jsonls: Sequence[Path | str] = (),
    epistemic_seed_jsonl: Path | str | None = None,
    cfg: V47BundleConfig | None = None,
    pack_tar_path: Path | str | None = None,
    image_sources: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Assemble, cap, balance, verify zero-leakage, and optionally tar-pack the `V4.7` 8k/1.6k training bundle."""
    c = cfg or V47BundleConfig.load_default()
    if not 0 <= float(c.new_event_val_ratio) < 1:
        raise ValueError("new_event_val_ratio must be in [0, 1)")
    held_out = _holdout_pattern()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    base_p = Path(v46_base_dir).resolve()
    st7_p = Path(v47_staging_dir).resolve() if v47_staging_dir else None

    excluded_lower = {x.strip().lower() for x in (c.excluded_duplicate_filenames or ())}

    # Collect explicit non-duplicate input JSONLs
    new_input_specs: list[tuple[str, Path, list[Path], str | None]] = []
    if st7_p is not None and st7_p.is_dir():
        standard_st7 = (
            ("v47_m10_courtroom", st7_p / "v47_trials_courtroom_candidates.jsonl", "autonomous"),
            ("v47_m12_breakthrough", st7_p / "v47_m12_400_breakthrough_candidates.jsonl", "autonomous"),
            ("v47_m13_m14_unified", st7_p / "v47_unified_m13_m14_candidates.jsonl", "autonomous"),
        )
        for tag, jp, def_prov in standard_st7:
            if jp.is_file():
                new_input_specs.append((tag, jp, [st7_p, base_p], def_prov))
        if epistemic_seed_jsonl is None:
            cand_seed = st7_p / "v47_epistemic_activation_seed_pack.jsonl"
            if cand_seed.is_file():
                epistemic_seed_jsonl = cand_seed

    if epistemic_seed_jsonl is not None:
        sp = Path(epistemic_seed_jsonl).resolve()
        if sp.is_file():
            roots_sp = [sp.parent]
            if st7_p is not None and st7_p not in roots_sp:
                roots_sp.append(st7_p)
            new_input_specs.append(("v47_epistemic_seed", sp, roots_sp, "synthetic"))

    for idx_ex, raw_ex in enumerate(extra_harvest_jsonls, start=1):
        ep = Path(raw_ex).resolve()
        if ep.name.lower() in excluded_lower:
            raise ValueError(
                f"Refusing duplicate standalone Phase 5 file {ep.name!r}: already included in unified M13+M14 candidates."
            )
        if not ep.is_file():
            raise FileNotFoundError(f"Extra harvest JSONL not found: {ep}")
        roots_ex = [ep.parent, ep.parent.parent]
        if st7_p is not None:
            roots_ex.append(st7_p)
        roots_ex.append(base_p)
        new_input_specs.append((f"extra_harvest_{idx_ex:02d}_{ep.stem[:24]}", ep, roots_ex, None))

    sha_cache: dict[Path, str] = {}
    size_cache: dict[Path, tuple[int, int]] = {}
    drop_stats: Counter[str] = Counter()
    denied_by_source: Counter[str] = Counter()
    blank_by_sha: dict[str, str | None] = {}

    def _drop_blank(imgs: Sequence[tuple[str, Path, str]], tag: str) -> bool:
        if not c.filter_blank_images:
            return False
        for _, path, digest in imgs:
            if digest not in blank_by_sha:
                with Image.open(path) as image:
                    blank_by_sha[digest] = blank_color(image.convert("RGB"))
            if color := blank_by_sha[digest]:
                drop_stats[f"{tag}:blank_{color}"] += 1
                return True
        return False

    def _deny_training_candidate(row: dict[str, Any], path: Path, tag: str) -> bool:
        if not _is_held_out(row, path, held_out):
            return False
        denied_by_source[tag] += 1
        return True

    def _load_split_file(
        path: Path,
        roots: Sequence[Path],
        *,
        is_dpo: bool,
        tag: str,
        def_prov: str | None,
        allow_legacy_cat: bool,
        filter_tokens: bool,
        training: bool = False,
    ) -> list[tuple[dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]]]:
        out_list: list[tuple[dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]]] = []
        for raw in _read_jsonl(path):
            if training and _deny_training_candidate(raw, path, tag):
                continue
            item = _prepare_and_validate_row(
                raw,
                roots=roots,
                sha_cache=sha_cache,
                size_cache=size_cache,
                is_dpo=is_dpo,
                source_tag=tag,
                default_provenance=def_prov,
                allow_legacy_cat_backfill=allow_legacy_cat,
                max_est_tokens=int(c.max_est_tokens),
                filter_over_tokens=filter_tokens,
                drop_stats=drop_stats,
            )
            if item is not None and not (training and _drop_blank(item[1], tag)):
                out_list.append(item)
        return out_list

    # 1. Load V4.6 base holdout val splits (immutable anchor holdouts — do not filter val by token budget!)
    base_roots = [base_p]
    base_val_fast = _load_split_file(
        base_p / "atomic_v4_6_val.jsonl",
        base_roots,
        is_dpo=False,
        tag="v46_val_fast",
        def_prov=None,
        allow_legacy_cat=True,
        filter_tokens=False,
    )
    base_val_full = _load_split_file(
        base_p / "atomic_v4_6_val_full.jsonl",
        base_roots,
        is_dpo=False,
        tag="v46_val_full",
        def_prov=None,
        allow_legacy_cat=True,
        filter_tokens=False,
    )
    base_dpo_val = _load_split_file(
        base_p / "atomic_v4_6_dpo_val.jsonl",
        base_roots,
        is_dpo=True,
        tag="v46_dpo_val",
        def_prov=None,
        allow_legacy_cat=True,
        filter_tokens=False,
    )

    # Load V4.6 base train & DPO train
    base_train = _load_split_file(
        base_p / "atomic_v4_6_train.jsonl",
        base_roots,
        is_dpo=False,
        tag="v46_base_train",
        training=True,
        def_prov=None,
        allow_legacy_cat=True,
        filter_tokens=bool(c.filter_over_max_est_tokens),
    )
    base_dpo_train = _load_split_file(
        base_p / "atomic_v4_6_dpo.jsonl",
        base_roots,
        is_dpo=True,
        tag="v46_base_dpo",
        training=True,
        def_prov=None,
        allow_legacy_cat=True,
        filter_tokens=bool(c.filter_over_max_est_tokens),
    )

    # 2. Build anchor val collision sets (`group_key`, canonical episode keys, image SHA-256)
    val_group_keys: set[str] = set()
    val_episode_keys: set[str] = set()
    val_img_shas: set[str] = set()

    def _add_to_val_barrier(row: dict[str, Any], imgs: Sequence[tuple[str, Path, str]]) -> None:
        gk = _extract_group_key(row)
        if gk:
            val_group_keys.add(gk)
        val_episode_keys.update(_extract_canonical_episode_keys(row))
        # Wave rows also depend on non-input evidence (including the rejected
        # outcome). Guard both frame encodings, pixel identity and scene keys.
        val_img_shas.update(_extract_meta(row).get("wave_evidence", []))
        for _rel, _src, dig in imgs:
            val_img_shas.add(dig)

    for r, imgs, _inf in (*base_val_fast, *base_val_full, *base_dpo_val):
        _add_to_val_barrier(r, imgs)

    # 3. Load ALL new V4.7 input files (splitting SFT vs DPO cleanly per file)
    new_sft_items: list[tuple[dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]]] = []
    new_dpo_items: list[tuple[dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]]] = []
    ingested_files_meta: list[dict[str, Any]] = []

    for tag, jp, roots_list, def_prov in new_input_specs:
        raw_rows = _read_jsonl(jp)
        sft_ok = 0
        dpo_ok = 0
        for raw in raw_rows:
            # All staging/seed/extra rows are training candidates before the lottery.
            if _deny_training_candidate(raw, jp, tag):
                continue
            is_dpo = "rejected_response" in raw
            item = _prepare_and_validate_row(
                raw,
                roots=roots_list,
                sha_cache=sha_cache,
                size_cache=size_cache,
                is_dpo=is_dpo,
                source_tag=tag,
                default_provenance=def_prov,
                allow_legacy_cat_backfill=False,
                max_est_tokens=int(c.max_est_tokens),
                filter_over_tokens=bool(c.filter_over_max_est_tokens),
                drop_stats=drop_stats,
            )
            if item is None or _drop_blank(item[1], tag):
                continue
            if is_dpo:
                new_dpo_items.append(item)
                dpo_ok += 1
            else:
                new_sft_items.append(item)
                sft_ok += 1
        ingested_files_meta.append(
            {
                "source_tag": tag,
                "path": str(jp),
                "sha256": _sha256_file(jp, sha_cache),
                "raw_rows": len(raw_rows),
                "valid_sft": sft_ok,
                "valid_dpo": dpo_ok,
            }
        )

    # 4. Atomic event/group-level holdout split for new events (zero explicitly disables it)
    # Guarantees ALL 6 streams + restraint + routing rows of the SAME event stay together in ONE split!
    new_val_event_keys: set[str] = set()
    if float(c.new_event_val_ratio) > 0.0:
        event_to_items: dict[str, list[tuple[dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]]]] = defaultdict(list)
        for item in (*new_sft_items, *new_dpo_items):
            r, imgs, _inf = item
            # Skip events already touching anchor val
            ek = _extract_canonical_episode_key(r)
            if ek:
                event_to_items[ek].append(item)
        eligible_events = sorted(ek for ek in event_to_items.keys() if ek not in val_episode_keys)
        if len(eligible_events) >= 2:
            rng_ev = random.Random(int(c.seed) + 77)
            shuffled_ev = list(eligible_events)
            rng_ev.shuffle(shuffled_ev)
            n_hold = max(1, int(round(len(shuffled_ev) * float(c.new_event_val_ratio))))
            if n_hold < len(shuffled_ev):
                # Small seed packs can disappear entirely in a large mixed lottery.
                # Allocate by input source, never by validation scores or target labels.
                # Keep the same shuffle, total event budget and atomic collision barrier.
                if c.stratify_seed_events:
                    seeds = [ek for ek in shuffled_ev if any(
                        info["source_tag"] == "v47_epistemic_seed" for _, _, info in event_to_items[ek]
                    )]
                    quota = min(n_hold, max(1, round(len(seeds) * c.new_event_val_ratio))) if seeds else 0
                    seed_set = set(seeds)
                    others = [ek for ek in shuffled_ev if ek not in seed_set]
                    shuffled_ev = seeds[:quota] + others + seeds[quota:]
                new_val_event_keys.update(shuffled_ev[:n_hold])
                for ek in new_val_event_keys:
                    for r, imgs, _inf in event_to_items[ek]:
                        _add_to_val_barrier(r, imgs)

    # Any new event that shares an image or episode/group key with val is blocked as an ENTIRE atomic event from train/dpo_train
    blocked_new_events: set[str] = set()
    for r, imgs, _inf in (*new_sft_items, *new_dpo_items):
        gk = _extract_group_key(r)
        eks = _extract_canonical_episode_keys(r)
        shas = {d for _, _, d in imgs}
        shas.update(_extract_meta(r).get("wave_evidence", []))
        if (gk and gk in val_group_keys) or (eks & val_episode_keys) or (shas & val_img_shas):
            blocked_new_events.update(eks)
            if gk:
                blocked_new_events.add(gk)

    def _collides_with_val(row: dict[str, Any], imgs: Sequence[tuple[str, Path, str]]) -> str | None:
        gk = _extract_group_key(row)
        if gk and gk in val_group_keys:
            return "val_group_leak"
        eks = _extract_canonical_episode_keys(row)
        if eks & val_episode_keys:
            return "val_episode_leak"
        if val_img_shas.intersection(_extract_meta(row).get("wave_evidence", [])):
            return "val_wave_evidence_leak"
        for _rel, _src, dig in imgs:
            if dig in val_img_shas:
                return "val_img_sha_leak"
        return None

    # 5. Assemble immutable + newly held-out validation splits & image materialization plan
    img_plan: dict[str, Path] = {}
    img_plan_sha: dict[str, str] = {}
    image_path_conflicts_rekeyed = 0

    def _normalize_portable_rel_img(raw_rel: str, dig: str) -> tuple[str, bool]:
        """Ensure every emitted image path is a clean POSIX relative path inside the bundle (no Windows drive letters or `..`)."""
        cleaned = str(raw_rel or "").replace("\\", "/").strip()
        p_obj = Path(cleaned)
        is_abs_or_unsafe = (
            not cleaned
            or p_obj.is_absolute()
            or cleaned.startswith("/")
            or bool(re.match(r"^[A-Za-z]:", cleaned))
            or ".." in p_obj.parts
        )
        if is_abs_or_unsafe:
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", p_obj.name or "frame.png")
            return f"images/v47_harvest/{dig[:16]}_{safe_name}", True
        return cleaned, (cleaned != str(raw_rel or ""))

    def _register_imgs(row: dict[str, Any], imgs: Sequence[tuple[str, Path, str]]) -> None:
        nonlocal image_path_conflicts_rekeyed
        new_rel_list: list[str] = []
        changed = False
        for raw_rel, src, dig in imgs:
            rel, norm_changed = _normalize_portable_rel_img(raw_rel, dig)
            if norm_changed:
                changed = True
            existing_sha = img_plan_sha.get(rel)
            if existing_sha is None:
                img_plan[rel] = src
                img_plan_sha[rel] = dig
                new_rel_list.append(rel)
            elif existing_sha == dig:
                new_rel_list.append(rel)
            else:
                safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(rel).name or "frame.png")
                rekey_rel = f"images/content_addressed/{dig[:16]}_{safe_name}"
                if rekey_rel in img_plan_sha and img_plan_sha[rekey_rel] != dig:
                    raise RuntimeError(f"Unresolvable SHA-256 image collision for {rekey_rel}")
                img_plan[rekey_rel] = src
                img_plan_sha[rekey_rel] = dig
                new_rel_list.append(rekey_rel)
                image_path_conflicts_rekeyed += 1
                changed = True
        if changed:
            row["images"] = new_rel_list

    final_val_fast: list[dict[str, Any]] = []
    final_val_full: list[dict[str, Any]] = []
    final_dpo_val: list[dict[str, Any]] = []
    seen_val_sigs: set[str] = set()
    seen_dpo_val_sigs: set[str] = set()

    for r, imgs, inf in base_val_fast:
        _register_imgs(r, imgs)
        final_val_fast.append(r)
    for r, imgs, inf in base_val_full:
        _register_imgs(r, imgs)
        seen_val_sigs.add(inf["sig"])
        final_val_full.append(r)
    for r, imgs, inf in base_dpo_val:
        _register_imgs(r, imgs)
        seen_dpo_val_sigs.add(inf["sig"])
        final_dpo_val.append(r)

    # Route newly held-out events cleanly into val_full / dpo_val (all 6 streams of the event stay in val!)
    train_new_sft_pool: list[tuple[dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]]] = []
    train_new_dpo_pool: list[tuple[dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]]] = []

    for r, imgs, inf in new_sft_items:
        ek = _extract_canonical_episode_key(r)
        eks = _extract_canonical_episode_keys(r)
        gk = _extract_group_key(r)
        if ek and ek in new_val_event_keys:
            if inf["sig"] not in seen_val_sigs:
                seen_val_sigs.add(inf["sig"])
                _register_imgs(r, imgs)
                final_val_full.append(r)
                final_val_fast.append(r)
            continue
        if (eks & blocked_new_events) or (gk and gk in blocked_new_events) or (_collides_with_val(r, imgs) is not None):
            drop_stats[f"{inf['source_tag']}:val_collision_blocked"] += 1
            continue
        train_new_sft_pool.append((r, imgs, inf))

    for r, imgs, inf in new_dpo_items:
        ek = _extract_canonical_episode_key(r)
        eks = _extract_canonical_episode_keys(r)
        gk = _extract_group_key(r)
        if ek and ek in new_val_event_keys:
            if inf["sig"] not in seen_dpo_val_sigs:
                seen_dpo_val_sigs.add(inf["sig"])
                _register_imgs(r, imgs)
                final_dpo_val.append(r)
            continue
        if (eks & blocked_new_events) or (gk and gk in blocked_new_events) or (_collides_with_val(r, imgs) is not None):
            drop_stats[f"{inf['source_tag']}:dpo_val_collision_blocked"] += 1
            continue
        train_new_dpo_pool.append((r, imgs, inf))

    # 6. Deduplicate unique train SFT & DPO pools (prioritizing NEW V4.7 items over V4.6 base!)
    # Enforce courtroom new-SFT curation quota (`<= max_new_courtroom_sft`, prioritizing breakthroughs/retrieval/modals)
    courtroom_rule = next((rr for rr in c.family_cap_rules if rr.get("family_id") == "courtroom_avg"), None)

    def _is_courtroom(row: dict[str, Any], gid: str) -> bool:
        if courtroom_rule is None:
            return False
        return "courtroom_avg" in match_family_caps(row, gid, [courtroom_rule])

    curated_new_sft: list[tuple[dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]]] = []
    new_courtroom_cands: list[tuple[int, int, tuple[dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]]]] = []
    for idx_i, item in enumerate(train_new_sft_pool):
        r, imgs, inf = item
        if _is_courtroom(r, inf["game_id"]):
            new_courtroom_cands.append((-_courtroom_priority_score(r), idx_i, item))
        else:
            curated_new_sft.append(item)
    new_courtroom_cands.sort(key=lambda t: (t[0], t[1]))
    kept_new_courtroom = [it for _, _, it in new_courtroom_cands[: max(0, int(c.max_new_courtroom_sft))]]
    dropped_new_courtroom = max(0, len(new_courtroom_cands) - len(kept_new_courtroom))
    if dropped_new_courtroom:
        drop_stats["new_courtroom_sft_curated_cap"] += dropped_new_courtroom
    curated_new_sft.extend(kept_new_courtroom)

    # Deduplicate SFT unique pool (new items first, then V4.6 base train)
    unique_sft: list[tuple[bool, dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]]] = []
    seen_sft_sigs: set[str] = set()
    for is_new, src_pool in ((True, curated_new_sft), (False, base_train)):
        for r, imgs, inf in src_pool:
            col = _collides_with_val(r, imgs)
            if col is not None:
                drop_stats[f"{inf['source_tag']}:{col}"] += 1
                continue
            if inf["sig"] in seen_sft_sigs:
                drop_stats[f"{inf['source_tag']}:dedup_sft"] += 1
                continue
            seen_sft_sigs.add(inf["sig"])
            unique_sft.append((is_new, r, imgs, inf))

    # Deduplicate DPO unique pool (new items first, then V4.6 base DPO)
    unique_dpo: list[tuple[bool, dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]]] = []
    seen_dpo_sigs: set[str] = set()
    for is_new, src_pool in ((True, train_new_dpo_pool), (False, base_dpo_train)):
        for r, imgs, inf in src_pool:
            col = _collides_with_val(r, imgs)
            if col is not None:
                drop_stats[f"{inf['source_tag']}:{col}"] += 1
                continue
            if inf["sig"] in seen_dpo_sigs:
                drop_stats[f"{inf['source_tag']}:dedup_dpo"] += 1
                continue
            seen_dpo_sigs.add(inf["sig"])
            unique_dpo.append((is_new, r, imgs, inf))

    # 7. Exposure budget selection with STRICT family caps, synthetic template caps, & oversampling ceilings!
    def _compute_cap_limits(budget: int, is_dpo_mode: bool) -> dict[str, int]:
        out: dict[str, int] = {}
        key = "max_dpo_ratio" if is_dpo_mode else "max_sft_ratio"
        for rule in c.family_cap_rules:
            fid = str(rule.get("family_id") or "").strip()
            ratio = rule.get(key)
            if fid and ratio is not None:
                out[fid] = max(1, int(budget * float(ratio)))
        return out

    def _select_with_caps(
        pool: Sequence[tuple[bool, dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]]],
        *,
        total_budget: int,
        tier_targets: dict[str, int] | None,
        is_dpo_mode: bool,
        seed_offset: int,
    ) -> tuple[list[tuple[dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]]], Counter[str], dict[str, int]]:
        rng = random.Random(int(c.seed) + seed_offset)
        family_limits = _compute_cap_limits(total_budget, is_dpo_mode)
        synth_tmpl_limit = max(
            1,
            int(
                total_budget
                * float(
                    c.max_single_synthetic_template_dpo_ratio
                    if is_dpo_mode
                    else c.max_single_synthetic_template_sft_ratio
                )
            ),
        )

        # Deterministic priority ordering:
        # 1) New V4.7 scarce-capability items (epistemic, restore/recovery, RPG logistics, multi-lane TD)
        # 2) Other new V4.7 items
        # 3) Existing V4.6 scarce-capability items
        # 4) Existing V4.6 regular items (shuffled deterministically for uniform multi-game coverage)
        scarce_caps = {
            "epistemic_research_restraint",
            "checkpoint_restore_recovery",
            "rpg_navigation_logistics",
            "multilane_td_resources",
            "narrative_memory_retrieval",
        }
        buckets_prio: list[list[tuple[bool, dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]]]] = [[], [], [], []]
        for entry in pool:
            is_new, _r, _imgs, inf = entry
            is_scarce = inf["primary_capability"] in scarce_caps
            if is_new and is_scarce:
                buckets_prio[0].append(entry)
            elif is_new:
                buckets_prio[1].append(entry)
            elif is_scarce:
                buckets_prio[2].append(entry)
            else:
                buckets_prio[3].append(entry)
        for b in buckets_prio:
            rng.shuffle(b)
        # Within regular V4.6 base rows (Priority 3), prefer admitting `tier1_direct` before `tier2_escalated`
        # so family-capped genres allocate remaining base quota toward the scarcer Tier-1 direct pool!
        buckets_prio[3].sort(key=lambda entry: 0 if entry[3]["tier"] == "tier1_direct" else 1)

        selected: list[tuple[int, dict[str, Any], list[tuple[str, Path, str]], dict[str, Any]]] = []
        fam_counts: Counter[str] = Counter()
        tmpl_counts: Counter[str] = Counter()
        tier_counts: Counter[str] = Counter()
        row_exposures: Counter[str] = Counter()
        cap_drops: Counter[str] = Counter()

        def _can_emit(row: dict[str, Any], inf: dict[str, Any], fams: Sequence[str], max_copies: int) -> tuple[bool, str | None]:
            if len(selected) >= total_budget:
                return False, "budget_full"
            if tier_targets is not None:
                t_lim = tier_targets.get(inf["tier"], total_budget)
                if tier_counts[inf["tier"]] >= t_lim:
                    return False, f"tier_budget_full:{inf['tier']}"
            if row_exposures[inf["sig"]] >= max_copies:
                return False, "oversampling_ceiling"
            for fid in fams:
                lim = family_limits.get(fid)
                if lim is not None and fam_counts[fid] >= lim:
                    return False, f"family_cap:{fid}"
            if inf["provenance"] == "synthetic" and inf["template_key"]:
                if tmpl_counts[inf["template_key"]] >= synth_tmpl_limit:
                    return False, "synthetic_template_cap"
            return True, None

        def _admit(prio_rank: int, r: dict[str, Any], imgs: list[tuple[str, Path, str]], inf: dict[str, Any], fams: Sequence[str]) -> None:
            selected.append((prio_rank, r, imgs, inf))
            tier_counts[inf["tier"]] += 1
            row_exposures[inf["sig"]] += 1
            for fid in fams:
                fam_counts[fid] += 1
            if inf["provenance"] == "synthetic" and inf["template_key"]:
                tmpl_counts[inf["template_key"]] += 1

        # Pass 1a: Emit 1x unique admission for Priority 0..2 (all NEW V4.7 items + existing scarce items)
        admitted_for_boost: list[tuple[int, dict[str, Any], list[tuple[str, Path, str]], dict[str, Any], list[str], int]] = []
        for prio_idx in (0, 1, 2):
            for _is_new, r, imgs, inf in buckets_prio[prio_idx]:
                fams = match_family_caps(r, inf["game_id"], c.family_cap_rules)
                os_bucket = inf["oversampling_bucket"]
                ceil_k = max(1, int(c.oversampling_ceilings.get(os_bucket, 1)))
                def_w = min(ceil_k, max(1, int(c.default_weights.get(os_bucket, 1))))
                if is_dpo_mode:
                    # Keep DPO unique diversity high (~1,350+ unique pairs) while still boosting scarce real tools 2x
                    def_w = 1 if _extract_meta(r).get("source") == "wave_preference" else min(def_w, 2)
                ok, reason = _can_emit(r, inf, fams, ceil_k)
                if not ok:
                    cap_drops[str(reason)] += 1
                    continue
                _admit(prio_idx, r, imgs, inf, fams)
                if def_w > 1:
                    admitted_for_boost.append((prio_idx, r, imgs, inf, fams, min(ceil_k, def_w)))

        # Pass 1b (SFT): Apply bounded oversampling (`2..def_w <= ceil_k`) to scarce Priority 0..2 items
        # BEFORE filling remaining slots with generic V4.6 Priority-3 rows so Tier-2 budget never starves scarce tools!
        def _run_boost_pass() -> None:
            max_rounds = max((w for *_, w in admitted_for_boost), default=1)
            for _round in range(2, max_rounds + 1):
                for prio_idx, r, imgs, inf, fams, target_w in admitted_for_boost:
                    if row_exposures[inf["sig"]] >= target_w:
                        continue
                    ok, reason = _can_emit(r, inf, fams, target_w)
                    if not ok:
                        cap_drops[f"boost:{reason}"] += 1
                        continue
                    _admit(prio_idx + 10, r, imgs, inf, fams)

        if not is_dpo_mode:
            _run_boost_pass()

        # Pass 2: Fill remaining Tier-1 & Tier-2 budget with 1x unique Priority-3 (diverse existing V4.6 base rows)
        for _is_new, r, imgs, inf in buckets_prio[3]:
            fams = match_family_caps(r, inf["game_id"], c.family_cap_rules)
            os_bucket = inf["oversampling_bucket"]
            ceil_k = max(1, int(c.oversampling_ceilings.get(os_bucket, 1)))
            ok, reason = _can_emit(r, inf, fams, ceil_k)
            if not ok:
                cap_drops[str(reason)] += 1
                continue
            _admit(3, r, imgs, inf, fams)

        if is_dpo_mode:
            # In DPO mode, admit ALL unique pairs first (Pass 1a + Pass 2), then boost scarce tools into remaining budget
            _run_boost_pass()

        # Pass 3: Actual-denominator family cap convergence!
        # When `len(selected) < total_budget` (e.g., because normal-op 1x ceiling yields < 8,000 unique SFT rows),
        # trim ONLY lowest-priority excess rows (Priority 3 base -> boost copies -> Priority 1/2 -> Priority 0)
        # so EVERY family strictly satisfies `count / actual_total <= max_ratio` in addition to `count <= budget * max_ratio`!
        actual_limits = dict(family_limits)
        ratio_key = "max_dpo_ratio" if is_dpo_mode else "max_sft_ratio"
        for _iter in range(12):
            cur_n = len(selected)
            if cur_n <= 0:
                break
            tight_limits: dict[str, int] = {}
            for rule in c.family_cap_rules:
                fid = str(rule.get("family_id") or "").strip()
                ratio = rule.get(ratio_key)
                if fid and ratio is not None:
                    tight_limits[fid] = min(family_limits.get(fid, cur_n), max(1, int(cur_n * float(ratio))))
            cur_fam: Counter[str] = Counter()
            item_fams: list[list[str]] = []
            for _pr, r, _imgs, inf in selected:
                fms = match_family_caps(r, inf["game_id"], c.family_cap_rules)
                item_fams.append(fms)
                for fid in fms:
                    cur_fam[fid] += 1
            over_fids = {fid: cur_fam[fid] - lim for fid, lim in tight_limits.items() if cur_fam[fid] > lim}
            if not over_fids:
                actual_limits = tight_limits
                break
            # Rank removable indices: trim Priority 3 (generic base) first, then boost copies of that family,
            # preserving Priority 0 (new V4.7 scarce rows) to the very last!
            # Order of removal priority (lowest key removed first):
            # prio 3 -> prio 12 -> prio 11 -> prio 2 -> prio 1 -> prio 10 -> prio 0;
            # within the same priority rank, evict surplus `tier2_escalated` before scarcer `tier1_direct`.
            def _evict_key(idx_pos: int) -> tuple[int, int, int]:
                pr = selected[idx_pos][0]
                tier_evict = 0 if selected[idx_pos][3]["tier"] == "tier2_escalated" else 1
                rank_map = {3: 0, 12: 1, 11: 2, 2: 3, 1: 4, 10: 5, 0: 6}
                return (rank_map.get(pr, 6), tier_evict, -idx_pos)

            drop_indices: set[int] = set()
            for fid, excess in sorted(over_fids.items(), key=lambda kv: -kv[1]):
                cand_idxs = [i for i in range(cur_n) if i not in drop_indices and fid in item_fams[i]]
                cand_idxs.sort(key=_evict_key)
                for di in cand_idxs[:excess]:
                    drop_indices.add(di)
                    cap_drops[f"actual_ratio_trim:{fid}"] += 1
            if not drop_indices:
                actual_limits = tight_limits
                break
            selected = [it for i, it in enumerate(selected) if i not in drop_indices]
            actual_limits = tight_limits

        return [(r, imgs, inf) for _pr, r, imgs, inf in selected], cap_drops, actual_limits

    sft_budget = max(1, int(c.sft_exposure_target))
    t1_target = int(round(sft_budget * float(c.sft_tier1_ratio)))
    t2_target = sft_budget - t1_target
    sel_sft_items, sft_cap_drops, sft_family_limits = _select_with_caps(
        unique_sft,
        total_budget=sft_budget,
        tier_targets={"tier1_direct": t1_target, "tier2_escalated": t2_target},
        is_dpo_mode=False,
        seed_offset=11,
    )

    dpo_budget = max(1, int(c.dpo_exposure_target))
    sel_dpo_items, dpo_cap_drops, dpo_family_limits = _select_with_caps(
        unique_dpo,
        total_budget=dpo_budget,
        tier_targets=None,
        is_dpo_mode=True,
        seed_offset=23,
    )

    final_train_sft: list[dict[str, Any]] = []
    final_train_sft_infos: list[dict[str, Any]] = []
    for r, imgs, inf in sel_sft_items:
        _register_imgs(r, imgs)
        final_train_sft.append(r)
        final_train_sft_infos.append(inf)

    final_dpo_train: list[dict[str, Any]] = []
    final_dpo_train_infos: list[dict[str, Any]] = []
    for r, imgs, inf in sel_dpo_items:
        _register_imgs(r, imgs)
        final_dpo_train.append(r)
        final_dpo_train_infos.append(inf)

    if c.shuffle_train:
        rng_sh = random.Random(int(c.seed) + 99)
        paired_sft = list(zip(final_train_sft, final_train_sft_infos))
        rng_sh.shuffle(paired_sft)
        final_train_sft = [x[0] for x in paired_sft]
        final_train_sft_infos = [x[1] for x in paired_sft]

        paired_dpo = list(zip(final_dpo_train, final_dpo_train_infos))
        rng_sh.shuffle(paired_dpo)
        final_dpo_train = [x[0] for x in paired_dpo]
        final_dpo_train_infos = [x[1] for x in paired_dpo]

    # 8. Materialize verified independent image copies (no symlinks / hardlinks)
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

    # 9. Full 30-cell post-merge cross-split zero-leakage matrix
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
    anti_leakage_res["new_heldout_val_events"] = sorted(new_val_event_keys)

    # 10. Compute Five-Dimensional Distributions & Full Hard-Gate Audits
    def _build_5d_report(
        rows: Sequence[dict[str, Any]],
        infos: Sequence[dict[str, Any]],
        family_limits: dict[str, int],
    ) -> dict[str, Any]:
        by_cap: Counter[str] = Counter()
        by_game: Counter[str] = Counter()
        by_family: Counter[str] = Counter()
        by_tool: Counter[str] = Counter()
        by_tier: Counter[str] = Counter()
        by_source: Counter[str] = Counter()
        by_provenance: Counter[str] = Counter()
        unique_sigs: set[str] = set()
        unique_events: set[str] = set()
        sig_counts: Counter[str] = Counter()
        max_exposure_by_bucket: dict[str, int] = {}
        est_tokens_total = 0

        for r, inf in zip(rows, infos):
            by_cap[inf["primary_capability"]] += 1
            by_game[inf["game_id"]] += 1
            for fid in match_family_caps(r, inf["game_id"], c.family_cap_rules):
                by_family[fid] += 1
            if inf["capability"]:
                by_tool[inf["capability"]] += 1
            by_tier[inf["tier"]] += 1
            by_source[inf["source_tag"]] += 1
            by_provenance[inf["provenance"]] += 1
            unique_sigs.add(inf["sig"])
            ek = _extract_canonical_episode_key(r)
            if ek:
                unique_events.add(ek)
            sig_counts[inf["sig"]] += 1
            ob = inf["oversampling_bucket"]
            max_exposure_by_bucket[ob] = max(max_exposure_by_bucket.get(ob, 0), sig_counts[inf["sig"]])
            est_tokens_total += int(inf["est_tokens"])

        cap_violations: list[str] = []
        for fid, lim in family_limits.items():
            cnt = int(by_family.get(fid, 0))
            if cnt > lim:
                cap_violations.append(f"{fid}:{cnt}>{lim}")
        oversampling_violations: list[str] = []
        for ob, mx in max_exposure_by_bucket.items():
            ceil_v = int(c.oversampling_ceilings.get(ob, 1))
            if mx > ceil_v:
                oversampling_violations.append(f"{ob}:{mx}x>{ceil_v}x")

        total_n = len(rows)
        return {
            "exposure_rows": total_n,
            "unique_rows": len(unique_sigs),
            "unique_events": len(unique_events),
            "estimated_total_tokens": est_tokens_total,
            "by_capability": dict(by_cap.most_common()),
            "by_game_top25": dict(by_game.most_common(25)),
            "by_capped_family": {
                fid: {
                    "count": int(by_family.get(fid, 0)),
                    "limit": int(lim),
                    "pct": round(int(by_family.get(fid, 0)) / max(1, total_n) * 100.0, 2),
                }
                for fid, lim in family_limits.items()
            },
            "by_tool": dict(by_tool.most_common()),
            "by_tier": {
                k: {"count": int(by_tier.get(k, 0)), "pct": round(int(by_tier.get(k, 0)) / max(1, total_n) * 100.0, 2)}
                for k in ("tier1_direct", "tier2_escalated")
            },
            "by_source": dict(by_source.most_common()),
            "by_provenance": {k: int(by_provenance.get(k, 0)) for k in _VALID_PROVENANCES},
            "max_oversampling_by_bucket": max_exposure_by_bucket,
            "cap_violations": cap_violations,
            "oversampling_violations": oversampling_violations,
        }

    sft_5d = _build_5d_report(final_train_sft, final_train_sft_infos, sft_family_limits)
    dpo_5d = _build_5d_report(final_dpo_train, final_dpo_train_infos, dpo_family_limits)

    # Independent hard-gate verification across ALL 5 emitted splits!
    all_splits = (
        ("train_sft", final_train_sft, False),
        ("val_fast", final_val_fast, False),
        ("val_full", final_val_full, False),
        ("dpo_train", final_dpo_train, True),
        ("dpo_val", final_dpo_val, True),
    )
    m26_fail_by_split: dict[str, int] = {}
    tier_fail_by_split: dict[str, int] = {}
    fourth_bullet_by_split: dict[str, int] = {}
    mode_signal_fail_by_split: dict[str, int] = {}
    epistemic_wl_fail_by_split: dict[str, int] = {}
    secret_leaks_by_split: dict[str, int] = {}
    dpo_parity_fail = 0
    decision_audit_residuals = 0
    mrs_leaks = 0

    for sp_name, sp_rows, sp_is_dpo in all_splits:
        m26_f = 0
        t_f = 0
        b4_f = 0
        ms_f = 0
        wl_f = 0
        sec_f = 0
        for r in sp_rows:
            if not audit_atomic_sample_m2_6(r, expect_dpo=sp_is_dpo).get("ok"):
                m26_f += 1
            if not check_tier_category_think_conflict(r).get("ok"):
                t_f += 1
            if scan_secret_leaks(r):
                sec_f += 1
            if _has_decision_audit_residual(r):
                decision_audit_residuals += 1
            if find_mrs_directive_leaks(str((r.get("messages") or [{}, {}])[1].get("content") or "")):
                mrs_leaks += 1
            ast_txt = str((r.get("messages") or [{}, {}, {}])[2].get("content") or "")
            rej_txt = str(r.get("rejected_response") or "")
            if has_fourth_bullet_in_think(ast_txt) or (sp_is_dpo and has_fourth_bullet_in_think(rej_txt)):
                b4_f += 1
            sys_txt = str((r.get("messages") or [{}])[0].get("content") or "")
            usr_txt = str((r.get("messages") or [{}, {}])[1].get("content") or "")
            is_t2 = bool(_THINK_RE.search(ast_txt) and _THINK_RE.search(ast_txt).group(1).strip())
            if is_t2:
                if (
                    "Thinking Mode: ENABLED" not in sys_txt
                    or "Thinking Mode: ENABLED" in usr_txt
                    or "- Fast Mode (Tier 1):" in sys_txt
                    or "Fast Mode: Tier 1" in sys_txt
                ):
                    ms_f += 1
            else:
                if (
                    "Fast Mode: Tier 1" not in sys_txt
                    or "Fast Mode: Tier 1" in usr_txt
                    or "Thinking Mode: ENABLED" in sys_txt
                ):
                    ms_f += 1
            wl_ok, _ = check_epistemic_tool_whitelist_consistency(r)
            if not wl_ok:
                wl_f += 1
            if sp_is_dpo and not _dpo_parity_strict_ok(r):
                dpo_parity_fail += 1
        m26_fail_by_split[sp_name] = m26_f
        tier_fail_by_split[sp_name] = t_f
        fourth_bullet_by_split[sp_name] = b4_f
        mode_signal_fail_by_split[sp_name] = ms_f
        epistemic_wl_fail_by_split[sp_name] = wl_f
        secret_leaks_by_split[sp_name] = sec_f

    p_train = out_p / "atomic_v4_7_train.jsonl"
    p_val = out_p / "atomic_v4_7_val.jsonl"
    p_val_full = out_p / "atomic_v4_7_val_full.jsonl"
    p_dpo = out_p / "atomic_v4_7_dpo.jsonl"
    p_dpo_val = out_p / "atomic_v4_7_dpo_val.jsonl"
    p_manifest = out_p / "v4_7_manifest.json"

    non_portable_image_paths = 0
    missing_materialized_images = 0
    for _sp_name, sp_rows, _ in all_splits:
        for r in sp_rows:
            for img_rel in (r.get("images") or ()):
                s_rel = str(img_rel or "")
                p_rel = Path(s_rel)
                if (
                    not s_rel
                    or "\\" in s_rel
                    or p_rel.is_absolute()
                    or s_rel.startswith("/")
                    or bool(re.match(r"^[A-Za-z]:", s_rel))
                    or ".." in p_rel.parts
                ):
                    non_portable_image_paths += 1
                elif c.materialize_images and not (out_p / s_rel).is_file():
                    missing_materialized_images += 1

    gate_failures: list[str] = []
    if denied_by_source:
        gate_failures.append(f"zero_shot_training_denied={dict(denied_by_source)}")
    route_coverage = {
        "val_fast": audit_route_coverage(final_val_fast),
        "val_full": audit_route_coverage(final_val_full),
    }
    for split, report in route_coverage.items():
        if report["missing"]:
            gate_failures.append(f"INSUFFICIENT_EVIDENCE:{split}:{','.join(report['missing'])}")
    for sp_name, sp_rows, _ in all_splits:
        invalid_hops = sum(not valid_two_hop_target(row) for row in sp_rows)
        if invalid_hops:
            gate_failures.append(f"invalid_two_hop_target:{sp_name}={invalid_hops}")
        if len(sp_rows) == 0:
            gate_failures.append(f"empty_split:{sp_name}")
        if any(not str(r.get("sample_id") or "").strip() for r in sp_rows):
            gate_failures.append(f"missing_sample_id:{sp_name}")
    if non_portable_image_paths != 0:
        gate_failures.append(f"non_portable_image_paths={non_portable_image_paths}")
    if missing_materialized_images != 0:
        gate_failures.append(f"missing_materialized_images={missing_materialized_images}")
    if not anti_leakage_res["zero_leakage_verified"]:
        gate_failures.append("zero_leakage_verified=False")
    if sum(m26_fail_by_split.values()) != 0:
        gate_failures.append(f"m2_6_fail={m26_fail_by_split}")
    if sum(tier_fail_by_split.values()) != 0:
        gate_failures.append(f"tier_fail={tier_fail_by_split}")
    if sum(fourth_bullet_by_split.values()) != 0:
        gate_failures.append(f"fourth_bullet_fail={fourth_bullet_by_split}")
    if sum(mode_signal_fail_by_split.values()) != 0:
        gate_failures.append(f"mode_signal_fail={mode_signal_fail_by_split}")
    if sum(epistemic_wl_fail_by_split.values()) != 0:
        gate_failures.append(f"epistemic_whitelist_fail={epistemic_wl_fail_by_split}")
    if sum(secret_leaks_by_split.values()) != 0:
        gate_failures.append(f"secret_leaks={secret_leaks_by_split}")
    if dpo_parity_fail != 0:
        gate_failures.append(f"dpo_parity_fail={dpo_parity_fail}")
    if decision_audit_residuals != 0:
        gate_failures.append(f"decision_audit_residuals={decision_audit_residuals}")
    if mrs_leaks != 0:
        gate_failures.append(f"mrs_leaks={mrs_leaks}")
    if sft_5d["cap_violations"] or dpo_5d["cap_violations"]:
        gate_failures.append(f"cap_violations:sft={sft_5d['cap_violations']},dpo={dpo_5d['cap_violations']}")
    if sft_5d["oversampling_violations"] or dpo_5d["oversampling_violations"]:
        gate_failures.append(
            f"oversampling_violations:sft={sft_5d['oversampling_violations']},dpo={dpo_5d['oversampling_violations']}"
        )

    manifest = {
        "schemaVersion": "atomic_v4_7_bundle.v1",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "promptFormatVersion": "v3.2",
        "diagnosticPolicy": "advisory_progress",
        "datasetVersionFamily": "v4_7",
        "compatible_with": (
            "run_qwen4_v4_atomic.py --bundle-tar atomic_v4_7_bundle.tar "
            "--max-length 8192 --enable-dpo --dpo-merge-sft-before-dpo --dpo-rpo-alpha 0.2 "
            "--dpo-lr 2.5e-6 --dpo-save-steps 25 --dpo-eval-steps 25 --dpo-load-best-model-at-end"
        ),
        "config": asdict(c),
        "ingested_new_sources": ingested_files_meta,
        "counts": {
            "train_sft_exposure": len(final_train_sft),
            "train_sft_unique": sft_5d["unique_rows"],
            "train_sft_budget_target": sft_budget,
            "val_fast_total": len(final_val_fast),
            "val_full_total": len(final_val_full),
            "dpo_train_exposure": len(final_dpo_train),
            "dpo_train_unique": dpo_5d["unique_rows"],
            "dpo_train_budget_target": dpo_budget,
            "dpo_val_total": len(final_dpo_val),
            "total_unique_referenced_images": len(img_plan),
            "images_materialized": images_materialized,
            "m2_6_fail_by_split": m26_fail_by_split,
            "tier_fail_by_split": tier_fail_by_split,
            "fourth_bullet_fail_by_split": fourth_bullet_by_split,
            "mode_signal_fail_by_split": mode_signal_fail_by_split,
            "epistemic_whitelist_fail_by_split": epistemic_wl_fail_by_split,
            "secret_leaks_by_split": secret_leaks_by_split,
            "dpo_parity_fail": dpo_parity_fail,
            "decision_audit_residuals": decision_audit_residuals,
            "mrs_leaks": mrs_leaks,
            "non_portable_image_paths": non_portable_image_paths,
            "missing_materialized_images": missing_materialized_images,
        },
        "five_dimensional_distributions": {
            "train_sft": sft_5d,
            "dpo_train": dpo_5d,
        },
        "anti_leakage": anti_leakage_res,
        "zero_shot_training_denied": dict(denied_by_source),
        "route_coverage": route_coverage,
        "drop_stats": dict(drop_stats),
        "cap_drop_stats": {
            "sft": dict(sft_cap_drops),
            "dpo": dict(dpo_cap_drops),
        },
        "outputs": {
            "train_jsonl": str(p_train),
            "val_fast_jsonl": str(p_val),
            "val_full_jsonl": str(p_val_full),
            "dpo_train_jsonl": str(p_dpo),
            "dpo_val_jsonl": str(p_dpo_val),
            "manifest_json": str(p_manifest),
        },
        "archive": None,
        "gate_passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
    }

    if gate_failures:
        for stale_p in (p_train, p_val, p_val_full, p_dpo, p_dpo_val):
            if stale_p.exists():
                stale_p.unlink()
        if pack_tar_path is not None and Path(pack_tar_path).exists():
            Path(pack_tar_path).unlink()
        p_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(f"V4.7 bundle fail-closed gate rejected assembly: {', '.join(gate_failures)}")

    _write_jsonl(p_train, final_train_sft)
    _write_jsonl(p_val, final_val_fast)
    _write_jsonl(p_val_full, final_val_full)
    _write_jsonl(p_dpo, final_dpo_train)
    _write_jsonl(p_dpo_val, final_dpo_val)
    # Optional in-memory bindings for an independent disk audit without copying images.
    if image_sources is not None:
        image_sources.update(img_plan)
    p_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if pack_tar_path is not None:
        tar_p = Path(pack_tar_path)
        archive_meta = _pack_directory_to_tar(out_p, tar_p)
        sha_hex = str(archive_meta.get("sha256") or "")
        if sha_hex:
            sha_file = tar_p.with_name(f"{tar_p.name}.sha256")
            sha_file.write_text(f"{sha_hex}  {tar_p.name}\n", encoding="utf-8")
            archive_meta["sha256_path"] = str(sha_file)
        manifest["archive"] = archive_meta
        p_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return manifest


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assemble & audit V4.7 8,000/1,600 unified atomic bundle.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--v46-base-dir", required=True)
    parser.add_argument("--v47-staging-dir", default=None)
    parser.add_argument("--epistemic-seed-jsonl", default=None)
    parser.add_argument("--extra-harvest-jsonl", action="append", default=[], help="Additional Step-B or live harvest JSONL (repeatable).")
    parser.add_argument("--cap-config-json", default=None, help="Optional JSON cap/budget config (defaults to config/v47_bundle_caps.json).")
    parser.add_argument("--sft-target", type=int, default=None)
    parser.add_argument("--dpo-target", type=int, default=None)
    parser.add_argument("--max-est-tokens", type=int, default=None)
    parser.add_argument("--new-event-val-ratio", type=float, help="Fraction of new events held out (default 0.15, zero disables).")
    parser.add_argument("--no-materialize-images", action="store_true")
    parser.add_argument("--pack-tar", default=None, help="Optional output .tar path (e.g. atomic_v4_7_bundle.tar).")
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = V47BundleConfig.load_default(args.cap_config_json)
    if args.sft_target is not None:
        cfg.sft_exposure_target = int(args.sft_target)
    if args.dpo_target is not None:
        cfg.dpo_exposure_target = int(args.dpo_target)
    if args.max_est_tokens is not None:
        cfg.max_est_tokens = int(args.max_est_tokens)
    if args.new_event_val_ratio is not None:
        cfg.new_event_val_ratio = args.new_event_val_ratio
    if args.no_materialize_images:
        cfg.materialize_images = False

    manifest = assemble_v47_bundle(
        out_dir=args.out_dir,
        v46_base_dir=args.v46_base_dir,
        v47_staging_dir=args.v47_staging_dir,
        extra_harvest_jsonls=args.extra_harvest_jsonl,
        epistemic_seed_jsonl=args.epistemic_seed_jsonl,
        cfg=cfg,
        pack_tar_path=args.pack_tar,
    )
    print(
        json.dumps(
            {
                "gate_passed": manifest["gate_passed"],
                "route_coverage": manifest["route_coverage"],
                "counts": manifest["counts"],
                "train_sft_5d": manifest["five_dimensional_distributions"]["train_sft"],
                "dpo_train_5d": manifest["five_dimensional_distributions"]["dpo_train"],
                "zero_leakage_verified": manifest["anti_leakage"]["zero_leakage_verified"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
