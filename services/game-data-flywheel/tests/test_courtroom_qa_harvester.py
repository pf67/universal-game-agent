"""Unit tests for V4.7 generic long-horizon narrative QA harvester & BM25 A/B evaluator.

Uses strictly abstract symbolic codes (`SPK_A`, `LOC_ALPHA`, `ITEM_01`, `OPT_01`) with zero
hardcoded game identifiers, character names, place names, or evidence proper nouns (`I2 = 0`).
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.courtroom_qa_harvester import (  # noqa: E402
    HybridNarrativeBM25Retriever,
    NarrativeTimeline,
    TimelineEntry,
    _bboxes_overlap,
    _build_symmetric_neutral_think_and_rationale,
    _check_dpo_heading_and_think_parity,
    _detect_multi_choice_elements,
    _evaluate_window_hit,
    _extract_core_answer_tokens,
    _extract_non_leaking_cue_terms,
    _format_exact_action_brief,
    _point_in_bbox,
    _qa_passes_zero_leakage,
    _select_disjoint_distractor_choice,
    extract_narrative_timeline,
    generate_courtroom_qa_suite,
    harvest_v47_courtroom_candidates,
    run_retrieval_ab_benchmark,
    run_v47_courtroom_pipeline,
    tokenize_hybrid_narrative_text,
)
from flywheel.exporter.atomic_sft_packer import _THINK_RE, audit_atomic_sample_m2_6  # noqa: E402
from flywheel.exporter.v46_bundle_assembler import check_tier_category_think_conflict  # noqa: E402


def _write_png(path: Path, color: tuple[int, int, int] = (40, 80, 120)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 180), color).save(path)


def _build_synthetic_multi_phase_run(
    run_dir: Path,
    *,
    illegal_loops: int | None = 0,
    write_match_summary: bool = True,
    include_rollback_branch: bool = False,
) -> Path:
    """Create a 280-step purely abstract symbolic multi-act trace (`LOC_ALPHA`, `ITEM_01`, `OPT_01`)."""
    sc_dir = run_dir / "match-01"
    screens_dir = sc_dir / "screens"
    screens_dir.mkdir(parents=True, exist_ok=True)

    img_dialog = screens_dir / "frame_dialog.png"
    img_choice = screens_dir / "frame_choice.png"
    img_panel = screens_dir / "frame_panel.png"
    _write_png(img_dialog, (30, 60, 90))
    _write_png(img_choice, (60, 120, 60))
    _write_png(img_panel, (120, 60, 60))

    speakers = ["角色甲", "角色乙", "角色丙", "角色丁"]
    places = ["LOC_ALPHA", "LOC_BETA", "LOC_GAMMA", "LOC_DELTA", "LOC_EPSILON"]
    items = ["【ITEM_01】", "【ITEM_02】", "【ITEM_03】", "【ITEM_04】", "【ITEM_05】"]
    topics = [
        "关于现场电源切换记录，其实在断电前五分钟就已经触发警报",
        "因为通道监控时钟偏慢，所以门口出入记录不能直接采信",
        "虽然表面看像是普通失窃，但是柜体锁芯却没有任何撬动痕迹",
        "明明登记表写着当日闭馆，然而侧门刷卡终端却留下通行记录",
        "由于地下室湿度异常偏高，因此纸质单据边缘出现了明显水渍",
        "原来昨晚值班人员临时换岗，并非最初陈述里提到的那位人员",
        "根据气象站风速监测数据，推测窗闩是在暴雨前从内侧锁上的",
        "这份备份档案解释了相关人员为何深夜赶往北门核对编号",
    ]

    wm_entities = (
        "Tracked Memory Facts:\n"
        "- (general) fact_place_01: 档案记载事件发生地点为LOC_ALPHA，需在多选环节准确指认。\n"
        "- (general) fact_code_01: 门禁终端编号为A90421877，记录于7月4日14:30。\n"
        "[Entities]: character_角色甲[character]{role=成员甲} | "
        "character_角色乙[character]{role=成员乙} | "
        "character_角色丙[character]{role=成员丙} | "
        "location_LOC_ALPHA[location]{}\n"
        "[Episodic Beats]: beat-01-s18(s18): 角色甲在LOC_ALPHA发现门禁编号A90421877。 | "
        "beat-02-s195(s195): 角色丙的陈述与7月4日14:30的值班记录存在直接矛盾。"
    )

    turns: list[dict] = []

    if include_rollback_branch:
        turns.append(
            {
                "stepIndex": 1,
                "sessionId": "synth-sess-1",
                "gameId": "synthetic_narrative_01",
                "timelineEpoch": 0,
                "dispatched": True,
                "uiChanged": True,
                "progressClassification": "canonical_progress",
                "enableThinking": False,
                "beforeScreenshotPath": str(img_dialog),
                "chosenPayload": {"kind": "act", "action": {"op": "click", "x": 400, "y": 600}},
                "chosenRationale": "废弃世界线步骤。",
                "workingMemoryDigest": wm_entities,
                "observationBefore": {
                    "surfaceMode": "mixed",
                    "surfaceHash": "h-abandoned-0",
                    "viewport": {"width": 1280, "height": 720},
                    "visibleTextBlocks": [
                        {"region": "bottom_dialog", "text": "角色甲 废弃分支伪记录99887766绝对不应进入活跃时间线。"}
                    ],
                    "elements": [],
                },
            }
        )

    def _mk_turn(
        step: int,
        *,
        vis_blocks: list[dict],
        elements: list[dict],
        action: dict,
        rationale: str,
        enable_thinking: bool,
        prog: str,
        img_p: Path,
        surface_hash: str,
        thought: str = "",
        epoch: int | None = None,
    ) -> dict:
        row: dict = {
            "stepIndex": step,
            "sessionId": "synth-sess-1",
            "gameId": "synthetic_narrative_01",
            "dispatched": True,
            "uiChanged": True,
            "progressClassification": prog,
            "enableThinking": enable_thinking,
            "beforeScreenshotPath": str(img_p),
            "chosenPayload": {"kind": "act", "action": action},
            "chosenRationale": rationale,
            "chosenThought": thought,
            "memoryNotesWritten": [],
            "workingMemoryDigest": wm_entities,
            "observationBefore": {
                "surfaceMode": "mixed",
                "surfaceHash": surface_hash,
                "viewport": {"width": 1280, "height": 720},
                "visibleTextBlocks": vis_blocks,
                "elements": elements,
            },
        }
        if epoch is not None:
            row["timelineEpoch"] = epoch
        return row

    active_ep = 1 if include_rollback_branch else None
    for s in range(1, 281):
        spk = speakers[s % len(speakers)]
        if s == 2:
            turns.append(
                _mk_turn(
                    s,
                    vis_blocks=[
                        {"region": "center_stage", "text": "保存档案 读取档案 日志回放 游戏设置 按键提示 返回标题"}
                    ],
                    elements=[],
                    action={"op": "click", "x": 640, "y": 360},
                    rationale="进入主剧情场景。",
                    enable_thinking=False,
                    prog="canonical_progress",
                    img_p=img_dialog,
                    surface_hash=f"h-{s}",
                    epoch=active_ep,
                )
            )
            continue

        if s == 237:
            choice_elems = [
                {
                    "ref": "e1",
                    "source": "ocr",
                    "role": "button",
                    "name": "OPT_01_BETA",
                    "disabled": False,
                    "zone": "choices",
                    "bbox": {"x": 560, "y": 200, "width": 160, "height": 30},
                },
                {
                    "ref": "e2",
                    "source": "ocr",
                    "role": "button",
                    "name": "LOC_ALPHA",
                    "disabled": False,
                    "zone": "choices",
                    "bbox": {"x": 560, "y": 265, "width": 160, "height": 30},
                },
                {
                    "ref": "e3",
                    "source": "ocr",
                    "role": "button",
                    "name": "OPT_03_GAMMA",
                    "disabled": False,
                    "zone": "choices",
                    "bbox": {"x": 560, "y": 330, "width": 160, "height": 30},
                },
            ]
            turns.append(
                _mk_turn(
                    s,
                    vis_blocks=[
                        {"region": "center_stage", "text": "OPT_01_BETA LOC_ALPHA OPT_03_GAMMA"},
                        {"region": "bottom_dialog", "text": "角色甲 根据档案记录，本次事件的发生地代号就是 旁白徽章"},
                    ],
                    elements=choice_elems,
                    action={"op": "click", "x": 640, "y": 280},
                    rationale="依据已记录档案，事件发生地为LOC_ALPHA，点击中间正确选项推进流程。",
                    enable_thinking=True,
                    prog="canonical_progress",
                    img_p=img_choice,
                    surface_hash="h-choice-237",
                    thought="档案明确记载发生地是LOC_ALPHA，直接选择中间选项。",
                    epoch=active_ep,
                )
            )
            continue

        if s in (130, 146, 200, 229, 254):
            panel_elems = [
                {
                    "ref": "e1",
                    "source": "ocr",
                    "role": "button",
                    "name": "点击以查看详情",
                    "disabled": False,
                    "zone": "choices",
                    "bbox": {"x": 500, "y": 260, "width": 180, "height": 28},
                },
                {
                    "ref": "e2",
                    "source": "ocr",
                    "role": "button",
                    "name": "档案卡片",
                    "disabled": False,
                    "zone": "choices",
                    "bbox": {"x": 500, "y": 320, "width": 180, "height": 28},
                },
            ]
            turns.append(
                _mk_turn(
                    s,
                    vis_blocks=[
                        {"region": "top_hud", "text": f"人证 物证 档案条目{s} 持有人{spk}，登记于7月{(s % 9) + 1}日14:{s % 50:02d}，编号A9042{s:04d}"},
                        {"region": "center_stage", "text": f"(点击以查看详情) 核验结论第{s}项特征与现场样本完全吻合"},
                        {"region": "bottom_dialog", "text": "1/1"},
                    ],
                    elements=panel_elems,
                    action={"op": "click", "x": 1242, "y": 34},
                    rationale="档案栏页码为1/1且内容已查看完毕，点击右上角关闭按钮返回主对话推进流程。",
                    enable_thinking=True,
                    prog="canonical_progress",
                    img_p=img_panel,
                    surface_hash=f"h-panel-{s}",
                    thought="1) Visual/Diff: 面板已读完。\n2) Check: 1/1无更多页。\n3) Decision: 点击右上角关闭。",
                    epoch=active_ep,
                )
            )
            continue

        if s % 3 == 0:
            place = places[(s // 3) % len(places)]
            item = items[(s // 3) % len(items)]
            topic = topics[(s // 3) % len(topics)]
            hour = 8 + (s % 12)
            minute = (s * 7) % 60
            line_txt = (
                f"{spk} 第{s}号陈述提到在{place}于{hour:02d}:{minute:02d}发现{item}，"
                f"并且{topic}（编号K{s:06d}）。 旁白徽章"
            )
        else:
            line_txt = f"{spk} 关于第{s}步的调查进展，我确认刚才提到的细节确实值得再次核实，不能轻易下结论。 旁白徽章"

        turns.append(
            _mk_turn(
                s,
                vis_blocks=[{"region": "bottom_dialog", "text": line_txt}],
                elements=[
                    {
                        "ref": "e1",
                        "source": "ocr",
                        "role": "button",
                        "name": "继续",
                        "disabled": False,
                        "zone": "dialogue",
                        "bbox": {"x": 400, "y": 600, "width": 200, "height": 40},
                    }
                ],
                action={"op": "click", "ref": "e1"},
                rationale=f"点击对话框推进第{s}步主线剧情。",
                enable_thinking=(s % 19 == 0),
                prog="canonical_progress",
                img_p=img_dialog,
                surface_hash=f"h-dlg-{s}",
                epoch=active_ep,
            )
        )

    (sc_dir / "sft_raw_turns.jsonl").write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n",
        encoding="utf-8",
    )
    if write_match_summary:
        summary_obj: dict = {
            "sessionId": "synth-sess-1",
            "gameId": "synthetic_narrative_01",
            "steps": 280,
            "outcome": "max_steps",
        }
        if illegal_loops is not None:
            summary_obj["illegalActionLoops"] = illegal_loops
        (sc_dir / "match-summary.json").write_text(
            json.dumps(summary_obj, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return run_dir


class TestCourtroomQAHarvester(unittest.TestCase):
    def test_p1_1_domain_purity_and_symbolic_renaming_invariance(self) -> None:
        # Pure behavioral invariance test (zero domain/game proper-noun literals in EITHER production or test files!)
        with tempfile.TemporaryDirectory() as tmp:
            rdir = _build_synthetic_multi_phase_run(Path(tmp) / "synth_inv_a")
            raw_p = rdir / "match-01" / "sft_raw_turns.jsonl"
            renamed_dir = Path(tmp) / "synth_inv_b"
            (renamed_dir / "match-01").mkdir(parents=True, exist_ok=True)
            txt = raw_p.read_text(encoding="utf-8")
            for old, new in (
                ("角色甲", "角色戊"),
                ("角色乙", "角色己"),
                ("角色丙", "角色庚"),
                ("角色丁", "角色辛"),
                ("LOC_ALPHA", "LOC_OMEGA"),
                ("ITEM_01", "ITEM_99"),
            ):
                txt = txt.replace(old, new)
            (renamed_dir / "match-01" / "sft_raw_turns.jsonl").write_text(txt, encoding="utf-8")
            tl_a = extract_narrative_timeline(rdir)
            tl_b = extract_narrative_timeline(renamed_dir)
            self.assertEqual(len(tl_a.entries), len(tl_b.entries))
            self.assertIn("loc_omega", tl_b.entity_phrases)
            qa_a = generate_courtroom_qa_suite(tl_a, min_questions=60, max_questions=72)
            qa_b = generate_courtroom_qa_suite(tl_b, min_questions=60, max_questions=72)
            self.assertEqual(qa_a["question_count"], qa_b["question_count"])
            self.assertTrue(qa_b["qa_zero_leakage_verified"])
            ab_b = run_retrieval_ab_benchmark(tl_b, qa_b, arm_a_top_k=5, arm_a_context_radius=2, arm_b_recent_steps=15)
            self.assertGreaterEqual(ab_b["overall"]["arm_a_single_line_exact_hit_rate"], 0.90)

    def test_p0_1_core_answer_token_zero_leakage_blocks_repeated_numeric_secret(self) -> None:
        # 1) Astra P0-1 numeric counterexample: `"门禁密码是 776655，核对后确实是 776655。"`
        ent = TimelineEntry(
            index=0,
            step_index=15,
            run_id="r",
            scenario_id="m1",
            scene_key="early_investigation:dialogue",
            phase="early_investigation",
            fine_phase="early_investigation",
            region="bottom_dialog",
            speaker="角色甲",
            text="门禁密码是 776655，核对后确实是 776655。",
            raw_text="角色甲 门禁密码是 776655，核对后确实是 776655。",
        )
        core_toks = _extract_core_answer_tokens(["核对后确实是 776655"])
        self.assertIn("776655", core_toks)
        self.assertFalse(
            _qa_passes_zero_leakage(
                question="关于门禁密码是776655的记录，后续结论是什么？",
                retrieval_query="门禁密码 776655",
                evidence_substring="核对后确实是 776655",
                expected_answers=["核对后确实是 776655"],
                archive=[ent],
                gt_line_indices=[0],
            )
        )
        self.assertTrue(
            _qa_passes_zero_leakage(
                question="关于角色甲提到的门禁密码，档案记录的编号是多少？",
                retrieval_query="角色甲 门禁密码",
                evidence_substring="776655",
                expected_answers=["776655"],
                archive=[ent],
                gt_line_indices=[0],
            )
        )

        # 2) Astra P0-1 R2 counterexample: CJK content word containing single-char particle (`把` inside `门把手`)!
        # `"核查门把手、钥匙，然而沾血的是门把手。"` without `门把手` pre-registered as a dynamic entity.
        ent_handle = TimelineEntry(
            index=0,
            step_index=25,
            run_id="r",
            scenario_id="m1",
            scene_key="early_investigation:dialogue",
            phase="early_investigation",
            fine_phase="early_investigation",
            region="bottom_dialog",
            speaker="角色甲",
            text="核查门把手、钥匙，然而沾血的是门把手。",
            raw_text="角色甲 核查门把手、钥匙，然而沾血的是门把手。",
        )
        handle_toks = _extract_core_answer_tokens(["然而沾血的是门把手"], entity_phrases=())
        self.assertIn("门把手", handle_toks)
        self.assertIn("门把", handle_toks)
        self.assertIn("把手", handle_toks)
        cues = _extract_non_leaking_cue_terms(
            "角色甲 核查门把手、钥匙",
            forbidden_substrings=["然而沾血的是门把手"],
            entity_phrases=(),
        )
        for c in cues:
            self.assertNotIn("门把手", c)
            self.assertNotIn("门把", c)
            self.assertNotIn("把手", c)
        self.assertFalse(
            _qa_passes_zero_leakage(
                question="当剧情讨论到“核查门把手、钥匙”时，角色“角色甲”作出的具体反驳、判断或补充结论是什么？",
                retrieval_query="角色甲 核查门把手 钥匙",
                evidence_substring="然而沾血的是门把手",
                expected_answers=["然而沾血的是门把手"],
                archive=[ent_handle],
                gt_line_indices=[0],
                entity_phrases=(),
            )
        )
        # End-to-end QA generation over this exact counterexample line must emit ZERO stem/query leaks of `门把手`/`门把`/`把手`!
        ent_nb = TimelineEntry(
            index=1,
            step_index=26,
            run_id="r",
            scenario_id="m1",
            scene_key="early_investigation:dialogue",
            phase="early_investigation",
            fine_phase="early_investigation",
            region="bottom_dialog",
            speaker="角色乙",
            text="现场金属锁芯与检验单已归档完毕。",
            raw_text="角色乙 现场金属锁芯与检验单已归档完毕。",
        )
        mini_tl = NarrativeTimeline(
            run_id="r",
            run_dir="",
            scenario_id="m1",
            session_id="s",
            game_id="g",
            total_steps=26,
            entries=[ent_handle, ent_nb],
            beats=[],
            entity_phrases=[],
            entities_meta={},
            tracked_facts=[],
            phase_counts={"early_investigation": 2},
            fine_phase_counts={"early_investigation": 2},
        )
        mini_suite = generate_courtroom_qa_suite(mini_tl, min_questions=1, max_questions=10)
        self.assertEqual(mini_suite["zero_stem_leakage_violations"], 0)
        for q in mini_suite["questions"]:
            if "门把手" in q["evidence_substring"] or any("门把手" in a for a in q["expected_answers"]):
                for leaked in ("门把手", "门把", "把手"):
                    self.assertNotIn(leaked, q["question"])
                    self.assertNotIn(leaked, q["retrieval_query"])

        # 3) Astra P0-1 R3 counterexample: stopword-table term (`对话`) appearing inside the answer itself!
        # `"核查对话、录音，然而被删的是对话。"` MUST block `对话` in BOTH `question` AND `retrieval_query`!
        ent_dlg = TimelineEntry(
            index=0,
            step_index=30,
            run_id="r",
            scenario_id="m1",
            scene_key="early_investigation:dialogue",
            phase="early_investigation",
            fine_phase="early_investigation",
            region="bottom_dialog",
            speaker="角色甲",
            text="核查对话、录音，然而被删的是对话。",
            raw_text="角色甲 核查对话、录音，然而被删的是对话。",
        )
        dlg_toks = _extract_core_answer_tokens(["然而被删的是对话"], entity_phrases=())
        self.assertIn("对话", dlg_toks)
        dlg_cues = _extract_non_leaking_cue_terms(
            "角色甲 核查对话、录音",
            forbidden_substrings=["然而被删的是对话"],
            entity_phrases=(),
        )
        for c in dlg_cues:
            self.assertNotIn("对话", c)
        self.assertFalse(
            _qa_passes_zero_leakage(
                question="关于核查对话与录音的线索，后续结论是什么？",
                retrieval_query="核查对话 录音",
                evidence_substring="然而被删的是对话",
                expected_answers=["然而被删的是对话"],
                archive=[ent_dlg],
                gt_line_indices=[0],
                entity_phrases=(),
            )
        )
        dlg_tl = NarrativeTimeline(
            run_id="r",
            run_dir="",
            scenario_id="m1",
            session_id="s",
            game_id="g",
            total_steps=30,
            entries=[ent_dlg, ent_nb],
            beats=[],
            entity_phrases=[],
            entities_meta={},
            tracked_facts=[],
            phase_counts={"early_investigation": 2},
            fine_phase_counts={"early_investigation": 2},
        )
        dlg_suite = generate_courtroom_qa_suite(dlg_tl, min_questions=1, max_questions=10)
        self.assertEqual(dlg_suite["zero_stem_leakage_violations"], 0)
        for q in dlg_suite["questions"]:
            if "对话" in q["evidence_substring"] or any("对话" in a for a in q["expected_answers"]):
                self.assertNotIn("对话", q["question"])
                self.assertNotIn("对话", q["retrieval_query"])

    def test_p0_2_illegal_action_loops_strict_fail_closed_with_zero_bypass(self) -> None:
        # Verify NO bypass kwarg (`require_zero_illegal_loops`) exists on `harvest_v47_courtroom_candidates`!
        sig = inspect.signature(harvest_v47_courtroom_candidates)
        self.assertNotIn("require_zero_illegal_loops", sig.parameters)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Missing match-summary.json -> fail closed
            r_no_sum = _build_synthetic_multi_phase_run(root / "no_summary", write_match_summary=False)
            with self.assertRaises(ValueError):
                harvest_v47_courtroom_candidates(r_no_sum, root / "o1" / "c.jsonl")

            # 2) Missing `illegalActionLoops` key -> fail closed
            r_no_key = _build_synthetic_multi_phase_run(root / "no_key", illegal_loops=None)
            with self.assertRaises(ValueError):
                harvest_v47_courtroom_candidates(r_no_key, root / "o2" / "c.jsonl")

            # 3) Explicit `null` / `False` / `> 0` / `-1` -> all fail closed!
            for idx, bad_val in enumerate((None, False, 2, -1, "0")):
                r_bad = _build_synthetic_multi_phase_run(root / f"bad_{idx}", illegal_loops=0)
                ms_p = r_bad / "match-01" / "match-summary.json"
                obj = json.loads(ms_p.read_text(encoding="utf-8"))
                obj["illegalActionLoops"] = bad_val
                ms_p.write_text(json.dumps(obj), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"Failed to reject illegalActionLoops={bad_val!r}"):
                    harvest_v47_courtroom_candidates(r_bad, root / f"ob_{idx}" / "c.jsonl")

    def test_p1_2_and_p1_3_symmetric_hit_judge_and_eval_at_step_causal_truncation(self) -> None:
        # 1) P1-2: Strictly symmetric `_evaluate_window_hit` separates `single_line_exact_hit` vs `window_combined_hit`!
        # Line A has step in GT range `[10, 10]` WITHOUT evidence; Line B has step `12` (outside GT) WITH evidence.
        split_window = [
            {"step_index": 10, "speaker": "角色甲", "text": "前情铺垫内容。"},
            {"step_index": 12, "speaker": "角色乙", "text": "目标编号887766出现于此。"},
        ]
        item = {"evidence_substring": "887766", "ground_truth_step_range": [10, 10]}
        res_split = _evaluate_window_hit(split_window, item)
        self.assertFalse(res_split["single_line_exact_hit"])
        self.assertTrue(res_split["window_combined_hit"])

        same_line_window = [
            {"step_index": 10, "speaker": "角色乙", "text": "目标编号887766出现于此。"},
        ]
        res_same = _evaluate_window_hit(same_line_window, item)
        self.assertTrue(res_same["single_line_exact_hit"])
        self.assertTrue(res_same["window_combined_hit"])

        # 2) P1-3: Full-pipeline strict causal prefix invariance!
        # Appending future turns (`step > K`, including repeating a 4-char speaker `调查员甲` first seen at `step == K`,
        # new `[Entities]`, and new trailing HUD badges) MUST produce BYTE-FOR-BYTE identical timeline & QA at `eval_at_step=K`!
        with tempfile.TemporaryDirectory() as tmp:
            rdir = _build_synthetic_multi_phase_run(Path(tmp) / "synth_causal_prefix")
            raw_p = rdir / "match-01" / "sft_raw_turns.jsonl"
            orig_rows = [json.loads(ln) for ln in raw_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            prefix_rows = [r for r in orig_rows if int(r.get("stepIndex") or 0) < 120]
            # Step 120 introduces a 4-char speaker token `调查员甲` appearing ONCE in `step <= 120`!
            step_120_row = {
                "stepIndex": 120,
                "sessionId": "synth-sess-1",
                "gameId": "synthetic_narrative_01",
                "dispatched": True,
                "uiChanged": True,
                "observationBefore": {
                    "visibleTextBlocks": [
                        {
                            "region": "bottom_dialog",
                            "text": "调查员甲 核查LOC_ALPHA现场记录并确认档案编号881200，然而时间记录存在偏差。",
                        }
                    ]
                },
            }
            prefix_rows.append(step_120_row)
            raw_p.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in prefix_rows) + "\n",
                encoding="utf-8",
            )

            tl_prefix_only = extract_narrative_timeline(rdir)
            qa_prefix_only = generate_courtroom_qa_suite(tl_prefix_only, min_questions=20, max_questions=60, eval_at_step=120)
            self.assertEqual(qa_prefix_only["eval_at_step"], 120)
            self.assertEqual(qa_prefix_only["future_step_violations"], 0)
            self.assertTrue(qa_prefix_only["qa_zero_leakage_verified"])
            self.assertTrue(all(e["step_index"] <= 120 for e in qa_prefix_only["timeline"]))

            # Now append future turns `step > 120` directly into the SAME trace, including repeating `调查员甲` at step 121
            # + future entity `LOC_FUTURE` + repeated future badge `未来徽章`!
            future_rows = [r for r in orig_rows if int(r.get("stepIndex") or 0) > 121]
            step_121_future_repeat = {
                "stepIndex": 121,
                "sessionId": "synth-sess-1",
                "gameId": "synthetic_narrative_01",
                "dispatched": True,
                "uiChanged": True,
                "workingMemoryDigest": "[Entities]: location_LOC_FUTURE[location]{name=LOC_FUTURE}",
                "observationBefore": {
                    "visibleTextBlocks": [
                        {
                            "region": "bottom_dialog",
                            "text": "调查员甲 复核未来新增地点LOC_FUTURE的编号991210记录。",
                        }
                    ]
                },
            }
            extended_rows = [*prefix_rows, step_121_future_repeat, *future_rows]
            raw_p.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in extended_rows) + "\n",
                encoding="utf-8",
            )

            # Confirm the future trace really DOES alter step 120 when extracted WITHOUT `max_step=120` (non-trivial test!)
            tl_full = extract_narrative_timeline(rdir)
            s120_prefix_spk = next(e.speaker for e in tl_prefix_only.entries if e.step_index == 120)
            s120_full_spk = next(e.speaker for e in tl_full.entries if e.step_index == 120)
            self.assertEqual(s120_prefix_spk, "")
            self.assertEqual(s120_full_spk, "调查员甲")

            # Both direct `extract_narrative_timeline(..., max_step=120)` AND `generate_courtroom_qa_suite(tl_full, eval_at_step=120)`
            # MUST match `qa_prefix_only` BYTE-FOR-BYTE!
            tl_causal_max = extract_narrative_timeline(rdir, max_step=120)
            qa_via_max = generate_courtroom_qa_suite(tl_causal_max, min_questions=20, max_questions=60, eval_at_step=120)
            qa_via_eval = generate_courtroom_qa_suite(tl_full, min_questions=20, max_questions=60, eval_at_step=120)

            self.assertEqual(
                json.dumps(qa_prefix_only, ensure_ascii=False, sort_keys=True),
                json.dumps(qa_via_max, ensure_ascii=False, sort_keys=True),
            )
            self.assertEqual(
                json.dumps(qa_prefix_only, ensure_ascii=False, sort_keys=True),
                json.dumps(qa_via_eval, ensure_ascii=False, sort_keys=True),
            )
            self.assertEqual(tl_prefix_only.entity_phrases, tl_causal_max.entity_phrases)
            for q in qa_via_eval["questions"]:
                self.assertLessEqual(q["ground_truth_step_range"][1], 120)
                self.assertNotIn("K000123", q["question"])
                self.assertNotIn("LOC_FUTURE", q["question"])
                self.assertNotIn("LOC_FUTURE", q["retrieval_query"])

            # 3) P1-3 R3: In-memory `tl_full` AFTER deleting disk `run_dir` (and clearing `run_dir=""`) MUST STILL
            # produce BYTE-FOR-BYTE identical causal timeline & QA via `raw_turns_snapshot`!
            tl_full_no_disk = dataclasses.replace(tl_full, run_dir="")
            shutil.rmtree(rdir)
            self.assertFalse(rdir.exists())
            qa_in_memory_no_disk = generate_courtroom_qa_suite(
                tl_full_no_disk,
                min_questions=20,
                max_questions=60,
                eval_at_step=120,
            )
            qa_prefix_norm = dict(qa_prefix_only, run_dir="")
            self.assertEqual(
                json.dumps(qa_prefix_norm, ensure_ascii=False, sort_keys=True),
                json.dumps(qa_in_memory_no_disk, ensure_ascii=False, sort_keys=True),
            )
            # And if BOTH `run_dir` AND snapshots are unavailable when `eval_at_step < total_steps` (including `eval_at_step=0`!) -> FAIL CLOSED!
            tl_no_snapshot = dataclasses.replace(
                tl_full_no_disk,
                raw_turns_snapshot=(),
                restore_events_snapshot=(),
                all_scenarios_snapshot=(),
            )
            with self.assertRaises(ValueError):
                generate_courtroom_qa_suite(tl_no_snapshot, min_questions=20, max_questions=60, eval_at_step=120)
            with self.assertRaises(ValueError):
                generate_courtroom_qa_suite(tl_no_snapshot, min_questions=20, max_questions=60, eval_at_step=0)
            with self.assertRaises(ValueError):
                run_retrieval_ab_benchmark(tl_no_snapshot, {"eval_at_step": 0, "questions": []})
            # P1-3b R5 exact counterexample: sourceless empty shell (`total_steps=0`, no snapshot, no `run_dir`) + `eval_at_step=0` MUST ALSO FAIL CLOSED!
            tl_zero_sourceless = NarrativeTimeline(
                run_id="empty_shell",
                run_dir="",
                scenario_id="match-01",
                session_id="s",
                game_id="g",
                total_steps=0,
                entries=[],
                beats=[],
                entity_phrases=[],
                entities_meta={},
                tracked_facts=[],
            )
            with self.assertRaises(ValueError):
                generate_courtroom_qa_suite(tl_zero_sourceless, min_questions=0, max_questions=10, eval_at_step=0)
            with self.assertRaises(ValueError):
                run_retrieval_ab_benchmark(tl_zero_sourceless, {"eval_at_step": 0, "questions": []})
            with self.assertRaises(ValueError):
                generate_courtroom_qa_suite(tl_full_no_disk, min_questions=20, max_questions=60, eval_at_step=-1)
            with self.assertRaises(ValueError):
                run_retrieval_ab_benchmark(tl_full_no_disk, {"eval_at_step": -1, "questions": []})

            # Explicit `eval_at_step=0` WITH in-memory snapshots truncates cleanly to 0 entries (never falls back to `total_steps`!)
            qa_zero = generate_courtroom_qa_suite(tl_full_no_disk, min_questions=0, max_questions=10, eval_at_step=0)
            self.assertEqual(qa_zero["eval_at_step"], 0)
            self.assertEqual(qa_zero["timeline_entry_count"], 0)
            self.assertEqual(qa_zero["question_count"], 0)
            ab_zero = run_retrieval_ab_benchmark(tl_full_no_disk, qa_zero)
            self.assertEqual(ab_zero["eval_at_step"], 0)
            self.assertEqual(ab_zero["total_steps"], 0)

            # 4) P1-3 R3/R4: Multi-scenario auto-selection MUST rank by `stepIndex <= max_step` BOTH on direct `max_step=20`
            # AND when extracting full `tl_multi_full = extract_narrative_timeline(multi_dir)` first, deleting `multi_dir`,
            # and then calling `generate_courtroom_qa_suite(tl_multi_full, eval_at_step=20)` / `run_retrieval_ab_benchmark`!
            multi_dir = Path(tmp) / "multi_scenario_causal"
            sc1 = multi_dir / "match-01"
            sc2 = multi_dir / "match-02"
            sc1.mkdir(parents=True, exist_ok=True)
            sc2.mkdir(parents=True, exist_ok=True)
            sc1_rows = [
                {
                    "stepIndex": s,
                    "sessionId": "sc1-s",
                    "gameId": "synthetic_narrative_01",
                    "observationBefore": {"visibleTextBlocks": [{"region": "bottom_dialog", "text": f"角色甲 场景一第{s}步记录编号{100000 + s}。"}]},
                }
                for s in range(1, 21)
            ]
            sc2_prefix_rows = [
                {
                    "stepIndex": s,
                    "sessionId": "sc2-s",
                    "gameId": "synthetic_narrative_01",
                    "observationBefore": {"visibleTextBlocks": [{"region": "bottom_dialog", "text": f"角色乙 场景二第{s}步记录编号{200000 + s}。"}]},
                }
                for s in range(1, 11)
            ]
            (sc1 / "sft_raw_turns.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sc1_rows) + "\n", encoding="utf-8")
            (sc2 / "sft_raw_turns.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sc2_prefix_rows) + "\n", encoding="utf-8")

            tl_multi_before = extract_narrative_timeline(multi_dir, max_step=20)
            self.assertEqual(tl_multi_before.scenario_id, "match-01")
            qa_multi_before = generate_courtroom_qa_suite(tl_multi_before, min_questions=1, max_questions=20, eval_at_step=20)

            # Append 40 future steps (`21..60`) to `match-02` so its raw file line count (`50`) exceeds `match-01` (`20`)!
            sc2_future_rows = [
                {
                    "stepIndex": s,
                    "sessionId": "sc2-s",
                    "gameId": "synthetic_narrative_01",
                    "observationBefore": {"visibleTextBlocks": [{"region": "bottom_dialog", "text": f"角色乙 未来步{s}记录编号{300000 + s}。"}]},
                }
                for s in range(21, 61)
            ]
            (sc2 / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in [*sc2_prefix_rows, *sc2_future_rows]) + "\n",
                encoding="utf-8",
            )
            tl_multi_after = extract_narrative_timeline(multi_dir, max_step=20)
            self.assertEqual(tl_multi_after.scenario_id, "match-01")
            self.assertEqual([e.to_dict() for e in tl_multi_before.entries], [e.to_dict() for e in tl_multi_after.entries])

            # Full untruncated extraction chooses `match-02` (50 > 20), THEN deleting `multi_dir` + slicing at `eval_at_step=20`
            # MUST re-rank `all_scenarios_snapshot` to `match-01` and match `qa_multi_before` BYTE-FOR-BYTE!
            tl_multi_full = extract_narrative_timeline(multi_dir)
            self.assertEqual(tl_multi_full.scenario_id, "match-02")
            shutil.rmtree(multi_dir)
            self.assertFalse(multi_dir.exists())
            tl_multi_full_no_disk = dataclasses.replace(tl_multi_full, run_dir="")
            qa_multi_from_full = generate_courtroom_qa_suite(
                tl_multi_full_no_disk,
                min_questions=1,
                max_questions=20,
                eval_at_step=20,
            )
            self.assertEqual(qa_multi_from_full["scenario_id"], "match-01")
            self.assertEqual(
                json.dumps(dict(qa_multi_before, run_dir=""), ensure_ascii=False, sort_keys=True),
                json.dumps(qa_multi_from_full, ensure_ascii=False, sort_keys=True),
            )
            ab_multi_from_full = run_retrieval_ab_benchmark(tl_multi_full_no_disk, qa_multi_from_full)
            self.assertEqual(ab_multi_from_full["total_steps"], 20)
            self.assertEqual(ab_multi_from_full["eval_at_step"], 20)

    def test_p1_4_same_epoch_increasing_step_restored_from_step_prunes_abandoned_turns(self) -> None:
        # Same `timelineEpoch=0` AND monotonically increasing `stepIndex` 1..7, where s6 declares `restoredFromStep=3`!
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "same_epoch_rollback"
            sc_dir = rdir / "match-01"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turns = []
            for s, txt, r_from in (
                (1, "角色甲 第一步初始记录有效线索111111。", None),
                (2, "角色乙 第二步现场核查有效线索222222。", None),
                (3, "角色甲 第三步存档点有效线索333333。", None),
                (4, "角色丙 第四步废弃分支错误证词444444。", None),
                (5, "角色丁 第五步废弃分支错误证词555555。", None),
                (6, "角色甲 读档回到第三步后新推论666666。", 3),
                (7, "角色乙 新分支最终结论777777。", None),
            ):
                row: dict = {
                    "stepIndex": s,
                    "sessionId": "same-ep-sess",
                    "gameId": "synthetic_narrative_01",
                    "timelineEpoch": 0,
                    "observationBefore": {
                        "visibleTextBlocks": [{"region": "bottom_dialog", "text": txt}],
                    },
                }
                if r_from is not None:
                    row["restoredFromStep"] = r_from
                turns.append(row)
            (sc_dir / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n",
                encoding="utf-8",
            )
            tl = extract_narrative_timeline(rdir)
            joined = "\n".join(e.text for e in tl.entries)
            for keep in ("111111", "222222", "333333", "666666", "777777"):
                self.assertIn(keep, joined)
            for dropped in ("444444", "555555"):
                self.assertNotIn(dropped, joined, f"Abandoned same-epoch rollback step {dropped} leaked into timeline!")

    def test_timeline_extraction_filters_chrome_strips_badges_and_isolates_cross_epoch_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = _build_synthetic_multi_phase_run(Path(tmp) / "synth_run_wl", include_rollback_branch=True)
            tl = extract_narrative_timeline(rdir)
            self.assertEqual(tl.total_steps, 280)
            self.assertGreaterEqual(len(tl.entries), 80)
            all_text = "\n".join(e.text for e in tl.entries)
            self.assertNotIn("99887766", all_text)
            self.assertNotIn("保存档案 读取档案", all_text)
            self.assertNotIn("旁白徽章", all_text)
            for fp in (
                "early_investigation",
                "pre_trial",
                "courtroom_reasoning",
                "courtroom_evidence_presentation",
            ):
                self.assertGreater(tl.fine_phase_counts.get(fp, 0), 0)
            self.assertIn("loc_alpha", tl.entity_phrases)
            self.assertGreaterEqual(len(tl.beats), 2)

    def test_hybrid_bm25_weights_scene_boundary_and_symmetric_ab_metrics(self) -> None:
        toks = tokenize_hybrid_narrative_text(
            "LOC_ALPHA于14:30登记编号A90421877",
            entity_phrases=["loc_alpha"],
        )
        self.assertAlmostEqual(toks.get("ent:loc_alpha", 0.0), 2.5)
        self.assertAlmostEqual(toks.get("num:14:30", 0.0), 2.2)
        self.assertAlmostEqual(toks.get("bg:登记", 0.0), 0.85)

        entries = [
            TimelineEntry(0, 10, "r", "m1", "early_investigation:dialogue", "early_investigation", "early_investigation", "bottom_dialog", "角色甲", "前置线索甲。", "角色甲 前置线索甲。"),
            TimelineEntry(1, 11, "r", "m1", "early_investigation:dialogue", "early_investigation", "early_investigation", "bottom_dialog", "角色乙", "关键密码为776655。", "角色乙 关键密码为776655。"),
            TimelineEntry(2, 12, "r", "m1", "pre_trial:dialogue", "pre_trial", "pre_trial", "bottom_dialog", "角色丙", "另一场景无关台词。", "角色丙 另一场景无关台词。"),
        ]
        ret = HybridNarrativeBM25Retriever(entries, entity_phrases=["角色乙"])
        res = ret.search("关键密码", limit=3, context_radius=2)
        self.assertEqual([l["index"] for l in res["hits"][0]["lines"]], [0, 1])

        with tempfile.TemporaryDirectory() as tmp:
            rdir = _build_synthetic_multi_phase_run(Path(tmp) / "synth_run_ab")
            tl = extract_narrative_timeline(rdir)
            suite = generate_courtroom_qa_suite(tl, min_questions=60, max_questions=72)
            self.assertTrue(suite["qa_zero_leakage_verified"])
            self.assertEqual(suite["zero_stem_leakage_violations"], 0)
            ab = run_retrieval_ab_benchmark(tl, suite, arm_a_top_k=5, arm_a_context_radius=2, arm_b_recent_steps=15)
            ov = ab["overall"]
            self.assertIn("arm_a_single_line_exact_hit_rate", ov)
            self.assertIn("arm_b_single_line_exact_hit_rate", ov)
            self.assertIn("arm_a_window_combined_hit_rate", ov)
            self.assertIn("arm_b_window_combined_hit_rate", ov)
            self.assertGreaterEqual(ov["arm_a_single_line_exact_hit_rate"], 0.90)
            self.assertEqual(ab["by_phase"]["early_investigation"]["arm_b_single_line_exact_hit_rate"], 0.0)
            self.assertGreater(ov["single_line_exact_gain"], 0.70)

    def test_p1_5_and_p1_6_neutral_dpo_zero_shortcut_and_strict_disjoint_choice_bbox(self) -> None:
        # 0) P1-5 structural proof: template helper has NO `is_chosen` flag at all (impossible to have branch-exclusive wording!)
        tmpl_sig = inspect.signature(_build_symmetric_neutral_think_and_rationale)
        self.assertNotIn("is_chosen", tmpl_sig.parameters)

        # 1) P1-6: Closed-interval edge touching (`y=[200,240]` vs `y=[240,280]`) MUST be treated as overlapping & rejected!
        opt_top = {"ref": "e1", "name": "OPT_TOP", "bbox": {"x": 400, "y": 200, "width": 300, "height": 40}}
        opt_touch = {"ref": "e2", "name": "OPT_TOUCH", "bbox": {"x": 400, "y": 240, "width": 300, "height": 40}}
        opt_far = {"ref": "e3", "name": "OPT_FAR", "bbox": {"x": 400, "y": 300, "width": 300, "height": 25}}
        self.assertTrue(_bboxes_overlap(opt_top["bbox"], opt_touch["bbox"], pad=0.0))
        self.assertFalse(_bboxes_overlap(opt_top["bbox"], opt_far["bbox"], pad=2.0))

        # Only touching option available -> fail closed (`distractor is None`)!
        ch_t, dist_touch_none = _select_disjoint_distractor_choice([opt_top, opt_touch], {"op": "click", "x": 550, "y": 220})
        self.assertIs(ch_t, opt_top)
        self.assertIsNone(dist_touch_none)

        # With `[opt_top, opt_touch, opt_far]`, touching `opt_touch` is skipped and strictly disjoint `opt_far` is selected!
        ch_t2, dist_far = _select_disjoint_distractor_choice([opt_top, opt_touch, opt_far], {"op": "click", "x": 550, "y": 220})
        self.assertIs(ch_t2, opt_top)
        self.assertIs(dist_far, opt_far)

        # Strict zero-tolerance in-bbox match: out-of-box click 5px above `opt_top` (previously matched by 18x14px pad) -> FAIL CLOSED!
        self.assertEqual(
            _select_disjoint_distractor_choice([opt_top, opt_far], {"op": "click", "x": 550, "y": 195}),
            (None, None),
        )
        # Ambiguous click right on shared edge `y=240` -> FAIL CLOSED!
        self.assertEqual(
            _select_disjoint_distractor_choice([opt_top, opt_touch, opt_far], {"op": "click", "x": 550, "y": 240}),
            (None, None),
        )
        # Overlapping interior boxes also rejected
        overlapping_elem = {"ref": "e4", "name": "OPT_OVERLAP", "bbox": {"x": 520, "y": 210, "width": 200, "height": 40}}
        ch_elem, dist_none = _select_disjoint_distractor_choice([opt_top, overlapping_elem], {"op": "click", "x": 430, "y": 220})
        self.assertIs(ch_elem, opt_top)
        self.assertIsNone(dist_none)

        # Out-of-box click also rejected by `_detect_multi_choice_elements` (no 18x14px fallback!)
        strict_obs = {
            "viewport": {"width": 1280, "height": 720},
            "visibleTextBlocks": [{"region": "bottom_dialog", "text": "请选择最终答案"}],
            "elements": [
                {"ref": "e1", "zone": "choices", "name": "OPT_A", "disabled": False, "bbox": {"x": 560, "y": 200, "width": 160, "height": 30}},
                {"ref": "e2", "zone": "choices", "name": "OPT_B", "disabled": False, "bbox": {"x": 560, "y": 265, "width": 160, "height": 30}},
            ],
        }
        self.assertEqual(_detect_multi_choice_elements(strict_obs, {"op": "click", "x": 640, "y": 192}), [])
        self.assertEqual(len(_detect_multi_choice_elements(strict_obs, {"op": "click", "x": 640, "y": 215})), 2)

        # 2) End-to-end clean harvest: verify exact `<TARGET>`-masked char-for-char isomorphism (`P1-5`) & disjoint clicks (`P1-6`)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_run = _build_synthetic_multi_phase_run(root / "clean_run", illegal_loops=0)
            out_dir = root / "v4_7_out"
            summary = run_v47_courtroom_pipeline(
                primary_run_dir=clean_run,
                out_dir=out_dir,
                min_questions=60,
                max_questions=72,
            )
            audit = summary["candidates_audit"]
            self.assertTrue(audit["all_gates_passed"], audit)
            self.assertEqual(audit["m2_6_fail"], 0)
            self.assertEqual(audit["tier_fail"], 0)
            self.assertEqual(audit["hdr_mm"], 0)
            self.assertEqual(audit["think_mm"], 0)
            self.assertEqual(audit["miss_top_sid"], 0)
            self.assertEqual(audit["stats"].get("emitted_sft:multi_choice_deduction_breakthrough"), 1)
            self.assertEqual(audit["stats"].get("emitted_dpo:multi_choice_verified_vs_distractor_dpo"), 1)

            rows = [
                json.loads(ln)
                for ln in (out_dir / "v47_trials_courtroom_candidates.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            banned_shortcut_phrases = (
                "quick recollection",
                "wait briefly",
                "pause briefly",
                "keep momentum",
                "instead of spending",
                "blindly",
                "guessing",
                "without checking",
                "盲猜",
                "盲目",
                "先前记忆轮廓",
                "记忆印象",
                "与线索记载吻合",
            )
            dpo_rows = [r for r in rows if "rejected_response" in r]
            self.assertGreaterEqual(len(dpo_rows), 5)
            for r in rows:
                is_dpo = "rejected_response" in r
                meta = r["dpo_meta"] if is_dpo else r["sash_meta"]
                self.assertTrue(str(r.get("sample_id") or "").strip())
                self.assertEqual(r["sample_id"], meta["sample_id"])
                self.assertTrue(audit_atomic_sample_m2_6(r, expect_dpo=is_dpo)["ok"])
                self.assertTrue(check_tier_category_think_conflict(r)["ok"])
            for r in dpo_rows:
                ch_txt = str(r["messages"][2]["content"])
                rj_txt = str(r["rejected_response"])
                th_ok, hd_ok = _check_dpo_heading_and_think_parity(r)
                self.assertTrue(th_ok and hd_ok)
                for ph in banned_shortcut_phrases:
                    self.assertNotIn(ph, rj_txt.lower(), f"Shortcut phrase '{ph}' leaked into rejected DPO!")
                    self.assertNotIn(ph, ch_txt.lower(), f"Shortcut phrase '{ph}' leaked into chosen DPO!")
                m_ch = _THINK_RE.search(ch_txt)
                m_rj = _THINK_RE.search(rj_txt)
                assert m_ch and m_rj
                ch_think = m_ch.group(1).strip()
                rj_think = m_rj.group(1).strip()
                ch_obj = json.loads(ch_txt.split("</think>\n", 1)[1])
                rj_obj = json.loads(rj_txt.split("</think>\n", 1)[1])
                ch_rat = str(ch_obj["rationale"])
                rj_rat = str(rj_obj["rationale"])

                # P1-5 exact mathematical isomorphism assertion: masking ONLY the per-branch target slot to `<TARGET>`
                # MUST make `chosen` and `rejected` `<think>` AND `rationale` CHARACTER-FOR-CHARACTER IDENTICAL!
                ch_brief = _format_exact_action_brief(ch_obj["action"])
                rj_brief = _format_exact_action_brief(rj_obj["action"])
                if r["dpo_meta"]["dpo_kind"] == "multi_choice_verified_vs_distractor_dpo":
                    m_ct = re.search(r"选定“([^”]+)”作为本步目标", ch_think)
                    m_rt = re.search(r"选定“([^”]+)”作为本步目标", rj_think)
                    assert m_ct and m_rt
                    ch_tgt, rj_tgt = m_ct.group(1), m_rt.group(1)
                    self.assertIn(ch_brief, ch_tgt)
                    self.assertIn(rj_brief, rj_tgt)
                else:
                    ch_tgt, rj_tgt = ch_brief, rj_brief
                self.assertEqual(
                    ch_think.replace(ch_tgt, "<TARGET>"),
                    rj_think.replace(rj_tgt, "<TARGET>"),
                    "DPO chosen/rejected <think> NOT character-for-character isomorphic after masking <TARGET>!",
                )
                self.assertEqual(
                    ch_rat.replace(ch_tgt, "<TARGET>"),
                    rj_rat.replace(rj_tgt, "<TARGET>"),
                    "DPO chosen/rejected rationale NOT character-for-character isomorphic after masking <TARGET>!",
                )

                # Multi-choice DPO rejected click must sit strictly outside chosen option bbox (y in [265, 295])!
                if r["dpo_meta"]["step_index"] == 237:
                    self.assertFalse(
                        _point_in_bbox(
                            float(rj_obj["action"]["x"]),
                            float(rj_obj["action"]["y"]),
                            {"x": 560, "y": 265, "width": 160, "height": 30},
                            pad_x=2.0,
                            pad_y=2.0,
                        )
                    )

    def test_detect_multi_choice_rejects_panel_and_unaligned_boxes(self) -> None:
        panel_obs = {
            "viewport": {"width": 1280, "height": 720},
            "visibleTextBlocks": [{"region": "bottom_dialog", "text": "1/1"}],
            "elements": [
                {"ref": "e1", "zone": "choices", "name": "OPT_A", "disabled": False, "bbox": {"x": 560, "y": 200, "width": 160, "height": 30}},
                {"ref": "e2", "zone": "choices", "name": "OPT_B", "disabled": False, "bbox": {"x": 560, "y": 265, "width": 160, "height": 30}},
            ],
        }
        self.assertEqual(_detect_multi_choice_elements(panel_obs, {"op": "click", "x": 640, "y": 280}), [])


if __name__ == "__main__":
    unittest.main()
