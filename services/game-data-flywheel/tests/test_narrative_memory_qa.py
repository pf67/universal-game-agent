from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from flywheel.eval.narrative_memory_qa import (  # noqa: E402
    QA_CATEGORIES,
    evaluate_memory_retention_offline,
    evaluate_openai_endpoint_on_qa_suite,
    generate_narrative_qa_suite,
    load_run_narrative_corpus,
    score_qa_answer,
)


def _write_synthetic_long_run(run_dir: Path) -> None:
    sc_dir = run_dir / "match-01"
    sc_dir.mkdir(parents=True, exist_ok=True)
    turns = [
        {
            "stepIndex": 5,
            "gameId": "generic_mystery_rpg",
            "observationBefore": {
                "surfaceHash": "h5",
                "visibleTextBlocks": [
                    {"region": "bottom_dialog", "text": "林清风：我是在下午14:30到达钟楼大厅的，当时门还开着。"}
                ],
            },
            "workingMemoryDigest": (
                "Tracked Memory Facts:\n"
                "- (general) testimony_lin: 林清风声称自己在14:30到达钟楼大厅并看到大门未锁。\n"
                "- (general) evidence_gate_log: 证物：门卫登记簿——记录了钟楼大厅全天的出入时间，其中14:30无任何人进入，林清风实际在16:15刷卡进入。\n"
                "[Entities]: lin_qingfeng[character]{name=林清风,role=witness}; gate_log[item]{name=门卫登记簿,scene=保安室桌台}\n"
                "[Episodic Beats]: beat-1-s5(s5): 林清风陈述自己14:30进入钟楼大厅。\n"
                "[Meta-Recovery Directive (4/6 steps left)]: Temporary overlay must be ignored."
            ),
            "memoryNotesWritten": [],
        },
        {
            "stepIndex": 45,
            "gameId": "generic_mystery_rpg",
            "observationBefore": {
                "surfaceHash": "h45",
                "visibleTextBlocks": [
                    {"region": "bottom_dialog", "text": "周明：我们在B-2储藏室找到了生锈的铜钥匙，地点位于钟楼西侧地下室。"}
                ],
            },
            "workingMemoryDigest": (
                "Tracked Memory Facts:\n"
                "- (general) testimony_lin: 林清风声称自己在14:30到达钟楼大厅并看到大门未锁。\n"
                "- (general) evidence_gate_log: 证物：门卫登记簿——记录了钟楼大厅全天的出入时间，其中14:30无任何人进入，林清风实际在16:15刷卡进入。\n"
                "- (general) item_copper_key: 道具：生锈的铜钥匙——在B-2储藏室铁盒内获取，可开启钟楼顶层机关锁。\n"
                "- (general) place_basement: 案发线索地点为西侧地下室，门口编号B-2。\n"
                "[Entities]: lin_qingfeng[character]{name=林清风,role=witness}; gate_log[item]{name=门卫登记簿,scene=保安室桌台}; copper_key[item]{name=生锈的铜钥匙,effect=开启顶层机关锁}\n"
                "[Episodic Beats]: beat-1-s5(s5): 林清风陈述自己14:30进入钟楼大厅。 | beat-2-s45(s45): 周明在B-2储藏室发现生锈的铜钥匙。"
            ),
            "memoryNotesWritten": [],
        },
        {
            "stepIndex": 95,
            "gameId": "generic_mystery_rpg",
            "observationBefore": {
                "surfaceHash": "h95",
                "visibleTextBlocks": [
                    {"region": "bottom_dialog", "text": "陈岚：门卫登记簿的16:15记录直接推翻了林清风的证言！"}
                ],
            },
            "workingMemoryDigest": (
                "Tracked Memory Facts:\n"
                "- (general) testimony_lin: 林清风声称自己在14:30到达钟楼大厅并看到大门未锁。\n"
                "- (general) evidence_gate_log: 证物：门卫登记簿——记录了钟楼大厅全天的出入时间，其中14:30无任何人进入，林清风实际在16:15刷卡进入。\n"
                "- (general) item_copper_key: 道具：生锈的铜钥匙——在B-2储藏室铁盒内获取，可开启钟楼顶层机关锁。\n"
                "- (general) contradiction_lin: 然而门卫登记簿证明林清风实际上在16:15才刷卡进入，与他早先声称的14:30直接矛盾。\n"
                "[Entities]: lin_qingfeng[character]{name=林清风,role=witness}; gate_log[item]{name=门卫登记簿,scene=保安室桌台}; copper_key[item]{name=生锈的铜钥匙,effect=开启顶层机关锁}\n"
                "[Episodic Beats]: beat-1-s5(s5): 林清风陈述自己14:30进入钟楼大厅。 | beat-2-s45(s45): 周明在B-2储藏室发现生锈的铜钥匙。 | beat-3-s95(s95): 陈岚指出门卫登记簿的16:15记录与林清风证言矛盾。"
            ),
            "memoryNotesWritten": [],
        },
    ]
    (sc_dir / "sft_raw_turns.jsonl").write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in turns) + "\n",
        encoding="utf-8",
    )


class TestNarrativeMemoryQA(unittest.TestCase):
    def test_load_and_generate_all_four_categories_across_time_spans(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-long-story"
            _write_synthetic_long_run(run_dir)

            corpus = load_run_narrative_corpus(run_dir, short_term_tail_steps=10)
            self.assertEqual(corpus.game_id, "generic_mystery_rpg")
            self.assertEqual(corpus.total_steps, 95)
            self.assertEqual(corpus.language, "zh")
            self.assertNotIn("[Meta-Recovery Directive", corpus.final_memory_digest)
            self.assertGreaterEqual(len(corpus.memory_facts), 4)
            self.assertGreaterEqual(len(corpus.entities), 3)
            self.assertGreaterEqual(len(corpus.beats), 3)

            suite = generate_narrative_qa_suite(corpus, seed=123, max_per_category=3)
            cats_found = set(suite["selected_counts_by_category"].keys())
            for cat in QA_CATEGORIES:
                self.assertIn(cat, cats_found, f"Missing QA category {cat}; pools={suite['candidate_pool_counts']}")

            # Verify determinism with identical seed
            suite2 = generate_narrative_qa_suite(corpus, seed=123, max_per_category=3)
            self.assertEqual(suite["questions"], suite2["questions"])

            # Verify every question has a non-empty ground-truth evidence anchor & expected answer
            for q in suite["questions"]:
                self.assertTrue(q["expected_answers"])
                self.assertIsInstance(q["evidence_anchor"], dict)
                self.assertIn(q["time_span_bucket"], ("early", "mid", "late"))

            # Verify offline memory retention comparison (full persisted memory > short-term tail)
            ret = evaluate_memory_retention_offline(
                suite,
                full_memory_text=corpus.final_memory_digest,
                short_term_text=corpus.short_term_window_text,
            )
            self.assertGreaterEqual(
                ret["persisted_memory_retention"]["strict_accuracy"],
                ret["short_term_tail_retention"]["strict_accuracy"],
            )

    def test_deterministic_scorer_handles_exact_numeric_mismatch_and_abstention(self) -> None:
        q_num = {
            "question_id": "q1",
            "category": "numeric_temporal_place_detail",
            "time_span_bucket": "early",
            "source_step": 10,
            "question": "林清风实际刷卡进入的时间是？",
            "expected_answers": ["16:15"],
            "required_numeric_tokens": ["16:15"],
            "evidence_anchor": {"step_index": 10},
        }
        g_ok = score_qa_answer(q_num, "根据门卫登记簿，实际进入时间是 16:15。")
        self.assertEqual(g_ok["verdict"], "correct")
        self.assertEqual(g_ok["score"], 1.0)

        g_wrong_num = score_qa_answer(q_num, "大概是 14:30。")
        self.assertNotEqual(g_wrong_num["verdict"], "correct")
        self.assertEqual(g_wrong_num["numeric_match_rate"], 0.0)

        g_abstain = score_qa_answer(q_num, "上下文未提及，我不知道。")
        self.assertTrue(g_abstain["abstained"])
        self.assertEqual(g_abstain["score"], 0.0)
        self.assertEqual(g_abstain["verdict"], "incorrect")

    def test_english_corpus_and_mocked_openai_endpoint_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run-en-if"
            sc_dir = run_dir / "match-01"
            sc_dir.mkdir(parents=True, exist_ok=True)
            turns = [
                {
                    "stepIndex": 2,
                    "gameId": "generic_english_if",
                    "observationBefore": {
                        "surfaceHash": "e2",
                        "visibleTextBlocks": [
                            {"region": "main", "text": "Archivist Clara said: The Brass Key opens the Vault Room at 09:45."}
                        ],
                    },
                    "workingMemoryDigest": (
                        "Tracked Memory Facts:\n"
                        "- (general) item_brass_key: Item: Brass Key — found on the oak study desk, unlocks the Vault Room.\n"
                        "- (general) log_time: Location: Vault Room opens at 09:45 according to Archivist Clara.\n"
                        "[Entities]: clara[character]{name=Clara,role=archivist}; brass_key[item]{name=Brass Key,location=oak desk}\n"
                        "[Episodic Beats]: beat-1-s2(s2): Clara warned that the Brass Key opens Vault Room at 09:45."
                    ),
                },
                {
                    "stepIndex": 20,
                    "gameId": "generic_english_if",
                    "observationBefore": {
                        "surfaceHash": "e20",
                        "visibleTextBlocks": [
                            {"region": "main", "text": "However, the ledger proved Clara actually entered Vault Room at 11:30."}
                        ],
                    },
                    "workingMemoryDigest": (
                        "Tracked Memory Facts:\n"
                        "- (general) item_brass_key: Item: Brass Key — found on the oak study desk, unlocks the Vault Room.\n"
                        "- (general) contra_clara: However, the ledger proved Clara actually entered Vault Room at 11:30 instead of 09:45.\n"
                        "[Entities]: clara[character]{name=Clara,role=archivist}; brass_key[item]{name=Brass Key,location=oak desk}\n"
                        "[Episodic Beats]: beat-1-s2(s2): Clara warned that the Brass Key opens Vault Room at 09:45. | beat-2-s20(s20): Ledger proved Clara entered Vault Room at 11:30."
                    ),
                },
            ]
            (sc_dir / "sft_raw_turns.jsonl").write_text(
                "\n".join(json.dumps(t) for t in turns) + "\n", encoding="utf-8"
            )
            corpus = load_run_narrative_corpus(run_dir)
            self.assertEqual(corpus.language, "en")
            suite = generate_narrative_qa_suite(corpus, seed=7, max_per_category=2)
            self.assertGreaterEqual(len(suite["questions"]), 3)

            # Strictly offline mocked transport (NEVER hits live :18080!)
            called_urls: list[str] = []

            def _mock_transport(*, endpoint_url: str, model: str, messages: list[dict[str, str]], **kwargs: object) -> str:
                called_urls.append(endpoint_url)
                user_q = messages[1]["content"]
                for q in suite["questions"]:
                    if q["question"] in user_q:
                        return q["expected_answers"][0]
                return "unknown"

            eval_res = evaluate_openai_endpoint_on_qa_suite(
                suite=suite,
                context_text=corpus.final_memory_digest,
                endpoint_url="http://127.0.0.1:18080/v1",
                model="mock-v45",
                transport_fn=_mock_transport,
            )
            self.assertEqual(eval_res["request_errors"], 0)
            self.assertEqual(eval_res["summary"]["strict_accuracy"], 1.0)
            self.assertEqual(len(called_urls), len(suite["questions"]))


if __name__ == "__main__":
    unittest.main()
