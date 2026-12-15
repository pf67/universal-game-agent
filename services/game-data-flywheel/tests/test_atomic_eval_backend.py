"""CPU-only regression tests for the atomic evaluator. No model or external service."""

from __future__ import annotations

import base64
import builtins
import io
import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import httpx
from PIL import Image

from colab import eval_qwen4_atomic as ev
from colab.atomic_eval_backend import OpenAICompatibleClient, select_samples

ACT = '{"mode":"act","action":{"op":"press_key","key":"right"},"goalStatus":"in_progress","rationale":"Go","memoryNotes":[]}'
THINK = "look " * 40
SEARCH = '{"mode":"tool_call","capability":"epistemic.search","input":{"query":"where"}}'
CONSULT = SEARCH.replace("search", "consult")


def row(key: str, category: str = "tier1_dom", gold: str = ACT, **meta: object) -> dict:
    return {
        "sample_id": key, "sash_meta": {"category": category, "prompt_format_version": "v3.2", **meta},
        "messages": [{"role": "user", "content": "Next?"}, {"role": "assistant", "content": gold}],
    }


def completion(content=ACT, finish="stop", **extras) -> dict:
    return {"choices": [{"message": {"content": content, **extras}, "finish_reason": finish}]}


class EvalCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.val = self.root / "val.jsonl"
        self.out = self.root / "out.json"
        self.manifest = self.root / "samples.json"
        self.args = ["--atomic-val-jsonl", str(self.val), "--out-json", str(self.out)]
        self.endpoint = ["--backend", "openai-compatible", "--model", "mock", "--base-url", "http://mock.invalid/v1"]
        self.write_rows([row("one")])

    def write_rows(self, rows):
        self.val.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def run_cli(self, *args):
        with redirect_stdout(io.StringIO()):
            return ev.main([*self.args, *args])

    def report(self):
        return json.loads(self.out.read_text(encoding="utf-8"))

    def transport(self, handler):
        # No sockets (including DNS) for error, retry and concurrency cases.
        return patch("httpx.Client", partial(httpx.Client, transport=httpx.MockTransport(handler)))


class AtomicEndpointTests(EvalCase):
    def test_loopback_multimodal_history_tiers_no_torch_or_teacher(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((self.path, self.headers.get("Authorization"), body))
                reasoning = THINK if body["chat_template_kwargs"]["enable_thinking"] else ""
                data = json.dumps(completion(reasoning_content=reasoning)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        frame = row("a")
        for color in ("red", "blue"):
            Image.new("RGB", (2, 1), color).save(self.root / f"{color}.png")
        frame["images"] = ["red.png", "blue.png"]
        frame["messages"][:-1] = [
            {"role": "system", "content": "Rules"},
            {"role": "user", "content": "before<image>after"},
            {"role": "assistant", "content": "<think>history</think>prior"},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "now"}]},
        ]
        self.write_rows([frame] + [row(str(i), "tier2_dom") for i in range(9)])
        original_import = builtins.__import__

        def guard(name, *args, **kwargs):
            if name in ("torch", "transformers", "colab.annotate_with_local_vlm"):
                raise AssertionError(f"Endpoint tried to import {name}")
            return original_import(name, *args, **kwargs)

        with patch.dict(os.environ, {"MOCK_EVAL_AUTH": "local-placeholder"}), patch("builtins.__import__", guard):
            self.assertEqual(0, self.run_cli(*self.endpoint, "--base-url", url, "--api-key-env", "MOCK_EVAL_AUTH",
                                              "--fail-on-gate", "--fast-concise-effort", "high"))
        self.assertEqual(len(seen), 10)
        path, auth, payload = seen[0]
        self.assertEqual((path, auth), ("/v1/chat/completions", "Bearer local-placeholder"))
        self.assertEqual((payload["temperature"], payload["model"], payload["max_tokens"]), (0.0, "mock", 1024))
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False, "reasoning_effort": "off"})
        self.assertEqual(seen[1][2]["chat_template_kwargs"], {"enable_thinking": True, "reasoning_effort": "high"})
        self.assertEqual(seen[1][2]["max_tokens"], 4096)
        msgs = payload["messages"]
        self.assertEqual(len(msgs), 4)
        self.assertEqual(msgs[2], {"role": "assistant", "content": "prior", "reasoning_content": "history"})
        self.assertEqual([p["type"] for p in msgs[1]["content"]], ["text", "image_url", "text"])
        for part, rgb in [(msgs[1]["content"][1], (255, 0, 0)), (msgs[3]["content"][0], (0, 0, 255))]:
            prefix, data = part["image_url"]["url"].split(",")
            self.assertEqual(prefix, "data:image/png;base64")
            with Image.open(io.BytesIO(base64.b64decode(data))) as img:
                self.assertEqual(img.getpixel((0, 0)), rgb)
        self.assertEqual(self.report()["metrics"]["tier2_concise_think_rate"], 1.0)
        for path in self.root.rglob("*.json"):
            self.assertNotIn("local-placeholder", path.read_text(encoding="utf-8"))

    def test_concurrent_calls_have_request_local_effort(self):
        barrier = threading.Barrier(2)
        seen = {}

        def handler(request):
            body = json.loads(request.content)
            barrier.wait(timeout=3)
            seen[body["max_tokens"]] = body["chat_template_kwargs"]
            return httpx.Response(200, json=completion())

        with self.transport(handler):
            client = OpenAICompatibleClient(base_url="http://mock.invalid/v1/chat/completions", model="mock")
            self.addCleanup(client.close)
            with ThreadPoolExecutor(max_workers=2) as pool:
                calls = [
                    pool.submit(client.complete, sample=row(effort), hf_messages=[], images=[],
                                max_tokens=n, reasoning_effort=effort, enable_thinking=enabled)
                    for n, effort, enabled in [(100, "off", False), (200, "xhigh", True)]
                ]
                for result in calls:
                    self.assertEqual(result.result()[0], ACT)
        self.assertEqual(seen, {100: {"reasoning_effort": "off", "enable_thinking": False},
                                200: {"reasoning_effort": "xhigh", "enable_thinking": True}})

    def test_retry_429_503_and_timeout(self):
        attempts = []

        def handler(request):
            attempts.append(request.content)
            if len(attempts) == 1:
                raise httpx.ReadTimeout("simulated timeout", request=request)
            if len(attempts) < 4:
                return httpx.Response(429 if len(attempts) == 2 else 503)
            return httpx.Response(200, json=completion())

        with self.transport(handler), patch("time.sleep") as sleep:
            self.assertEqual(0, self.run_cli(*self.endpoint, "--max-retries", "3", "--timeout", "0.1"))
        self.assertEqual((len(attempts), len(set(attempts)), sleep.call_count), (4, 1, 3))

    def test_timeout_exhausted_no_fallback(self):
        calls = []

        def timeout(request):
            calls.append(request.extensions["timeout"]["read"])
            raise httpx.ReadTimeout("mock", request=request)

        with self.transport(timeout), patch("time.sleep"), self.assertRaises(httpx.ReadTimeout):
            self.run_cli(*self.endpoint, "--timeout", "0.5", "--max-retries", "1")
        self.assertEqual(calls, [0.5, 0.5])
        self.assertFalse(self.out.exists())

    def test_invalid_empty_and_truncated_replies_never_checkpoint(self):
        for body in (completion(finish="length"), completion(content=None), completion(content=" "),
                     completion(content="<think>missing answer</think>"), completion(content="<think>cut off"),
                     {"choices": []}, {"choices": ["no message"]},
                     {"error": {"message": "failed"}}, completion(finish="content_filter")):
            with self.subTest(body=body), self.transport(lambda _: httpx.Response(200, json=body)):
                with self.assertRaises(ValueError):
                    self.run_cli(*self.endpoint)
        self.assertFalse(self.out.exists())
        self.assertFalse((self.root / "out.json.checkpoints").exists())

    def test_reasoning_variants_preserve_once_and_detect_tier1_thinking(self):
        self.write_rows([row(str(i), "tier2_dom") for i in range(5)] + [row("direct")])
        both = f"<think>{THINK}</think>{ACT}"
        responses = iter([completion(both, reasoning_content=THINK), completion(THINK + "</think>" + ACT),
                          completion([{"type": "text", "text": ACT}], thinking=THINK),
                          completion(reasoning=THINK), completion(reasoning_content=f"<think>{THINK}</think>"),
                          completion("<think></think>" + ACT, reasoning_content=THINK)])
        with self.transport(lambda _: httpx.Response(200, json=next(responses))):
            self.assertNotEqual(0, self.run_cli(*self.endpoint, "--fail-on-gate"))
        report = self.report()
        self.assertEqual([r["score"]["think_chars"] for r in report["records"]], [len(THINK.strip())] * 6)
        self.assertEqual(report["metrics"]["tier1_direct_rate"], 0)
        self.assertEqual(report["metrics"]["tier2_concise_think_rate"], 1)

    def test_resume_only_matching_completed_requests_and_rescore(self):
        self.write_rows([row("one"), row("two", "tier2_dom")])
        calls = []

        def handler(request):
            data = json.loads(request.content)
            calls.append(data["max_tokens"])
            if len(calls) == 2:
                return httpx.Response(401)
            return httpx.Response(200, json=completion(reasoning_content=THINK if data["max_tokens"] == 777 else ""))

        args = [*self.endpoint, "--tier1-max-tokens", "111", "--tier2-max-tokens", "777", "--model-sha256", "a" * 64]
        with self.transport(handler):
            with self.assertRaises(httpx.HTTPStatusError):
                self.run_cli(*args)
            self.assertFalse(self.out.exists())
            self.assertEqual(calls, [111, 777])
            self.assertEqual(0, self.run_cli(*args, "--fail-on-gate"))
            self.assertEqual(calls, [111, 777, 777])
            self.assertEqual([r["resumed"] for r in self.report()["records"]], [True, False])
            self.run_cli(*args, "--tier1-max-tokens", "112")
            self.assertEqual(calls, [111, 777, 777, 112])
            self.run_cli(*args, "--model-sha256", "b" * 64)
            self.assertEqual(calls, [111, 777, 777, 112, 111, 777])
            self.run_cli(*args, "--fast-concise-effort", "low")
            self.assertEqual(len(calls), 7)
            self.assertEqual(self.report()["records"][0]["model_hash"], "a" * 64)

    def test_image_content_changes_invalidate_checkpoint(self):
        sample = row("picture")
        sample["images"] = ["p.png"]
        sample["messages"][0]["content"] = "<image>Next?"
        self.write_rows([sample])
        with self.transport(lambda _: httpx.Response(200, json=completion())):
            for color in ("red", "blue"):
                Image.new("RGB", (1, 1), color).save(self.root / "p.png")
                self.run_cli(*self.endpoint)
                self.assertFalse(self.report()["records"][0]["resumed"])
            self.run_cli(*self.endpoint)
            self.assertTrue(self.report()["records"][0]["resumed"])

    def test_corrupt_checkpoint_cannot_be_scored(self):
        with self.transport(lambda _: httpx.Response(200, json=completion())):
            self.run_cli(*self.endpoint)
            path, = (self.root / "out.json.checkpoints").glob("*.json")
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["pred_reply"] = CONSULT
            path.write_text(json.dumps(saved), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                self.run_cli(*self.endpoint)

    def test_missing_key_invalid_limits_and_backend_mixing(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            self.run_cli(*self.endpoint, "--api-key-env", "MISSING_LOCAL_KEY")
        for args in (["--max-retries", "-1"], ["--timeout", "0"], ["--tier2-max-tokens", "0"]):
            with self.assertRaises(ValueError):
                self.run_cli(*self.endpoint, *args)
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            self.run_cli(*self.endpoint, "--single-model-dir", "mock")

    def test_gate_report_precedes_strict_exit_and_default_exit_compatible(self):
        with self.transport(lambda _: httpx.Response(200, json=completion("not JSON"))):
            self.assertEqual(0, self.run_cli(*self.endpoint))
            self.assertNotEqual(0, self.run_cli(*self.endpoint, "--fail-on-gate"))
        self.assertFalse(self.report()["metrics"]["gate_passed"])
        self.assertTrue(self.report()["records"][0]["resumed"])


class AtomicSelectionTests(EvalCase):
    def test_val32_category_order_tool_split_and_random_seed(self):
        cats = ["tier2_mixed", "tier1_dom", "tier2_pixel", "tier1_pixel", "tier1_card_canvas",
                "tier1_spatial_puzzle_canvas", "tier1_battle_canvas", "tier2_dom", "tier2_card_canvas",
                "tier2_spatial_puzzle_canvas", "tool_discipline", "goal_achieved", "blocked_pivot"]
        rows = [row(f"{i}-{cat}", cat, subkind=f"tool_loop_step{1+i%2}_mock") for i in range(8) for cat in cats]

        def select(seed):
            return select_samples(rows, max_samples=32, sampling_strategy="stratified", seed=seed, sample_manifest=None)

        expected = [40, 92, 27, 29, 16, 3, 69, 30, 70, 44, 45, 19, 72, 98, 85, 41, 67, 28, 34, 60, 74, 61,
                    39, 52, 62, 10, 88, 49, 75, 23, 12, 11]
        self.assertEqual(select(42), expected)
        self.assertNotEqual(select(7), expected)
        self.assertEqual(len(set(select(7))), 32)

        for i in (49, 75):
            rows[i]["sash_meta"]["tier"] = "tier1_direct"
        self.write_rows(rows)
        args = [*self.endpoint, "--max-samples", "32", "--sampling-strategy", "stratified", "--seed", "42",
                "--sample-manifest", str(self.manifest), "--fail-on-gate"]
        calls = []

        def handler(request):
            payload = json.loads(request.content)
            calls.append(payload["max_tokens"])
            reasoning = THINK if payload["chat_template_kwargs"]["enable_thinking"] else ""
            return httpx.Response(200, json=completion(reasoning_content=reasoning))

        with self.transport(handler):
            self.assertEqual(self.run_cli(*args), 0)
            self.assertEqual([rec["source_index"] for rec in self.report()["records"]], expected)
            self.assertEqual((calls.count(1024), calls.count(4096)), (15, 17))
            self.assertEqual(self.run_cli(*args), 0)
            self.assertEqual(len(calls), 32)
            self.assertTrue(all(rec["resumed"] for rec in self.report()["records"]))

    def test_sparse_strata_fill_without_duplicates(self):
        rows = [row(str(i), "tier1_dom" if i < 40 else "new") for i in range(42)]
        for limit in (0, 2, 32, 100):
            chosen = select_samples(rows, max_samples=limit, sampling_strategy="stratified", seed=8, sample_manifest=None)
            self.assertEqual(len(set(chosen)), min(limit or 42, 42))
            self.assertTrue(any(i >= 40 for i in chosen))

    def test_manifest_freeze_replay_reordered_rows_and_detect_drift(self):
        rows = [row(str(i)) for i in range(6)]
        self.write_rows(rows)
        args = ["--single-model-dir", "mock", "--label", "v4", "--dry-run", "--sample-manifest", str(self.manifest)]
        self.run_cli(*args, "--max-samples", "4", "--sampling-strategy", "stratified")
        ids = [r["sample_id"] for r in self.report()["records"]]
        self.assertEqual(len(ids), 4)
        self.write_rows(rows[::-1])
        self.run_cli(*args, "--max-samples", "1", "--seed", "123")
        self.assertEqual([r["sample_id"] for r in self.report()["records"]], ids)
        rows[int(ids[0])]["messages"][0]["content"] = "changed"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "content changed"):
            self.run_cli(*args)

    def test_historical_report_replays_heldout_ids_only_and_rejects_ambiguity(self):
        rows = [row("first"), row("second")]
        rows[1]["sash_meta"]["sample_id"] = rows[1].pop("sample_id")
        opts = dict(max_samples=1, sampling_strategy="first", seed=42, sample_manifest=self.manifest)
        doc = {"records": [{"sample_id": "second"}, {"sample_id": "first"}],
               "epistemic_probe_in_distribution_only": {"records": [{"sample_id": "probe"}]}}
        self.manifest.write_text(json.dumps(doc), encoding="utf-8")
        self.assertEqual(select_samples(rows, **opts), [1, 0])
        with self.assertRaises(ValueError):
            select_samples(rows + [row("first")], **opts)
        for ids in ([], ["first", "first"], ["unknown"]):
            self.manifest.write_text(json.dumps({"sample_ids": ids}), encoding="utf-8")
            with self.assertRaises(ValueError):
                select_samples(rows, **opts)


class TransformersCompatibilityTests(EvalCase):
    def test_old_client_no_thinking_kwarg_restored_after_failure(self):
        class Legacy:
            reasoning_effort = "original"

            def complete_hf(self, *, hf_messages, images, temperature, max_tokens, preserve_think_tokens):
                self.seen = (self.reasoning_effort, max_tokens)
                raise RuntimeError("legacy failure")

        legacy = Legacy()
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "legacy failure"):
            ev.evaluate_atomic_single_model(model_dir=self.root, val_jsonl=self.val, image_root=self.root, client=legacy)
        self.assertEqual(legacy.seen, ("off", 256))
        self.assertEqual(legacy.reasoning_effort, "original")

    def test_per_call_effort_client_and_legacy_budgets(self):
        class PerCall:
            __slots__ = ()

            def complete_hf(self, *, reasoning_effort, **kwargs):
                seen.append((reasoning_effort, kwargs["enable_thinking"], kwargs["max_tokens"]))
                return ACT

        seen = []
        self.write_rows([row("a"), row("b", "tier2_pixel"), row("c", "strategic_depth")])
        ev.evaluate_atomic_single_model(model_dir=self.root, val_jsonl=self.val, image_root=self.root, client=PerCall())
        self.assertEqual(seen, [("off", False, 256), ("low", True, 768), ("high", True, 1536)])

    def test_transformers_single_and_comparison_strict_exit(self):
        self.assertNotEqual(0, self.run_cli("--dry-run", "--single-model-dir", "mock", "--fail-on-gate"))
        with patch.object(ev, "compare_atomic_models", return_value={"models": [self.report()]}) as compare:
            self.assertNotEqual(0, self.run_cli("--dry-run", "--ft-model-dir", "mock", "--fail-on-gate",
                                                "--sample-manifest", str(self.manifest), "--tier2-max-tokens", "901"))
            self.assertEqual(compare.call_args.kwargs["sample_manifest"], self.manifest)
            self.assertEqual(compare.call_args.kwargs["tier2_max_tokens"], 901)


class EpistemicRoutingTests(unittest.TestCase):
    def test_route_denominators_wrong_capability_and_independent_tool_gate(self):
        examples = [
            (row("a", "tier2_epistemic_search", SEARCH), CONSULT),
            (row("b", "tool_discipline", CONSULT, subkind="tool_call_scoped"), ACT),
            (row("c", "tier2_mixed", SEARCH, stream_schema="epistemic_assisted_sft.v1"), SEARCH),
            (row("d", "tier2_epistemic_restraint_narrative"), ACT),
            (row("e", stream_schema="epistemic_restraint_sft.v1"), SEARCH),
            (row("f", "tier2_epistemic_post_verify"), CONSULT),
            (row("g", subkind="detached_verified_breakthrough_sft"), ACT),
            (row("h", gold=CONSULT, two_hop_authorized=True), CONSULT),
            (row("i", gold=CONSULT, epistemic_route="two_hop_authorized"), SEARCH),
            (row("j", two_hop_authorized=False), CONSULT),
            (row("k", epistemic_route="two_hop_unauthorized"), ACT),
            (row("ordinary"), ACT),
        ]
        records = [{"score": ev.score_atomic_val_prediction(s, pred)} for s, pred in examples]
        self.assertTrue(records[1]["score"]["tool_discipline_ok"])
        routes = ev.aggregate_atomic_metrics(records)["epistemic_routing"]
        expected = {"activation_recall": (2, 3), "exact_capability_accuracy": (1, 3),
                    "restraint_specificity": (1, 2), "post_tool_act_rate": (1, 2),
                    "two_hop_authorized_recall": (1, 2), "unauthorized_escalation_rate": (1, 2)}
        for key, (num, den) in expected.items():
            self.assertEqual(routes[key], {"numerator": num, "denominator": den, "rate": round(num/den, 4),
                                           "status": "MEASURED"})

    def test_missing_route_evidence_and_unlabeled_two_hop_are_not_passes(self):
        ordinary = ev.score_atomic_val_prediction(row("plain"), ACT)
        uncertain = ev.score_atomic_val_prediction(row("unlabeled", "tier2_epistemic_two_hop", CONSULT), CONSULT)
        for records in ([], [{"score": ordinary}, {"score": uncertain}]):
            routes = ev.aggregate_atomic_metrics(records)["epistemic_routing"]
            self.assertEqual(len(routes), 6)
            for entry in routes.values():
                self.assertIsNone(entry["rate"])
                self.assertEqual((entry["denominator"], entry["status"]), (0, "INSUFFICIENT_EVIDENCE"))

    def test_markdown_distinguishes_atomic_gate_and_observed_route_counts(self):
        score = ev.score_atomic_val_prediction(row("first", gold=SEARCH), CONSULT)
        metrics = ev.aggregate_atomic_metrics([{"score": score}])
        md = ev.render_atomic_comparison_markdown({"models": [{"label": "mock", "metrics": metrics}]})
        self.assertIn("activation_recall | 100.0% (1/1)", md)
        self.assertIn("exact_capability_accuracy | 0.0% (0/1)", md)
        self.assertIn("two_hop_authorized_recall | INSUFFICIENT_EVIDENCE (0/0)", md)

    def test_malformed_prediction_cannot_earn_restraint(self):
        bad = ev.score_atomic_val_prediction(row("negative", epistemic_route="restraint"), "broken")
        self.assertIs(bad["epistemic_routing"]["restraint_specificity"], False)
