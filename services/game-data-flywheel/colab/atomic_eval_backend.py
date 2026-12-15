"""Sampling, frozen IDs and the OpenAI-compatible transport for atomic evaluation."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# V4.7 Val32 shuffles every category in *first occurrence* order, including
# unused buckets. The two tool strata share one shuffled list.
_VAL32 = (
    ("tier1_dom", 3), ("tier1_pixel", 3), ("tier1_card_canvas", 2),
    ("tier1_spatial_puzzle_canvas", 2), ("tier1_battle_canvas", 2),
    ("tier2_dom", 3), ("tier2_pixel", 3), ("tier2_card_canvas", 2),
    ("tier2_spatial_puzzle_canvas", 2), ("tier2_mixed", 2),
    ("tool_loop_step1", 3), ("tool_loop_step2", 3),
    ("blocked_pivot", 1), ("goal_achieved", 1),
)


def digest(value: Any) -> str:
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Publish a complete record or keep the previous one on interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        tmp_path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def sample_id(row: dict[str, Any]) -> str:
    key = row.get("sample_id") or (row.get("sash_meta") or {}).get("sample_id")
    return str(key) if key else "sha256:" + digest(row)


def _stratified(rows: list[dict[str, Any]], limit: int, seed: int) -> list[int]:
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        category = (row.get("sash_meta") or {}).get("category") or "unknown"
        groups.setdefault(category, []).append(i)
    rng = random.Random(seed)
    for indices in groups.values():
        rng.shuffle(indices)

    chosen: list[int] = []
    if limit == 32:
        for category, count in _VAL32:
            if category.startswith("tool_loop_"):
                indices = [
                    i for i in groups.get("tool_discipline", [])
                    if str(rows[i]["sash_meta"].get("subkind") or "").startswith(category)
                ]
            else:
                indices = groups.get(category, [])
            chosen.extend(indices[:count])

    # Smaller/new datasets may lack historical strata. Fill from the remaining
    # buckets round-robin, without resampling or changing the frozen prefix.
    used = set(chosen)
    remaining = [[i for i in reversed(bucket) if i not in used] for bucket in groups.values()]
    while len(chosen) < limit:
        for bucket in remaining:
            if bucket:
                chosen.append(bucket.pop())
                if len(chosen) == limit:
                    break
    return chosen


def select_samples(
    rows: list[dict[str, Any]], *, max_samples: int, sampling_strategy: str,
    seed: int, sample_manifest: Path | None,
) -> list[int]:
    """Return source indices. An existing manifest is authoritative, including order."""
    if sample_manifest and sample_manifest.exists():
        doc = json.loads(sample_manifest.read_text(encoding="utf-8-sig"))
        # Historical reports also contain in-distribution probes. Only replay
        # the top-level held-out records, never a nested probe or its predictions.
        items = doc.get("samples", doc.get("sample_ids", doc.get("records"))) if isinstance(doc, dict) else doc
        if not isinstance(items, list) or not items:
            raise ValueError("Expected a nonempty sample manifest")
        by_id = _index_by_id(rows)
        selected = []
        seen = set()
        for item in items:
            entry = {"sample_id": item} if isinstance(item, str) else item
            if not isinstance(entry, dict) or not isinstance(entry.get("sample_id"), str):
                raise ValueError("Each manifest entry needs a sample_id")
            key = entry["sample_id"]
            if key not in by_id or key in seen:
                raise ValueError(f"Missing or duplicate manifest sample_id: {key}")
            seen.add(key)
            i = by_id[key]
            if "sample_sha256" in entry and entry["sample_sha256"] != digest(rows[i]):
                raise ValueError(f"Manifest sample content changed: {key}")
            selected.append(i)
        return selected

    limit = min(max_samples, len(rows)) if max_samples > 0 else len(rows)
    if sampling_strategy == "first":
        selected = list(range(limit))
    elif sampling_strategy == "stratified":
        selected = _stratified(rows, limit, seed)
    else:
        raise ValueError(f"Unknown sampling strategy: {sampling_strategy}")
    if sample_manifest and selected:
        _index_by_id(rows)
        write_json(sample_manifest, {
            "schema_version": "atomic_samples.v1", "sampling_strategy": sampling_strategy, "seed": seed,
            "samples": [
                {"sample_id": sample_id(rows[i]), "source_index": i, "sample_sha256": digest(rows[i])}
                for i in selected
            ],
        })
    return selected


def _index_by_id(rows: list[dict[str, Any]]) -> dict[str, int]:
    indices = {sample_id(row): i for i, row in enumerate(rows)}
    if len(indices) != len(rows):
        raise ValueError("Ambiguous sample_id in validation data")
    return indices


def openai_messages(hf_messages: list[dict[str, Any]], images: list[Any]) -> list[dict[str, Any]]:
    """Encode RGB pixels losslessly, retaining placeholder order and assistant history."""
    messages = []
    cursor = 0
    for msg in hf_messages:
        content = msg["content"]
        if isinstance(content, list):
            parts = []
            for part in content:
                if part["type"] == "image":
                    if cursor >= len(images):
                        raise ValueError("Image placeholder has no matching image")
                    buf = io.BytesIO()
                    images[cursor].save(buf, format="PNG")
                    cursor += 1
                    data = base64.b64encode(buf.getvalue()).decode("ascii")
                    parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}})
                else:
                    parts.append(part)
            content = parts
        messages.append({**msg, "content": content})
    if cursor != len(images):
        raise ValueError("Unmatched images in prompt")
    return messages


def _reply(response: Any) -> str:
    if not isinstance(response, dict) or response.get("error") or not response.get("choices"):
        raise ValueError("Missing completion or endpoint error")
    choices = response["choices"]
    if not isinstance(choices, list) or not isinstance(choices[0], dict):
        raise ValueError("Malformed completion choices")
    choice = choices[0]
    if choice.get("finish_reason") != "stop":
        raise ValueError("Incomplete or truncated completion (finish_reason must be stop)")
    msg = choice.get("message") or {}
    if not isinstance(msg, dict):
        raise ValueError("Malformed completion message")
    content = msg.get("content")
    if isinstance(content, list):
        content = "".join(part["text"] for part in content if part.get("type") == "text")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Empty completion content")
    content = content.strip()
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or msg.get("thinking") or ""
    if not isinstance(reasoning, str):
        raise ValueError("Malformed reasoning content")
    if reasoning.strip():
        content = re.sub(r"^<think>\s*</think>\s*", "", content)
    if "<think>" not in content and "</think>" in content:
        content = "<think>" + content
    if "<think>" not in content and reasoning.strip():
        reasoning = reasoning.strip().removeprefix("<think>").removesuffix("</think>").strip()
        content = f"<think>{reasoning}</think>\n{content}"
    if content.count("<think>") != content.count("</think>"):
        raise ValueError("Incomplete thinking block")
    if not re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip():
        raise ValueError("Empty completion after thinking")
    return content


class OpenAICompatibleClient:
    """Stateless per-request thinking controls and atomic, content-keyed checkpoints."""

    def __init__(
        self, *, base_url: str, model: str, api_key_env: str | None = None,
        timeout: float = 120, max_retries: int = 2, model_sha256: str | None = None,
        checkpoint_dir: Path | None = None,
    ) -> None:
        import httpx

        url = urlsplit(base_url)
        if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                or url.query or url.fragment or not model.strip()):
            raise ValueError("Provide an HTTP(S) base URL without credentials/query and a model ID")
        if not math.isfinite(timeout) or timeout <= 0 or max_retries < 0:
            raise ValueError("Expected positive timeout and nonnegative max_retries")
        if model_sha256 is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", model_sha256):
            raise ValueError("Expected a 64-digit model SHA-256")
        endpoint = base_url.rstrip("/")
        if not url.path.strip("/"):
            endpoint += "/v1"
        self.endpoint = endpoint if endpoint.endswith("/chat/completions") else endpoint + "/chat/completions"
        self.model = model
        self.model_hash = model_sha256.lower() if model_sha256 else digest([self.endpoint, model])
        self.max_retries = max_retries
        self.checkpoint_dir = checkpoint_dir
        headers = {}
        if api_key_env:
            token = os.environ.get(api_key_env)
            if not token:
                raise ValueError("Requested API key environment variable is unset or empty")
            headers["Authorization"] = "Bearer " + token
        self.http = httpx.Client(timeout=timeout, headers=headers, trust_env=False)

    def close(self) -> None:
        self.http.close()

    def _post(self, payload: dict[str, Any]) -> str:
        import httpx

        for attempt in range(self.max_retries + 1):
            try:
                response = self.http.post(self.endpoint, json=payload)
                if response.status_code != 429 and not 500 <= response.status_code < 600:
                    response.raise_for_status()
                    return _reply(response.json())
                if attempt == self.max_retries:
                    response.raise_for_status()
            except httpx.TransportError:
                if attempt == self.max_retries:
                    raise
            time.sleep(0.25 * 2 ** min(attempt, 4))
        raise RuntimeError("No completion received")

    def complete(
        self, *, sample: dict[str, Any], hf_messages: list[dict[str, Any]], images: list[Any],
        max_tokens: int, reasoning_effort: str, enable_thinking: bool,
    ) -> tuple[str, dict[str, Any]]:
        if len(images) != len(sample.get("images") or []):
            raise ValueError("Unmatched images in sample")
        payload = {
            "model": self.model, "temperature": 0.0, "max_tokens": max_tokens,
            "messages": openai_messages(hf_messages, images),
            "chat_template_kwargs": {"enable_thinking": enable_thinking, "reasoning_effort": reasoning_effort},
        }
        identity = {
            "model_hash": self.model_hash, "sample_id": sample_id(sample), "sample_sha256": digest(sample),
            "request_sha256": digest(["atomic_chat.v1", self.endpoint, payload]),
        }
        path = self.checkpoint_dir / (digest(identity) + ".json") if self.checkpoint_dir else None
        if path and path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            reply = saved["pred_reply"]
            if saved["identity"] != identity or not isinstance(reply, str) or saved["reply_sha256"] != digest(reply):
                raise ValueError("Corrupt or mismatched completion checkpoint")
            return reply, {**identity, "resumed": True}

        reply = self._post(payload)
        if path:
            write_json(path, {"identity": identity, "pred_reply": reply, "reply_sha256": digest(reply)})
        return reply, {**identity, "resumed": False}
