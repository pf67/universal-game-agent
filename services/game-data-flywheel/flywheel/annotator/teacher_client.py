"""Pluggable OpenAI-compatible VLM teacher client for hindsight annotation."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

import httpx

from flywheel.config import FlywheelConfig, get_secret


def encode_image_data_url(path: Path | str) -> str:
    """Encode an image file to a base64 JPEG/PNG data URI."""
    p = Path(path)
    raw = p.read_bytes()
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


class TeacherClient(ABC):
    """Abstract multimodal teacher client returning raw completion text."""

    provider_name: str
    model_name: str

    @abstractmethod
    def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int = 384,
        temperature: float = 0.2,
    ) -> str:
        """Send multimodal chat completion request and return text."""


class OpenAICompatTeacherClient(TeacherClient):
    """HTTP client for OpenAI-compatible endpoints (MiMo, NInfer, custom)."""

    def __init__(
        self,
        *,
        provider_name: str,
        base_url: str,
        model_name: str,
        api_key: str | None = None,
        timeout_seconds: float = 90.0,
        use_json_mode: bool = False,
        disable_thinking: bool = True,
        chat_template_kwargs: dict[str, Any] | None = None,
        default_max_tokens: int | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.base_url = base_url
        self.model_name = model_name
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.use_json_mode = use_json_mode
        self.disable_thinking = disable_thinking
        self.chat_template_kwargs = dict(chat_template_kwargs) if chat_template_kwargs else None
        self.default_max_tokens = default_max_tokens

    def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int = 384,
        temperature: float = 0.2,
    ) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        effective_max_tokens = (
            max(int(max_tokens), int(self.default_max_tokens))
            if self.default_max_tokens is not None
            else int(max_tokens)
        )
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": effective_max_tokens,
            "temperature": temperature,
        }
        if self.use_json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.chat_template_kwargs:
            payload["chat_template_kwargs"] = dict(self.chat_template_kwargs)
        if self.disable_thinking and self.provider_name == "local-ninfer":
            payload["reasoning_effort"] = "none"

        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    resp = client.post(self.base_url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                msg = data["choices"][0]["message"]
                content = msg.get("content")
                if not content and msg.get("reasoning_content"):
                    content = msg["reasoning_content"]
                return str(content or "")
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < 2:
                    time.sleep(1.5 * (2**attempt))
        assert last_exc is not None
        raise last_exc


class DryRunTeacherClient(TeacherClient):
    """Offline deterministic teacher client for smoke tests & unit verification."""

    provider_name = "dry-run"
    model_name = "dry-run-template-v1"

    def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int = 384,
        temperature: float = 0.2,
    ) -> str:
        user_text = ""
        for msg in messages:
            if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                for part in msg["content"]:
                    if isinstance(part, dict) and part.get("type") == "text":
                        user_text += part.get("text", "") + "\n"
        action_line = "ACT wait=300"
        for line in user_text.splitlines():
            if "ACT " in line:
                idx = line.find("ACT ")
                action_line = line[idx:].strip()
                break

        payload = {
            "thought": f"观察当前游戏画面并结合当前目标，准备执行动作 `{action_line}` 以推进当前状态。",
            "expected_outcome": "推进当前交互或进入下一步状态",
            "observed_outcome": "画面响应动作并产生状态更新",
            "action_reasonable": True,
            "confidence": 0.85,
            "tags": ["dry_run", "state_advance"],
            "refined_action_dsl": None,
        }
        return json.dumps(payload, ensure_ascii=False)


class OpenCodeTeacherClient(TeacherClient):
    """Multimodal teacher client backed by local OpenCode CLI (`google-ai-plan/gemini-4-*`).

    Avoids consuming local GPU `:18080` slots or external paid API keys by delegating
    hindsight prompts + attached triplet frames to `opencode run --auto --archived`.
    """

    provider_name = "opencode-gemini"

    def __init__(
        self,
        *,
        model_name: str = "google-ai-plan/gemini-4-neon",
        fallback_models: Sequence[str] = ("google-ai-plan/gemini-4-carbon",),
        timeout_seconds: float = 120.0,
        temp_root: Path | None = None,
        opencode_bin: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.fallback_models = tuple(m for m in fallback_models if m and m != model_name)
        self.timeout_seconds = float(timeout_seconds)
        self.temp_root = Path(temp_root) if temp_root else None
        self.opencode_bin = opencode_bin or shutil.which("opencode") or "opencode"

    @staticmethod
    def _extract_prompt_and_images(
        messages: list[dict[str, Any]],
        work_dir: Path,
    ) -> tuple[str, list[Path]]:
        text_parts: list[str] = []
        image_paths: list[Path] = []
        img_idx = 0
        for msg in messages:
            role = str(msg.get("role") or "user").upper()
            content = msg.get("content")
            if isinstance(content, str):
                text_parts.append(f"[{role}]\n{content}")
            elif isinstance(content, list):
                seg_texts: list[str] = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type")
                    if ptype == "text":
                        seg_texts.append(str(part.get("text") or ""))
                    elif ptype == "image_url":
                        url = str((part.get("image_url") or {}).get("url") or "")
                        m = re.match(r"^data:image/([a-zA-Z0-9+.-]+);base64,(.+)$", url, re.S)
                        if m:
                            img_idx += 1
                            ext = "png" if "png" in m.group(1).lower() else "jpg"
                            out_img = work_dir / f"frame_{img_idx:02d}.{ext}"
                            out_img.write_bytes(base64.b64decode(m.group(2)))
                            image_paths.append(out_img)
                if seg_texts:
                    text_parts.append(f"[{role}]\n" + "\n".join(seg_texts))
        prompt = "\n\n".join(text_parts).strip()
        return prompt, image_paths

    @staticmethod
    def _parse_opencode_output(stdout: str) -> str:
        raw = (stdout or "").strip()
        if not raw:
            return ""
        # Handle `--format json` NDJSON event streams if present.
        chunks: list[str] = []
        parsed_events = 0
        for line in raw.splitlines():
            s = line.strip()
            if not s or not s.startswith("{"):
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            ev_type = str(obj.get("type") or "")
            if ev_type == "text":
                part = obj.get("part") or {}
                txt = part.get("text") if isinstance(part, dict) else obj.get("text")
                if isinstance(txt, str) and txt:
                    chunks.append(txt)
                    parsed_events += 1
            elif ev_type in ("message", "assistant") and isinstance(obj.get("content"), str):
                chunks.append(obj["content"])
                parsed_events += 1
        if parsed_events > 0 and chunks:
            return "".join(chunks).strip()
        return raw

    def _run_once(self, *, model: str, prompt: str, image_paths: list[Path], work_dir: Path) -> str:
        prompt_file = work_dir / "hindsight_prompt.txt"
        prompt_file.write_text(prompt, encoding="utf-8")
        # Single-line CLI message avoids Windows `.cmd` newline truncation while passing full instructions via `-f`.
        frame_order = ", ".join(p.name for p in image_paths)
        one_line_msg = (
            f"Follow every instruction in attached {prompt_file.name} to annotate the attached game screenshots "
            f"in exact chronological order ({frame_order}). Output ONLY one strict JSON object and nothing else."
        )
        cmd: list[str] = [
            self.opencode_bin,
            "run",
            "--auto",
            "--archived",
            "--format",
            "json",
            "-m",
            model,
        ]
        for img_p in image_paths:
            cmd.extend(["-f", str(img_p)])
        cmd.extend(["-f", str(prompt_file), one_line_msg])

        if os.name == "nt" and self.opencode_bin.lower().endswith((".ps1", ".cmd", ".bat")):
            cmd_bin = shutil.which("opencode.cmd") or self.opencode_bin
            if cmd_bin.lower().endswith(".ps1"):
                cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", cmd_bin, *cmd[1:]]
            else:
                cmd = [cmd_bin, *cmd[1:]]

        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout_seconds,
            check=False,
        )
        out_text = self._parse_opencode_output(proc.stdout)
        if proc.returncode != 0 or not out_text:
            err_tail = (proc.stderr or proc.stdout or "")[-600:]
            raise RuntimeError(f"opencode run ({model}) failed rc={proc.returncode}: {err_tail}")
        if "high demand" in out_text.lower() and "{" not in out_text:
            raise RuntimeError(f"opencode ({model}) transient high demand: {out_text[:200]}")
        return out_text

    def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int = 384,
        temperature: float = 0.2,
    ) -> str:
        del max_tokens, temperature
        models_to_try = [self.model_name, *self.fallback_models]
        base_tmp = str(self.temp_root) if self.temp_root else None
        if base_tmp:
            Path(base_tmp).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="oc_hindsight_", dir=base_tmp) as td:
            work_dir = Path(td)
            prompt, image_paths = self._extract_prompt_and_images(messages, work_dir)
            last_exc: Exception | None = None
            for idx, model in enumerate(models_to_try):
                try:
                    return self._run_once(
                        model=model,
                        prompt=prompt,
                        image_paths=image_paths,
                        work_dir=work_dir,
                    )
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if idx + 1 < len(models_to_try):
                        time.sleep(1.0)
            assert last_exc is not None
            raise last_exc


def create_teacher_client(
    *,
    provider: str,
    cfg: FlywheelConfig,
    model_override: str | None = None,
) -> TeacherClient:
    """Factory creating a configured TeacherClient for the chosen provider."""
    norm = provider.strip().lower()
    if norm == "dry-run":
        return DryRunTeacherClient()
    if norm in ("opencode-gemini", "opencode"):
        return OpenCodeTeacherClient(
            model_name=model_override or "google-ai-plan/gemini-4-neon",
            temp_root=cfg.data_root / "_oc_tmp",
        )
    if norm == "local-ninfer":
        return OpenAICompatTeacherClient(
            provider_name="local-ninfer",
            base_url=cfg.ninfer_url,
            model_name=model_override or cfg.ninfer_model,
            api_key=None,
            use_json_mode=False,
            disable_thinking=True,
        )
    if norm == "remote-mimo":
        key = get_secret(
            ("MIMO_TOKEN_PLAN_API_KEY", "AIRI_MIMO_TOKEN_PLAN_API_KEY"),
            cfg.repo_root,
        )
        if not key:
            raise RuntimeError(
                "Missing MIMO_TOKEN_PLAN_API_KEY / AIRI_MIMO_TOKEN_PLAN_API_KEY for remote-mimo"
            )
        return OpenAICompatTeacherClient(
            provider_name="remote-mimo",
            base_url=cfg.mimo_url,
            model_name=model_override or cfg.mimo_model,
            api_key=key,
            use_json_mode=True,
            disable_thinking=False,
        )
    if norm == "custom-openai":
        base_url = get_secret(("OPENAI_BASE_URL",), cfg.repo_root)
        key = get_secret(("OPENAI_API_KEY",), cfg.repo_root)
        if not base_url:
            raise RuntimeError("Missing OPENAI_BASE_URL for custom-openai provider")
        return OpenAICompatTeacherClient(
            provider_name="custom-openai",
            base_url=base_url,
            model_name=model_override or "gpt-4o-mini",
            api_key=key,
            use_json_mode=False,
            disable_thinking=False,
        )
    raise ValueError(f"Unknown teacher provider: {provider!r}")
