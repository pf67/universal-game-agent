#!/usr/bin/env python3
"""Colab GPU offline self-annotation with a local open-source VLM (Option 1).

Zero external LLM API calls: loads a local Hugging Face VLM (default
`Qwen/Qwen4-35B-A3B-FP8`) via isolated `vllm` (or `transformers`), runs hindsight
annotation + quality gate on pending `raw` episodes unpacked from Google Drive
(`bundles/local` + `bundles/cloud` + `bundles/annotated`), writes updated shards
back to Drive (`bundles/annotated/` + `db/annotated_flywheel_snapshot.db`), and
exits cleanly so GPU VRAM is 100% released before training begins.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Mapping
import gc
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.train_qwen38_qlora import _prepare_base_model, discover_drive_tars  # noqa: E402
from flywheel.annotator.teacher_client import (  # noqa: E402
    DryRunTeacherClient,
    OpenAICompatTeacherClient,
    TeacherClient,
)
from flywheel.annotator.worker import run_annotation_worker  # noqa: E402
from flywheel.config import resolve_config  # noqa: E402
from flywheel.db import FlywheelDB, utc_now_iso  # noqa: E402
from flywheel.exporter.archive_sync import (  # noqa: E402
    backup_sqlite_db,
    pack_episodes_to_tars,
    unpack_episode_tars,
)


def _model_slug(model_id: str) -> str:
    """Return a filesystem-safe directory slug for a Hugging Face repo ID."""
    tail = str(model_id or "").strip().rstrip("/").split("/")[-1] or "model"
    return re.sub(r"[^A-Za-z0-9._-]", "_", tail)


_QWEN4_EFFORT_MAP = {
    "off": "off",
    "none": "off",
    "low": "low",
    "medium": "low",
    "med": "low",
    "high": "high",
    "xhigh": "xhigh",
}


def build_teacher_chat_template_kwargs(
    teacher_model: str,
    reasoning_effort: str = "off",
) -> dict[str, Any]:
    """Build chat template kwargs appropriate for Qwen4 vs Qwen3.x thinking control."""
    effort = str(reasoning_effort or "off").strip().lower()
    if "qwen4" in str(teacher_model or "").lower():
        return {"reasoning_effort": _QWEN4_EFFORT_MAP.get(effort, "low")}
    if effort == "off":
        return {"enable_thinking": False}
    return {}


def build_vllm_server_cmd(
    *,
    vllm_python: str,
    model_dir: Path | str,
    teacher_model: str,
    port: int,
    max_model_len: int,
    gpu_memory_utilization: float = 0.90,
    kv_cache_dtype: str = "auto",
    reasoning_parser: str = "auto",
    reasoning_effort: str = "off",
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build the local vLLM OpenAI API server command for offline teacher annotation."""
    cmd = [
        str(vllm_python),
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(model_dir),
        "--host",
        "127.0.0.1",
        "--port",
        str(int(port)),
        "--served-model-name",
        teacher_model,
        "--trust-remote-code",
        "--max-model-len",
        str(int(max_model_len)),
        "--gpu-memory-utilization",
        str(float(gpu_memory_utilization)),
        "--kv-cache-dtype",
        kv_cache_dtype,
        "--enable-prefix-caching",
    ]
    rp = str(reasoning_parser or "auto").strip()
    effort = str(reasoning_effort or "off").strip().lower()
    if rp == "auto":
        if "qwen4" in str(teacher_model or "").lower() and effort != "off":
            cmd.extend(["--reasoning-parser", "qwen4"])
    elif rp.lower() not in ("", "none"):
        cmd.extend(["--reasoning-parser", rp])
    cmd.extend(list(extra_args))
    return cmd


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    if tmp.exists():
        tmp.unlink()
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _decode_data_url_image(url: str) -> Image.Image:
    if url.startswith("data:image/"):
        if ";base64," not in url:
            raise ValueError("Unsupported data URL without ;base64, marker")
        _, b64_data = url.split(";base64,", 1)
        raw = base64.b64decode(b64_data)
        with Image.open(io.BytesIO(raw)) as img:
            return img.convert("RGB")
    if Path(url).is_file():
        with Image.open(url) as img:
            return img.convert("RGB")
    raise ValueError(f"Unsupported image_url scheme for local VLM decoding: {url[:64]!r}")


def _load_pil_image(src: Any) -> Image.Image:
    if isinstance(src, Image.Image):
        return src.convert("RGB")
    if isinstance(src, (str, Path)):
        return _decode_data_url_image(str(src))
    raise ValueError(f"Unsupported inline image payload type: {type(src).__name__}")


def openai_messages_to_hf_multimodal(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    """Convert OpenAI multimodal messages (`data:` base64 image_url) to HF chat template + PIL images."""
    hf_messages: list[dict[str, Any]] = []
    images: list[Image.Image] = []

    for msg in messages:
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str):
            hf_messages.append({"role": role, "content": content})
            continue
        if isinstance(content, list):
            new_parts: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    new_parts.append({"type": "text", "text": str(part.get("text") or "")})
                elif ptype == "image_url":
                    url_obj = part.get("image_url")
                    url = str(url_obj.get("url") if isinstance(url_obj, dict) else url_obj or "")
                    images.append(_decode_data_url_image(url))
                    new_parts.append({"type": "image"})
                elif ptype == "image":
                    if "image" in part and part.get("image") is not None:
                        images.append(_load_pil_image(part.get("image")))
                    new_parts.append({"type": "image"})
            hf_messages.append({"role": role, "content": new_parts})
            continue
        hf_messages.append({"role": role, "content": str(content or "")})

    return hf_messages, images


_QWEN4_NON_THINK_CONTROL_TOKENS = (
    "<|im_end|>",
    "<|endoftext|>",
    "<|im_start|>",
    "<|pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)


def clean_decoded_qwen4_reply(text: str, *, prepend_open_think: bool = False) -> str:
    """Strip non-think Qwen4 control tokens while preserving `<think>`/`</think>` boundaries."""
    cleaned = str(text or "")
    for tok in _QWEN4_NON_THINK_CONTROL_TOKENS:
        cleaned = cleaned.replace(tok, "")
    cleaned = cleaned.strip()
    if prepend_open_think and cleaned and not cleaned.startswith("<think>"):
        cleaned = f"<think>{cleaned}"
    return cleaned


def _split_text_with_image_placeholders(text: str) -> list[dict[str, Any]]:
    if "<image>" not in text:
        return [{"type": "text", "text": text}]
    parts: list[dict[str, Any]] = []
    segs = text.split("<image>")
    for idx, seg in enumerate(segs):
        if seg:
            parts.append({"type": "text", "text": seg})
        if idx < len(segs) - 1:
            parts.append({"type": "image"})
    return parts


def normalize_hf_multimodal_messages_and_images(
    hf_messages: list[dict[str, Any]],
    images: list[Image.Image] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Image.Image], int]:
    """Normalize string `<image>`, OpenAI `image_url`, and HF `image` slots with strict 1:1 checks."""
    provided_images = list(images or [])
    unbound_refs: list[dict[str, Any]] = []
    inline_msgs: list[dict[str, Any]] = []
    legacy_msgs: list[dict[str, Any]] = []
    ordered_slots: list[tuple[bool, Any]] = []

    def _handle_text(raw_txt: str, in_parts: list[dict[str, Any]], leg_parts: list[dict[str, Any]]) -> None:
        for sub in _split_text_with_image_placeholders(raw_txt):
            if sub.get("type") == "image":
                slot = {"type": "image"}
                in_parts.append(slot)
                leg_parts.append({"type": "image"})
                unbound_refs.append(slot)
                ordered_slots.append((False, slot))
            else:
                in_parts.append(dict(sub))
                leg_parts.append(dict(sub))

    for msg in hf_messages:
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str):
            if "<image>" in content:
                in_parts: list[dict[str, Any]] = []
                leg_parts: list[dict[str, Any]] = []
                _handle_text(content, in_parts, leg_parts)
                inline_msgs.append({"role": role, "content": in_parts})
                legacy_msgs.append({"role": role, "content": leg_parts})
            else:
                inline_msgs.append(dict(msg))
                legacy_msgs.append(dict(msg))
            continue

        if isinstance(content, list):
            in_parts = []
            leg_parts = []
            for part in content:
                if not isinstance(part, dict):
                    in_parts.append(part)
                    leg_parts.append(part)
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    _handle_text(str(part.get("text") or ""), in_parts, leg_parts)
                elif ptype == "image_url":
                    url_obj = part.get("image_url")
                    url = str(url_obj.get("url") if isinstance(url_obj, dict) else url_obj or "")
                    img_obj = _decode_data_url_image(url)
                    slot = {"type": "image", "image": img_obj}
                    in_parts.append(slot)
                    leg_parts.append({"type": "image"})
                    ordered_slots.append((True, img_obj))
                elif ptype == "image":
                    raw_img = part.get("image")
                    if raw_img is not None:
                        img_obj = _load_pil_image(raw_img)
                        slot = dict(part)
                        slot["image"] = img_obj
                        leg_slot = dict(part)
                        leg_slot.pop("image", None)
                        in_parts.append(slot)
                        leg_parts.append(leg_slot)
                        ordered_slots.append((True, img_obj))
                    else:
                        slot = dict(part)
                        leg_slot = dict(part)
                        leg_slot.pop("image", None)
                        in_parts.append(slot)
                        leg_parts.append(leg_slot)
                        unbound_refs.append(slot)
                        ordered_slots.append((False, slot))
                else:
                    in_parts.append(dict(part))
                    leg_parts.append(dict(part))
            inline_msgs.append({"role": role, "content": in_parts})
            legacy_msgs.append({"role": role, "content": leg_parts})
            continue

        inline_msgs.append(dict(msg))
        legacy_msgs.append(dict(msg))

    if len(unbound_refs) != len(provided_images):
        raise ValueError(
            f"Multimodal image count mismatch: {len(unbound_refs)} image placeholder(s) "
            f"vs {len(provided_images)} provided image(s)"
        )

    for slot, img in zip(unbound_refs, provided_images):
        slot["image"] = img

    all_images: list[Image.Image] = []
    for is_inline, payload in ordered_slots:
        if is_inline:
            all_images.append(payload)
        else:
            all_images.append(payload["image"])

    return inline_msgs, legacy_msgs, all_images, len(all_images)


def _attach_images_inline_to_hf_messages(
    hf_messages: list[dict[str, Any]],
    images: list[Image.Image],
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper returning normalized inline-image HF messages."""
    inline_msgs, _legacy_msgs, _all_images, _cnt = normalize_hf_multimodal_messages_and_images(
        hf_messages, images
    )
    return inline_msgs


def _prompt_ends_with_open_think(input_ids: Any, tokenizer: Any) -> bool:
    """Inspect decoded prompt tail token IDs (up to 16) to detect an open `<think>` prefix."""
    decode_fn = getattr(tokenizer, "decode", None)
    if not callable(decode_fn):
        return False
    try:
        seq: Any = input_ids
        if hasattr(seq, "tolist") and not isinstance(seq, list):
            seq = seq.tolist()
        while isinstance(seq, (list, tuple)) and seq and isinstance(seq[0], (list, tuple)):
            seq = seq[0]
        if not isinstance(seq, (list, tuple)) or not seq:
            return False
        tail_ids = [int(x) for x in seq[-16:]]
        if not tail_ids:
            return False
        tail_txt = str(decode_fn(tail_ids, skip_special_tokens=False) or "")
        return tail_txt.rstrip().endswith("<think>")
    except Exception as exc:
        warnings.warn(
            f"[local-vlm] _prompt_ends_with_open_think warning: {type(exc).__name__}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return False


def _has_nonempty_pixel_values(res: Mapping[str, Any]) -> bool:
    """Return True only when pre-tokenized processor output has a non-None, non-empty `pixel_values` tensor."""
    if "pixel_values" not in res:
        return False
    pv = res.get("pixel_values")
    if pv is None:
        return False
    numel_fn = getattr(pv, "numel", None)
    if callable(numel_fn):
        try:
            return int(numel_fn()) > 0
        except Exception:
            return False
    shape = getattr(pv, "shape", None)
    if isinstance(shape, (tuple, list)):
        if not shape:
            return False
        prod = 1
        for dim in shape:
            try:
                d = int(dim)
            except (TypeError, ValueError):
                return False
            if d <= 0:
                return False
            prod *= d
        return prod > 0
    if hasattr(pv, "__len__"):
        try:
            return len(pv) > 0
        except Exception:
            return False
    return False


def _resolve_local_vlm_device_map(
    config: Any,
    total_mem_bytes: int,
    ple_device_map: dict[str, Any] | None,
) -> Any:
    """Choose host-pinned PLE map on <=120 GiB GPUs (e.g. 80G A100 / 96G G4) when PLE layers exist."""
    del config
    if ple_device_map and int(total_mem_bytes) < 120 * (1 << 30):
        return ple_device_map
    if int(total_mem_bytes) >= 85 * (1 << 30):
        return {"": 0}
    return "auto"


class LocalTransformersTeacherClient(TeacherClient):
    """In-process Hugging Face Transformers multimodal teacher (zero external API)."""

    def __init__(
        self,
        *,
        model_dir: Path | str,
        model_name: str,
        load_in_4bit: bool = False,
        reasoning_effort: str = "off",
    ) -> None:
        import torch  # type: ignore[import-untyped]
        import transformers as transformers_mod  # type: ignore[import-untyped]

        from colab.run_qwen4_swift import (  # noqa: E402
            build_ple_cpu_device_map,
            install_a100_fp8_shim,
            resolve_experts_implementation,
        )

        AutoProcessor = transformers_mod.AutoProcessor
        model_cls = getattr(transformers_mod, "AutoModelForMultimodalLM", None) or getattr(
            transformers_mod, "AutoModelForImageTextToText"
        )

        self.provider_name = "local-transformers"
        self.model_name = model_name
        self.reasoning_effort = str(reasoning_effort or "off").strip().lower()
        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)

        w8a16_active = install_a100_fp8_shim(force=False)
        experts_impl = resolve_experts_implementation(w8a16_active)
        config = transformers_mod.AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
        if experts_impl:
            for cfg_obj in (config, getattr(config, "text_config", None)):
                if cfg_obj is not None:
                    setattr(cfg_obj, "_experts_implementation", experts_impl)

        qcfg = getattr(config, "quantization_config", None)
        qmethod = ""
        if isinstance(qcfg, dict):
            qmethod = str(qcfg.get("quant_method") or "").lower()
        elif qcfg is not None:
            qmethod = str(getattr(qcfg, "quant_method", "") or "").lower()
        is_prequant_fp8 = (qmethod == "fp8") or ("fp8" in str(model_dir).lower())

        device_map: Any = "auto"
        if torch.cuda.is_available():
            total_mem = int(torch.cuda.get_device_properties(0).total_memory)
            ple_map = build_ple_cpu_device_map(config, cuda_device=0)
            device_map = _resolve_local_vlm_device_map(config, total_mem, ple_map)

        model_kwargs: dict[str, Any] = {
            "config": config,
            "device_map": device_map,
            "trust_remote_code": True,
        }
        preferred_dtype: Any = None
        if load_in_4bit:
            from transformers import BitsAndBytesConfig  # type: ignore[import-untyped]

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
        else:
            preferred_dtype = "auto" if is_prequant_fp8 else torch.bfloat16
            model_kwargs["dtype"] = preferred_dtype

        def _load_with_cls(target_cls: Any) -> Any:
            try:
                return target_cls.from_pretrained(str(model_dir), **model_kwargs)
            except TypeError:
                if preferred_dtype is not None and "dtype" in model_kwargs:
                    fallback_kwargs = dict(model_kwargs)
                    fallback_kwargs["torch_dtype"] = fallback_kwargs.pop("dtype")
                    return target_cls.from_pretrained(str(model_dir), **fallback_kwargs)
                raise

        try:
            self.model = _load_with_cls(model_cls)
        except (ValueError, KeyError):
            if getattr(config, "model_type", "") == "qwen4_moe":
                from transformers.models.qwen4_moe.modeling_qwen4_moe import (  # type: ignore[import-untyped]
                    Qwen4MoeForConditionalGeneration,
                )

                self.model = _load_with_cls(Qwen4MoeForConditionalGeneration)
            else:
                raise
        self.model.eval()

    def complete_hf(
        self,
        *,
        hf_messages: list[dict[str, Any]],
        images: list[Image.Image],
        max_tokens: int = 384,
        temperature: float = 0.2,
        preserve_think_tokens: bool = False,
        enable_thinking: bool | None = None,
    ) -> str:
        """Run multimodal generation directly from HF messages and PIL images."""
        explicit_thinking = (enable_thinking is not None) or (self.reasoning_effort != "auto")
        candidates: list[dict[str, Any]] = []
        if not explicit_thinking:
            candidates.append({})
        else:
            if self.reasoning_effort != "auto":
                ct_kwargs = build_teacher_chat_template_kwargs(self.model_name, self.reasoning_effort)
                if ct_kwargs:
                    candidates.append(ct_kwargs)
            enable_val = bool(enable_thinking) if enable_thinking is not None else (self.reasoning_effort != "off")
            enable_kw = {"enable_thinking": enable_val}
            if enable_kw not in candidates:
                candidates.append(enable_kw)

        inline_msgs, legacy_msgs, all_images, total_images = normalize_hf_multimodal_messages_and_images(
            hf_messages, images
        )
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        inputs: Any = None
        prompt: str | None = None
        prepend_open_think = False
        last_err: Exception | None = None

        for kw in candidates:
            try:
                res = self.processor.apply_chat_template(
                    inline_msgs,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    **kw,
                )
                if isinstance(res, Mapping) and "input_ids" in res:
                    if total_images > 0 and not _has_nonempty_pixel_values(res):
                        last_err = RuntimeError("Pre-tokenized chat template output missing non-empty pixel_values")
                        continue
                    inputs = res
                    prepend_open_think = _prompt_ends_with_open_think(inputs["input_ids"], tokenizer)
                    break
                if isinstance(res, str):
                    prompt = res
                    break
                inputs = res
                break
            except (TypeError, ValueError) as exc:
                last_err = exc
                continue

        if inputs is None and prompt is None:
            for kw in candidates:
                try:
                    rendered = self.processor.apply_chat_template(
                        legacy_msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        **kw,
                    )
                    if isinstance(rendered, str):
                        prompt = rendered
                        break
                except (TypeError, ValueError) as exc:
                    last_err = exc
                    continue

        if inputs is None:
            if prompt is None:
                raise RuntimeError(
                    f"Failed to render chat template with thinking control "
                    f"(reasoning_effort={self.reasoning_effort!r}, enable_thinking={enable_thinking!r}): {last_err}"
                )
            inputs = self.processor(
                text=[prompt],
                images=all_images if all_images else None,
                padding=True,
                return_tensors="pt",
            )
            prepend_open_think = prompt.rstrip().endswith("<think>")

        if total_images > 0 and (not isinstance(inputs, Mapping) or not _has_nonempty_pixel_values(inputs)):
            raise RuntimeError(
                f"Tokenized processor output missing non-empty pixel_values for {total_images} image(s)"
            )

        device = next((p.device for p in self.model.parameters() if p.device.type == "cuda"), self.model.device)
        tensor_inputs: dict[str, Any] | None = None
        out_ids: Any = None
        try:
            tensor_inputs = {
                k: (v.to(device) if hasattr(v, "to") else v)
                for k, v in inputs.items()
            }
            in_len = int(tensor_inputs["input_ids"].shape[1])

            if self.reasoning_effort in ("off", "auto"):
                effective_max_new = int(max_tokens)
            elif self.reasoning_effort in ("high", "xhigh"):
                effective_max_new = max(int(max_tokens), 2048)
            else:
                effective_max_new = max(int(max_tokens), 1536)
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": effective_max_new,
                "use_cache": True,
            }
            if temperature > 0:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
            else:
                gen_kwargs["do_sample"] = False

            with self._torch.inference_mode():
                out_ids = self.model.generate(**tensor_inputs, **gen_kwargs)

            trimmed = out_ids[:, in_len:]
            if preserve_think_tokens:
                decoded = tokenizer.batch_decode(trimmed, skip_special_tokens=False)
                if not decoded:
                    return ""
                return clean_decoded_qwen4_reply(
                    str(decoded[0]),
                    prepend_open_think=prepend_open_think,
                )
            decoded = tokenizer.batch_decode(trimmed, skip_special_tokens=True)
            return str(decoded[0]).strip() if decoded else ""
        finally:
            if tensor_inputs is not None:
                tensor_inputs.clear()
            del out_ids, tensor_inputs

    def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int = 384,
        temperature: float = 0.2,
    ) -> str:
        hf_msgs, images = openai_messages_to_hf_multimodal(messages)
        return self.complete_hf(
            hf_messages=hf_msgs,
            images=images,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def close(self) -> None:
        """Release model/processor references and reclaim GPU VRAM."""
        for attr in ("model", "processor"):
            if hasattr(self, attr):
                delattr(self, attr)
        gc.collect()
        torch_mod = getattr(self, "_torch", None)
        if torch_mod is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()


def _wait_for_vllm(port: int, proc: subprocess.Popen[str], timeout_s: float = 300.0) -> None:
    import httpx

    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"vLLM server exited early with code {rc}")
        try:
            resp = httpx.get(url, timeout=2.0)
            if resp.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"vLLM server did not become ready on port {port} within {timeout_s}s")


def _stop_vllm_server(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _sync_annotated_tars_to_drive(stage_dir: Path, drive_ann_dir: Path) -> list[str]:
    synced: list[str] = []
    if not stage_dir.is_dir():
        return synced
    for path in sorted(stage_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix == ".tar" or path.name.endswith("_packed_manifest.json"):
            dst = drive_ann_dir / path.name
            _atomic_copy_file(path, dst)
            if path.suffix == ".tar":
                synced.append(str(dst))
                path.unlink()
    return synced


def _sync_annotation_checkpoint(
    *,
    db: FlywheelDB,
    cfg: Any,
    ann_stage_dir: Path,
    drive_ann_dir: Path,
    drive_snap: Path,
    max_shard_mb: int,
) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    prev_manifest = drive_ann_dir / "annotated_episodes_packed_manifest.json"
    if prev_manifest.is_file():
        ann_stage_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(prev_manifest, ann_stage_dir / prev_manifest.name)

    pack_res = pack_episodes_to_tars(
        db=db,
        cfg=cfg,
        out_dir=ann_stage_dir,
        prefix="annotated_episodes",
        statuses=("verified", "annotated"),
        max_shard_mb=max_shard_mb,
        skip_existing_manifest=True,
        existing_tars_dir=drive_ann_dir,
    )
    synced_tars = _sync_annotated_tars_to_drive(ann_stage_dir, drive_ann_dir)
    backup_res = backup_sqlite_db(cfg.db_path, drive_snap)
    return pack_res, synced_tars, backup_res


def _reset_mismatched_teacher_episodes(db: FlywheelDB, teacher_model: str) -> int:
    """Reset non-raw episodes without passed human reviews whose think teacher != `teacher_model`."""
    now = utc_now_iso()
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT ep.episode_id
            FROM episodes ep
            WHERE ep.status != 'raw'
              AND EXISTS (
                  SELECT 1 FROM events e
                  WHERE e.episode_id = ep.episode_id
                    AND e.step_mode = 'think'
                    AND (e.teacher_model IS NULL OR e.teacher_model != ?)
              )
              AND NOT EXISTS (
                  SELECT 1 FROM events e2
                  WHERE e2.episode_id = ep.episode_id
                    AND e2.human_review_status = 'pass'
              )
            ORDER BY ep.created_at ASC, ep.episode_id ASC
            """,
            (teacher_model,),
        ).fetchall()
        ep_ids = [str(r["episode_id"]) for r in rows]
        if not ep_ids:
            return 0

        conn.execute("BEGIN IMMEDIATE")
        try:
            for ep_id in ep_ids:
                conn.execute(
                    """
                    UPDATE events
                    SET thought_text = NULL,
                        expected_outcome = NULL,
                        observed_outcome = NULL,
                        confidence = NULL,
                        verify_status = 'pending',
                        verify_reasons_json = '[]',
                        teacher_model = NULL,
                        annotated_at = NULL
                    WHERE episode_id = ?
                    """,
                    (ep_id,),
                )
                conn.execute(
                    """
                    UPDATE episodes
                    SET status = 'raw',
                        think_count = 0,
                        quality_score = NULL,
                        updated_at = ?
                    WHERE episode_id = ?
                    """,
                    (now, ep_id),
                )
                conn.execute(
                    """
                    INSERT INTO jobs (
                        kind, ref_id, payload_json, status, attempts,
                        worker_id, lease_until, last_error, created_at, updated_at
                    ) VALUES ('annotate_episode', ?, ?, 'pending', 0, NULL, NULL, NULL, ?, ?)
                    ON CONFLICT(kind, ref_id) DO UPDATE SET
                        status = 'pending',
                        attempts = 0,
                        worker_id = NULL,
                        lease_until = NULL,
                        last_error = NULL,
                        updated_at = excluded.updated_at
                    """,
                    (ep_id, json.dumps({"episode_id": ep_id}), now, now),
                )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return len(ep_ids)


def _count_pending_annotate_jobs(db: FlywheelDB) -> int:
    with db.connect() as conn:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE kind = 'annotate_episode' AND status = 'pending'"
            ).fetchone()[0]
        )


def run_local_vlm_annotation(args: argparse.Namespace) -> dict[str, Any]:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    drive_root = Path(args.drive_root)
    work_root = Path(args.work_root)
    flywheel_root = work_root / "flywheel_data"

    cfg = resolve_config(flywheel_root)
    cfg.ensure_dirs()
    db = FlywheelDB(cfg.db_path)

    explicit_dirs = [Path(p.strip()) for p in args.tar_dirs.split(",") if p.strip()] if args.tar_dirs else None
    tar_files = discover_drive_tars(drive_root, explicit_dirs)
    unpack_res: dict[str, Any] = {"tars_processed": 0, "episodes_restored": 0}
    if tar_files:
        unpack_res = unpack_episode_tars(
            tar_paths=tar_files,
            db=db,
            cfg=cfg,
            overwrite_existing=True,
        )

    reannotated_reset = 0
    if args.reannotate_teacher_mismatch:
        reannotated_reset = _reset_mismatched_teacher_episodes(db, args.teacher_model)

    ann_subdir = (
        args.annotated_subdir
        if args.annotated_subdir is not None
        else ("annotated/qwen4" if args.reannotate_teacher_mismatch else "annotated")
    )
    ann_parts = [p for p in ann_subdir.replace("\\", "/").split("/") if p and p not in (".", "..")]
    drive_ann_dir = (
        drive_root.joinpath("bundles", *ann_parts)
        if ann_parts
        else (drive_root / "bundles" / "annotated")
    )
    stage_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", "/".join(ann_parts) or "annotated").strip("_") or "annotated"
    ann_stage_dir = cfg.staging_dir / f"annotated_tars_{stage_slug}"

    pending_jobs = _count_pending_annotate_jobs(db)

    if pending_jobs == 0:
        return {
            "dry_run": bool(args.dry_run),
            "backend": args.backend,
            "teacher_model": args.teacher_model,
            "reasoning_effort": args.reasoning_effort,
            "reannotated_reset": reannotated_reset,
            "drive_annotated_dir": str(drive_ann_dir),
            "cleaned_teacher_model": False,
            "skipped": True,
            "reason": "no pending annotate_episode jobs",
            "unpack": unpack_res,
            "db_stats": db.get_stats(),
        }

    teacher: TeacherClient | None = None
    vllm_proc: subprocess.Popen[str] | None = None
    model_dir = (
        Path(args.local_model_dir)
        if args.local_model_dir
        else Path("/content/hf_models") / _model_slug(args.teacher_model)
    )
    drive_snap = drive_root / "db" / "annotated_flywheel_snapshot.db"

    sync_every = max(0, int(args.sync_every))
    max_minutes_raw = getattr(args, "max_minutes", None)
    max_minutes = float(max_minutes_raw) if max_minutes_raw is not None else None
    stopped_by_time_budget = False
    annotate_totals: dict[str, int] = {
        "jobs_processed": 0,
        "jobs_failed": 0,
        "events_passed": 0,
        "events_warned": 0,
        "events_rejected": 0,
        "batches": 0,
    }
    all_synced_tars: list[str] = []
    last_pack: dict[str, Any] = {}
    last_backup: dict[str, Any] = {}
    cleaned_teacher_model = False
    annotation_completed = False
    consecutive_zero_progress = 0

    try:
        if args.dry_run:
            teacher = DryRunTeacherClient()
        else:
            model_dir = _prepare_base_model(
                base_model=args.teacher_model,
                local_base_dir=model_dir,
                drive_root=drive_root,
                cache_to_drive=args.cache_base_to_drive,
                dry_run=False,
            )
            if args.backend == "vllm":
                vllm_python = args.vllm_python or sys.executable
                extra_args = shlex.split(args.vllm_extra_args) if args.vllm_extra_args else []
                vllm_cmd = build_vllm_server_cmd(
                    vllm_python=vllm_python,
                    model_dir=model_dir,
                    teacher_model=args.teacher_model,
                    port=args.vllm_port,
                    max_model_len=args.vllm_max_model_len,
                    gpu_memory_utilization=args.vllm_gpu_memory_utilization,
                    kv_cache_dtype=args.vllm_kv_cache_dtype,
                    reasoning_parser=args.vllm_reasoning_parser,
                    reasoning_effort=args.reasoning_effort,
                    extra_args=extra_args,
                )
                vllm_proc = subprocess.Popen(vllm_cmd, text=True)
                _wait_for_vllm(args.vllm_port, vllm_proc, timeout_s=args.vllm_startup_timeout)
                teacher = OpenAICompatTeacherClient(
                    provider_name="custom-openai",
                    base_url=f"http://127.0.0.1:{args.vllm_port}/v1/chat/completions",
                    model_name=args.teacher_model,
                    api_key=None,
                    timeout_seconds=180.0,
                    use_json_mode=False,
                    disable_thinking=False,
                    chat_template_kwargs=build_teacher_chat_template_kwargs(
                        args.teacher_model, args.reasoning_effort
                    ),
                    default_max_tokens=384 if args.reasoning_effort == "off" else 1536,
                )
            else:
                teacher = LocalTransformersTeacherClient(
                    model_dir=model_dir,
                    model_name=args.teacher_model,
                    load_in_4bit=args.load_in_4bit,
                    reasoning_effort=args.reasoning_effort,
                )

        loop_start = time.monotonic()
        while True:
            remaining_overall = (
                None if args.limit is None else max(0, int(args.limit) - annotate_totals["jobs_processed"])
            )
            if remaining_overall is not None and remaining_overall == 0:
                break
            if sync_every > 0:
                batch_limit = sync_every if remaining_overall is None else min(sync_every, remaining_overall)
            else:
                batch_limit = remaining_overall

            batch_res = run_annotation_worker(
                cfg=cfg,
                db=db,
                teacher=teacher,
                once=True,
                limit=batch_limit,
                ignore_idle_guard=True,
            )
            annotate_totals["batches"] += 1
            for key in ("jobs_processed", "jobs_failed", "events_passed", "events_warned", "events_rejected"):
                annotate_totals[key] += int(batch_res.get(key, 0))

            batch_processed = int(batch_res.get("jobs_processed", 0))
            batch_failed = int(batch_res.get("jobs_failed", 0))
            if batch_processed > 0:
                consecutive_zero_progress = 0
                last_pack, synced_tars, last_backup = _sync_annotation_checkpoint(
                    db=db,
                    cfg=cfg,
                    ann_stage_dir=ann_stage_dir,
                    drive_ann_dir=drive_ann_dir,
                    drive_snap=drive_snap,
                    max_shard_mb=args.max_shard_mb,
                )
                all_synced_tars.extend(synced_tars)
                print(
                    json.dumps(
                        {
                            "batch": annotate_totals["batches"],
                            "batch_annotate": batch_res,
                            "total_jobs_processed": annotate_totals["jobs_processed"],
                            "synced_tars": synced_tars,
                        },
                        ensure_ascii=False,
                    ),
                    file=sys.stderr,
                    flush=True,
                )
            elif batch_failed > 0:
                consecutive_zero_progress += 1
                last_backup = backup_sqlite_db(cfg.db_path, drive_snap)
                print(
                    json.dumps(
                        {
                            "batch": annotate_totals["batches"],
                            "batch_annotate": batch_res,
                            "total_jobs_processed": annotate_totals["jobs_processed"],
                            "synced_tars": [],
                        },
                        ensure_ascii=False,
                    ),
                    file=sys.stderr,
                    flush=True,
                )
            elif annotate_totals["batches"] == 1:
                last_pack, synced_tars, last_backup = _sync_annotation_checkpoint(
                    db=db,
                    cfg=cfg,
                    ann_stage_dir=ann_stage_dir,
                    drive_ann_dir=drive_ann_dir,
                    drive_snap=drive_snap,
                    max_shard_mb=args.max_shard_mb,
                )
                all_synced_tars.extend(synced_tars)

            remaining_pending = _count_pending_annotate_jobs(db)
            if consecutive_zero_progress >= 3 and remaining_pending > 0:
                raise RuntimeError(
                    f"Annotation stalled with {remaining_pending} pending jobs after "
                    f"{consecutive_zero_progress} zero-progress batches"
                )
            if max_minutes is not None and max_minutes > 0 and (time.monotonic() - loop_start) >= max_minutes * 60.0:
                stopped_by_time_budget = True
                break
            if sync_every == 0 or remaining_pending == 0 or (batch_processed == 0 and batch_failed == 0):
                break
        annotation_completed = True
    finally:
        close_fn = getattr(teacher, "close", None) if teacher is not None else None
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
        _stop_vllm_server(vllm_proc)
        if (
            args.cleanup_teacher_model
            and annotation_completed
            and not args.dry_run
            and _model_slug(args.teacher_model) != "Qwen3.8-27B"
            and model_dir.is_dir()
        ):
            shutil.rmtree(model_dir, ignore_errors=True)
            cleaned_teacher_model = True

    return {
        "dry_run": bool(args.dry_run),
        "backend": args.backend,
        "teacher_model": args.teacher_model,
        "reasoning_effort": args.reasoning_effort,
        "model_dir": str(model_dir),
        "sync_every": sync_every,
        "max_minutes": max_minutes,
        "stopped_by_time_budget": stopped_by_time_budget,
        "reannotated_reset": reannotated_reset,
        "drive_annotated_dir": str(drive_ann_dir),
        "cleaned_teacher_model": cleaned_teacher_model,
        "pending_before": pending_jobs,
        "unpack": unpack_res,
        "annotate": annotate_totals,
        "pack": last_pack,
        "synced_annotated_tars": all_synced_tars,
        "drive_snapshot": last_backup,
        "db_stats": db.get_stats(),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Option 1: Colab 80GB local open-source VLM offline hindsight annotation -> Drive TAR"
    )
    p.add_argument("--drive-root", default="/content/drive/MyDrive/airi_flywheel_30tb")
    p.add_argument("--work-root", default="/content/train_work")
    p.add_argument("--teacher-model", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument(
        "--local-model-dir",
        default=None,
        help="Local HF model directory override (defaults to /content/hf_models/<model-slug>)",
    )
    p.add_argument("--tar-dirs", default=None, help="Comma-separated TAR dirs/files override")
    p.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--vllm-python", default=None, help="Python executable for isolated vLLM server")
    p.add_argument("--vllm-port", type=int, default=8000)
    p.add_argument("--vllm-max-model-len", type=int, default=16384)
    p.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--vllm-kv-cache-dtype", default="auto")
    p.add_argument("--vllm-reasoning-parser", default="auto")
    p.add_argument("--vllm-startup-timeout", type=float, default=600.0)
    p.add_argument("--vllm-extra-args", default="", help="Extra CLI args forwarded to vllm server")
    p.add_argument(
        "--reasoning-effort",
        choices=["off", "low", "medium", "high", "xhigh"],
        default="off",
    )
    p.add_argument(
        "--annotated-subdir",
        default=None,
        help="Subdir under Drive bundles/ (defaults to annotated/qwen4 when --reannotate-teacher-mismatch else annotated)",
    )
    p.add_argument("--reannotate-teacher-mismatch", action="store_true")
    p.add_argument("--cleanup-teacher-model", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="Max pending episodes to annotate")
    p.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="Optional wall-clock budget in minutes; stops cleanly after finishing the current sync batch",
    )
    p.add_argument(
        "--sync-every",
        type=int,
        default=10,
        help="Sync annotated TAR & DB snapshot to Drive every N episodes (0 = end only)",
    )
    p.add_argument("--max-shard-mb", type=int, default=512)
    p.add_argument("--cache-base-to-drive", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_local_vlm_annotation(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
