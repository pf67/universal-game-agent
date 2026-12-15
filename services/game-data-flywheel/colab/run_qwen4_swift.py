#!/usr/bin/env python3
"""In-process ms-swift launcher shim for single-GPU Qwen4-35B-A3B-FP8 LoRA training.

Solves two verified single-GPU constraints in upstream ms-swift / transformers:
1. Single-GPU PLE offload: ms-swift only invokes `_pin_qwen4_exp_ple_ngram_on_host`
   and `_patch_qwen4_exp_qsa_indexer_no_grad` under FSDP2 (`ACCELERATE_USE_FSDP=true`).
   On single GPU we load `ple.ple_embedding.ngram_embedding` directly onto `"cpu"` via
   `device_map`, remove Accelerate placement hooks, wrap it in `_HostEmbeddingProxy`,
   and remove `hf_device_map` so HF Trainer / PEFT keep it pinned on host RAM (~18 GiB).
2. A100 (`sm_80`, compute capability < 8.9) FP8 safeguard: transformers'
   `FineGrainedFP8HfQuantizer.validate_environment()` flips `dequantize=True`, which
   expands ~30 GiB FP8 experts to ~60 GiB BF16 and OOMs an 80 GB card. On `< (8, 9)`
   only, we keep `dequantize=False`, force `eager` experts, and compute forward linear
   products via on-the-fly W8A16 dequantization (matching FP8LinearFunction.backward).
   On H100 (`sm_90`, compute capability >= 8.9), native FP8 Tensor Cores run untouched.
"""

from __future__ import annotations

import functools
import inspect
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterator, Sequence


def should_enable_w8a16_fp8_shim(
    compute_capability: tuple[int, int] | None,
    *,
    allow_native_sm120: bool | None = None,
) -> bool:
    """Return True when PyTorch/Triton FP8 MoE execution should use our verified W8A16 shim.

    Enabled for CUDA < SM 8.9 (e.g. A100 `sm_80`) and Blackwell workstation GPUs (`sm_120+`,
    e.g. RTX PRO 6000 Blackwell on Colab G4).
    """
    if compute_capability is None:
        return False
    major, minor = int(compute_capability[0]), int(compute_capability[1])
    if (major, minor) < (8, 9):
        return True
    # NOTICE: On Colab G4 (`sm_120`, Triton 3.8.0), letting transformers fetch unguarded
    # `kernels-community/finegrained-fp8` (`grouped_mm`) corrupted Qwen4 Step-1 forward pass
    # (`loss=14.80 > ln(vocab)=12.42`, `token_acc=0.008547`, `grad_norm=13.92`). Keep W8A16
    # active on `sm_120+` unless explicitly opted out via AIRI_QWEN4_ALLOW_NATIVE_FP8_SM120=1.
    if major >= 12:
        allow_native = (
            os.environ.get("AIRI_QWEN4_ALLOW_NATIVE_FP8_SM120", "").strip().lower() in ("1", "true", "yes")
            if allow_native_sm120 is None
            else bool(allow_native_sm120)
        )
        return not allow_native
    return False


def should_disable_deepgemm(compute_capability: tuple[int, int] | None) -> bool:
    """Return True when DeepGEMM lacks kernel support (< SM 8.9 or Blackwell workstation SM 120+)."""
    if compute_capability is None:
        return False
    major, minor = int(compute_capability[0]), int(compute_capability[1])
    return (major, minor) < (8, 9) or major >= 12


def _is_triton_available() -> bool:
    """Return True when Triton is importable in the active Python runtime."""
    try:
        import triton  # type: ignore[import-untyped]  # noqa: F401

        return True
    except ImportError:
        return False


def resolve_experts_implementation(
    w8a16_active: bool,
    override: str | None = None,
    *,
    triton_available: bool | None = None,
) -> str | None:
    """Select `grouped_mm` (verified W8A16 on A100/G4 or native FP8 on H100) with `eager` fallback."""
    raw = override if override is not None else os.environ.get("AIRI_QWEN4_EXPERTS_IMPL")
    if raw is not None:
        cleaned = str(raw).strip()
        if cleaned.lower() == "none":
            return None
        if cleaned:
            return cleaned
    if not w8a16_active:
        return "grouped_mm"
    triton_ok = _is_triton_available() if triton_available is None else bool(triton_available)
    use_triton = triton_ok and not _TRITON_W8A16_GROUPED_DISABLED
    return "grouped_mm" if use_triton else "eager"


def _disable_deepgemm_experts() -> None:
    """Disable Hugging Face DeepGEMM MoE dispatch so Triton `fp8_grouped_matmul` is used."""
    try:
        import transformers.integrations.finegrained_fp8 as fp8_int  # type: ignore[import-untyped]
    except ImportError:
        return
    if hasattr(fp8_int, "FP8Experts"):
        fp8_int.FP8Experts._deepgemm_disabled = True


def _dequantize_fp8_tensor(weight: Any, weight_scale_inv: Any, block_size: Any, dtype: Any) -> Any:
    try:
        import transformers.integrations.finegrained_fp8 as fp8_int  # type: ignore[import-untyped]

        dequant_fn = getattr(fp8_int, "_dequantize_fp8_weight", None)
    except ImportError:
        dequant_fn = None

    if callable(dequant_fn):
        return dequant_fn(weight, weight_scale_inv, block_size, dtype)

    scale = weight_scale_inv.to(dtype)
    dequant_weight = weight.to(dtype)
    if block_size is None:
        return dequant_weight * scale
    rows, cols = dequant_weight.shape[-2:]
    scale = scale.repeat_interleave(block_size[0], dim=-2)[..., :rows, :]
    scale = scale.repeat_interleave(block_size[1], dim=-1)[..., :cols]
    return dequant_weight * scale


def w8a16_fp8_linear(
    input: Any,
    weight: Any,
    weight_scale_inv: Any,
    block_size: Any,
    bias: Any = None,
    activation_scale: Any = None,
    allow_deepgemm: bool = False,
) -> Any:
    """W8A16 FP8 linear forward via on-the-fly block dequantization for pre-SM89 GPUs."""
    del activation_scale, allow_deepgemm
    import torch.nn.functional as F  # type: ignore[import-untyped]

    dequant_weight = _dequantize_fp8_tensor(weight, weight_scale_inv, block_size, input.dtype)
    return F.linear(input, dequant_weight, bias)


_TRITON_W8A16_GROUPED_DISABLED: bool = False


def _can_use_triton_w8a16_grouped(x: Any, weight: Any, weight_scale_inv: Any, block_size: Any) -> bool:
    import torch  # type: ignore[import-untyped]

    if _TRITON_W8A16_GROUPED_DISABLED:
        return False

    if not getattr(x, "is_cuda", False) or getattr(weight, "dtype", None) != getattr(torch, "float8_e4m3fn", None):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16):
        return False
    if getattr(weight, "ndim", 0) != 3 or getattr(weight_scale_inv, "ndim", 0) != 3:
        return False
    if block_size is None or len(block_size) != 2:
        return False
    b0, b1 = int(block_size[0]), int(block_size[1])
    if b0 < 64 or b1 < 64 or b0 % 64 != 0 or b1 % 64 != 0:
        return False
    return _is_triton_available()


_TRITON_W8A16_GROUPED_KERNEL: Any = None


def _get_triton_w8a16_grouped_kernel() -> Any:
    global _TRITON_W8A16_GROUPED_KERNEL
    if _TRITON_W8A16_GROUPED_KERNEL is not None:
        return _TRITON_W8A16_GROUPED_KERNEL

    import triton  # type: ignore[import-untyped]
    import triton.language as tl  # type: ignore[import-untyped]

    @triton.jit
    def _w8a16_grouped_mm_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        out_ptr,
        offsets_ptr,
        tile_offsets_ptr,
        E: tl.constexpr,
        NEXT_POW2_E: tl.constexpr,
        IN_DIM,
        OUT_DIM,
        stride_xm,
        stride_xk,
        stride_we,
        stride_w_in,
        stride_w_out,
        stride_se,
        stride_s_in,
        stride_s_out,
        stride_om,
        stride_on,
        BLOCK_SCALE_IN: tl.constexpr,
        BLOCK_SCALE_OUT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_e = tl.arange(0, NEXT_POW2_E)
        t_offs = tl.load(tile_offsets_ptr + offs_e, mask=offs_e < E, other=2147483647)
        e = tl.sum((t_offs <= pid_m).to(tl.int32))
        if e >= E:
            return

        prev_e = tl.maximum(e - 1, 0)
        tile_start = tl.where(e > 0, tl.load(tile_offsets_ptr + prev_e), 0)
        row_start = tl.where(e > 0, tl.load(offsets_ptr + prev_e), 0)
        row_end = tl.load(offsets_ptr + e)
        row_base = row_start + (pid_m - tile_start) * BLOCK_M
        if row_base >= row_end:
            return

        offs_m = row_base + tl.arange(0, BLOCK_M)
        n_start = pid_n * BLOCK_N
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_m = offs_m < row_end
        mask_n = offs_n < OUT_DIM

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        w_base = w_ptr + e * stride_we
        s_base = s_ptr + e * stride_se + (n_start // BLOCK_SCALE_OUT) * stride_s_out

        for k_start in range(0, IN_DIM, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < IN_DIM
            a = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w_u8 = tl.load(
                w_base + offs_k[:, None] * stride_w_in + offs_n[None, :] * stride_w_out,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0,
            )
            # Decode IEEE-like E4M3FN byte to FP32 before casting to activation dtype (avoids sm_80 bf16 FP8 cast assert).
            u = w_u8.to(tl.int32)
            sign = (u & 0x80) << 24
            exp = (u >> 3) & 0x0F
            mant = u & 0x07
            normal_f32 = (sign | ((exp + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True)
            sub_f32 = tl.where((u & 0x80) != 0, -1.0, 1.0) * (mant.to(tl.float32) * (1.0 / 512.0))
            w_f32 = tl.where(exp == 0, sub_f32, normal_f32)
            w_cast = w_f32.to(a.dtype)
            s = tl.load(s_base + (k_start // BLOCK_SCALE_IN) * stride_s_in).to(tl.float32)
            acc += tl.dot(a, w_cast) * s

        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    _TRITON_W8A16_GROUPED_KERNEL = _w8a16_grouped_mm_kernel
    return _TRITON_W8A16_GROUPED_KERNEL


def _w8a16_grouped_matmul_fallback(
    input: Any,
    weight: Any,
    weight_scale_inv: Any,
    offsets: Any,
    block_size: Any,
    transpose_b: bool,
) -> Any:
    import torch  # type: ignore[import-untyped]
    import torch.nn.functional as F  # type: ignore[import-untyped]

    out_dim = int(weight.size(1) if transpose_b else weight.size(2))
    output = torch.zeros(input.size(0), out_dim, device=input.device, dtype=input.dtype)
    start = 0
    for i, end in enumerate(offsets.tolist()):
        if start == end:
            continue
        w_e = _dequantize_fp8_tensor(weight[i], weight_scale_inv[i], block_size, input.dtype)
        x_slice = input[start:end]
        output[start:end] = F.linear(x_slice, w_e) if transpose_b else torch.mm(x_slice, w_e)
        start = end
    return output


def w8a16_grouped_matmul(
    input: Any,
    weight: Any,
    weight_scale_inv: Any,
    offsets: Any,
    tokens_per_expert: Any = None,
    block_size: Any = None,
    *,
    transpose_b: bool = True,
) -> Any:
    """Grouped FP8 W8A16 GEMM for A100 (`sm_80`) using fused Triton block dequantization."""
    del tokens_per_expert
    import torch  # type: ignore[import-untyped]

    out_dim = int(weight.size(1) if transpose_b else weight.size(2))
    in_dim = int(weight.size(2) if transpose_b else weight.size(1))
    total_tokens = int(input.size(0))
    if total_tokens == 0:
        return input.new_zeros((0, out_dim))

    if not _can_use_triton_w8a16_grouped(input, weight, weight_scale_inv, block_size):
        return _w8a16_grouped_matmul_fallback(input, weight, weight_scale_inv, offsets, block_size, transpose_b)

    import triton  # type: ignore[import-untyped]

    x = input.contiguous()
    offsets_i32 = offsets.to(torch.int32).contiguous()
    scale = weight_scale_inv.contiguous()
    w_u8 = weight.view(torch.uint8)
    num_experts = int(weight.size(0))

    prev = torch.empty_like(offsets_i32)
    prev[0] = 0
    if num_experts > 1:
        prev[1:] = offsets_i32[:-1]
    counts = (offsets_i32 - prev).clamp_min(0)
    block_m = 64
    block_n = 64
    block_k = 64
    tile_offsets = torch.cumsum((counts + (block_m - 1)) // block_m, dim=0, dtype=torch.int32)
    max_m_tiles = (total_tokens + block_m - 1) // block_m + num_experts
    out = torch.zeros((total_tokens, out_dim), device=x.device, dtype=x.dtype)

    if transpose_b:
        stride_w_in, stride_w_out = w_u8.stride(2), w_u8.stride(1)
        stride_s_in, stride_s_out = scale.stride(2), scale.stride(1)
        block_scale_in, block_scale_out = int(block_size[1]), int(block_size[0])
    else:
        stride_w_in, stride_w_out = w_u8.stride(1), w_u8.stride(2)
        stride_s_in, stride_s_out = scale.stride(1), scale.stride(2)
        block_scale_in, block_scale_out = int(block_size[0]), int(block_size[1])

    grid = (max_m_tiles, triton.cdiv(out_dim, block_n))
    kernel = _get_triton_w8a16_grouped_kernel()
    kernel[grid](
        x,
        w_u8,
        scale,
        out,
        offsets_i32,
        tile_offsets,
        E=num_experts,
        NEXT_POW2_E=triton.next_power_of_2(num_experts),
        IN_DIM=in_dim,
        OUT_DIM=out_dim,
        stride_xm=x.stride(0),
        stride_xk=x.stride(1),
        stride_we=w_u8.stride(0),
        stride_w_in=stride_w_in,
        stride_w_out=stride_w_out,
        stride_se=scale.stride(0),
        stride_s_in=stride_s_in,
        stride_s_out=stride_s_out,
        stride_om=out.stride(0),
        stride_on=out.stride(1),
        BLOCK_SCALE_IN=block_scale_in,
        BLOCK_SCALE_OUT=block_scale_out,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=3,
    )
    return out


try:
    import torch as _torch_autograd  # type: ignore[import-untyped]

    _AutogradFunctionBase: Any = _torch_autograd.autograd.Function
except ImportError:
    _AutogradFunctionBase = object


class W8A16GroupedMatmulFunction(_AutogradFunctionBase):
    """Autograd wrapper for Triton W8A16 grouped MoE projections on SM 8.0 GPUs."""

    @staticmethod
    def forward(ctx: Any, input: Any, weight: Any, weight_scale_inv: Any, offsets: Any, tokens_per_expert: Any, block_size: Any) -> Any:
        ctx.save_for_backward(weight, weight_scale_inv, offsets)
        ctx.block_size = block_size
        return w8a16_grouped_matmul(
            input,
            weight,
            weight_scale_inv,
            offsets,
            tokens_per_expert,
            block_size,
            transpose_b=True,
        )

    @staticmethod
    def backward(ctx: Any, grad_output: Any) -> tuple[Any, None, None, None, None, None]:
        weight, weight_scale_inv, offsets = ctx.saved_tensors
        grad_input = w8a16_grouped_matmul(
            grad_output,
            weight,
            weight_scale_inv,
            offsets,
            None,
            ctx.block_size,
            transpose_b=False,
        )
        return grad_input, None, None, None, None, None


def verify_w8a16_grouped_kernel_numerics(
    device: Any = "cuda",
    *,
    max_abs_tol: float = 0.20,
    min_cosine: float = 0.995,
) -> bool:
    """Self-test Triton W8A16 grouped matmul against pure-PyTorch dequantize fallback.

    Disables `_TRITON_W8A16_GROUPED_DISABLED` automatically if numerics diverge on the active GPU.
    """
    global _TRITON_W8A16_GROUPED_DISABLED
    import torch  # type: ignore[import-untyped]
    import torch.nn.functional as F  # type: ignore[import-untyped]

    _TRITON_W8A16_GROUPED_DISABLED = False
    try:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(0)
        num_experts, out_dim, in_dim = 4, 128, 256
        total_tokens = 16
        block_size = (128, 128)
        w_f32 = (torch.randn((num_experts, out_dim, in_dim), generator=gen, dtype=torch.float32) * 0.5).to(device)
        w_fp8 = w_f32.to(torch.float8_e4m3fn)
        scale = (torch.rand((num_experts, 1, 2), generator=gen, dtype=torch.float32) * 0.4 + 0.1).to(device)
        offsets = torch.tensor([4, 9, 12, 16], device=device, dtype=torch.int32)

        x_fwd = torch.randn((total_tokens, in_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        ref_fwd = _w8a16_grouped_matmul_fallback(x_fwd, w_fp8, scale, offsets, block_size, True)
        got_fwd = w8a16_grouped_matmul(x_fwd, w_fp8, scale, offsets, block_size=block_size, transpose_b=True)

        x_bwd = torch.randn((total_tokens, out_dim), generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        ref_bwd = _w8a16_grouped_matmul_fallback(x_bwd, w_fp8, scale, offsets, block_size, False)
        got_bwd = w8a16_grouped_matmul(x_bwd, w_fp8, scale, offsets, block_size=block_size, transpose_b=False)

        for tag, got, ref in (("fwd", got_fwd, ref_fwd), ("bwd", got_bwd, ref_bwd)):
            if not bool(torch.isfinite(got).all()):
                raise RuntimeError(f"Non-finite output in W8A16 {tag}")
            max_err = float((got.float() - ref.float()).abs().max().item())
            cos = float(F.cosine_similarity(got.float().reshape(-1), ref.float().reshape(-1), dim=0).item())
            if max_err > max_abs_tol or cos < min_cosine:
                raise RuntimeError(f"W8A16 {tag} divergence: max_err={max_err:.4f}, cos={cos:.6f}")
        return True
    except Exception as exc:  # noqa: BLE001
        _TRITON_W8A16_GROUPED_DISABLED = True
        print(
            f"[qwen4-shim] WARNING: Triton W8A16 grouped self-test failed ({exc}); "
            "falling back to pure-PyTorch eager FP8 dequantize.",
            flush=True,
        )
        return False


def build_ple_cpu_device_map(config: Any, cuda_device: int = 0) -> dict[str, Any]:
    """Map Qwen4 PLE n-gram embedding table(s) to CPU while placing the trunk on GPU."""
    text_config = getattr(config, "text_config", config)
    ple_layer_ids = getattr(text_config, "ple_layer_ids", None) or ()
    if not ple_layer_ids:
        return {}
    has_outer_model = hasattr(config, "text_config")
    layer_prefix = "model.language_model.layers" if has_outer_model else "model.layers"
    device_map: dict[str, Any] = {"": int(cuda_device)}
    for lid in ple_layer_ids:
        idx = int(lid) - 1
        if idx < 0:
            raise ValueError(f"Expected 1-based ple_layer_ids entry >= 1, got {lid!r}")
        device_map[f"{layer_prefix}.{idx}.ple.ple_embedding.ngram_embedding"] = "cpu"
    return device_map


def _iter_ple_ngram_modules(model: Any) -> Iterator[tuple[Any, Any]]:
    """Yield `(ple_module, ngram_embedding_module)` pairs across Qwen4 layer containers."""
    import torch.nn as nn  # type: ignore[import-untyped]

    inner = getattr(model, "model", model)
    language_model = getattr(inner, "language_model", inner)
    layers = getattr(language_model, "layers", None)
    if layers is None:
        return
    for layer in layers:
        ple = getattr(layer, "ple", None)
        if ple is None:
            continue
        ple_emb = getattr(ple, "ple_embedding", None)
        ngram_mod = getattr(ple_emb, "ngram_embedding", None)
        if isinstance(ngram_mod, nn.Embedding):
            yield ple, ngram_mod


def _make_host_embedding_proxy(host_embedding: Any) -> Any:
    """Wrap a host-resident (possibly FP8-scaled) embedding outside `nn.Module` parameter registration."""
    import torch  # type: ignore[import-untyped]
    import torch.nn as nn  # type: ignore[import-untyped]

    class _ScaledHostEmbeddingProxy(nn.Module):
        """Async pinned-memory host embedding lookup that preserves FP8Embedding `weight_scale`."""

        def __init__(self, host_emb: Any) -> None:
            super().__init__()
            object.__setattr__(self, "_host_embedding", host_emb)
            object.__setattr__(self, "_staging", None)

        @property
        def weight(self) -> Any:
            return self._host_embedding.weight

        @property
        def weight_scale(self) -> Any:
            return getattr(self._host_embedding, "weight_scale", None)

        def _staging_buffer(self, n: int, use_event: bool) -> tuple[Any, Any]:
            table = self._host_embedding.weight
            buffer, event = self._staging or (None, None)
            if buffer is None or buffer.shape[0] < n:
                if event is not None:
                    event.synchronize()
                pin_ok = bool(torch.cuda.is_available())
                buffer = torch.empty(n, table.shape[-1], dtype=table.dtype, pin_memory=pin_ok)
                event = torch.cuda.Event() if (use_event and pin_ok and buffer.is_pinned()) else None
                object.__setattr__(self, "_staging", (buffer, event))
            return buffer[:n], event

        def forward(self, input_ids: Any) -> Any:
            host = self._host_embedding
            table = host.weight
            if table.device.type != "cpu":
                return host(input_ids.to(table.device)).to(input_ids.device)
            ids = input_ids.detach().to("cpu", copy=False)
            buffer, event = self._staging_buffer(ids.numel(), use_event=(input_ids.device.type == "cuda"))
            if event is not None:
                event.synchronize()
            torch.index_select(table, 0, ids.reshape(-1).long(), out=buffer)
            rows = buffer.to(input_ids.device, non_blocking=(event is not None))
            if event is not None:
                event.record()
            out = rows.view(*input_ids.shape, table.shape[-1])
            scale = getattr(host, "weight_scale", None)
            if scale is not None:
                scale_dev = scale.to(device=out.device, non_blocking=(event is not None))
                out = out.to(scale_dev.dtype) * scale_dev
            return out

        def _save_to_state_dict(self, destination: Any, prefix: str, keep_vars: bool) -> None:
            super()._save_to_state_dict(destination, prefix, keep_vars)
            weight = self._host_embedding.weight
            destination[prefix + "weight"] = weight if keep_vars else weight.detach()
            scale = getattr(self._host_embedding, "weight_scale", None)
            if scale is not None:
                destination[prefix + "weight_scale"] = scale if keep_vars else scale.detach()

        def _load_from_state_dict(
            self,
            state_dict: Any,
            prefix: str,
            local_metadata: Any,
            strict: Any,
            missing_keys: Any,
            unexpected_keys: Any,
            error_msgs: Any,
        ) -> None:
            key = prefix + "weight"
            if key in state_dict:
                self._host_embedding.weight.copy_(state_dict.pop(key))
            scale_key = prefix + "weight_scale"
            scale = getattr(self._host_embedding, "weight_scale", None)
            if scale_key in state_dict and scale is not None:
                scale.copy_(state_dict.pop(scale_key))
            super()._load_from_state_dict(
                state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
            )

    return _ScaledHostEmbeddingProxy(host_embedding)


def _has_ple_input_ids_param(forward_fn: Any) -> bool:
    for follow_wrapped in (False, True):
        try:
            if "ple_input_ids" in inspect.signature(forward_fn, follow_wrapped=follow_wrapped).parameters:
                return True
        except (TypeError, ValueError):
            continue
    return False


def reapply_qwen4_ple_input_ids_patch(model: Any, patch_fn: Any = None) -> bool:
    """Restore ms-swift's `ple_input_ids` forward patch after Accelerate hooks are removed."""
    core = getattr(model, "model", None)
    if core is None:
        return False

    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", config)
    if not getattr(text_config, "ple_layer_ids", None):
        return False

    if _has_ple_input_ids_param(core.forward):
        return True

    for attr in ("_swift_ple_input_ids_patched", "_swift_ple_forward"):
        if hasattr(core, attr):
            try:
                delattr(core, attr)
            except Exception:
                pass

    language_model = getattr(core, "language_model", None)
    if language_model is not None and hasattr(language_model, "_swift_reverse_embedding"):
        language_model.reverse_embedding = language_model._swift_reverse_embedding
        try:
            delattr(language_model, "_swift_reverse_embedding")
        except Exception:
            pass

    if patch_fn is None:
        try:
            import swift.model.models.qwen as swift_qwen  # type: ignore[import-untyped]

            patch_fn = getattr(swift_qwen, "_patch_qwen4_exp_ple_input_ids", None)
        except Exception:
            patch_fn = None

    if callable(patch_fn):
        patch_fn(model)

    if not _has_ple_input_ids_param(core.forward):
        raise RuntimeError(
            "Failed to restore `ple_input_ids` forwarding on `model.model.forward`; "
            "Qwen4 multimodal training would fall back to full-vocab `reverse_embedding` and OOM."
        )
    return True


def pin_ple_ngram_on_host_single_gpu(model: Any, ple_patch_fn: Any = None) -> int:
    """Keep Qwen4 PLE n-gram table(s) pinned on CPU RAM on single-GPU setups."""
    if getattr(model, "_airi_ple_pinned", False):
        return 0

    try:
        from accelerate.hooks import remove_hook_from_module  # type: ignore[import-untyped]

        remove_hook_from_module(model, recurse=True)
    except Exception:
        pass

    pinned = 0
    for ple, ngram_mod in list(_iter_ple_ngram_modules(model)):
        ngram_mod.to("cpu")
        for param in ngram_mod.parameters():
            param.requires_grad_(False)
        for buf in ngram_mod.buffers():
            if getattr(buf, "device", None) is not None and buf.device.type != "cpu":
                buf.data = buf.data.to("cpu")
        ple.ple_embedding.ngram_embedding = _make_host_embedding_proxy(ngram_mod)
        pinned += 1

    for container in (model, getattr(model, "model", None)):
        if container is not None and hasattr(container, "hf_device_map"):
            try:
                delattr(container, "hf_device_map")
            except Exception:
                setattr(container, "hf_device_map", None)

    reapply_qwen4_ple_input_ids_patch(model, patch_fn=ple_patch_fn)
    setattr(model, "_airi_ple_pinned", True)
    return pinned


def install_a100_fp8_shim(force: bool = False) -> bool:
    """Enable W8A16 FP8 linear fallback on CUDA < SM 8.9 without global dequantization."""
    import torch  # type: ignore[import-untyped]

    cc: tuple[int, int] | None = None
    if torch.cuda.is_available():
        raw_cc = torch.cuda.get_device_capability()
        cc = (int(raw_cc[0]), int(raw_cc[1]))

    enabled = bool(force or should_enable_w8a16_fp8_shim(cc))
    if not enabled:
        if should_disable_deepgemm(cc):
            _disable_deepgemm_experts()
            print(
                f"[qwen4-shim] GPU compute_capability={cc} >= (8, 9): keeping native Triton FP8 Tensor Cores "
                "(DeepGEMM disabled for sm_120+).",
                flush=True,
            )
        else:
            print(
                f"[qwen4-shim] GPU compute_capability={cc} >= (8, 9): keeping native FP8 Tensor Cores.",
                flush=True,
            )
        return False

    import transformers.integrations.finegrained_fp8 as fp8_int  # type: ignore[import-untyped]
    from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer  # type: ignore[import-untyped]

    if not getattr(FineGrainedFP8HfQuantizer.validate_environment, "_airi_w8a16_patched", False):
        orig_validate = FineGrainedFP8HfQuantizer.validate_environment

        @functools.wraps(orig_validate)
        def _validate_keep_prequantized(self: Any, *args: Any, **kwargs: Any) -> Any:
            orig_dequant = bool(getattr(self.quantization_config, "dequantize", False))
            res = orig_validate(self, *args, **kwargs)
            if getattr(self, "pre_quantized", False) and not orig_dequant:
                self.quantization_config.dequantize = False
            return res

        _validate_keep_prequantized._airi_w8a16_patched = True  # type: ignore[attr-defined]
        FineGrainedFP8HfQuantizer.validate_environment = _validate_keep_prequantized  # type: ignore[method-assign]

    fp8_int.fp8_linear = w8a16_fp8_linear
    if hasattr(fp8_int, "fp8_grouped_matmul"):
        fp8_int.fp8_grouped_matmul = w8a16_grouped_matmul
    if hasattr(fp8_int, "FP8GroupedMatmulFunction"):
        fp8_int.FP8GroupedMatmulFunction = W8A16GroupedMatmulFunction
    _disable_deepgemm_experts()

    if _is_triton_available() and torch.cuda.is_available():
        ok_triton = verify_w8a16_grouped_kernel_numerics("cuda:0")
        print(
            f"[qwen4-shim] Triton W8A16 grouped self-test "
            f"{'PASSED' if ok_triton else 'FAILED (using PyTorch eager fallback)'}.",
            flush=True,
        )

    grouped_mode = "triton grouped_mm" if (_is_triton_available() and not _TRITON_W8A16_GROUPED_DISABLED) else "eager fallback"
    print(
        f"[qwen4-shim] GPU compute_capability={cc}: enabled W8A16 FP8 Experts shim "
        f"(keeping FP8 weights compressed on GPU, {grouped_mode} forward/backward).",
        flush=True,
    )
    return True


def _extract_cli_arg(args: Sequence[str], flag: str) -> str | None:
    """Return the last explicit CLI value for `--flag value` or `--flag=value`."""
    prefix = f"{flag}="
    found: str | None = None
    i = 0
    while i < len(args):
        tok = str(args[i])
        if tok == flag and i + 1 < len(args):
            found = str(args[i + 1])
            i += 2
            continue
        if tok.startswith(prefix):
            found = tok[len(prefix) :]
        i += 1
    return found


def evaluate_step1_health(
    logs: dict[str, Any],
    *,
    step: int,
    max_loss: float = 4.5,
    min_token_acc: float = 0.35,
) -> tuple[bool, str]:
    """Check initial train step loss / token accuracy to abort corrupted forward kernels early."""
    if step > 10 or "eval_loss" in logs or "loss" not in logs:
        return True, "skip"
    try:
        loss_val = float(logs["loss"])
    except (TypeError, ValueError):
        return False, f"step={step} non-numeric loss={logs['loss']!r}"
    if not math.isfinite(loss_val):
        return False, f"step={step} non-finite loss={loss_val!r}"
    acc_val: float | None = None
    if "token_acc" in logs and logs["token_acc"] is not None:
        try:
            acc_val = float(logs["token_acc"])
        except (TypeError, ValueError):
            acc_val = None
        if acc_val is not None and not math.isfinite(acc_val):
            return False, f"step={step} non-finite token_acc={logs['token_acc']!r}"
    if loss_val > float(max_loss):
        return False, (
            f"step={step} initial loss={loss_val:.4f} > max_init_loss={max_loss:.2f} "
            f"(token_acc={acc_val}); likely FP8/MoE forward corruption."
        )
    if acc_val is not None and acc_val < float(min_token_acc):
        return False, (
            f"step={step} initial token_acc={acc_val:.4f} < min_init_token_acc={min_token_acc:.2f} "
            f"(loss={loss_val:.4f}); likely FP8/MoE forward corruption."
        )
    return True, f"step={step} loss={loss_val:.4f} token_acc={acc_val}"


def evaluate_dpo_step1_health(
    logs: dict[str, Any],
    *,
    step: int,
    max_abs_margin: float = 1.5,
    min_loss: float = 0.45,
    max_loss: float = 1.25,
) -> tuple[bool, str]:
    """Verify initial DPO step has matched policy/ref_model (margin near 0, loss near ln(2)=0.693)."""
    if step > 5 or "eval_loss" in logs or "loss" not in logs:
        return True, "skip"
    try:
        loss_val = float(logs["loss"])
    except (TypeError, ValueError):
        return False, f"dpo step={step} non-numeric loss={logs['loss']!r}"
    if not math.isfinite(loss_val):
        return False, f"dpo step={step} non-finite loss={loss_val!r}"

    margin_val: float | None = None
    if "rewards/margins" in logs and logs["rewards/margins"] is not None:
        try:
            margin_val = float(logs["rewards/margins"])
        except (TypeError, ValueError):
            margin_val = None
        if margin_val is not None and not math.isfinite(margin_val):
            return False, f"dpo step={step} non-finite rewards/margins={logs['rewards/margins']!r}"

    if margin_val is not None and abs(margin_val) > float(max_abs_margin):
        return False, (
            f"dpo step={step} initial |rewards/margins|={abs(margin_val):.4f} > max_init_dpo_abs_margin={max_abs_margin:.2f} "
            f"(loss={loss_val:.4f}); ref_model likely mismatched with Stage-1 SFT policy (merge SFT before DPO!)."
        )
    if loss_val < float(min_loss) or loss_val > float(max_loss):
        return False, (
            f"dpo step={step} initial loss={loss_val:.4f} outside [{min_loss:.2f}, {max_loss:.2f}] "
            f"(margins={margin_val}); likely ref_model mismatch or corrupted forward."
        )
    return True, f"dpo step={step} loss={loss_val:.4f} rewards/margins={margin_val}"


def install_step1_forward_health_gate(
    *,
    max_loss: float | None = None,
    min_token_acc: float | None = None,
    is_dpo: bool = False,
    max_dpo_abs_margin: float | None = None,
    min_dpo_loss: float | None = None,
    max_dpo_loss: float | None = None,
    trainer_cls: Any = None,
) -> bool:
    """Wrap HF `Trainer.log` idempotently so corrupted Step-1 forwards or DPO ref mismatches fail fast."""
    if os.environ.get("AIRI_DISABLE_STEP1_HEALTH_GATE", "").strip().lower() in ("1", "true", "yes"):
        return False
    if trainer_cls is None:
        try:
            from transformers import Trainer  # type: ignore[import-untyped]

            trainer_cls = Trainer
        except ImportError:
            return False
    orig_log = getattr(trainer_cls, "log", None)
    if orig_log is None:
        return False
    if getattr(orig_log, "_airi_step1_gate_patched", False):
        return True

    max_l = float(max_loss if max_loss is not None else os.environ.get("AIRI_MAX_INIT_LOSS", "4.5"))
    min_a = float(min_token_acc if min_token_acc is not None else os.environ.get("AIRI_MIN_INIT_TOKEN_ACC", "0.35"))
    max_m = float(
        max_dpo_abs_margin
        if max_dpo_abs_margin is not None
        else os.environ.get("AIRI_MAX_INIT_DPO_ABS_MARGIN", "1.5")
    )
    min_dl = float(min_dpo_loss if min_dpo_loss is not None else os.environ.get("AIRI_MIN_INIT_DPO_LOSS", "0.45"))
    max_dl = float(max_dpo_loss if max_dpo_loss is not None else os.environ.get("AIRI_MAX_INIT_DPO_LOSS", "1.25"))

    @functools.wraps(orig_log)
    def _gated_log(self: Any, logs: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        res = orig_log(self, logs, *args, **kwargs)
        if not getattr(self, "_airi_step1_health_checked", False) and isinstance(logs, dict):
            step = int(getattr(getattr(self, "state", None), "global_step", 0) or 0)
            if is_dpo:
                ok, msg = evaluate_dpo_step1_health(
                    logs,
                    step=step,
                    max_abs_margin=max_m,
                    min_loss=min_dl,
                    max_loss=max_dl,
                )
            else:
                ok, msg = evaluate_step1_health(logs, step=step, max_loss=max_l, min_token_acc=min_a)
            if msg != "skip":
                if not ok:
                    raise RuntimeError(f"[qwen4-health-gate] ABORT: {msg}")
                setattr(self, "_airi_step1_health_checked", True)
                print(f"[qwen4-health-gate] PASS: {msg}", flush=True)
        return res

    _gated_log._airi_step1_gate_patched = True  # type: ignore[attr-defined]
    trainer_cls.log = _gated_log  # type: ignore[method-assign]
    return True


def _is_single_gpu_non_fsdp() -> bool:
    if os.environ.get("ACCELERATE_USE_FSDP", "").strip().lower() == "true":
        return False
    world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
    return world_size <= 1


def install_single_gpu_ple_loader_patch(
    force_eager_experts: bool = False,
    experts_implementation: str | None = None,
) -> None:
    """Patch ms-swift's Qwen4 loaders so single-GPU runs keep PLE on CPU and QSA indexer no-grad."""
    import torch  # type: ignore[import-untyped]
    import swift.model.models.qwen as swift_qwen  # type: ignore[import-untyped]

    target_experts_impl = (
        experts_implementation if experts_implementation is not None else ("eager" if force_eager_experts else None)
    )
    target_loaders = [
        cls
        for name in ("Qwen4MoeLoader", "Qwen4ExpLoader")
        if (cls := getattr(swift_qwen, name, None)) is not None
    ]
    for loader_cls in target_loaders:
        if getattr(loader_cls.get_model, "_airi_ple_patched", False):
            continue
        orig_get_model = loader_cls.get_model

        @functools.wraps(orig_get_model)
        def _patched_get_model(
            self: Any,
            model_dir: str,
            config: Any,
            processor: Any,
            model_kwargs: dict[str, Any],
        ) -> Any:
            if target_experts_impl:
                text_config = getattr(config, "text_config", config)
                for cfg_obj in (config, text_config):
                    if cfg_obj is not None:
                        setattr(cfg_obj, "_experts_implementation", target_experts_impl)
                print(
                    f"[qwen4-shim] Set config._experts_implementation={target_experts_impl!r}.",
                    flush=True,
                )

            single_gpu = _is_single_gpu_non_fsdp() and torch.cuda.is_available()
            kwargs_to_pass = dict(model_kwargs or {})
            existing_dm = kwargs_to_pass.get("device_map")
            if single_gpu and (existing_dm is None or isinstance(existing_dm, str)):
                ple_map = build_ple_cpu_device_map(config, cuda_device=0)
                if ple_map:
                    kwargs_to_pass["device_map"] = ple_map

            patch_indexer = getattr(swift_qwen, "_patch_qwen4_exp_qsa_indexer_no_grad", None)
            if callable(patch_indexer):
                patch_indexer()

            model = orig_get_model(self, model_dir, config, processor, kwargs_to_pass)

            if single_gpu:
                pinned = pin_ple_ngram_on_host_single_gpu(model)
                if pinned > 0:
                    allocated_gib = torch.cuda.memory_allocated() / float(1 << 30)
                    core = getattr(model, "model", None)
                    ple_fwd_ok = core is not None and _has_ple_input_ids_param(core.forward)
                    print(
                        f"[qwen4-shim] Pinned {pinned} PLE n-gram table(s) to CPU; "
                        f"single-GPU CUDA allocated={allocated_gib:.2f} GiB; "
                        f"ple_input_ids_forwarded={ple_fwd_ok}.",
                        flush=True,
                    )
            return model

        _patched_get_model._airi_ple_patched = True  # type: ignore[attr-defined]
        loader_cls.get_model = _patched_get_model


def main(argv: Sequence[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    cmd_mode = "sft"
    if raw_args and raw_args[0] in ("sft", "rlhf"):
        cmd_mode = raw_args[0]
        swift_args = raw_args[1:]
    else:
        swift_args = raw_args

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("USE_HF", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    try:
        from swift.cli.utils import try_use_single_device_mode  # type: ignore[import-untyped]

        try_use_single_device_mode()
    except ImportError:
        pass

    w8a16_active = install_a100_fp8_shim(force=False)
    experts_override = os.environ.get("AIRI_QWEN4_EXPERTS_IMPL")
    if experts_override is None:
        experts_override = _extract_cli_arg(swift_args, "--experts_impl")
    experts_impl = resolve_experts_implementation(w8a16_active, override=experts_override)
    install_single_gpu_ple_loader_patch(
        force_eager_experts=w8a16_active,
        experts_implementation=experts_impl,
    )
    if cmd_mode == "rlhf":
        install_step1_forward_health_gate(min_token_acc=0.0, is_dpo=True)
    else:
        install_step1_forward_health_gate()

    if cmd_mode == "rlhf":
        try:
            from swift.pipelines import rlhf_main  # type: ignore[import-untyped]
        except ImportError:
            from swift.llm import rlhf_main  # type: ignore[import-untyped]

        rlhf_main(swift_args)
    else:
        try:
            from swift.pipelines import sft_main  # type: ignore[import-untyped]
        except ImportError:
            from swift.llm import sft_main  # type: ignore[import-untyped]

        sft_main(swift_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
