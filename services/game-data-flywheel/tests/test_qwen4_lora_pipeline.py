import gc
import inspect
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn
from safetensors.torch import load_file as st_load_file, save_file as st_save_file

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from colab.export_qwen4_to_basalt import (  # noqa: E402
    build_basalt_attach_dflash2_command,
    build_basalt_attach_dmtp_command,
    build_basalt_convert_command,
    inspect_basalt_pack,
    normalize_qwen4_dmtp_model_name,
)
import colab.run_qwen4_swift as run_qwen4_swift  # noqa: E402
from colab.run_qwen4_swift import (  # noqa: E402
    W8A16GroupedMatmulFunction,
    _extract_cli_arg,
    build_ple_cpu_device_map,
    evaluate_step1_health,
    install_step1_forward_health_gate,
    pin_ple_ngram_on_host_single_gpu,
    reapply_qwen4_ple_input_ids_patch,
    resolve_experts_implementation,
    should_disable_deepgemm,
    should_enable_w8a16_fp8_shim,
    verify_w8a16_grouped_kernel_numerics,
    w8a16_fp8_linear,
    w8a16_grouped_matmul,
)
from colab.train_qwen4_lora import (  # noqa: E402
    build_qwen4_swift_stage_command,
    merge_lora_into_qwen4_checkpoint,
)


def _make_synthetic_qwen4_checkpoint(base_dir: Path) -> dict[str, torch.Tensor]:
    base_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    shard1_tensors = {
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": (
            torch.randn((4, 4), dtype=torch.float32)
        ).to(torch.float8_e4m3fn),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": torch.ones((1, 1), dtype=torch.float32),
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": (
            torch.randn((8, 4), dtype=torch.float32)
        ).to(torch.float8_e4m3fn),
    }
    shard2_tensors = {
        "model.language_model.layers.0.self_attn.q_proj.weight": (
            torch.randn((4, 4), dtype=torch.float32).to(torch.bfloat16)
        ),
        "model.language_model.layers.0.self_attn.o_proj.weight": (
            torch.randn((4, 4), dtype=torch.float32).to(torch.bfloat16)
        ),
        "model.language_model.layers.0.mlp.gate.weight": (
            torch.randn((4, 4), dtype=torch.float32).to(torch.bfloat16)
        ),
    }

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    st_save_file(shard1_tensors, str(base_dir / s1_name))
    st_save_file(shard2_tensors, str(base_dir / s2_name))

    weight_map = {k: s1_name for k in shard1_tensors}
    weight_map.update({k: s2_name for k in shard2_tensors})
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1024}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    (base_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "vocab_size": 248320,
                    "ple_layer_ids": [2],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (base_dir / "tiktoken.model").write_text("YQ== 0\n", encoding="utf-8")
    (base_dir / "tokenization_qwen4.py").write_text("# qwen4 tokenizer stub\n", encoding="utf-8")
    compat_dir = base_dir / "tokenizer-compat"
    compat_dir.mkdir(exist_ok=True)
    (compat_dir / "tokenizer.json").write_text('{"model":{"type":"BPE"}}', encoding="utf-8")
    return {**shard1_tensors, **shard2_tensors}


class Qwen4LoraPipelineTests(unittest.TestCase):
    def test_w8a16_fp8_capability_check_and_dequant_math(self) -> None:
        self.assertTrue(should_enable_w8a16_fp8_shim((8, 0)))
        self.assertTrue(should_enable_w8a16_fp8_shim((8, 6)))
        self.assertFalse(should_enable_w8a16_fp8_shim((8, 9)))
        self.assertFalse(should_enable_w8a16_fp8_shim((9, 0)))
        self.assertTrue(should_enable_w8a16_fp8_shim((12, 0)))
        self.assertFalse(should_enable_w8a16_fp8_shim((10, 0)))
        self.assertFalse(should_enable_w8a16_fp8_shim((12, 0), allow_native_sm120=True))
        with mock.patch.dict("os.environ", {"AIRI_QWEN4_ALLOW_NATIVE_FP8_SM120": "1"}):
            self.assertFalse(should_enable_w8a16_fp8_shim((12, 0)))
        self.assertFalse(should_enable_w8a16_fp8_shim(None))

        self.assertTrue(should_disable_deepgemm((8, 0)))
        self.assertFalse(should_disable_deepgemm((8, 9)))
        self.assertFalse(should_disable_deepgemm((9, 0)))
        self.assertFalse(should_disable_deepgemm((10, 0)))
        self.assertTrue(should_disable_deepgemm((12, 0)))
        self.assertTrue(should_disable_deepgemm((12, 1)))
        self.assertFalse(should_disable_deepgemm(None))

        self.assertEqual(resolve_experts_implementation(True, triton_available=True), "grouped_mm")
        self.assertEqual(resolve_experts_implementation(True, triton_available=False), "eager")
        self.assertEqual(resolve_experts_implementation(True, "eager", triton_available=True), "eager")
        self.assertEqual(resolve_experts_implementation(False), "grouped_mm")
        self.assertEqual(resolve_experts_implementation(False, "batched_mm"), "batched_mm")
        self.assertIsNone(resolve_experts_implementation(False, "none"))

        cfg = SimpleNamespace(text_config=SimpleNamespace(ple_layer_ids=[2]))
        self.assertEqual(
            build_ple_cpu_device_map(cfg, cuda_device=0),
            {
                "": 0,
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": "cpu",
            },
        )
        cfg_empty = SimpleNamespace(text_config=SimpleNamespace(ple_layer_ids=[]))
        self.assertEqual(build_ple_cpu_device_map(cfg_empty), {})

        x = torch.randn((2, 4), dtype=torch.float32)
        w_f32 = torch.tensor(
            [
                [1.0, -0.5, 0.25, 2.0],
                [0.5, 1.5, -1.0, 0.0],
                [-2.0, 0.25, 0.5, 1.0],
                [0.0, 1.0, 1.0, -0.5],
            ],
            dtype=torch.float32,
        )
        w_fp8 = w_f32.to(torch.float8_e4m3fn)
        scale_inv = torch.tensor([[0.25]], dtype=torch.float32)
        bias = torch.tensor([0.1, -0.2, 0.3, 0.4], dtype=torch.float32)
        got = w8a16_fp8_linear(x, w_fp8, scale_inv, block_size=(128, 128), bias=bias)
        expected = torch.nn.functional.linear(x, w_fp8.to(torch.float32) * 0.25, bias)
        self.assertTrue(torch.allclose(got, expected, atol=1e-5))

    def test_w8a16_grouped_matmul_forward_backward_and_sentinels(self) -> None:
        torch.manual_seed(7)
        num_experts, n_dim, k_dim = 4, 192, 256
        block_size = (128, 128)
        w_f32 = torch.randn((num_experts, n_dim, k_dim), dtype=torch.float32) * 0.5
        w_fp8 = w_f32.to(torch.float8_e4m3fn)
        scale_inv = torch.rand((num_experts, 2, 2), dtype=torch.float32) * 0.4 + 0.1

        # Expert 0 & 2 have 0 tokens; rows 5..6 are trailing EP sentinels past offsets[-1].
        counts = torch.tensor([0, 3, 0, 2], dtype=torch.int32)
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        x_base = torch.randn((7, k_dim), dtype=torch.bfloat16)

        x_got = x_base.detach().clone().requires_grad_(True)
        got = W8A16GroupedMatmulFunction.apply(x_got, w_fp8, scale_inv, offsets, counts, block_size)
        loss_weights = torch.randn_like(got)
        (got * loss_weights).sum().backward()

        x_ref = x_base.detach().clone().requires_grad_(True)
        ref_slices = [
            x_ref.new_zeros((0, n_dim)),
            w8a16_fp8_linear(x_ref[0:3], w_fp8[1], scale_inv[1], block_size),
            w8a16_fp8_linear(x_ref[3:5], w_fp8[3], scale_inv[3], block_size),
            x_ref.new_zeros((2, n_dim)),
        ]
        ref = torch.cat(ref_slices, dim=0)
        (ref * loss_weights).sum().backward()

        self.assertTrue(torch.equal(got[5:], torch.zeros_like(got[5:])))
        self.assertTrue(torch.equal(x_got.grad[5:], torch.zeros_like(x_got.grad[5:])))
        self.assertTrue(torch.allclose(got[:5], ref[:5], rtol=1e-2, atol=1e-2))
        self.assertTrue(torch.allclose(x_got.grad[:5], x_ref.grad[:5], rtol=1e-2, atol=1e-2))

        direct = w8a16_grouped_matmul(x_base[:0], w_fp8, scale_inv, offsets, counts, block_size)
        self.assertEqual(tuple(direct.shape), (0, n_dim))

    def test_host_embedding_proxy_keeps_ple_off_parameters(self) -> None:
        class _PleHolder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.ple_embedding = nn.Module()
                self.ple_embedding.ngram_embedding = nn.Embedding(16, 4)

        class _Layer(nn.Module):
            def __init__(self, has_ple: bool) -> None:
                super().__init__()
                self.ple = _PleHolder() if has_ple else None

        model = nn.Module()
        model.model = nn.Module()
        model.model.language_model = nn.Module()
        model.model.language_model.layers = nn.ModuleList([_Layer(False), _Layer(True)])
        model.hf_device_map = {"": 0}

        expected_weight = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding.weight.detach().clone()
        pinned = pin_ple_ngram_on_host_single_gpu(model)

        self.assertEqual(pinned, 1)
        self.assertFalse(hasattr(model, "hf_device_map"))
        self.assertEqual(list(model.parameters()), [])
        proxy = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
        self.assertEqual(proxy.weight.device.type, "cpu")
        self.assertFalse(proxy.weight.requires_grad)
        lookup = proxy(torch.tensor([[1, 5]]))
        self.assertTrue(torch.equal(lookup, expected_weight[torch.tensor([[1, 5]])]))

    def test_host_embedding_proxy_applies_fp8_weight_scale(self) -> None:
        class _FakeFP8Embedding(nn.Embedding):
            def __init__(self) -> None:
                super().__init__(16, 4)
                fp8_w = torch.randn(16, 4).to(torch.float8_e4m3fn)
                self.weight = nn.Parameter(fp8_w, requires_grad=False)
                self.weight_scale = nn.Parameter(torch.tensor([0.0051], dtype=torch.bfloat16), requires_grad=False)

        class _PleHolder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.ple_embedding = nn.Module()
                self.ple_embedding.ngram_embedding = _FakeFP8Embedding()

        class _Layer(nn.Module):
            def __init__(self, has_ple: bool) -> None:
                super().__init__()
                self.ple = _PleHolder() if has_ple else None

        model = nn.Module()
        model.model = nn.Module()
        model.model.language_model = nn.Module()
        model.model.language_model.layers = nn.ModuleList([_Layer(False), _Layer(True)])

        orig_emb = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
        raw_w = orig_emb.weight.detach().clone()
        raw_scale = orig_emb.weight_scale.detach().clone()
        pinned = pin_ple_ngram_on_host_single_gpu(model)

        self.assertEqual(pinned, 1)
        self.assertEqual(list(model.parameters()), [])
        proxy = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
        ids = torch.tensor([[2, 7]])
        lookup = proxy(ids)
        expected = raw_w[ids].to(torch.bfloat16) * raw_scale
        self.assertEqual(lookup.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(lookup, expected))

    def test_pin_ple_restores_ple_input_ids_after_accelerate_hook_removal(self) -> None:
        class _PleHolder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.ple_embedding = nn.Module()
                self.ple_embedding.ngram_embedding = nn.Embedding(16, 4)

        class _Layer(nn.Module):
            def __init__(self, has_ple: bool) -> None:
                super().__init__()
                self.ple = _PleHolder() if has_ple else None

        class _LanguageModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([_Layer(False), _Layer(True)])

            def reverse_embedding(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
                del inputs_embeds
                raise RuntimeError("OOM_1165_GIB")

        class _CoreModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.language_model = _LanguageModel()

            def forward(self, inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
                return self.language_model.reverse_embedding(inputs_embeds)

        class _DummyHook:
            def detach_hook(self, module: nn.Module) -> nn.Module:
                return module

        model = nn.Module()
        model.config = SimpleNamespace(text_config=SimpleNamespace(ple_layer_ids=[2]))
        core = _CoreModel()
        model.model = core
        model.hf_device_map = {"": 0}

        original_reverse = core.language_model.reverse_embedding
        ple_ctx: ContextVar[tuple[object, torch.Tensor | None] | None] = ContextVar("test_ple_ids", default=None)

        # Simulate accelerate.dispatch_model saving _old_forward before ms-swift patches core.forward.
        core._hf_hook = _DummyHook()
        core._old_forward = core.forward
        core.forward = MethodType(lambda self, *args, **kwargs: self._old_forward(*args, **kwargs), core)

        def _fake_swift_patch(m: nn.Module) -> None:
            c = m.model
            if getattr(c, "_swift_ple_input_ids_patched", False):
                return
            fwd = c.forward
            lm = c.language_model

            @wraps(getattr(lm.reverse_embedding, "__func__", lm.reverse_embedding))
            def _rev(self, inputs_embeds):
                ctx = ple_ctx.get()
                if ctx is not None and ctx[0] is self and ctx[1] is not None:
                    return ctx[1]
                return self._swift_reverse_embedding(inputs_embeds)

            @wraps(getattr(fwd, "__func__", fwd))
            def _fwd(self, *args, ple_input_ids=None, **kwargs):
                tok = ple_ctx.set((self.language_model, ple_input_ids))
                try:
                    return self._swift_ple_forward(*args, **kwargs)
                finally:
                    ple_ctx.reset(tok)

            lm._swift_reverse_embedding = lm.reverse_embedding
            lm.reverse_embedding = MethodType(_rev, lm)
            c._swift_ple_forward = fwd
            c.forward = MethodType(_fwd, c)
            c._swift_ple_input_ids_patched = True

        _fake_swift_patch(model)

        pinned = pin_ple_ngram_on_host_single_gpu(model, ple_patch_fn=_fake_swift_patch)
        self.assertEqual(pinned, 1)
        self.assertEqual(pin_ple_ngram_on_host_single_gpu(model, ple_patch_fn=_fake_swift_patch), 0)
        self.assertFalse(hasattr(core, "_hf_hook"))
        self.assertFalse(hasattr(core, "_old_forward"))
        self.assertIn("ple_input_ids", inspect.signature(core.forward, follow_wrapped=False).parameters)
        self.assertEqual(core.language_model._swift_reverse_embedding, original_reverse)
        self.assertTrue(reapply_qwen4_ple_input_ids_patch(model, patch_fn=_fake_swift_patch))

        expected_ids = torch.tensor([[10, 20, 30, 40]])
        resolved = core(inputs_embeds=torch.zeros((1, 4, 8)), ple_input_ids=expected_ids)
        self.assertTrue(torch.equal(resolved, expected_ids))

    def test_build_qwen4_swift_stage_command_flags(self) -> None:
        flags = {
            "--tuner_type",
            "--torch_dtype",
            "--attn_impl",
            "--router_aux_loss_coef",
            "--experts_impl",
        }
        s1_eager = build_qwen4_swift_stage_command(
            model_path=Path("/content/hf_models/Qwen4-35B-A3B-FP8"),
            train_jsonl=Path("/content/sash/stage1_instant_train.jsonl"),
            val_jsonl=None,
            output_dir=Path("/content/out/s1"),
            lora_rank=32,
            lora_alpha=64,
            num_epochs=2.0,
            learning_rate=1e-4,
            max_length=6144,
            batch_size=1,
            grad_accum=16,
            save_steps=100,
            experts_impl="eager",
            supported_flags=flags,
        )
        self.assertIn("run_qwen4_swift.py", s1_eager[2])
        self.assertEqual(s1_eager[3], "sft")
        for expected in (
            "--model_type",
            "qwen4_moe",
            "--template",
            "qwen4_moe",
            "--tuner_type",
            "lora",
            "--target_modules",
            "all-linear",
            "--freeze_vit",
            "true",
            "--freeze_aligner",
            "false",
            "--lora_rank",
            "32",
            "--lora_alpha",
            "64",
            "--torch_dtype",
            "bfloat16",
            "--attn_impl",
            "sdpa",
            "--router_aux_loss_coef",
            "1e-3",
            "--experts_impl",
            "eager",
            "--disable_ignore_empty_think",
            "true",
            "--loss_scale",
            "default",
        ):
            self.assertIn(expected, s1_eager)
        self.assertEqual(s1_eager[s1_eager.index("--disable_ignore_empty_think") + 1], "true")
        self.assertEqual(s1_eager[s1_eager.index("--loss_scale") + 1], "default")
        self.assertNotIn("--quant_method", s1_eager)
        self.assertNotIn("--quant_bits", s1_eager)

        s2_h100 = build_qwen4_swift_stage_command(
            model_path=Path("/content/hf_models/Qwen4-35B-A3B-FP8"),
            train_jsonl=Path("/content/sash/stage2_sash_train.jsonl"),
            val_jsonl=None,
            output_dir=Path("/content/out/s2"),
            lora_rank=32,
            lora_alpha=64,
            num_epochs=2.0,
            learning_rate=5e-5,
            max_length=6144,
            batch_size=1,
            grad_accum=16,
            save_steps=100,
            experts_impl="grouped_mm",
            init_adapters=Path("/content/out/s1/checkpoint-100"),
            resume_checkpoint=Path("/content/out/s2/checkpoint-200"),
            supported_flags=flags,
        )
        idx_exp = s2_h100.index("--experts_impl")
        self.assertEqual(s2_h100[idx_exp + 1], "grouped_mm")
        self.assertIn("--adapters", s2_h100)
        self.assertIn("--resume_from_checkpoint", s2_h100)

    def test_surgical_lora_merge_hardlinks_untouched_and_merges_bf16(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir = root / "base_fp8"
            base_tensors = _make_synthetic_qwen4_checkpoint(base_dir)

            # Case 1: Standard LoRA scaling (alpha / r) + modules_to_save
            adapter_dir = root / "adapter_std"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps({"r": 2, "lora_alpha": 4, "use_rslora": False}),
                encoding="utf-8",
            )
            a_q = torch.full((2, 4), 0.25, dtype=torch.float32)
            b_q = torch.full((4, 2), 0.5, dtype=torch.float32)
            gate_override = torch.full((4, 4), -1.5, dtype=torch.bfloat16)
            st_save_file(
                {
                    "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": a_q,
                    "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": b_q,
                    "base_model.model.model.language_model.layers.0.mlp.gate.modules_to_save.default.weight": gate_override,
                },
                str(adapter_dir / "adapter_model.safetensors"),
            )

            merged_dir = root / "merged_std"
            res = merge_lora_into_qwen4_checkpoint(
                base_model_dir=base_dir,
                adapter_dir=adapter_dir,
                merged_out_dir=merged_dir,
            )
            self.assertEqual(res["merged_lora_tensors"], 1)
            self.assertEqual(res["replaced_save_tensors"], 1)
            self.assertEqual(res["rewritten_shards"], ["model-00002-of-00002.safetensors"])
            self.assertEqual(res["hardlinked_shards"], ["model-00001-of-00002.safetensors"])
            self.assertEqual(res["vocab_check"]["vocab_size"], 248320)

            src_s1 = base_dir / "model-00001-of-00002.safetensors"
            dst_s1 = merged_dir / "model-00001-of-00002.safetensors"
            self.assertEqual(src_s1.stat().st_ino, dst_s1.stat().st_ino)
            self.assertEqual(src_s1.read_bytes(), dst_s1.read_bytes())

            self.assertTrue((merged_dir / "tiktoken.model").is_file())
            self.assertTrue((merged_dir / "tokenization_qwen4.py").is_file())
            self.assertTrue((merged_dir / "tokenizer-compat" / "tokenizer.json").is_file())

            merged_s2 = st_load_file(str(merged_dir / "model-00002-of-00002.safetensors"))
            base_q = base_tensors["model.language_model.layers.0.self_attn.q_proj.weight"]
            expected_q = (base_q.float() + (b_q @ a_q) * (4.0 / 2.0)).to(torch.bfloat16)
            self.assertTrue(
                torch.allclose(
                    merged_s2["model.language_model.layers.0.self_attn.q_proj.weight"].float(),
                    expected_q.float(),
                    atol=1e-2,
                )
            )
            self.assertTrue(
                torch.equal(
                    merged_s2["model.language_model.layers.0.mlp.gate.weight"],
                    gate_override,
                )
            )
            # Untouched weight in shard 2 must stay bit-exact.
            self.assertTrue(
                torch.equal(
                    merged_s2["model.language_model.layers.0.self_attn.o_proj.weight"],
                    base_tensors["model.language_model.layers.0.self_attn.o_proj.weight"],
                )
            )

            # Case 2: rsLoRA scaling (alpha / sqrt(r)) + .default. adapter suffix
            adapter_rslora = root / "adapter_rslora"
            adapter_rslora.mkdir(parents=True, exist_ok=True)
            (adapter_rslora / "adapter_config.json").write_text(
                json.dumps({"r": 4, "lora_alpha": 8, "use_rslora": True}),
                encoding="utf-8",
            )
            a_o = torch.full((4, 4), 0.125, dtype=torch.float32)
            b_o = torch.full((4, 4), 0.25, dtype=torch.float32)
            st_save_file(
                {
                    "base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_A.default.weight": a_o,
                    "base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_B.default.weight": b_o,
                },
                str(adapter_rslora / "adapter_model.safetensors"),
            )
            merged_rs_dir = root / "merged_rs"
            merge_lora_into_qwen4_checkpoint(
                base_model_dir=base_dir,
                adapter_dir=adapter_rslora,
                merged_out_dir=merged_rs_dir,
            )
            merged_rs_s2 = st_load_file(str(merged_rs_dir / "model-00002-of-00002.safetensors"))
            base_o = base_tensors["model.language_model.layers.0.self_attn.o_proj.weight"]
            expected_o = (base_o.float() + (b_o @ a_o) * (8.0 / math.sqrt(4))).to(torch.bfloat16)
            self.assertTrue(
                torch.allclose(
                    merged_rs_s2["model.language_model.layers.0.self_attn.o_proj.weight"].float(),
                    expected_o.float(),
                    atol=1e-2,
                )
            )

            # Case 3: Fail fast on unmatched key
            bad_unknown = root / "adapter_bad_unknown"
            bad_unknown.mkdir(parents=True, exist_ok=True)
            (bad_unknown / "adapter_config.json").write_text(
                json.dumps({"r": 2, "lora_alpha": 4}),
                encoding="utf-8",
            )
            st_save_file(
                {
                    "base_model.model.nonexistent_layer.lora_A.weight": a_q,
                    "base_model.model.nonexistent_layer.lora_B.weight": b_q,
                },
                str(bad_unknown / "adapter_model.safetensors"),
            )
            with self.assertRaises(ValueError):
                merge_lora_into_qwen4_checkpoint(
                    base_model_dir=base_dir,
                    adapter_dir=bad_unknown,
                    merged_out_dir=root / "merged_fail1",
                )

            # Case 4: Fail fast when targeting an FP8 weight
            bad_fp8 = root / "adapter_bad_fp8"
            bad_fp8.mkdir(parents=True, exist_ok=True)
            (bad_fp8 / "adapter_config.json").write_text(
                json.dumps({"r": 2, "lora_alpha": 4}),
                encoding="utf-8",
            )
            st_save_file(
                {
                    "base_model.model.model.language_model.layers.0.mlp.experts.0.gate_proj.lora_A.weight": a_q,
                    "base_model.model.model.language_model.layers.0.mlp.experts.0.gate_proj.lora_B.weight": b_q,
                },
                str(bad_fp8 / "adapter_model.safetensors"),
            )
            with self.assertRaises(ValueError):
                merge_lora_into_qwen4_checkpoint(
                    base_model_dir=base_dir,
                    adapter_dir=bad_fp8,
                    merged_out_dir=root / "merged_fail2",
                )

            # Release safetensors mmap handles before Windows TemporaryDirectory cleanup
            del merged_s2, merged_rs_s2
            gc.collect()

    def test_export_qwen4_to_basalt_dry_run_and_commands(self) -> None:
        convert_cmd = build_basalt_convert_command(
            basalt_kit_dir=Path("/content/basalt_kit"),
            merged_dir=Path("/content/merged"),
            out_basalt=Path("/content/out.basalt"),
            model_name="AIRI Qwen4",
            workers=8,
        )
        self.assertEqual(
            convert_cmd[2:],
            [
                str(Path("/content/basalt_kit/tools/convert/convert.py")),
                "--checkpoint",
                str(Path("/content/merged")),
                "--out",
                str(Path("/content/out.basalt")),
                "--name",
                "AIRI Qwen4",
                "--workers",
                "8",
                "--force",
            ],
        )

        attach_cmd = build_basalt_attach_dflash2_command(
            basalt_kit_dir=Path("/content/basalt_kit"),
            dflash2_dir=Path("/content/dflash2"),
            out_basalt=Path("/content/out.basalt"),
            undo_dir=Path("/content/undo"),
        )
        self.assertEqual(
            attach_cmd[2:],
            [
                str(Path("/content/basalt_kit/tools/convert/convert.py")),
                "--drafter",
                str(Path("/content/dflash2")),
                "--into",
                str(Path("/content/out.basalt")),
                "--undo-dir",
                str(Path("/content/undo")),
            ],
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SERVICE_DIR / "colab" / "export_qwen4_to_basalt.py"),
                    "--drive-root",
                    str(root / "drive"),
                    "--work-root",
                    str(root / "work"),
                    "--merged-dir",
                    str(root / "merged"),
                    "--basalt-kit-dir",
                    str(root / "basalt_kit"),
                    "--out-basalt",
                    str(root / "work" / "airi.basalt"),
                    "--workers",
                    "4",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout.split("\n", 2)[-1] if proc.stdout.startswith("CMD:") else proc.stdout)
            self.assertTrue(payload["dry_run"])
            self.assertIn("--checkpoint", payload["convert_cmd"])
            self.assertIn("--drafter", payload["attach_dflash2_cmd"])

        basalt_dir = Path(r"G:\AI\llama-server\basalt-qwen4\basalt")
        if (basalt_dir / "tools" / "model_file.py").is_file():
            sys.path.insert(0, str(basalt_dir / "tools"))
            from model_file import ModelWriter  # type: ignore[import-untyped]

            with tempfile.TemporaryDirectory() as td:
                pack = Path(td) / "tiny.basalt"
                w = ModelWriter(str(pack))
                for sec in ("experts", "experts.layout", "dense", "dense.index", "gguf", "hc8", "mtp/dense", "mtp/experts", "vision/mmproj", "dflash2"):
                    w.add_bytes(sec, f"payload-{sec}".encode("utf-8"))
                w.add_bytes("meta", json.dumps({"format": "basalt", "version": 2, "name": "TinyAIRI"}).encode("utf-8"))
                w.close()

                info = inspect_basalt_pack(
                    basalt_kit_dir=basalt_dir,
                    basalt_path=pack,
                    require_dflash2=True,
                    require_vision=True,
                    compute_sha256=True,
                )
                self.assertEqual(info["name"], "TinyAIRI")

    def test_export_qwen4_to_basalt_v073_fast_one_copy_dmtp_name_and_commands(self) -> None:
        self.assertEqual(
            normalize_qwen4_dmtp_model_name("AIRI Qwen4-35B-A3B V4.5 Atomic NVFP4"),
            "Qwen4-35B-A3B (AIRI Qwen4-35B-A3B V4.5 Atomic NVFP4)",
        )
        self.assertEqual(
            normalize_qwen4_dmtp_model_name("Qwen4-35B-A3B (AIRI V4.5)"),
            "Qwen4-35B-A3B (AIRI V4.5)",
        )

        dmtp_cmd = build_basalt_attach_dmtp_command(
            basalt_kit_dir=Path("/content/basalt_kit"),
            dmtp_dir=Path("/content/hf_models/Qwen4-35B-A3B-dmtp"),
            out_basalt=Path("/content/out.basalt"),
            undo_dir=Path("/content/dmtp_undo"),
        )
        self.assertEqual(
            dmtp_cmd[2:],
            [
                str(Path("/content/basalt_kit/tools/convert/convert.py")),
                "--dmtp",
                str(Path("/content/hf_models/Qwen4-35B-A3B-dmtp")),
                "--into",
                str(Path("/content/out.basalt")),
                "--undo-dir",
                str(Path("/content/dmtp_undo")),
            ],
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SERVICE_DIR / "colab" / "export_qwen4_to_basalt.py"),
                    "--drive-root",
                    str(root / "drive"),
                    "--work-root",
                    str(root / "work"),
                    "--merged-dir",
                    str(root / "merged"),
                    "--basalt-kit-dir",
                    str(root / "basalt_kit"),
                    "--out-basalt",
                    str(root / "work" / "airi_v45.basalt"),
                    "--model-name",
                    "AIRI Qwen4-35B-A3B V4.5 Atomic NVFP4",
                    "--fast-one-copy",
                    "--ple-q",
                    "iq4_nl",
                    "--expert-device",
                    "cuda",
                    "--workers",
                    "4",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout[proc.stdout.index("{") :])
            self.assertEqual(payload["effective_model_name"], "Qwen4-35B-A3B (AIRI Qwen4-35B-A3B V4.5 Atomic NVFP4)")
            self.assertEqual(payload["dmtp_repo"], "Piggy12/Qwen4-35B-A3B-dmtp")
            self.assertIn("--ple-q", payload["convert_cmd"])
            self.assertIn("iq4_nl", payload["convert_cmd"])
            self.assertIn("--dense-i8", payload["convert_cmd"])
            self.assertIn("only", payload["convert_cmd"])
            self.assertIn("--head-i8", payload["splice_head_hc_cmd"])
            self.assertIn("--hc-fp8", payload["splice_head_hc_cmd"])
            self.assertIn("--one-copy", payload["one_copy_cmd"])
            self.assertIn("--dmtp", payload["attach_dmtp_cmd"])
            self.assertEqual(payload["effective_model_name"].split(" (")[0], "Qwen4-35B-A3B")

        basalt_dir = Path(r"G:\AI\llama-server\basalt-qwen4\basalt")
        if (basalt_dir / "tools" / "model_file.py").is_file():
            sys.path.insert(0, str(basalt_dir / "tools"))
            from model_file import ModelWriter  # type: ignore[import-untyped]

            with tempfile.TemporaryDirectory() as td:
                pack = Path(td) / "tiny_dmtp.basalt"
                w = ModelWriter(str(pack))
                for sec in (
                    "experts",
                    "experts.layout",
                    "dense",
                    "dense.index",
                    "gguf",
                    "dense_i8",
                    "head_i8",
                    "hc_fp8",
                    "mtp/dense",
                    "mtp/experts",
                    "vision/mmproj",
                    "dflash2",
                    "dmtp",
                ):
                    w.add_bytes(sec, f"payload-{sec}".encode("utf-8"))
                w.add_bytes(
                    "meta",
                    json.dumps(
                        {
                            "format": "basalt",
                            "version": 2,
                            "name": "Qwen4-35B-A3B (TinyAIRI)",
                            "dmtp": {"section": "dmtp", "layers": 5},
                        }
                    ).encode("utf-8"),
                )
                w.close()

                info = inspect_basalt_pack(
                    basalt_kit_dir=basalt_dir,
                    basalt_path=pack,
                    require_dflash2=True,
                    require_dmtp=True,
                    require_vision=True,
                    require_fast_one_copy=True,
                    compute_sha256=True,
                )
                self.assertTrue(info["has_dmtp"])
                self.assertTrue(info["has_dense_i8"])
                self.assertTrue(info["has_head_i8"])
                self.assertTrue(info["has_hc_fp8"])
                self.assertTrue(info["has_dflash2"])
                self.assertTrue(info["has_vision"])
                self.assertTrue(info["has_mtp"])
                self.assertEqual(len(info["sha256"]), 64)

    def test_sm120_step1_health_gate_cli_extract_and_w8a16_numerics(self) -> None:
        self.assertEqual(_extract_cli_arg(["--experts_impl", "eager"], "--experts_impl"), "eager")
        self.assertEqual(_extract_cli_arg(["--experts_impl=none"], "--experts_impl"), "none")
        self.assertIsNone(_extract_cli_arg(["--model", "x"], "--experts_impl"))

        ok_bad, msg_bad = evaluate_step1_health({"loss": 14.80, "token_acc": 0.008547}, step=1)
        self.assertFalse(ok_bad)
        self.assertIn("max_init_loss", msg_bad)

        ok_nan, _ = evaluate_step1_health({"loss": float("nan"), "token_acc": 0.7}, step=1)
        self.assertFalse(ok_nan)

        ok_low_acc, msg_acc = evaluate_step1_health({"loss": 2.1, "token_acc": 0.12}, step=1)
        self.assertFalse(ok_low_acc)
        self.assertIn("min_init_token_acc", msg_acc)

        ok_good, _ = evaluate_step1_health({"loss": 2.05, "token_acc": 0.71}, step=1)
        self.assertTrue(ok_good)

        ok_eval, msg_eval = evaluate_step1_health({"loss": 15.0, "eval_loss": 15.0}, step=1)
        self.assertTrue(ok_eval)
        self.assertEqual(msg_eval, "skip")

        ok_late, msg_late = evaluate_step1_health({"loss": 15.0}, step=12)
        self.assertTrue(ok_late)
        self.assertEqual(msg_late, "skip")

        class _FakeTrainer:
            def __init__(self, step: int) -> None:
                self.state = SimpleNamespace(global_step=step)
                self.seen: list[dict[str, float]] = []

            def log(self, logs: dict[str, float], *args: object, **kwargs: object) -> None:
                del args, kwargs
                self.seen.append(dict(logs))

        self.assertTrue(install_step1_forward_health_gate(max_loss=4.5, min_token_acc=0.35, trainer_cls=_FakeTrainer))
        tr_bad = _FakeTrainer(step=1)
        with self.assertRaisesRegex(RuntimeError, "ABORT"):
            tr_bad.log({"loss": 14.8, "token_acc": 0.008547})

        tr_ok = _FakeTrainer(step=1)
        tr_ok.log({"loss": 2.05, "token_acc": 0.71})
        self.assertTrue(getattr(tr_ok, "_airi_step1_health_checked", False))
        # Later step after gate checked passes cleanly
        tr_ok.log({"loss": 5.0})

        orig_disabled = run_qwen4_swift._TRITON_W8A16_GROUPED_DISABLED
        try:
            self.assertTrue(verify_w8a16_grouped_kernel_numerics("cpu"))
            self.assertEqual(resolve_experts_implementation(True, triton_available=True), "grouped_mm")

            with mock.patch.object(
                run_qwen4_swift,
                "w8a16_grouped_matmul",
                side_effect=lambda x, *_a, **_kw: torch.full((x.size(0), 128), float("nan")),
            ):
                self.assertFalse(verify_w8a16_grouped_kernel_numerics("cpu"))
            self.assertTrue(run_qwen4_swift._TRITON_W8A16_GROUPED_DISABLED)
            self.assertEqual(resolve_experts_implementation(True, triton_available=True), "eager")
        finally:
            run_qwen4_swift._TRITON_W8A16_GROUPED_DISABLED = orig_disabled

        cmd = build_qwen4_swift_stage_command(
            model_path=Path("/tmp/base"),
            train_jsonl=Path("/tmp/train.jsonl"),
            val_jsonl=None,
            output_dir=Path("/tmp/out"),
            lora_rank=32,
            lora_alpha=64,
            num_epochs=2.0,
            learning_rate=2.5e-5,
            max_length=6144,
            batch_size=1,
            grad_accum=16,
            save_steps=50,
            experts_impl="eager",
            supported_flags={"--tuner_type", "--torch_dtype", "--experts_impl", "--logging_first_step", "--reasoning_effort"},
            reasoning_effort="low",
        )
        self.assertIn("--logging_first_step", cmd)
        self.assertIn("--reasoning_effort", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning_effort") + 1], "low")


if __name__ == "__main__":
    unittest.main()
