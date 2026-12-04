from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile
import weakref
from collections.abc import Mapping
from unittest.mock import patch

import torch
from torch import nn

from hcu_sglang.models.glm_loop.attention import bank_slots, sparse_mla_banks
from hcu_sglang.models.glm_loop.config import GlmLoopConfig, GlmLoopTextConfig, resolve_glm_loop_layout
from hcu_sglang.models.glm_loop.sharing import (
    GlmLoopSharedSlots, GlmLoopSlot, alias_module_parameters, blend_cycle_output,
    damp_beta, glm_loop_damp_gate_cycles, remap_glm_loop_weight_name,
)


def reference_attention(query, prefix, current, prefix_slots, current_slots, scale, value_dim):
    output = []
    for row in range(query.shape[0]):
        keys = []
        for bank, selected in ((prefix, prefix_slots), (current, current_slots)):
            keys.extend(bank[int(i)].double() for i in selected[row] if int(i) >= 0)
        if not keys:
            output.append(torch.zeros((query.shape[1], value_dim), dtype=torch.float64))
            continue
        keys = torch.stack(keys)
        logits = query[row].double().cpu() @ keys.T.cpu() * scale
        output.append(logits.softmax(-1) @ keys[:, :value_dim].cpu())
    return torch.stack(output).to(query.dtype)


class GlmLoopContractTests(unittest.TestCase):
    def test_schedule_snapshot_uses_native_fields_and_keeps_plugin_state(self):
        from hcu_sglang.prefill_graph_sync import ScheduleBatch
        requests = [object(), object()]
        batch = ScheduleBatch(reqs=requests, dp_pure_prefill=True, global_cp_num_tokens=[7, 11])
        batch.prefill_stats = object()
        copied = batch.copy()
        self.assertIsInstance(copied, ScheduleBatch)
        self.assertIsNot(copied.reqs, requests)
        self.assertEqual(copied.reqs, requests)
        self.assertIs(copied.prefill_stats, batch.prefill_stats)
        self.assertTrue(copied.dp_pure_prefill)
        self.assertEqual(copied.global_cp_num_tokens, [7, 11])

    def test_lm_head_forwards_0523_output_buffer(self):
        from hcu_sglang.layers.glm53_decode import around_lm_head
        processor, hidden, head, bias, output = (object() for _ in range(5))
        def original(actual_processor, actual_hidden, actual_head, actual_bias, *, out):
            self.assertIs(actual_processor, processor)
            self.assertIs(actual_hidden, hidden)
            self.assertIs(actual_head, head)
            self.assertIs(actual_bias, bias)
            self.assertIs(out, output)
            return out
        self.assertIs(around_lm_head(original, processor, hidden, head, bias, out=output), output)

    @unittest.skipUnless(os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1", "HCU GPU test opt-in required")
    def test_hcu_glm_loop_rope_preserves_native_fp32_cache(self):
        from sglang.srt.layers.rotary_embedding import get_rope_wrapper
        from hcu_sglang.layers.rotary import configure_glm_rope_cache
        rope = get_rope_wrapper(64, rotary_dim=64, max_position=256, base=8000000,
                                is_neox_style=False, device="cuda").to("cuda")
        configure_glm_rope_cache(rope, GlmLoopTextConfig())
        self.assertEqual(rope.cos_sin_cache.dtype, torch.float32)
        positions = torch.tensor([0, 127, 128], device="cuda")
        query = torch.randn(3, 8 * 64, device="cuda", dtype=torch.bfloat16)
        key = torch.randn(3, 64, device="cuda", dtype=torch.bfloat16)
        def reference(value):
            paired = value.double().reshape(3, -1, 32, 2)
            angle = positions.double()[:, None, None] * (8000000.0 ** (-torch.arange(0, 64, 2, device="cuda").double() / 64))
            left, right = paired[..., 0], paired[..., 1]
            return torch.stack((left * angle.cos() - right * angle.sin(), right * angle.cos() + left * angle.sin()), -1).reshape_as(value).to(value.dtype)
        expected_q, expected_k = reference(query), reference(key)
        actual_q, actual_k = rope(positions, query.clone(), key.clone())
        torch.testing.assert_close(actual_q, expected_q, rtol=0.015, atol=0.008)
        torch.testing.assert_close(actual_k, expected_k, rtol=0.015, atol=0.008)

    def test_channel_mla_absorb_uses_bf16_without_tensor_requantization(self):
        from hcu_sglang.models.glm_loop.model import materialize_mla_weights
        torch.manual_seed(16)
        raw = torch.randn(12, 8).to(torch.float8_e4m3fn)
        scale = torch.linspace(0.125, 0.875, 12)[:, None]
        for transpose in (False, True):
            attention = SimpleNamespace(kv_b_proj=SimpleNamespace(weight=raw.T if transpose else raw, weight_scale=scale),
                                        num_local_heads=2, qk_nope_head_dim=2, v_head_dim=4, kv_lora_rank=8)
            materialize_mla_weights(attention)
            decoded = (raw.float() * scale).to(torch.bfloat16)
            self.assertEqual(attention.w_kc.dtype, torch.bfloat16)
            self.assertEqual(attention.w_vc.dtype, torch.bfloat16)
            self.assertFalse(attention.use_deep_gemm_bmm)
            torch.testing.assert_close(attention.w_kc, torch.stack([decoded[:2], decoded[6:8]]), rtol=0, atol=0)
            torch.testing.assert_close(attention.w_vc, torch.stack([decoded[2:6].T, decoded[8:12].T]), rtol=0, atol=0)

    def test_unsupported_modes_are_rejected_before_model_allocation(self):
        from hcu_sglang.models.glm_loop.integration import resolve_model
        from sglang.srt.arg_groups import model_override_base, overrides
        config = SimpleNamespace(hf_config=GlmLoopConfig())
        for name, value in (("pp_size", 2), ("attn_cp_size", 2), ("attn_dcp_size", 2),
                            ("enable_hisparse", True), ("enable_two_batch_overlap", True),
                            ("enable_prefill_cp", True), ("enable_dsa_cache_layer_split", True),
                            ("speculative_algorithm", "EAGLE3"), ("disaggregation_mode", "prefill"),
                            ("kv_cache_dtype", "fp8_e4m3")):
            with self.subTest(option=name), patch.object(overrides, "resolving_view", return_value=SimpleNamespace(**{name: value})), patch.object(model_override_base, "model_config_of", return_value=config):
                with self.assertRaisesRegex(ValueError, name):
                    resolve_model(object(), lambda args: None)

        config = SimpleNamespace(hf_config=GlmLoopConfig(text_config={"index_topk": 8}))
        with patch.object(overrides, "resolving_view", return_value=SimpleNamespace()), patch.object(model_override_base, "model_config_of", return_value=config):
            with self.assertRaisesRegex(ValueError, "index_topk"):
                resolve_model(object(), lambda args: None)

    def test_full_prefix_validators_use_native_0523_traversal(self):
        from sglang.srt.mem_cache.unified_cache import unified_tree_core as native
        seen = []
        def component(kind):
            def create_match_validator(*, match_device_only):
                seen.append((kind, match_device_only))
                return kind
            return SimpleNamespace(component_type=kind, create_match_validator=create_match_validator)
        core = SimpleNamespace(components=[component(native.BASE_COMPONENT_TYPE), component(object())])
        validators = native.UnifiedTreeCore._create_match_validators(core, SimpleNamespace(return_full_match=True), True)
        self.assertEqual(validators, (native.BASE_COMPONENT_TYPE,))
        self.assertEqual(seen, [(native.BASE_COMPONENT_TYPE, True)])
        self.assertEqual(len(native.UnifiedTreeCore._create_match_validators(core, SimpleNamespace(return_full_match=False), False)), 2)
        self.assertEqual(native.UnifiedTreeCore.match_prefix.__module__, native.__name__)

    def test_prefix_protocol_without_swa_uses_0523_gate(self):
        from hcu_sglang.mem_cache.prefix_protocol import _UnifiedMethods
        cache = SimpleNamespace(components={})
        self.assertEqual(_UnifiedMethods.swa_reprefill_tail_tokens(cache), 0)

    def test_configurator_forwards_draft_layout_and_restores_context(self):
        from hcu_sglang.mem_cache.dsa_layer_split_integration import around_init_configurator, _scratch_source
        scratch, layout = object(), object()
        runner = SimpleNamespace(dsa_layer_split_scratch_source=scratch)
        sentinel = object()

        def original(actual_runner, draft_layout, *, mode):
            self.assertIs(actual_runner, runner)
            self.assertIs(draft_layout, layout)
            self.assertIs(_scratch_source.get(), scratch)
            self.assertEqual(mode, "candidate")
            return sentinel

        before = _scratch_source.get()
        self.assertIs(around_init_configurator(original, runner, layout, mode="candidate"), sentinel)
        self.assertIs(_scratch_source.get(), before)

    def test_topk_0523_shared_layout_legacy_and_current_api(self):
        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.layers.moe.topk import TopK
        from hcu_sglang.layers.moe import topk_source
        for waterfill in (False, True):
            shared = SharedExpertsConfig(num_fused_shared_experts=1, use_waterfill=waterfill)
            with patch.object(topk_source, "get_model", return_value=SimpleNamespace(shared_experts=shared)):
                legacy = TopK(3, layer_id=1, num_fused_shared_experts=1)
                current = TopK(2, layer_id=1)
            self.assertIs(legacy.topk_config.shared_experts, shared)
            self.assertIs(current.topk_config.shared_experts, shared)
            self.assertEqual(legacy.topk_config.top_k, 2 if waterfill else 3)
            self.assertEqual(current.topk_config.top_k, legacy.topk_config.top_k)
            self.assertEqual(legacy.topk_config.num_shared_topk_slots, 0 if waterfill else 1)
        with patch.object(topk_source, "get_model", return_value=SimpleNamespace(shared_experts=SharedExpertsConfig())):
            with self.assertRaisesRegex(ValueError, "resolved model layout"):
                TopK(3, layer_id=1, num_fused_shared_experts=1)

    def test_real_tokenizer_roundtrip_and_chat_template(self):
        from transformers import AutoTokenizer
        path = os.environ.get("GLM_LOOP_CONFIG")
        if path is None:
            self.skipTest("GLM_LOOP_CONFIG must select a local tokenizer")
        root = Path(path).parent
        tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
        for text in ("你好", "请用一句话解释注意力机制。"):
            tokens = tokenizer.encode(text, add_special_tokens=False)
            self.assertEqual(tokenizer.decode(tokens), text)
            self.assertTrue(all(0 <= token < 154880 for token in tokens))
        chat = tokenizer.apply_chat_template([{"role": "user", "content": "你好"}],
                                             tokenize=True, add_generation_prompt=True)
        print(json.dumps({"tokenizer_class": type(tokenizer).__name__, "chat_template_return": type(chat).__name__}))
        if isinstance(chat, Mapping):
            chat = chat["input_ids"]
        self.assertGreater(len(chat), 2)
        self.assertTrue(all(0 <= token < 154880 for token in chat))
        self.assertIn("你好", tokenizer.decode(chat))

    def test_public_loader_resolves_owned_model_before_transformers_fallback(self):
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.model_loader.utils import get_model_architecture
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(json.dumps(GlmLoopConfig(architectures=["GlmLoopForConditionalGeneration"]).to_dict()))
            config = ModelConfig(directory, dtype="bfloat16", enable_multimodal=False, language_model_only=True)
            cls, architecture = get_model_architecture(config)
            self.assertEqual(architecture, "GlmLoopForConditionalGeneration")
            self.assertEqual(cls.__module__, "hcu_sglang.models.glm_loop.model")

    def test_real_layout_and_checkpoint_names(self):
        path = os.environ.get("GLM_LOOP_CONFIG")
        config = GlmLoopConfig(**json.loads(Path(path).read_text())) if path else GlmLoopConfig()
        layout = resolve_glm_loop_layout(config)
        self.assertEqual((layout.physical_layers, layout.effective_layers), (78, 106))
        self.assertEqual(layout.alias_pairs, tuple((54 + i, 26 + i) for i in range(28)))
        self.assertEqual(remap_glm_loop_weight_name("model.language_model.layers.54.self_attn.q_b_proj.weight", layout),
                         "model.layers.82.self_attn.q_b_proj.weight")
        self.assertIsNone(remap_glm_loop_weight_name("model.language_model.layers.78.eh_proj.weight", layout))
        for cycle in range(2):
            self.assertEqual(remap_glm_loop_weight_name(f"loop_region_gate_1_{cycle}.bias", layout),
                             f"model.loop_damp_gates.{cycle}.bias")
        restored = GlmLoopConfig(**config.to_dict())
        self.assertEqual(restored.text_config.num_hidden_layers, 106)

    def test_topk_snapshot_survives_full_anchor_and_is_reset(self):
        from hcu_sglang.models.glm_loop.model import GlmLoopState
        layout = resolve_glm_loop_layout(GlmLoopConfig())
        state = GlmLoopState(layout)
        anchor = torch.tensor([[2, 7, -1]], dtype=torch.int32)
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False))
        first = GlmLoopSlot(state, slot=26, offset=0, index_topk=3, is_cycle0=True)
        later = GlmLoopSlot(state, slot=54, offset=0, index_topk=3, is_later_cycle=True, is_last_cycle=True)
        self.assertIs(first.after(anchor, batch), anchor)
        self.assertIs(later.before(torch.tensor([[99]])), anchor)
        self.assertIs(later.after(None, batch), anchor)
        self.assertIsNone(state.cycle0_topk[0])
        with self.assertRaisesRegex(RuntimeError, "no cycle-0"):
            later.before(None)
        state.cycle_input = torch.ones(2)
        state.reset()
        self.assertIsNone(state.cycle_input)

    def test_gate_formula_and_incomplete_checkpoint(self):
        torch.manual_seed(27)
        x = torch.randn(4, 32)
        gate = nn.Linear(32, 1)
        normalized = x * (x.square().mean(-1, keepdim=True) + torch.finfo(x.dtype).eps).rsqrt()
        expected = (normalized @ gate.weight.T + gate.bias).sigmoid()
        torch.testing.assert_close(damp_beta(gate, x), expected, rtol=1e-6, atol=1e-6)
        y = torch.randn_like(x)
        torch.testing.assert_close(blend_cycle_output(y, x, expected), (1 - expected) * x + expected * y)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            glm_loop_damp_gate_cycles(["model.loop_damp_gates.0.weight"])

    def test_aliases_rebind_after_quantization(self):
        processed = []

        class Quant:
            def process_weights_after_loading(self, module):
                processed.append(module)
                module.weight = nn.Parameter(torch.randn(8, 8))
                module.register_buffer("weight_scale", torch.tensor([0.5]))
                self.scale = module.weight_scale

        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = nn.Module()
                self.self_attn.indexer = None
                for name in ("w_kc", "w_vc", "w_scale", "w_scale_k", "w_scale_v"):
                    setattr(self.self_attn, name, torch.ones(2))
                self.self_attn.use_deep_gemm_bmm = False
                self.proj = nn.Linear(8, 8, bias=False)
                self.proj.quant_method = Quant()
                self.mlp = nn.Module()

        layout = SimpleNamespace(alias_pairs=((1, 0),))
        layers = nn.ModuleList([Layer(), Layer()])
        alias_module_parameters(layers[1], layers[0])
        shared = GlmLoopSharedSlots(layers, layout)
        self.assertIs(layers[0].proj.weight, layers[1].proj.weight)
        self.assertIsNot(layers[0], layers[1])
        shared.snapshot_sources()
        layers[0].self_attn.w_kc = torch.randn(2)
        root = nn.Module()
        root.layers = layers
        root.loop_layout = layout
        root.rebind_shared_parameters = shared.rebind
        from sglang.srt.model_loader.loader import DefaultModelLoader
        DefaultModelLoader.postprocess_weights(root, torch.device("cpu"))
        self.assertEqual(processed, [layers[0].proj])
        self.assertIs(layers[1].proj.weight, layers[0].proj.weight)
        self.assertIs(layers[1].proj.weight_scale, layers[0].proj.weight_scale)
        self.assertIs(layers[1].self_attn.w_kc, layers[0].self_attn.w_kc)
        self.assertIs(layers[1].proj.quant_method.scale, layers[0].proj.quant_method.scale)

    def test_lazy_aiter_shuffle_keeps_loop_weight_aliases(self):
        from aiter.moe import MoeSolutionType
        from hcu_sglang.layers.moe.aiter_w4a8 import (
            _get_w8a8_weights_for_solution, get_aiter_w8a8_fp8_quant_info,
            get_aiter_w8a8_int8_quant_info,
        )

        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = nn.Module()
                self.self_attn.indexer = None
                for name in ("w_kc", "w_vc", "w_scale", "w_scale_k", "w_scale_v"):
                    setattr(self.self_attn, name, torch.ones(2))
                self.self_attn.use_deep_gemm_bmm = False
                self.mlp = nn.Module()
                self.mlp.experts = nn.Module()
                experts = self.mlp.experts
                experts.quant_method = SimpleNamespace()
                experts.w13_weight = nn.Parameter(torch.arange(128.).reshape(2, 8, 8), requires_grad=False)
                experts.w2_weight = nn.Parameter(torch.arange(64.).reshape(2, 8, 4), requires_grad=False)
                for name in ("w13_weight_scale", "w2_weight_scale", "w13_input_scale", "w2_input_scale"):
                    setattr(experts, name, nn.Parameter(torch.ones(1), requires_grad=False))

        for getter, prefix in ((get_aiter_w8a8_fp8_quant_info, "_aiter_w8a8_fp8"), (get_aiter_w8a8_int8_quant_info, "_aiter_w8a8_int8")):
            for first in (0, 2):
                with self.subTest(mode=prefix, first=first):
                    layers = nn.ModuleList([Layer(), Layer(), Layer()])
                    for index in (1, 2):
                        alias_module_parameters(layers[index], layers[0])
                    shared = GlmLoopSharedSlots(layers, SimpleNamespace(alias_pairs=((1, 0), (2, 0))))
                    shared.snapshot_sources()
                    shared.rebind()
                    experts = [layer.mlp.experts for layer in layers]
                    old_weight = weakref.ref(experts[0].w13_weight)
                    expected = experts[0].w13_weight.detach().flip(-1).clone()
                    config = SimpleNamespace(solution_type=MoeSolutionType.MOE_C, need_shuffle=True)
                    with patch("aiter.ops.shuffle.moe_layout_shuffle_gemm2", side_effect=lambda tensor: tensor.flip(-1).contiguous()) as shuffle:
                        info = getter(experts[first])
                        w13, w2 = _get_w8a8_weights_for_solution(info, config)
                        for expert in experts:
                            self.assertIs(expert.w13_weight, w13)
                            self.assertIs(expert.w2_weight, w2)
                            self.assertTrue(getattr(expert, prefix + "_moe_c_weight_layout"))
                            other = getter(expert)
                            self.assertIs(_get_w8a8_weights_for_solution(other, config)[0], w13)
                            with self.assertRaisesRegex(RuntimeError, "already shuffled"):
                                _get_w8a8_weights_for_solution(other, SimpleNamespace(solution_type=MoeSolutionType.TRITON, need_shuffle=False))
                        self.assertEqual(shuffle.call_count, 2)
                        shuffle.reset_mock()
                    torch.testing.assert_close(w13, expected, rtol=0, atol=0)
                    self.assertIsNone(old_weight())

    def test_window_uses_token_positions_and_request_ownership(self):
        table = torch.arange(1, 601, dtype=torch.int32).reshape(2, 300)
        req = torch.tensor([0, 1, 0])
        pos = torch.tensor([0, 127, 128])
        topk = torch.tensor([[0, 1, -1], [0, 127, 128], [0, 128, 129]], dtype=torch.int32)
        selected, current = bank_slots(table, req, pos, topk, 128)
        self.assertEqual(selected.tolist(), [[1, -1, -1], [301, 428, -1], [1, 129, -1]])
        self.assertEqual(current[0].tolist(), [-1] * 127 + [1])
        self.assertEqual(current[1].tolist(), list(range(301, 429)))
        self.assertEqual(current[2].tolist(), list(range(2, 130)))

    def test_joint_softmax_keeps_distinct_banks_and_masked_rows(self):
        torch.manual_seed(14)
        q = torch.randn(3, 8, 576)
        prefix = torch.randn(40, 576)
        current = torch.randn(40, 576) * 0.7 + 0.3
        prefix[0].fill_(float("nan"))
        ids0 = torch.tensor([[1, 4, 7, -1], [8, 9, 10, 11], [-1] * 4])
        ids1 = torch.tensor([[1, 4, -1], [8, 9, 12], [-1] * 3])
        expected = reference_attention(q, prefix, current, ids0, ids1, 1 / 16, 512)
        actual = sparse_mla_banks(q, prefix, current, ids0, ids1, 1 / 16, 512)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertEqual(actual[-1].count_nonzero().item(), 0)
        single = sparse_mla_banks(q[:1], prefix, prefix, ids0[:1], ids0[:1, :0], 1 / 16, 512)
        self.assertGreater((single - actual[:1]).abs().max().item(), 0.1)

    @unittest.skipUnless(os.getenv("HCU_PLUGIN_RUN_GPU_TESTS") == "1", "explicit GPU test opt-in")
    def test_hcu_bf16_dual_bank_and_graph_replay(self):
        torch.manual_seed(8)
        q = torch.randn(2, 8, 576, device="cuda", dtype=torch.bfloat16)
        prefix = torch.randn(260, 576, device="cuda", dtype=torch.bfloat16)
        current = torch.randn_like(prefix)
        table = torch.arange(1, 257, device="cuda", dtype=torch.int32)[None]
        requests = torch.zeros(2, dtype=torch.long, device="cuda")
        positions = torch.tensor([127, 128], device="cuda")
        topk = torch.tensor([[0, 9, 127, -1], [3, 8, 128, -1]], dtype=torch.int32, device="cuda")

        def run():
            selected, window = bank_slots(table, requests, positions, topk, 128)
            return sparse_mla_banks(q, prefix, current, selected, window, 1 / 16, 512)

        for _ in range(3):
            actual = run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        for step in range(2):
            if step:
                q.add_(0.25)
                positions.add_(1)
                topk[:, 0].add_(1)
                current.mul_(0.9)
            graph.replay()
            torch.cuda.synchronize()
            ids0, ids1 = bank_slots(table, requests, positions, topk, 128)
            expected = reference_attention(q.cpu(), prefix.cpu(), current.cpu(), ids0.cpu(), ids1.cpu(), 1 / 16, 512)
            torch.testing.assert_close(captured.cpu(), expected, rtol=0.015, atol=0.008)

    @unittest.skipUnless(os.getenv("HCU_PLUGIN_RUN_GPU_TESTS") == "1", "explicit GPU test opt-in")
    def test_real_checkpoint_channel_fp8_projection(self):
        from compressed_tensors.quantization import QuantizationArgs
        from safetensors import safe_open
        from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsLinearMethod
        from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8 import CompressedTensorsW8A8Fp8
        from lightop.quant.fp8 import per_token_quant_fp8

        config_path = os.environ.get("GLM_LOOP_CONFIG")
        if config_path is None:
            self.skipTest("GLM_LOOP_CONFIG must select a local checkpoint")
        root = Path(config_path).parent
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        prefix = "model.language_model.layers.26.self_attn.kv_b_proj."
        tensors = {}
        for suffix in ("weight", "weight_scale"):
            name = prefix + suffix
            with safe_open(root / index[name], framework="pt", device="cpu") as handle:
                tensors[suffix] = handle.get_tensor(name)
        weight, scale = tensors["weight"].cuda(), tensors["weight_scale"].cuda()
        self.assertEqual(weight.shape, (64 * (192 + 256), 512))
        self.assertEqual(scale.shape, (weight.shape[0], 1))
        scheme = CompressedTensorsW8A8Fp8(QuantizationArgs(num_bits=8, type="float", strategy="channel"), False)
        layer = nn.Module()
        layer.scheme = scheme
        method = CompressedTensorsLinearMethod(None)
        with torch.device("cuda"):
            method.create_weights(layer, 512, [weight.shape[0]], 512, weight.shape[0], torch.bfloat16,
                                  weight_loader=lambda *args, **kwargs: None)
        layer.weight.data.copy_(weight)
        layer.weight_scale.data.copy_(scale)
        method.process_weights_after_loading(layer)
        x = torch.randn(4, 512, device="cuda", dtype=torch.bfloat16)
        quantized, xscale = per_token_quant_fp8(x, dtype=torch.float8_e4m3fn)
        expected = ((quantized.float() * xscale) @ (weight.float() * scale).T).to(torch.bfloat16)
        actual = method.apply(layer, (quantized, xscale, torch.bfloat16))
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0.025, atol=0.025)
        print(json.dumps({"lane": "checkpoint_channel_fp8_kv_b", "shape": list(weight.shape),
                          "max_abs_error": (actual.float() - expected.float()).abs().max().item()}))


if __name__ == "__main__":
    from sglang.srt.plugins import load_plugins
    load_plugins()
    unittest.main()
