from __future__ import annotations

import copy

import torch
from torch import nn
from transformers.models.glm4v.configuration_glm4v import Glm4vVisionConfig

from hcu_sglang.models.glm5_next.model import (
    Glm5NextForConditionalGeneration,
    ModelNextDecoderLayer,
    ModelNextForCausalLM,
    ModelNextModel,
)
from .config import resolve_glm_loop_layout
from .sharing import (
    GlmLoopSharedSlots,
    GlmLoopSlot,
    alias_module_parameters,
    blend_cycle_output,
    damp_beta,
    glm_loop_damp_gate_cycles,
    iter_glm_loop_weights,
    _sync_moe_correction_bias,
)


def materialize_mla_weights(attention):
    weight = attention.kv_b_proj.weight
    expected = (attention.num_local_heads * (attention.qk_nope_head_dim + attention.v_head_dim), attention.kv_lora_rank)
    if tuple(weight.shape) == expected[::-1]:
        weight = weight.T
    if tuple(weight.shape) != expected:
        raise ValueError(f"GLM Loop MLA weight shape {tuple(weight.shape)} differs from {expected}")
    if weight.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
        scale = attention.kv_b_proj.weight_scale
        if scale.numel() != expected[0]:
            raise ValueError("GLM Loop FP8 MLA requires one scale per output channel")
        decoded = (weight.float() * scale.reshape(-1, 1).float()).to(torch.bfloat16)
    elif weight.dtype == torch.bfloat16:
        decoded = weight
    else:
        raise ValueError(f"GLM Loop MLA weight dtype {weight.dtype} is not supported")
    key, value = decoded.unflatten(0, (attention.num_local_heads, attention.qk_nope_head_dim + attention.v_head_dim)).split(
        (attention.qk_nope_head_dim, attention.v_head_dim), dim=1)
    attention.w_kc = key.transpose(1, 2).contiguous().transpose(1, 2)
    attention.w_vc = value.contiguous().transpose(1, 2)
    attention.w_scale = 1.0
    attention.w_scale_k = None
    attention.w_scale_v = None
    attention.use_deep_gemm_bmm = False


class GlmLoopState:
    def __init__(self, layout):
        self.cycle0_topk = [None] * layout.loop_layers
        self.cycle_input = None
        self.beta = None

    def reset(self):
        self.cycle0_topk = [None] * len(self.cycle0_topk)
        self.cycle_input = None
        self.beta = None


class GlmLoopDecoderLayer(ModelNextDecoderLayer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.layer_communicator.requires_materialized_residual = True
        self.loop_region_entry = False

    def forward(
        self,
        positions,
        hidden_states,
        forward_batch,
        residual,
        zero_allocator=None,
        gemm_output_zero_allocator=None,
        prev_topk_indices=None,
        next_full_attention_layer_id=None,
    ):
        if self.loop_region_entry:
            hidden_states = self._enter_region(hidden_states, residual)
            residual = None
        attended_topk = self.loop_slot.before(prev_topk_indices)
        hidden_states, residual, topk = super().forward(
            positions,
            hidden_states,
            forward_batch,
            residual,
            zero_allocator,
            gemm_output_zero_allocator,
            prev_topk_indices=attended_topk,
            next_full_attention_layer_id=next_full_attention_layer_id,
        )
        return hidden_states, residual, self.loop_slot.after(topk, forward_batch)

    def _enter_region(self, hidden_states, residual):
        layout, state = self.loop_layout, self.loop_state
        if getattr(hidden_states, "_sglang_needs_allreduce_fusion", False):
            raise RuntimeError("GLM Loop damp boundaries require a materialized FFN reduction")
        if residual is not None:
            hidden_states = hidden_states + residual
        if self.layer_id != layout.first_cycle_start:
            hidden_states = blend_cycle_output(hidden_states, state.cycle_input, state.beta)
        if self.layer_id < layout.first_coda_slot:
            cycle = layout.cycle_index(self.layer_id)
            state.beta = damp_beta(self.loop_damp_gates[cycle], hidden_states)
            state.cycle_input = hidden_states
            hidden_states = hidden_states.clone()
        else:
            state.cycle_input = None
            state.beta = None
        return hidden_states


class GlmLoopModel(ModelNextModel):
    def __init__(self, config, quant_config=None, prefix=""):
        self.loop_layout = resolve_glm_loop_layout(config)
        if self.loop_layout is None:
            raise ValueError("GLM Loop requires the checkpoint loop layout")
        self._loop_alias_sources = {}
        self._loop_alias_of = dict(self.loop_layout.alias_pairs)
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self._loop_alias_sources.clear()
        self.loop_state = GlmLoopState(self.loop_layout)
        self.loop_damp_gates = (
            nn.ModuleList([
                nn.Linear(config.hidden_size, 1, bias=True)
                for _ in range(self.loop_layout.cycles)
            ]) if self.loop_layout.cycles > 1 else None
        )
        self._configure_loop_slots()
        self.shared_slots = GlmLoopSharedSlots(self.layers, self.loop_layout)

    def _build_layer(self, idx, prefix, quant_config):
        layer = GlmLoopDecoderLayer(
            config=self.config,
            layer_id=idx,
            quant_config=quant_config,
            prefix=prefix,
            alt_stream=self.alt_stream,
        )
        source = self._loop_alias_of.get(idx)
        if source is not None:
            alias_module_parameters(layer, self._loop_alias_sources[source])
            _sync_moe_correction_bias(layer)
        elif self.loop_layout.is_loop_slot(idx):
            self._loop_alias_sources[idx] = layer
        return layer

    def _configure_loop_slots(self):
        layout = self.loop_layout
        for slot, layer in enumerate(self.layers):
            layer.loop_state = self.loop_state
            layer.loop_layout = layout
            object.__setattr__(layer, "loop_damp_gates", self.loop_damp_gates)
            layer.loop_region_entry = layout.cycles > 1 and slot in layout.region_boundaries
            cycle = layout.cycle_index(slot) if layout.cycles > 1 and layout.is_loop_slot(slot) else None
            offset = layout.loop_offset(slot) if cycle is not None else 0
            layer.loop_slot = GlmLoopSlot(
                self.loop_state,
                slot=slot,
                offset=offset,
                index_topk=self.config.index_topk,
                is_cycle0=cycle == 0,
                is_later_cycle=cycle is not None and cycle > 0,
                is_last_cycle=cycle == layout.cycles - 1,
            )
            attn = layer.self_attn
            attn.loop_force_mla = True
            attn.loop_return_topk = cycle == 0
            attn.attn_mqa.loop_attention = True
            if cycle is not None and cycle > 0:
                attn.attn_mqa.loop_prefix_layer_id = layout.first_cycle_start + offset
                attn.attn_mqa.loop_window = self.config.loop_swa_window

    def forward(self, input_ids, positions, forward_batch, input_embeds=None, pp_proxy_tensors=None):
        try:
            return super().forward(input_ids, positions, forward_batch, input_embeds=input_embeds,
                                   pp_proxy_tensors=pp_proxy_tensors)
        finally:
            self.loop_state.reset()


def flatten_config(config):
    text = copy.copy(getattr(config, "text_config", config))
    for key in (
        "image_token_id", "video_token_id", "image_start_token_id", "image_end_token_id",
        "video_start_token_id", "video_end_token_id", "encoder_only", "language_only",
    ):
        if hasattr(config, key):
            setattr(text, key, getattr(config, key))
    vision = getattr(config, "vision_config", None)
    if vision is not None:
        text.vision_config = Glm4vVisionConfig(**vision.to_dict())
    text.full_attention_layer_ids = list(range(text.num_hidden_layers))
    text.linear_layer_ids = []
    text.language_only = bool(getattr(config, "language_only", False) or getattr(config, "language_model_only", False))
    return text


class GlmLoopForConditionalGeneration(Glm5NextForConditionalGeneration):
    @staticmethod
    def shared_experts_fusion_disable_reason(config, quant_config):
        return "GLM Loop HCU currently uses separate shared experts."

    def __init__(self, config, quant_config=None, prefix=""):
        self.loop_layout = resolve_glm_loop_layout(config)
        if self.loop_layout is None:
            raise ValueError("GLM Loop requires the checkpoint loop layout")
        self._mla_weight_names = None
        super().__init__(flatten_config(config), quant_config=quant_config, prefix=prefix)

    def _build_model(self, config, quant_config, prefix):
        return GlmLoopModel(config, quant_config=quant_config, prefix=prefix)

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, pp_proxy_tensors=None):
        if self.config.language_only and getattr(forward_batch, "mrope_positions", None) is None:
            return ModelNextForCausalLM.forward(self, input_ids, positions, forward_batch,
                                               input_embeds=input_embeds, pp_proxy_tensors=pp_proxy_tensors)
        return super().forward(input_ids, positions, forward_batch,
                               input_embeds=input_embeds, pp_proxy_tensors=pp_proxy_tensors)

    def post_load_weights(self, is_nextn=False, weight_names=None):
        self._mla_weight_names = weight_names
        if is_nextn:
            raise ValueError("GLM Loop draft heads require a dedicated draft architecture")
        alias_slots = {destination for destination, source in self.loop_layout.alias_pairs}
        for slot, layer in enumerate(self.model.layers):
            if slot not in alias_slots:
                materialize_mla_weights(layer.self_attn)

    def rebind_shared_parameters(self):
        if self.model is None:
            return
        self.post_load_weights(is_nextn=False, weight_names=self._mla_weight_names)
        self.model.shared_slots.rebind()

    def load_weights(self, weights, is_nextn=False, params_dict=None, is_eagle=False):
        if is_nextn or is_eagle:
            raise ValueError("GLM Loop draft heads require a dedicated draft architecture")
        gate_names = set()

        def remapped():
            for name, weight in iter_glm_loop_weights(weights, self.loop_layout):
                if name.startswith("model.loop_damp_gates."):
                    gate_names.add(name)
                yield name, weight

        result = super().load_weights(remapped(), params_dict=params_dict)
        if self.loop_layout.cycles > 1:
            if glm_loop_damp_gate_cycles(gate_names) != set(range(self.loop_layout.cycles)):
                raise RuntimeError("GLM Loop checkpoint must supply every damp gate weight and bias")
        if self.model is not None:
            self.model.shared_slots.snapshot_sources()
        return result
