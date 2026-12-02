# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
from __future__ import annotations

import re
import weakref
from typing import Iterable, Iterator, List, Optional, Tuple

import torch
from torch import nn

from .config import LAYER_NAME_RE, GlmLoopLayout, normalize_glm_loop_weight_name

_GATE_RE = re.compile(r"^loop_region_gate_(\d+)_(\d+)\.(weight|bias)$")
_DAMP_GATE_RE = re.compile(r"^model\.loop_damp_gates\.(\d+)\.(weight|bias)$")
_MODULE_REGISTRIES = frozenset(("_parameters", "_buffers", "_modules", "_non_persistent_buffers_set"))

def remap_glm_loop_weight_name(name: str, layout: GlmLoopLayout) -> Optional[str]:
    """Map one checkpoint tensor name into the expanded-slot namespace.

    Returns ``None`` for the target-side MTP/NextN keys (physical layer id at
    or past ``physical_layers``); they are filtered before the coda shift, so
    a physical layer 78 cannot masquerade as effective slot 78 (a later-cycle
    slot).
    """
    name = normalize_glm_loop_weight_name(name)

    gate_match = _GATE_RE.match(name)
    if gate_match is not None:
        region, cycle, param = gate_match.groups()
        if int(region) != 1:
            raise ValueError(f"GLM LoopLM gate region must be 1, got {name!r}")
        if int(cycle) >= layout.cycles:
            raise ValueError(
                f"GLM LoopLM gate cycle {cycle} exceeds loop_cycles="
                f"{layout.cycles} in {name!r}"
            )
        return f"model.loop_damp_gates.{cycle}.{param}"

    layer_match = LAYER_NAME_RE.match(name)
    if layer_match is None:
        return name
    physical, suffix = int(layer_match.group(1)), layer_match.group(2)
    if physical >= layout.physical_layers:
        return None
    first_coda_physical = layout.first_cycle_start + layout.loop_layers
    if physical >= first_coda_physical:
        return f"model.layers.{physical + layout.coda_shift}.{suffix}"
    return name


def iter_glm_loop_weights(
    weights: Iterable[Tuple[str, object]], layout: GlmLoopLayout
) -> Iterator[Tuple[str, object]]:
    """Wrap a ``(name, tensor)`` iterator with LoopLM name remapping."""
    for name, loaded_weight in weights:
        remapped = remap_glm_loop_weight_name(name, layout)
        if remapped is None:
            continue
        yield remapped, loaded_weight


def iter_glm_loop_nextn_weights(
    weights: Iterable[Tuple[str, object]], layout: GlmLoopLayout
) -> Iterator[Tuple[str, object]]:
    """Keep only the MTP/NextN layer, renamed to the draft's own layer id.

    The draft module is built as a single layer, so the checkpoint's physical
    MTP id becomes the effective id the draft was constructed with.
    """
    prefix = f"model.layers.{layout.physical_layers}."
    effective_prefix = f"model.layers.{layout.effective_layers}."
    for name, loaded_weight in weights:
        normalized = normalize_glm_loop_weight_name(name)
        if normalized.startswith(prefix):
            yield effective_prefix + normalized[len(prefix) :], loaded_weight


def glm_loop_damp_gate_cycles(weight_names: Iterable[str]) -> set:
    """Cycles whose damp gate the checkpoint supplies, by remapped name."""
    seen: dict = {}
    for name in weight_names:
        match = _DAMP_GATE_RE.match(name)
        if match is not None:
            seen.setdefault(int(match.group(1)), set()).add(match.group(2))
    complete = set()
    for cycle, params in seen.items():
        if params != {"weight", "bias"}:
            raise ValueError(
                f"GLM LoopLM damp gate {cycle} is incomplete: loaded "
                f"{sorted(params)}, need weight and bias"
            )
        complete.add(cycle)
    return complete


class GlmLoopSlot:
    """One effective slot's part in the Top-K schedule.

    A prelude or coda slot keeps the plain adjacent chain. A cycle-0 slot
    publishes the Top-K it attended for its paired later-cycle slots, and a
    later-cycle slot reads that instead of running the indexer.
    """

    __slots__ = (
        "_state",
        "_offset",
        "_index_topk",
        "_slot",
        "is_cycle0",
        "is_later_cycle",
        "_is_last_cycle",
    )

    def __init__(
        self,
        state: GlmLoopState,
        *,
        slot: int,
        offset: int = 0,
        index_topk: int = 0,
        is_cycle0: bool = False,
        is_later_cycle: bool = False,
        is_last_cycle: bool = False,
    ):
        self._state = state
        self._slot = slot
        self._offset = offset
        self._index_topk = index_topk
        self.is_cycle0 = is_cycle0
        self.is_later_cycle = is_later_cycle
        self._is_last_cycle = is_last_cycle

    def before(self, prev_topk_indices: Optional[torch.Tensor]):
        """The Top-K this slot attends: its paired snapshot, or the chain's."""
        if not self.is_later_cycle:
            return prev_topk_indices
        paired = self._state.cycle0_topk[self._offset]
        if paired is None:
            raise RuntimeError(
                f"GLM LoopLM slot {self._slot} has no cycle-0 Top-K to reuse "
                f"for loop offset {self._offset}"
            )
        return paired

    def after(
        self,
        topk_indices: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ):
        """The Top-K this slot hands to the next one, publishing cycle 0's."""
        if self.is_cycle0:
            anchor = _cycle0_topk(
                topk_indices,
                forward_batch=forward_batch,
                index_topk=self._index_topk,
                slot=self._slot,
            )
            self._state.cycle0_topk[self._offset] = anchor
            return anchor
        if not self.is_later_cycle:
            return topk_indices
        # The value a later cycle produces is never the next slot's input: its
        # successor is either another paired slot or a full indexer layer.
        paired = self._state.cycle0_topk[self._offset]
        if self._is_last_cycle:
            self._state.cycle0_topk[self._offset] = None
        return paired


def damp_beta(gate: nn.Module, cycle_input: torch.Tensor) -> torch.Tensor:
    """Per-token damp coefficient ``beta = sigmoid(gate(rms_norm(x)))``.

    The RMSNorm before the gate is parameter-free and takes no explicit eps,
    matching the training reference (torch picks the dtype default rather than
    the transformer's rms_norm_eps).
    """
    gate_input = torch.nn.functional.rms_norm(cycle_input, (cycle_input.size(-1),))
    return torch.sigmoid(gate(gate_input))


def blend_cycle_output(
    cycle_output: torch.Tensor,
    cycle_input: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
) -> torch.Tensor:
    """Commit one loop cycle: ``x_{k+1} = x_k + beta_k * (z_k - x_k)``."""
    if cycle_input is None or beta is None:
        raise RuntimeError("GLM LoopLM cycle commit is missing its input or beta")
    return cycle_input + beta * (cycle_output - cycle_input)


def alias_module_parameters(dst: nn.Module, src: nn.Module) -> None:
    """Point every registered Parameter of ``dst`` at ``src``'s Parameter.

    Only parameters are shared; the module objects (and so layer ids,
    RadixAttention state and KV cache layer ids) stay independent.
    ``remove_duplicate=False`` keeps every registration path, so a parameter
    reachable under two attribute names is aliased under both.
    """
    src_params = {
        name: parameter
        for name, parameter in src.named_parameters(remove_duplicate=False)
        if not (name.startswith("self_attn.indexer.") and dst.self_attn.indexer is None)
    }
    dst_params = dict(dst.named_parameters(remove_duplicate=False))
    if src_params.keys() != dst_params.keys():
        raise RuntimeError(
            "GLM LoopLM alias layers have different parameter trees: "
            f"src={sorted(src_params.keys())} dst={sorted(dst_params.keys())}"
        )
    for name, parameter in src_params.items():
        parent_name, _, leaf_name = name.rpartition(".")
        parent = dst.get_submodule(parent_name) if parent_name else dst
        setattr(parent, leaf_name, parameter)


def _sync_moe_correction_bias(layer: nn.Module) -> None:
    """Re-point the router-bias copies that ``named_parameters()`` cannot see.

    ``DeepseekV2MoE.__init__`` captures ``gate.e_score_correction_bias`` in the
    TopK config and, on a2a backends, as a plain ``.data`` reference. Both
    still point at the alias layer's own uninitialized tensor after
    ``alias_module_parameters``, and the loader never fills it: the
    later-cycle names never appear after the weight remap.
    """
    mlp = layer.mlp
    gate = getattr(mlp, "gate", None)
    gate_bias = getattr(gate, "e_score_correction_bias", None)
    if gate_bias is None:
        return
    topk = getattr(mlp, "topk", None)
    topk_config = getattr(topk, "topk_config", None)
    if topk_config is not None and topk_config.correction_bias is not None:
        topk_config.correction_bias = gate_bias
    if getattr(mlp, "correction_bias", None) is not None:
        mlp.correction_bias = gate_bias.data


class GlmLoopSharedSlots:
    """The loop's parameter sharing, as the loader's weight-sharing contract.

    The quantization postprocess must run once per physical layer: re-running
    it on an alias would transform the shared storage twice. Alias modules
    carry ``quantized_parameters_are_shared``, which the loader's module walk
    skips. :meth:`snapshot_sources` records the source modules before the
    postprocess and :meth:`rebind` then hands each alias whatever the
    postprocess changed: replaced Parameters, new scale buffers, and the plain
    attributes a kernel backend materializes once per layer.
    """

    def __init__(self, layers: nn.ModuleList, layout: GlmLoopLayout) -> None:
        self._layers = layers
        self._alias_pairs = layout.alias_pairs
        self._source_states: Optional[dict] = None
        for dst_slot, _ in self._alias_pairs:
            for module in layers[dst_slot].modules():
                module.quantized_parameters_are_shared = True

    def snapshot_sources(self) -> None:
        """Record each quantized source module once the checkpoint is loaded."""
        self._source_states = {}
        for _, src_slot in self._alias_pairs:
            for src in self._layers[src_slot].modules():
                if getattr(src, "quant_method", None) is not None:
                    self._source_states[id(src)] = (
                        dict(vars(src)),
                        dict(vars(src.quant_method)),
                    )

    def rebind(self) -> None:
        if self._source_states is None:
            raise RuntimeError(
                "GLM LoopLM alias rebind needs the pre-postprocess snapshot "
                "that load_weights takes"
            )
        for dst_slot, src_slot in self._alias_pairs:
            src_layer, dst_layer = self._layers[src_slot], self._layers[dst_slot]
            # Later cycles reuse Top-K and have no indexer, even when their
            # paired cycle-0 layer owns one.
            for name, dst in dst_layer.named_modules():
                src = src_layer.get_submodule(name) if name else src_layer
                # Copy the registration dicts, not the module: layer ids,
                # streams and KV cache layer ids stay independent.
                dst._parameters = src._parameters.copy()
                if getattr(src, "quant_method", None) is None:
                    continue
                if type(src.quant_method) is not type(dst.quant_method):
                    raise RuntimeError(
                        f"GLM LoopLM quantization differs across aliases at {name}"
                    )
                dst._buffers = src._buffers.copy()
                dst._non_persistent_buffers_set = src._non_persistent_buffers_set.copy()
                module_state, method_state = self._source_states[id(src)]
                _mirror_changed_attributes(dst, src, module_state)
                _mirror_changed_attributes(
                    dst.quant_method, src.quant_method, method_state
                )
                if hasattr(src, "w13_weight") and hasattr(src, "w2_weight"):
                    peers = [entry() for entry in getattr(src, "_hcu_shared_moe_aliases", ()) if entry() is not None]
                    for module in (src, dst):
                        if all(peer is not module for peer in peers):
                            peers.append(module)
                    references = tuple(weakref.ref(module) for module in peers)
                    for module in peers:
                        module._hcu_shared_moe_aliases = references
                dispatcher = getattr(dst, "dispatcher", None)
                if dispatcher is not None:
                    dispatcher.set_quant_config(src.dispatcher.quant_config)
            _sync_moe_correction_bias(dst_layer)
            _sync_mla_derived_tensors(dst_layer.self_attn, src_layer.self_attn)
        self._source_states = None


def _mirror_changed_attributes(dst, src, before: dict) -> None:
    """Give ``dst`` every plain attribute ``src`` gained or rebound since ``before``."""
    for key, value in vars(src).items():
        if key in _MODULE_REGISTRIES:
            continue
        if key not in before or before[key] is not value:
            vars(dst)[key] = value


def _sync_mla_derived_tensors(dst_attn: nn.Module, src_attn: nn.Module) -> None:
    """Share the post-load MLA tensors derived from ``kv_b_proj.weight``.

    The parent loader derives them only for slots whose weights appear in the
    checkpoint; an alias holds the shared ``kv_b_proj`` Parameter but its own
    derived tensors stay None.
    """
    for attr in ("w_kc", "w_vc", "w_scale", "w_scale_k", "w_scale_v"):
        setattr(dst_attn, attr, getattr(src_attn, attr))
    dst_attn.use_deep_gemm_bmm = src_attn.use_deep_gemm_bmm


def _cycle0_topk(
    topk_indices: Optional[torch.Tensor],
    *,
    forward_batch: ForwardBatch,
    index_topk: int,
    slot: int,
) -> torch.Tensor:
    """The cycle-0 anchor its paired later-cycle slots read.

    Every Top-K backend returns a freshly allocated tensor that no later call
    writes to, so holding the reference keeps the anchor intact.
    """
    if topk_indices is None:
        if forward_batch.forward_mode.is_idle():
            # An idle DP rank has no query to select Top-K for, but still runs
            # every slot for the MoE collectives; the paired cycles take this
            # empty selection through their normal reuse path.
            return torch.empty(
                (0, index_topk),
                dtype=torch.int32,
                device=forward_batch.input_ids.device,
            )
        raise RuntimeError(f"GLM LoopLM cycle-0 slot {slot} returned no Top-K")
    return topk_indices
