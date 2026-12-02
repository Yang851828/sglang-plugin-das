from __future__ import annotations

import torch

from hcu_sglang.layers.attention.glm5_next.dsa_backend import NativeSparseAttnBackend
from hcu_sglang.layers.attention.glm5_next.topk_transform import TopkTransformMethod
from .attention import bank_slots, query_request_rows, sparse_mla_banks


class GlmLoopSparseAttnBackend(NativeSparseAttnBackend):
    def __init__(self, runner, *args, **kwargs):
        super().__init__(runner, *args, **kwargs)
        if self.token_to_kv_pool.dtype != torch.bfloat16 or self.dsa_kv_cache_store_fp8:
            raise ValueError("GLM Loop HCU currently requires BF16 KV; FP8 model weights remain supported")
        if self.dsa_index_kpool != 1:
            raise ValueError("GLM Loop HCU requires index_kpool=1")
        if self.dsa_index_topk != 2048:
            raise ValueError("GLM Loop HCU requires index_topk=2048")
        self.use_fused_topk = False

    def _use_fused_topk(self, forward_batch):
        return False

    def set_dsa_prefill_impl(self, forward_batch=None):
        super().set_dsa_prefill_impl(forward_batch)
        self.use_mha = False

    def get_topk_transform_method(self, forward_mode=None):
        return TopkTransformMethod.PAGED

    def _forward_loop(self, q, k, v, layer, forward_batch, save_kv_cache, q_rope, k_rope, topk_indices):
        if topk_indices is None:
            raise RuntimeError("GLM Loop later-cycle attention requires its paired cycle-0 Top-K")
        if k is not None and save_kv_cache:
            self.token_to_kv_pool.set_mla_kv_buffer(layer, forward_batch.out_cache_loc, k, k_rope)
        rows = q.shape[0]
        if q_rope is not None:
            query = torch.cat((q.view(rows, layer.tp_q_head_num, layer.v_head_dim), q_rope), dim=-1)
        else:
            query = q.view(rows, layer.tp_q_head_num, layer.head_dim)
        requests = query_request_rows(forward_batch, rows, query.device)
        positions = forward_batch.positions[:rows]
        prefix_slots, current_slots = bank_slots(
            self.req_to_token_pool.req_to_token,
            requests,
            positions,
            topk_indices,
            layer.loop_window,
        )
        prefix = self.token_to_kv_pool.get_key_buffer(layer.loop_prefix_layer_id).view(-1, layer.head_dim)
        current = self.token_to_kv_pool.get_key_buffer(layer.layer_id).view(-1, layer.head_dim)
        output = sparse_mla_banks(query, prefix, current, prefix_slots, current_slots, layer.scaling, layer.v_head_dim)
        return output.reshape(rows, layer.tp_q_head_num * layer.v_head_dim)

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True,
                       q_rope=None, k_rope=None, topk_indices=None, **kwargs):
        if not hasattr(layer, "loop_prefix_layer_id"):
            return super().forward_extend(q, k, v, layer, forward_batch, save_kv_cache,
                                          q_rope=q_rope, k_rope=k_rope, topk_indices=topk_indices, **kwargs)
        if kwargs.get("attn_sink") is not None or kwargs.get("cos_sin_cache") is not None:
            raise ValueError("GLM Loop HCU requires explicit RoPE and no attention sink")
        return self._forward_loop(q, k, v, layer, forward_batch, save_kv_cache, q_rope, k_rope, topk_indices)

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True,
                       q_rope=None, k_rope=None, topk_indices=None, **kwargs):
        if not hasattr(layer, "loop_prefix_layer_id"):
            return super().forward_decode(q, k, v, layer, forward_batch, save_kv_cache,
                                          q_rope=q_rope, k_rope=k_rope, topk_indices=topk_indices, **kwargs)
        if kwargs.get("attn_sink") is not None or kwargs.get("cos_sin_cache") is not None:
            raise ValueError("GLM Loop HCU requires explicit RoPE and no attention sink")
        return self._forward_loop(q, k, v, layer, forward_batch, save_kv_cache, q_rope, k_rope, topk_indices)
