from __future__ import annotations

import torch


def sparse_mla_banks(query, prefix, current, prefix_slots, current_slots, scale, value_dim):
    if query.ndim != 3 or prefix.ndim != 2 or current.ndim != 2:
        raise ValueError("GLM Loop MLA expects [queries, heads, dim] and [slots, dim] banks")
    if prefix.shape[1] != query.shape[-1] or current.shape[1] != query.shape[-1]:
        raise ValueError("GLM Loop MLA query and KV dimensions differ")
    if not 0 < value_dim <= query.shape[-1]:
        raise ValueError("Invalid GLM Loop latent value dimension")
    if any(slots.ndim != 2 or slots.shape[0] != query.shape[0] for slots in (prefix_slots, current_slots)):
        raise ValueError("GLM Loop bank indices must have one row per query")
    if any(slots.dtype not in (torch.int32, torch.int64) for slots in (prefix_slots, current_slots)):
        raise TypeError("GLM Loop bank indices must be integers")
    if not (query.device == prefix.device == current.device == prefix_slots.device == current_slots.device):
        raise ValueError("GLM Loop query, banks and indices must share a device")
    result = torch.empty((*query.shape[:2], value_dim), dtype=query.dtype, device=query.device)
    for start in range(0, query.shape[0], 4):
        stop = min(start + 4, query.shape[0])
        banks, masks = [], []
        for pool, indices in ((prefix, prefix_slots), (current, current_slots)):
            indices = indices[start:stop]
            valid = (indices >= 0) & (indices < pool.shape[0])
            gathered = pool[indices.clamp(0, pool.shape[0] - 1).long()]
            banks.append(torch.where(valid[..., None], gathered, 0).float())
            masks.append(valid)
        kv = torch.cat(banks, dim=1)
        valid = torch.cat(masks, dim=1)
        scores = torch.einsum("qhd,qkd->qhk", query[start:stop].float(), kv) * scale
        scores.masked_fill_(~valid[:, None, :], float("-inf"))
        probs = torch.nan_to_num(scores.softmax(-1), nan=0.0)
        output = torch.einsum("qhk,qkv->qhv", probs, kv[..., :value_dim])
        result[start:stop].copy_(output.to(query.dtype))
    return result


def query_request_rows(forward_batch, rows, device):
    requests = forward_batch.req_pool_indices
    if forward_batch.forward_mode.is_decode_or_idle():
        if requests.numel() != rows:
            raise ValueError("GLM Loop decode query/request rows differ")
        return requests.long()
    if forward_batch.forward_mode.is_target_verify():
        width = forward_batch.spec_info.draft_token_num
        if width <= 0 or requests.numel() * width != rows:
            raise ValueError("GLM Loop verify query/request rows differ")
        return torch.repeat_interleave(requests, width, output_size=rows).long()
    lengths = getattr(forward_batch, "extend_seq_lens", None)
    if lengths is None:
        raise ValueError("GLM Loop extend requires per-request query lengths")
    return torch.repeat_interleave(requests, lengths, output_size=rows).long()


def bank_slots(req_to_token, request_rows, positions, logical_topk, window):
    if positions.ndim != 1 or positions.shape[0] != request_rows.shape[0]:
        raise ValueError("GLM Loop window uses one sequential position per query")
    if logical_topk.ndim != 2 or logical_topk.shape[0] != positions.shape[0]:
        raise ValueError("GLM Loop Top-K/query rows differ")
    if window <= 0:
        raise ValueError("GLM Loop window must be positive")
    request_valid = (request_rows >= 0) & (request_rows < req_to_token.shape[0])
    requests = request_rows.clamp(0, req_to_token.shape[0] - 1)
    selected_valid = (logical_topk >= 0) & (logical_topk <= positions[:, None])
    selected_valid &= logical_topk < req_to_token.shape[1]
    selected = req_to_token[
        requests[:, None], logical_topk.clamp(0, req_to_token.shape[1] - 1).long()
    ]
    selected = torch.where(selected_valid & request_valid[:, None] & (selected > 0), selected, -1)
    offsets = torch.arange(window, device=positions.device)
    columns = positions[:, None] - window + 1 + offsets[None, :]
    valid = (columns >= 0) & (columns < req_to_token.shape[1]) & request_valid[:, None]
    current = req_to_token[requests[:, None], columns.clamp(0, req_to_token.shape[1] - 1).long()]
    current = torch.where(valid & (current > 0), current, -1)
    return selected, current
