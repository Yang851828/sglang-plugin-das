from importlib import import_module
from importlib.util import find_spec
import sys

_MODULE_ALIASES = (
    ("sglang.kernels.ops.attention.dsv4.elementwise", "sglang.kernels.ops.attention.dsv4.norm_rope"),
    ("sglang.kernels.ops.attention.dsa_metadata", "sglang.kernels.ops.attention.dsa.metadata"),
    ("sglang.kernels.ops.attention.dsa_kpool_metadata", "sglang.kernels.ops.attention.dsa.kpool_metadata"),
    ("sglang.kernels.ops.attention.dsa_kpool_metadata.decode", "sglang.kernels.ops.attention.dsa.kpool_metadata.decode"),
    ("sglang.kernels.ops.attention.dsa_kpool_metadata.draft_extend", "sglang.kernels.ops.attention.dsa.kpool_metadata.draft_extend"),
    ("sglang.kernels.ops.attention.dsa_kpool_metadata.verify", "sglang.kernels.ops.attention.dsa.kpool_metadata.verify"),
    ("sglang.kernels.ops.attention.fused_metadata_copy", "sglang.kernels.ops.attention.dsa.fused_metadata_copy"),
    ("sglang.kernels.ops.attention.fused_store_index_cache", "sglang.kernels.ops.kvcache.dsa_fused_store_index_cache"),
    ("sglang.kernels.ops.kvcache.kv_indices", "sglang.kernels.ops.attention.kv_indices"),
    ("sglang.kernels.ops.attention.deepseek_v4_rope", "sglang.kernels.ops.attention.dsv4.rope"),
)

_EXPORT_ALIASES = (
    ("sglang.kernels.ops.attention.dsa.kpool_metadata.decode", "fused_dsa_decode_metadata", "sglang.kernels.ops.attention.dsa.kpool_metadata.decode", "fused_dsa_decode_metadata_kpool"),
    ("sglang.kernels.ops.attention.dsa.kpool_metadata.draft_extend", "fused_dsa_draft_extend_metadata", "sglang.kernels.ops.attention.dsa.kpool_metadata.draft_extend", "fused_dsa_draft_extend_metadata_kpool"),
    ("sglang.kernels.ops.attention.dsa.kpool_metadata.verify", "fused_dsa_target_verify_metadata", "sglang.kernels.ops.attention.dsa.kpool_metadata.verify", "fused_dsa_target_verify_metadata_kpool"),
    ("sglang.kernels.ops.attention.dsv4.online_c128_mtp", "OnlineC128MTPController", "sglang.srt.layers.attention.dsv4.online_c128_mtp", "OnlineC128MTPController"),
    ("sglang.kernels.ops.attention.dsa.cp_split", "dsa_cp_interleave_q_seqs_kernel", "sglang.kernels.ops.attention.dsa.cp_split", "_dsa_cp_interleave_q_seqs_kernel"),
    ("sglang.kernels.ops.attention.dsa.dequant_k_cache", "dequantize_k_cache_paged", "sglang.kernels.ops.attention.dsa.dequant_k_cache", "dequantize_k_cache_paged_dsa"),
    ("sglang.kernels.ops.attention.dsa.dequant_k_cache", "gather_dequant_requant_fp8_paged", "sglang.kernels.ops.attention.dsa.dequant_k_cache", "gather_dequant_requant_fp8_paged_dsa"),
    ("sglang.srt.layers.attention.dsa_backend", "dequantize_k_cache_paged", "sglang.kernels.ops.attention.dsa.dequant_k_cache", "dequantize_k_cache_paged_dsa"),
    ("sglang.srt.layers.attention.dsa_backend", "gather_dequant_requant_fp8_paged", "sglang.kernels.ops.attention.dsa.dequant_k_cache", "gather_dequant_requant_fp8_paged_dsa"),
    ("sglang.kernels.ops.attention.utils", "seqlens_expand_triton", "sglang.kernels.ops.attention.pad", "seqlens_expand_triton"),
)


def _missing(name):
    try:
        return find_spec(name) is None
    except ModuleNotFoundError as exc:
        if exc.name and (name == exc.name or name.startswith(exc.name + ".")):
            return True
        raise


def install():
    missing = [(old, new) for old, new in _MODULE_ALIASES if _missing(old)]
    for old, new in missing:
        module = import_module(new)
        parent, name = old.rsplit(".", 1)
        sys.modules[old] = module
        setattr(import_module(parent), name, module)
    for owner, name, source, source_name in _EXPORT_ALIASES:
        module = import_module(owner)
        if not hasattr(module, name):
            setattr(module, name, getattr(import_module(source), source_name))
    owner = import_module("sglang.srt.layers.attention.linear.kda_backend")
    if not hasattr(owner, "kda_fused_decode_aiter_hip"):
        owner.kda_fused_decode_aiter_hip = import_module(
            "sglang.kernels.ops.attention.kda_fused_decode_aiter_hip"
        )
