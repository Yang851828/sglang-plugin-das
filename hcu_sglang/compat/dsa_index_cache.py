from importlib.util import find_spec

if find_spec("sglang.kernels.ops.kvcache.dsa_index_k_cache") is not None:
    from sglang.kernels.ops.kvcache import dsa_index_k_cache as index_buf_accessor
else:
    from sglang.kernels.ops.attention.dsa import index_buf_accessor
