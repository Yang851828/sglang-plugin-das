from importlib.util import find_spec

if find_spec("sglang.kernels.ops.kvcache.dsv4_c128_cleanup") is not None:
    from sglang.kernels.ops.kvcache.dsv4_c128_cleanup import (
        clear_unaccepted_c128_draft_states,
    )
else:
    from sglang.kernels.ops.attention.dsv4 import clear_unaccepted_c128_draft_states

if find_spec("sglang.kernels.ops.kvcache.dsv4_main_kv_store") is not None:
    from sglang.kernels.ops.kvcache import dsv4_main_kv_store as index_buf_accessor
else:
    from sglang.kernels.ops.attention.dsv4 import index_buf_accessor

NopeFp8RopeBf16Pack = index_buf_accessor.NopeFp8RopeBf16Pack
