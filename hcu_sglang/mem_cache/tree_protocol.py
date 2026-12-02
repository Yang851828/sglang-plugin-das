from __future__ import annotations

import types
from sglang.srt.mem_cache.unified_cache import unified_tree_core as N
from hcu_sglang.utils.detection import is_hcu

class _TreeMethods:
    def _create_match_validators(self, params, match_device_only):
        return tuple(
            component.create_match_validator(match_device_only=match_device_only)
            for component in self.components
            if not params.return_full_match or component.component_type == BASE_COMPONENT_TYPE
        )

_REGISTERED = False


def register_hooks():
    global _REGISTERED
    if _REGISTERED or not is_hcu():
        return
    for name, raw in vars(_TreeMethods).items():
        if not isinstance(raw, types.FunctionType):
            continue
        fn = types.FunctionType(raw.__code__, vars(N), name,
                                raw.__defaults__, raw.__closure__)
        fn.__kwdefaults__ = raw.__kwdefaults__
        fn.__annotations__ = raw.__annotations__
        fn.__qualname__ = N.UnifiedTreeCore.__qualname__ + "." + name
        setattr(N.UnifiedTreeCore, name, fn)
    _REGISTERED = True
