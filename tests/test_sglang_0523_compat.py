import importlib.util
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def load_compat():
    spec = importlib.util.spec_from_file_location(
        'sglang_0523_under_test', ROOT / 'hcu_sglang/compat/sglang_0523.py'
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Sglang0523CompatibilityTests(unittest.TestCase):
    def test_missing_module_does_not_hide_external_dependency_errors(self):
        module = load_compat()
        with patch.object(module, 'find_spec', side_effect=ModuleNotFoundError(name='torch')):
            with self.assertRaises(ModuleNotFoundError):
                module._missing('sglang.kernels.ops.old')
        with patch.object(module, 'find_spec', side_effect=ModuleNotFoundError(name='sglang.kernels.ops')):
            self.assertTrue(module._missing('sglang.kernels.ops.old'))

    def test_alias_reuses_canonical_module_and_preserves_existing_wrapper(self):
        module = load_compat()
        parent = ModuleType('compat_test_parent')
        canonical = ModuleType('compat_test_canonical')
        old = 'compat_test_parent.old'
        new = canonical.__name__
        wrapped = object()
        canonical.existing = wrapped
        canonical.source = object()
        kda = ModuleType('sglang.srt.layers.attention.linear.kda_backend')
        kda.kda_fused_decode_aiter_hip = object()
        modules = {parent.__name__: parent, new: canonical, kda.__name__: kda}
        exports = ((new, 'existing', new, 'source'), (new, 'restored', new, 'source'))
        with patch.dict(sys.modules, modules), \
             patch.object(module, '_MODULE_ALIASES', ((old, new),)), \
             patch.object(module, '_EXPORT_ALIASES', exports), \
             patch.object(module, 'find_spec', side_effect=lambda name: object() if name in sys.modules else None), \
             patch.object(module, 'import_module', side_effect=lambda name: sys.modules[name]):
            module.install()
            module.install()
            self.assertIs(sys.modules[old], canonical)
            self.assertIs(parent.old, canonical)
            self.assertIs(canonical.existing, wrapped)
            self.assertIs(canonical.restored, canonical.source)

    def test_loading_mapping_does_not_import_torch_or_vendor_libraries(self):
        before = set(sys.modules)
        load_compat()
        added = set(sys.modules) - before
        self.assertFalse(any(n.split('.')[0] in {'torch', 'triton', 'aiter', 'lightop'} for n in added))


if __name__ == '__main__':
    unittest.main()
