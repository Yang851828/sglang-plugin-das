from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

def load_integration():
    package = ModuleType("glm_loop_resolution_fixture")
    package.__path__ = []
    config = ModuleType(package.__name__ + ".config")
    for name in ("GlmLoopConfig", "GlmLoopTextConfig", "GlmLoopVisionConfig"):
        setattr(config, name, type(name, (), {}))
    config.is_glm_loop_config = lambda value: value.model_type == "glm_loop"
    path = Path(__file__).resolve().parents[1] / "hcu_sglang/models/glm_loop/integration.py"
    spec = importlib.util.spec_from_file_location(package.__name__ + ".integration", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {package.__name__: package, config.__name__: config}):
        spec.loader.exec_module(module)
    return module


integration = load_integration()


class GlmLoopMtpResolutionTests(unittest.TestCase):
    def resolve(self, **changes):
        values = dict(model_path="model", speculative_draft_model_path="model",
                      speculative_algorithm="EAGLE", speculative_eagle_topk=1,
                      revision=None, speculative_draft_model_revision=None)
        values.update(changes)
        args = SimpleNamespace(**values)
        calls = []
        base = ModuleType("sglang.srt.arg_groups.model_override_base")
        overrides = ModuleType("sglang.srt.arg_groups.overrides")
        config = SimpleNamespace(hf_config=SimpleNamespace(
            model_type="glm_loop", text_config=SimpleNamespace(
                index_topk=2048, num_nextn_predict_layers=1, index_share_for_mtp_iteration=False)))

        def previous(actual):
            self.assertIs(actual, args)
            calls.append("previous")
            return 7

        def model_config_of(actual):
            self.assertIs(actual, args)
            self.assertEqual(calls, ["previous"])
            return config

        base.model_config_of = model_config_of
        overrides.resolving_view = lambda actual: actual
        with patch.dict(sys.modules, {base.__name__: base, overrides.__name__: overrides}):
            return integration.resolve_model(args, previous)

    def test_native_default_and_matching_revisions_keep_previous_result(self):
        for target, draft in ((None, None), (None, "main"), ("main", None),
                              ("main", "main"), ("release", "release")):
            with self.subTest(target=target, draft=draft):
                self.assertEqual(self.resolve(revision=target, speculative_draft_model_revision=draft), 7)

    def test_different_checkpoint_revisions_are_rejected(self):
        for target, draft in (("release", None), (None, "release"),
                              ("release-a", "release-b")):
            with self.subTest(target=target, draft=draft):
                with self.assertRaisesRegex(ValueError, "speculative_draft_model_revision"):
                    self.resolve(revision=target, speculative_draft_model_revision=draft)

    def test_target_without_speculation_does_not_check_draft_revision(self):
        self.assertEqual(self.resolve(speculative_algorithm=None, revision="release"), 7)

    def test_other_draft_checkpoint_and_branching_remain_rejected(self):
        for changes, field in (({"speculative_draft_model_path": "other"}, "speculative_draft_model_path"),
                               ({"speculative_eagle_topk": 2}, "speculative_eagle_topk")):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    self.resolve(**changes)


if __name__ == "__main__":
    unittest.main()
