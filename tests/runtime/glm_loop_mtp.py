from __future__ import annotations

from types import SimpleNamespace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from hcu_sglang.models.glm_loop.attention import bank_slots, query_request_rows
from hcu_sglang.models.glm_loop.config import GlmLoopConfig, resolve_glm_loop_layout
from hcu_sglang.models.glm_loop.sharing import iter_glm_loop_nextn_weights


class GlmLoopMtpTests(unittest.TestCase):
    def test_public_draft_loader_resolves_owned_head_and_mla_shapes(self):
        from sglang.srt.configs.model_config import AttentionArch, ModelConfig
        from sglang.srt.model_loader.utils import get_model_architecture
        with tempfile.TemporaryDirectory() as directory:
            config = GlmLoopConfig(architectures=["GlmLoopForConditionalGeneration"])
            Path(directory, "config.json").write_text(json.dumps(config.to_dict()))
            draft = ModelConfig(directory, dtype="bfloat16", enable_multimodal=False,
                                language_model_only=True, is_draft_model=True, speculative_algorithm="EAGLE")
            cls, architecture = get_model_architecture(draft)
            self.assertEqual(architecture, "GlmLoopForConditionalGenerationNextN")
            self.assertEqual(cls.__module__, "hcu_sglang.models.glm_loop.nextn")
            self.assertEqual(draft.attention_arch, AttentionArch.MLA)
            self.assertEqual(draft.kv_lora_rank, 512)
            self.assertEqual(draft.num_nextn_predict_layers, 1)

    def test_draft_config_selects_one_head_without_reexpanding_target(self):
        from hcu_sglang.models.glm_loop.integration import after_draft_model
        config = GlmLoopConfig()
        model = SimpleNamespace(is_draft_model=True, hf_config=config, hf_text_config=config.text_config)
        after_draft_model(None, model)
        self.assertEqual(model.hf_config.architectures, ["GlmLoopForConditionalGenerationNextN"])
        self.assertEqual(model.hf_text_config.architectures, model.hf_config.architectures)
        self.assertEqual(model.hf_text_config.num_hidden_layers, 106)
        self.assertEqual(model.hf_text_config.num_nextn_predict_layers, 1)
        self.assertEqual(resolve_glm_loop_layout(model.hf_text_config).physical_layers, 78)
        after_draft_model(None, model)
        self.assertEqual(model.hf_text_config.num_hidden_layers, 106)

    def test_checkpoint_head_is_selected_by_physical_layer(self):
        layout = resolve_glm_loop_layout(GlmLoopConfig().text_config)
        tensor = object()
        source = [(f"model.language_model.layers.{layer}.eh_proj.weight", tensor) for layer in (77, 78, 79, 106)]
        self.assertEqual(list(iter_glm_loop_nextn_weights(source, layout)), [("model.layers.106.eh_proj.weight", tensor)])

    def test_quantization_mapper_maps_head_norms_and_decoder(self):
        from hcu_sglang.models.glm_loop.nextn import GlmLoopForConditionalGenerationNextN
        mapper = GlmLoopForConditionalGenerationNextN.get_hf_to_sglang_mapper(GlmLoopConfig())
        for root in ("model.layers.78", "model.language_model.layers.78"):
            for suffix in ("eh_proj", "enorm", "hnorm"):
                self.assertEqual(mapper._map_name(root + "." + suffix), "model." + suffix)
            self.assertEqual(mapper._map_name(root + ".self_attn.q_b_proj"), "model.decoder.self_attn.q_b_proj")

    def test_only_linear_same_checkpoint_eagle_is_allowed(self):
        from hcu_sglang.models.glm_loop.integration import resolve_model
        from sglang.srt.arg_groups import model_override_base, overrides
        config = SimpleNamespace(hf_config=GlmLoopConfig())
        values = dict(speculative_algorithm="EAGLE", speculative_eagle_topk=1,
                      model_path="/model", speculative_draft_model_path="/model",
                      revision=None, speculative_draft_model_revision="main")
        with patch.object(model_override_base, "model_config_of", return_value=config):
            with patch.object(overrides, "resolving_view", return_value=SimpleNamespace(**values)):
                self.assertEqual(resolve_model(object(), lambda args: 7), 7)
            for name, value in (("speculative_algorithm", "EAGLE3"), ("speculative_eagle_topk", 2),
                                ("speculative_draft_model_path", "/other"),
                                ("speculative_draft_model_revision", "other")):
                with self.subTest(option=name), patch.object(overrides, "resolving_view", return_value=SimpleNamespace(**(values | {name: value}))):
                    with self.assertRaisesRegex(ValueError, name):
                        resolve_model(object(), lambda args: None)

    def test_target_verify_rows_keep_requests_and_future_kv_separate(self):
        batch = SimpleNamespace(req_pool_indices=torch.tensor([2, 0]),
                                forward_mode=SimpleNamespace(is_decode_or_idle=lambda: False, is_target_verify=lambda: True),
                                spec_info=SimpleNamespace(draft_token_num=4), extend_seq_lens=None)
        rows = query_request_rows(batch, 8, torch.device("cpu"))
        self.assertEqual(rows.tolist(), [2, 2, 2, 2, 0, 0, 0, 0])
        positions = torch.tensor([126, 127, 128, 129, 62, 63, 64, 65])
        table = torch.arange(1, 3 * 160 + 1).reshape(3, 160)
        topk = torch.stack((positions - 1, positions, positions + 1), dim=1)
        prefix, current = bank_slots(table, rows, positions, topk, 128)
        self.assertTrue(torch.equal(prefix[:, -1], torch.full((8,), -1)))
        for row, request, position in zip(range(8), rows, positions):
            self.assertEqual(prefix[row, 1], table[request, position])
            self.assertEqual(current[row, -1], table[request, position])
            valid = current[row][current[row] > 0]
            self.assertTrue(torch.equal(valid, table[request, max(0, int(position) - 127):int(position) + 1]))
        with self.assertRaisesRegex(ValueError, "verify"):
            query_request_rows(batch, 7, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
