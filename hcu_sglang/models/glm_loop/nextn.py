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

from sglang.srt.models.utils import WeightsMapper

from hcu_sglang.models.glm5_next.nextn import Glm5NextForConditionalGenerationNextN
from .config import resolve_glm_loop_layout
from .model import GlmLoopForConditionalGeneration, materialize_mla_weights
from .sharing import iter_glm_loop_nextn_weights


class GlmLoopForConditionalGenerationNextN(Glm5NextForConditionalGenerationNextN):
    fuse_eh_norm = False
    packed_modules_mapping = GlmLoopForConditionalGeneration.packed_modules_mapping

    def __init__(self, config, quant_config=None, prefix=""):
        self.loop_layout = resolve_glm_loop_layout(config)
        if self.loop_layout is None:
            raise ValueError("GLM Loop draft requires the checkpoint loop layout")
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        attention = self.model.decoder.self_attn
        attention.loop_force_mla = True
        attention.attn_mqa.loop_force_mla = True

    @classmethod
    def get_hf_to_sglang_mapper(cls, config):
        layout = resolve_glm_loop_layout(config)
        if layout is None:
            raise ValueError("GLM Loop draft requires the checkpoint loop layout")
        rules = {}
        for root in (f"model.language_model.layers.{layout.physical_layers}",
                     f"model.layers.{layout.physical_layers}"):
            for name in ("eh_proj", "enorm", "hnorm"):
                rules[root + "." + name] = "model." + name
            rules[root] = "model.decoder"
        return WeightsMapper(orig_to_new_substr=rules)

    def load_weights(self, weights):
        return super().load_weights(iter_glm_loop_nextn_weights(weights, self.loop_layout))

    def post_load_weights(self, is_nextn=True, weight_names=None):
        materialize_mla_weights(self.model.decoder.self_attn)

    def rebind_shared_parameters(self):
        self.post_load_weights()
