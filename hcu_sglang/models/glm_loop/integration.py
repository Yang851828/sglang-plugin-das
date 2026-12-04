from __future__ import annotations

from .config import GlmLoopConfig, GlmLoopTextConfig, GlmLoopVisionConfig, is_glm_loop_config

_RESOLUTION_REGISTERED = False


def after_draft_model(result, model_config):
    if not model_config.is_draft_model or not is_glm_loop_config(model_config.hf_config):
        return result
    model_config.hf_config.architectures = ["GlmLoopForConditionalGenerationNextN"]
    model_config.hf_text_config.architectures = list(model_config.hf_config.architectures)
    model_config.hf_text_config.num_nextn_predict_layers = 1
    return result


def after_is_dsa(result, config):
    return result or is_glm_loop_config(config)


def after_model_shapes(result, model_config):
    if not is_glm_loop_config(model_config.hf_config):
        return result
    from sglang.srt.configs.model_config import AttentionArch

    text = model_config.hf_text_config
    model_config.attention_arch = AttentionArch.MLA
    model_config.head_dim = text.qk_nope_head_dim + text.qk_rope_head_dim
    for field in ("kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "index_head_dim"):
        setattr(model_config, field, getattr(text, field))
    model_config.swa_kv_lora_rank = text.kv_lora_rank
    model_config.swa_qk_rope_head_dim = text.qk_rope_head_dim
    model_config._init_mla_scaling(text.rope_parameters)
    return result


def around_quantized_modules(original, model):
    for module, method in original(model):
        if getattr(module, "quantized_parameters_are_shared", False) is not True:
            yield module, method


def after_postprocess(result, model, target_device):
    if getattr(model, "loop_layout", None) is not None and callable(getattr(model, "rebind_shared_parameters", None)):
        model.rebind_shared_parameters()
    return result


def around_attention_dispatch(original, attention, forward_batch):
    if not getattr(attention, "loop_force_mla", False):
        return original(attention, forward_batch)
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_methods import AttnForwardMethod

    attention.current_attention_backend = "dsa"
    return AttnForwardMethod.MLA


def around_model_architecture(original, model_config):
    if is_glm_loop_config(model_config.hf_config):
        from sglang.srt.models.registry import ModelRegistry
        ModelRegistry.resolve_model_cls(model_config.hf_config.architectures)
    return original(model_config)


def resolve_model(server_args, previous):
    result = previous(server_args)
    from sglang.srt.arg_groups.model_override_base import model_config_of
    from sglang.srt.arg_groups.overrides import resolving_view

    view = resolving_view(server_args)
    config = model_config_of(view)
    if not is_glm_loop_config(config.hf_config):
        return result
    unsupported = []
    text = getattr(config.hf_config, "text_config", config.hf_config)
    if text.index_topk != 2048:
        unsupported.append("index_topk (HCU integration requires 2048)")
    for name in ("pp_size", "attn_cp_size", "attn_dcp_size"):
        if getattr(view, name, 1) > 1:
            unsupported.append(name)
    for name in ("enable_hisparse", "enable_two_batch_overlap", "enable_prefill_cp", "enable_dsa_cache_layer_split"):
        if getattr(view, name, False):
            unsupported.append(name)
    algorithm = getattr(view, "speculative_algorithm", None)
    if algorithm is not None:
        if algorithm != "EAGLE":
            unsupported.append("speculative_algorithm (requires EAGLE)")
        if getattr(view, "speculative_eagle_topk", None) not in (None, 1):
            unsupported.append("speculative_eagle_topk (requires a linear chain: 1)")
        if (getattr(view, "speculative_draft_model_path", None) is None or
                view.speculative_draft_model_path != getattr(view, "model_path", None)):
            unsupported.append("speculative_draft_model_path (requires the target checkpoint)")
        target_revision = getattr(view, "revision", None) or "main"
        draft_revision = getattr(view, "speculative_draft_model_revision", None) or "main"
        if draft_revision != target_revision:
            unsupported.append("speculative_draft_model_revision (requires the target revision)")
        if getattr(text, "num_nextn_predict_layers", 1) != 1:
            unsupported.append("num_nextn_predict_layers (requires one head)")
        if getattr(text, "index_share_for_mtp_iteration", False):
            unsupported.append("index_share_for_mtp_iteration")
    if getattr(view, "disaggregation_mode", "null") != "null":
        unsupported.append("disaggregation_mode")
    if getattr(view, "kv_cache_dtype", "auto") not in ("auto", "bf16", "bfloat16"):
        unsupported.append("kv_cache_dtype (requires BF16 KV)")
    if unsupported:
        raise ValueError("GLM Loop HCU unsupported configuration: " + ", ".join(unsupported))
    return result


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from transformers import AutoConfig
    from sglang.srt.configs import model_config
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
    from sglang.srt.server_args import ServerArgs

    for config in (GlmLoopConfig, GlmLoopTextConfig, GlmLoopVisionConfig):
        AutoConfig.register(config.model_type, config, exist_ok=True)
    if "GlmLoopForConditionalGeneration" not in ServerArgs.LANGUAGE_MODEL_ONLY_ARCHITECTURES:
        ServerArgs.LANGUAGE_MODEL_ONLY_ARCHITECTURES = (
            *ServerArgs.LANGUAGE_MODEL_ONLY_ARCHITECTURES, "GlmLoopForConditionalGeneration",
        )
    for name in (
        "multimodal_model_archs", "piecewise_cuda_graph_disabled_model_archs",
        "multimodal_breakable_cuda_graph_supported_model_archs",
    ):
        architectures = getattr(model_config, name)
        if "GlmLoopForConditionalGeneration" not in architectures:
            architectures.append("GlmLoopForConditionalGeneration")
    for target, function, kind in (
        ("sglang.srt.configs.model_config.is_deepseek_dsa", after_is_dsa, HookType.AFTER),
        ("sglang.srt.configs.model_config.is_glm_moe_dsa", after_is_dsa, HookType.AFTER),
        ("sglang.srt.configs.model_config.ModelConfig._derive_model_shapes", after_model_shapes, HookType.AFTER),
        ("sglang.srt.configs.model_config.ModelConfig._config_draft_model", after_draft_model, HookType.AFTER),
        ("sglang.srt.model_loader.loader._modules_with_quant_method", around_quantized_modules, HookType.AROUND),
        ("sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights", after_postprocess, HookType.AFTER),
        ("sglang.srt.models.deepseek_v2.DeepseekV2AttentionMLA.dispatch_attn_forward_method", around_attention_dispatch, HookType.AROUND),
        ("sglang.srt.model_loader.utils.get_model_architecture", around_model_architecture, HookType.AROUND),
    ):
        HookRegistry.register(target, function, kind)
    global _RESOLUTION_REGISTERED
    if not _RESOLUTION_REGISTERED:
        register_resolution_hook("handle_model_specific_adjustments")(resolve_model)
        _RESOLUTION_REGISTERED = True
