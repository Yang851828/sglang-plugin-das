from __future__ import annotations

import argparse
import json
import gzip
import os
from pathlib import Path
import traceback


def make_checkpoint(directory, quantized, index_topk=2048, include_nextn=False):
    import torch
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(307)
    text = {
        "model_type": "glm_loop_text", "vocab_size": 128, "hidden_size": 128,
        "intermediate_size": 256, "moe_intermediate_size": 256, "num_hidden_layers": 4,
        "num_attention_heads": 8, "num_key_value_heads": 8, "n_shared_experts": 1,
        "n_routed_experts": 4, "num_experts_per_tok": 2, "n_group": 1, "topk_group": 1,
        "q_lora_rank": 128, "kv_lora_rank": 512, "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64, "v_head_dim": 256, "index_n_heads": 32,
        "index_head_dim": 128, "index_topk": index_topk, "loop_prelude_layers": 1,
        "loop_layers": 2, "loop_coda_layers": 1, "loop_cycles": 2, "loop_swa_window": 128,
        "first_k_dense_replace": 1, "indexer_types": ["full", "full", "shared", "full"],
        "max_position_embeddings": 256, "rope_parameters": {
            "rope_theta": 8000000, "rope_type": "default", "mrope_section": [8, 12, 12]},
        "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
    }
    config = {
        "architectures": ["GlmLoopForConditionalGeneration"], "model_type": "glm_loop",
        "dtype": "bfloat16", "vocab_size": 128, "text_config": text,
        "vision_config": {"out_hidden_size": 128},
    }
    if quantized:
        config["quantization_config"] = {
            "quant_method": "compressed-tensors", "format": "float-quantized",
            "quantization_status": "compressed", "config_groups": {"fp8": {
                "targets": ["Linear"], "weights": {
                    "type": "float", "num_bits": 8, "strategy": "channel",
                    "dynamic": False, "symmetric": True},
                "input_activations": {
                    "type": "float", "num_bits": 8, "strategy": "token",
                    "dynamic": True, "symmetric": True}}},
            "ignore": ["lm_head", "re:.*norm$", "re:.*mlp\\.gate$",
                       "re:.*indexer\\.weights_proj$", "re:^loop_region_gate_.*"],
        }
    tensors = {}

    def linear(name, output, inputs, quantize=True, dtype=torch.bfloat16):
        weight = torch.randn(output, inputs) * 0.02
        if quantized and quantize:
            scale = torch.linspace(0.005, 0.015, output)[:, None]
            tensors[name + ".weight"] = (weight / scale).to(torch.float8_e4m3fn)
            tensors[name + ".weight_scale"] = scale
        else:
            tensors[name + ".weight"] = weight.to(dtype)

    linear("model.language_model.embed_tokens", 128, 128, False)
    linear("lm_head", 128, 128, False)
    tensors["model.language_model.norm.weight"] = torch.ones(128, dtype=torch.bfloat16)
    for cycle in range(2):
        linear(f"loop_region_gate_1_{cycle}", 1, 128, False)
        tensors[f"loop_region_gate_1_{cycle}.bias"] = torch.tensor([cycle - 0.5], dtype=torch.bfloat16)
    for layer in range(4):
        prefix = f"model.language_model.layers.{layer}"
        for suffix in ("input_layernorm", "post_attention_layernorm"):
            tensors[f"{prefix}.{suffix}.weight"] = torch.ones(128, dtype=torch.bfloat16)
        attention = prefix + ".self_attn"
        for suffix, output, inputs in (
            ("q_a_proj", 128, 128), ("kv_a_proj_with_mqa", 576, 128),
            ("q_b_proj", 2048, 128), ("kv_b_proj", 3584, 512), ("o_proj", 128, 2048),
        ):
            linear(f"{attention}.{suffix}", output, inputs)
        tensors[f"{attention}.q_a_layernorm.weight"] = torch.ones(128, dtype=torch.bfloat16)
        tensors[f"{attention}.kv_a_layernorm.weight"] = torch.ones(512, dtype=torch.bfloat16)
        if layer != 2:
            linear(f"{attention}.indexer.wk", 128, 128)
            linear(f"{attention}.indexer.wq_b", 4096, 128)
            linear(f"{attention}.indexer.weights_proj", 32, 128, False)
            tensors[f"{attention}.indexer.k_norm.weight"] = torch.ones(128, dtype=torch.bfloat16)
            tensors[f"{attention}.indexer.k_norm.bias"] = torch.zeros(128, dtype=torch.bfloat16)
        if layer == 0:
            experts = [prefix + ".mlp"]
        else:
            experts = [prefix + f".mlp.experts.{expert}" for expert in range(4)]
            experts += [prefix + ".mlp.shared_experts"]
            linear(prefix + ".mlp.gate", 4, 128, False, torch.float32)
            tensors[prefix + ".mlp.gate.e_score_correction_bias"] = torch.zeros(4)
        for expert in experts:
            linear(expert + ".gate_proj", 256, 128)
            linear(expert + ".up_proj", 256, 128)
            linear(expert + ".down_proj", 128, 256)
    if include_nextn:
        for name, tensor in list(tensors.items()):
            if name.startswith("model.language_model.layers.3."):
                tensors[name.replace("layers.3.", "layers.4.")] = tensor.clone()
        root = "model.language_model.layers.4"
        linear(root + ".eh_proj", 128, 256, False)
        for name in ("enorm", "hnorm", "shared_head.norm"):
            tensors[root + "." + name + ".weight"] = torch.ones(128, dtype=torch.bfloat16)
    (directory / "config.json").write_text(json.dumps(config, indent=2))
    save_file(tensors, directory / "model.safetensors")
    return {"tensors": len(tensors), "bytes": (directory / "model.safetensors").stat().st_size}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quantization", choices=["bf16", "channel-fp8"], default="channel-fp8")
    parser.add_argument("--nccl-port", type=int, default=29734)
    parser.add_argument("--verify-dispatch", action="store_true")
    parser.add_argument("--index-topk", type=int, default=2048)
    parser.add_argument("--moe-backend", choices=["lightop", "triton", "aiter"], default="triton")
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--reference-result", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "checkpoint"
    fixture = make_checkpoint(checkpoint, args.quantization == "channel-fp8", args.index_topk, include_nextn=True)
    result = {"synthetic_checkpoint": True, "quantization": args.quantization,
              "fixture": fixture, "physical_layers": 4, "effective_slots": 6,
              "full_checkpoint_quality_validated": False, "index_topk": args.index_topk}
    if args.quantization == "channel-fp8" and args.moe_backend == "triton":
        import triton
        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import get_config_file_name
        config_root = args.output_dir.resolve() / "moe-config"
        config_dir = config_root / "configs" / ("triton_" + triton.__version__.replace(".", "_"))
        config_dir.mkdir(parents=True, exist_ok=True)
        kernel_config = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64,
                         "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 1}
        for down in (False, True):
            name = get_config_file_name(4, 256, "fp8_w8a8", per_channel_quant=True, down_moe=down)
            (config_dir / name).write_text(json.dumps({"1": kernel_config, "131": kernel_config}))
        os.environ["SGLANG_MOE_CONFIG_DIR"] = str(config_root)
        result["fixture_moe_kernel_config"] = kernel_config
    engine = None
    try:
        from sglang import Engine
        speculative = dict(speculative_algorithm="EAGLE", speculative_draft_model_path=str(checkpoint),
                           speculative_num_steps=3, speculative_eagle_topk=1,
                           speculative_num_draft_tokens=4) if args.mtp else {}
        result["speculative"] = speculative
        engine = Engine(
            model_path=str(checkpoint), dtype="bfloat16", tp_size=1,
            context_length=256, max_total_tokens=512, max_running_requests=4,
            mem_fraction_static=0.08, attention_backend="dsa", kv_cache_dtype="bf16",
            dsa_prefill_backend="flashmla_sparse", dsa_decode_backend="flashmla_sparse",
            moe_runner_backend=args.moe_backend, disable_cuda_graph=True,
            skip_tokenizer_init=True,
            language_model_only=True, random_seed=31, log_level="warning",
            nccl_port=args.nccl_port,
            **speculative,
        )
        prompt = ([3, 7, 4, 9, 11, 8, 14] * 19)[:131]
        params = {"temperature": 0, "max_new_tokens": 12, "ignore_eos": True}
        responses = []
        for _ in range(2):
            responses.append(engine.generate(input_ids=prompt, sampling_params=params,
                                             return_logprob=True, logprob_start_len=len(prompt) - 1))
        result["responses"] = responses
        assert len(responses[0]["output_ids"]) == 12
        assert responses[0]["output_ids"] == responses[1]["output_ids"]
        for left, right in zip(responses[0]["meta_info"]["output_token_logprobs"],
                               responses[1]["meta_info"]["output_token_logprobs"]):
            assert abs(left[0] - right[0]) < 0.01, (left, right)
        assert responses[1]["meta_info"]["cached_tokens"] >= 128, responses[1]["meta_info"]
        if args.reference_result:
            reference = json.loads(args.reference_result.read_text())
            for actual, expected in zip(responses, reference["responses"], strict=True):
                assert actual["output_ids"] == expected["output_ids"], (actual, expected)
            result["matches_reference_tokens"] = True
        if args.verify_dispatch:
            traces = args.output_dir.resolve() / "dispatch-trace"
            engine.flush_cache()
            engine.start_profile(output_dir=str(traces), activities=["CPU"], with_stack=True, record_shapes=False)
            profiled = engine.generate(input_ids=prompt, sampling_params=params)
            engine.stop_profile()
            assert profiled["output_ids"] == responses[0]["output_ids"]
            calls = []
            for path in traces.rglob("*"):
                if path.is_file() and (path.name.endswith(".json") or path.name.endswith(".json.gz")):
                    data = json.loads(gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text())
                    calls.extend(event["name"] for event in data.get("traceEvents", [])
                                 if "glm_loop" in event.get("name", "") and "_forward_loop" in event["name"])
            result["dual_bank_dispatch_calls"] = len(calls)
            result["dispatch_events"] = sorted(set(calls))
            assert len(calls) >= 2, "CPU trace did not show actual GLM Loop dual-bank dispatch"
        result["status"] = "passed"
    except Exception:
        result["status"] = "failed"
        result["exception"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        if engine is not None:
            engine.shutdown()
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))
    raise SystemExit(0 if result["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
