"""
32K -> 1M 8-pass global attention scaling benchmark (PyTorch FlashAttention vs Inkling-D-LSA)
plus a BABILong 32K sanity check on 1x NVIDIA H200.
"""

import modal

app = modal.App("inkling-dlsa-scaling")
model_vol = modal.Volume.from_name("inkling-2-mini-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch>=2.6.0",
        "triton>=3.2.0",
        "numpy",
        "safetensors",
        "accelerate",
        "huggingface_hub",
        "datasets",
        "pillow",
        "tiktoken",
        "sentencepiece",
        "protobuf",
        "git+https://github.com/huggingface/transformers.git",
    )
    .add_local_dir("inkling_dlsa", remote_path="/root/inkling_dlsa")
)


@app.function(
    image=image,
    gpu="H200",
    timeout=900,
    volumes={"/models": model_vol},
    env={"HF_HOME": "/models/hf_cache", "HF_DATASETS_CACHE": "/models/hf_datasets", "HF_HUB_ENABLE_HF_TRANSFER": "0"},
)
def run_scaling(router: str = "injaneity/Inkling-2-Mini-D-LSA"):
    import json
    import os
    import sys
    import time
    import types
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from inkling_dlsa import inkling_ssa_forward, load_router

    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Inkling-D-LSA 32K -> 1M Scaling on {gpu_name} ===")

    router_src = "/models/inkling_dlsa_v3_full.pt" if os.path.exists("/models/inkling_dlsa_v3_full.pt") else router
    index_maps = load_router(router_src, device=device)
    sample_imap = index_maps[sorted(index_maps.keys())[0]]

    B, HQ, HKV, D, D_REL, REL_EXTENT = 1, 24, 8, 128, 16, 1024
    rel_proj = torch.randn(D_REL, REL_EXTENT, device=device, dtype=torch.bfloat16) * 0.2

    scaling_res = {}
    for T_sc in [32768, 65536, 131072, 262144, 524288, 1048576]:
        torch.cuda.empty_cache()
        q = torch.randn(B, HQ, T_sc, D, device=device, dtype=torch.bfloat16) * 0.5
        k = torch.randn(B, HKV, T_sc, D, device=device, dtype=torch.bfloat16) * 0.5
        v = torch.randn(B, HKV, T_sc, D, device=device, dtype=torch.bfloat16) * 0.5
        rs = torch.randn(B, T_sc, HQ, D_REL, device=device, dtype=torch.bfloat16) * 0.2
        sk = torch.randn(B, HQ, T_sc, 1, device=device, dtype=torch.bfloat16) * 0.5

        # 1. PyTorch FlashAttention (causal GQA, WITHOUT rel_bias or sink -> toughest dense baseline!)
        _ = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        torch.cuda.synchronize()
        n_it = 3 if T_sc <= 131072 else 1
        t0 = time.perf_counter()
        for _ in range(n_it):
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        torch.cuda.synchronize()
        fa_1pass_ms = (time.perf_counter() - t0) * 1000 / n_it

        # 2. Inkling-D-LSA v3 (k=4096, kv_block=16, q_block=64, pool_q_block=True, WITH rel_bias + sink + 4.21MB router!)
        _, _, _ = inkling_ssa_forward(
            q, k, v, rs, rel_proj, sk,
            budget_tokens=4096, sink_tokens=128, beam_width=64,
            kv_block=16, q_block=64, top_max_nodes=4096,
            use_ward=False, spread_z=0.0, index_map=sample_imap,
            pool_q_block=True, return_timings=True,
        )
        torch.cuda.synchronize()
        n_it = 2 if T_sc <= 262144 else 1
        timings_acc = {"local_ms": 0.0, "tree_ms": 0.0, "route_ms": 0.0, "far_ms": 0.0}
        t0 = time.perf_counter()
        for _ in range(n_it):
            _, _, tm = inkling_ssa_forward(
                q, k, v, rs, rel_proj, sk,
                budget_tokens=4096, sink_tokens=128, beam_width=64,
                kv_block=16, q_block=64, top_max_nodes=4096,
                use_ward=False, spread_z=0.0, index_map=sample_imap,
                pool_q_block=True, return_timings=True,
            )
            for k_t in timings_acc:
                timings_acc[k_t] += tm.get(k_t, 0.0) / n_it
        torch.cuda.synchronize()
        ssa_1pass_ms = (time.perf_counter() - t0) * 1000 / n_it

        fa_8s = fa_1pass_ms * 8 / 1000.0
        ssa_8s = ssa_1pass_ms * 8 / 1000.0
        sp = fa_1pass_ms / ssa_1pass_ms
        print(
            f"  T={T_sc:9,d} | FA (8 passes)={fa_8s:7.2f}s | D-LSA v3 (8 passes)={ssa_8s:5.2f}s | "
            f"speedup={sp:5.2f}x | [loc={timings_acc['local_ms']:.0f} tree={timings_acc['tree_ms']:.0f} "
            f"rt={timings_acc['route_ms']:.0f} far={timings_acc['far_ms']:.0f} ms/pass]"
        )
        scaling_res[str(T_sc)] = {
            "fa_1pass_ms": fa_1pass_ms, "ssa_1pass_ms": ssa_1pass_ms,
            "fa_8pass_s": fa_8s, "ssa_8pass_s": ssa_8s, "speedup": sp,
            "breakdown_ms": timings_acc,
        }
        del q, k, v, rs, sk
        torch.cuda.empty_cache()

    # Quick BABILong 32k sanity check with pool_q_block=True to verify zero accuracy drop!
    print("\n--- Quick BABILong 32k verification with pool_q_block=True (q_block=64 body, q_block=1 question/decode) ---")
    model_id = "thinkingmachines/Inkling-2-Mini"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    st = {"indices": {}, "global_ms": 0.0}
    for _, mod in [(n, m) for n, m in model.named_modules() if type(m).__name__ == "Inkling2LoopFullAttention"]:
        def make_h():
            def fwd(self, hidden_states, key_hidden_states, value_hidden_states, attention_mask, relative_distance, conv_mask=None, cache=None, cache_offset=0, **kwargs):
                cidx = self.layer_idx + cache_offset
                ishape = hidden_states.shape[:-1]
                pos_ids = kwargs["position_ids"]
                q_s = self.q_proj(hidden_states, pos_ids)
                k_s = self.k_proj(key_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
                v_s = self.v_proj(value_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
                if cache is not None:
                    k_s, v_s = cache.update(k_s, v_s, cidx, kwargs=kwargs)
                tq, tk = q_s.shape[2], k_s.shape[2]
                rpb = self.relative_position_bias
                rel_s = rpb.norm(rpb.linear(hidden_states).view(*hidden_states.shape[:-1], rpb.num_heads, -1), pos_ids)
                sinks = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
                qb = 1 if tq <= 128 else 64
                cached = st["indices"].get(cidx)
                idx_obj = cached[1] if (cached is not None and tq <= 128 and (tk - cached[0]) < 512) else None
                torch.cuda.synchronize()
                ta = time.perf_counter()
                out, nidx = inkling_ssa_forward(
                    q_s, k_s, v_s, rel_s, rpb.proj, sinks,
                    budget_tokens=4096, sink_tokens=128, beam_width=64,
                    kv_block=16, q_block=qb, top_max_nodes=4096,
                    use_ward=False, spread_z=0.0, scaling=self.scaling,
                    q_offset=tk - tq, index=idx_obj, index_map=index_maps[cidx],
                    pool_q_block=(qb > 1),
                )
                torch.cuda.synchronize()
                st["global_ms"] += (time.perf_counter() - ta) * 1000
                if idx_obj is None:
                    st["indices"][cidx] = (tk, nidx)
                return self.o_proj(out.transpose(1, 2).reshape(*ishape, -1).contiguous(), hidden_states), None
            return fwd
        mod.forward = types.MethodType(make_h(), mod)

    stop_ids = {tokenizer.convert_tokens_to_ids(t) for t in ["<|end_message|>", "<|content_model_end_sampling|>"]}
    raw_eos = model.config.eos_token_id
    stop_ids |= ({raw_eos} if isinstance(raw_eos, int) else set(raw_eos or []))
    ds1 = load_dataset("RMT-team/babilong", "32k", split="qa1[:5]")
    ds2 = load_dataset("RMT-team/babilong", "32k", split="qa2[:5]")
    h1 = h2 = 0
    gl = []
    with torch.inference_mode():
        for tn, ex in ([("qa1", e) for e in ds1] + [("qa2", e) for e in ds2]):
            msg = f"Read the text carefully and answer the question with ONLY the exact short answer (1-2 words).\n\nText:\n{ex['input']}\n\nQuestion: {ex['question']}\nAnswer:"
            b = tokenizer.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=False, reasoning_effort="none")
            ids = tokenizer(b + "<|message_model|><|content_text|>", return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            st["indices"].clear(); st["global_ms"] = 0.0
            T = ids.shape[1]; cache = None; be = max(0, T - 128)
            rgs = [(s, min(be, s + 4096)) for s in range(0, be, 4096)] + ([(be, T)] if be < T else [])
            ll = None
            for s, e in rgs:
                out = model(input_ids=ids[:, s:e], position_ids=torch.arange(s, e, device=device).unsqueeze(0), cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                if e == T:
                    ll = out.logits[:, -1, :].float()
            gl.append(st["global_ms"] / 1000.0)
            gen = []; nt = ll.argmax(dim=-1, keepdim=True); cp = T
            for _ in range(16):
                tv = nt.item()
                if tv in stop_ids:
                    break
                gen.append(tv)
                out = model(input_ids=nt, position_ids=torch.tensor([[cp]], device=device), cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                nt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                cp += 1
            ans = tokenizer.decode(gen, skip_special_tokens=True).strip()
            ok = ex["target"].lower() in ans.lower()
            if tn == "qa1":
                h1 += int(ok)
            else:
                h2 += int(ok)
            del cache; torch.cuda.empty_cache()
    print(f"  BABILong 32k (pool_q_block=True, q_block=64): qa1={h1}/5 qa2={h2}/5 ({(h1+h2)*10:.1f}%) | avg global={sum(gl)/len(gl):.2f}s")
    print("\n=== SCALING_JSON_START ===")
    print(json.dumps({"gpu": gpu_name, "scaling_8pass": scaling_res, "babilong_32k_pooled": {"qa1": h1, "qa2": h2, "acc_pct": (h1+h2)*10, "global_s": sum(gl)/len(gl)}}, indent=2))
    print("=== SCALING_JSON_END ===")


@app.local_entrypoint()
def main():
    run_scaling.remote()
