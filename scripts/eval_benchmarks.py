"""
Parallel NVIDIA H200 long-context benchmark harness for Inkling-D-LSA.

Evaluates Exact Dense vs Inkling-D-LSA (`budget=4096`, frozen Inkling-2-Mini) across:
  - BABILong 32K (n=30: 15 qa1 + 15 qa2)
  - BABILong 64K (n=24: 12 qa1 + 12 qa2)
  - BABILong 128K (n=16: 8 qa1 + 8 qa2)
  - LongBench-v2 (n=36 real long documents and codebases)

Logs per-sample accuracy, prefill/decode/total task times, and global attention times
to `paper_eval_results.json`.
"""

import json
import modal

app = modal.App("inkling-paper-eval")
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
    timeout=3000,
    volumes={"/models": model_vol},
    env={
        "HF_HOME": "/models/hf_cache",
        "HF_DATASETS_CACHE": "/models/hf_datasets",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
    },
)
def run_worker(job_name: str, eval_budget: int = 4096, router: str = "injaneity/Inkling-2-Mini-D-LSA"):
    import math
    import os
    import re
    import statistics
    import sys
    import time
    import types
    import numpy as np
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from inkling_dlsa import (
        InklingGlobalSparseAdapter,
        InklingIndexMap,
        inkling_ssa_forward,
        load_router,
        merge_local_and_far,
        triton_inkling_far_sparse_attn,
        triton_inkling_local_rel_attn,
    )

    device = "cuda"
    model_id = "thinkingmachines/Inkling-2-Mini"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[{job_name}] Starting on {gpu_name} | budget={eval_budget}")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"[{job_name}] Loaded frozen Inkling-2-Mini in {time.perf_counter()-t0:.1f}s")

    router_src = "/models/inkling_dlsa_v3_full.pt" if os.path.exists("/models/inkling_dlsa_v3_full.pt") else router
    maps_v3 = load_router(router_src, device=device)

    adapters_v3 = {}
    if os.path.exists("/models/inkling_dlsa_v3_full.pt"):
        ckpt_v3 = torch.load("/models/inkling_dlsa_v3_full.pt", map_location=device, weights_only=True)
        for lidx, sd in ckpt_v3.get("adapters", {}).items():
            ad = InklingGlobalSparseAdapter(hidden_size=2304, num_heads=24, head_dim=128, rank=16).to(device)
            ad.load_state_dict({k: v.float() for k, v in sd.items()})
            adapters_v3[int(lidx)] = ad.eval()

    maps_v2 = {}
    if os.path.exists("/models/inkling_dlsa_maps_v2.pt"):
        ckpt_v2 = torch.load("/models/inkling_dlsa_maps_v2.pt", map_location=device, weights_only=True)
        for lidx, sd in ckpt_v2.items():
            m = InklingIndexMap(hkv=8, gqa_groups=3, head_dim=128, index_dim=64).to(device)
            m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
            maps_v2[int(lidx)] = m.eval()

    print(f"[{job_name}] Loaded router ({len(maps_v3)} passes) from {router_src}")

    REL_EXTENT = 1024
    SINK_TOKENS = 128

    state = {
        "mode": "dense",   # dense | zeroshot | unmasked_v2 | v3_with_lora | v3_frozen | oracle
        "budget": eval_budget,
        "indices": {},
        "global_ms": 0.0,
    }

    def oracle_block_sparse_forward(
        q, k, v, rel_states, rel_proj, sinks, budget_tokens, scaling, q_offset, q_block, kv_block=16
    ):
        """True exact-logit top-k block-sparse oracle over 16-token blocks."""
        rel_extent = rel_proj.shape[-1]
        out_loc, lse2_loc = triton_inkling_local_rel_attn(
            q, k, v, rel_states, rel_proj, sinks, scaling=scaling, q_offset=q_offset
        )
        b, hq, tq, d = q.shape
        _, hkv, tk, _ = k.shape
        if q_offset + tq <= rel_extent:
            return out_loc
        n_leaves = math.ceil(tk / kv_block)
        n_qblocks = math.ceil(tq / q_block)
        k_sel = min(math.ceil(budget_tokens / kv_block), n_leaves)
        n_sink = min(SINK_TOKENS // kv_block, n_leaves)
        k_dyn = max(1, k_sel - n_sink)

        pad_k = n_leaves * kv_block - tk
        k_pad = (
            torch.cat([k, torch.zeros((b, hkv, pad_k, d), device=k.device, dtype=k.dtype)], dim=2)
            if pad_k > 0
            else k
        )
        groups = hq // hkv
        result = torch.full((b, hkv, n_qblocks, k_sel), -1, device=q.device, dtype=torch.int32)
        k_pos_all = torch.arange(n_leaves * kv_block, device=q.device)
        sink_ids = torch.arange(n_sink, device=q.device, dtype=torch.int32)

        pad_q = n_qblocks * q_block - tq
        q_pad = (
            torch.cat([q, torch.zeros((b, hq, pad_q, d), device=q.device, dtype=q.dtype)], dim=2)
            if pad_q > 0
            else q
        )
        q_u = (
            q_pad.view(b, hkv, groups, n_qblocks, q_block, d)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(b, hkv, n_qblocks, groups * q_block, d)
        )
        tok_ok = (
            (torch.arange(n_qblocks * q_block, device=q.device).view(n_qblocks, q_block) < tq)
            .unsqueeze(1)
            .expand(-1, groups, -1)
            .reshape(n_qblocks, groups * q_block)
        )
        qb_max_kp = (
            q_offset
            + torch.minimum(
                (torch.arange(n_qblocks, device=q.device) + 1) * q_block - 1,
                torch.tensor(tq - 1, device=q.device),
            )
            - rel_extent
        )
        step = max(1, 256 // (groups * q_block))
        for qs in range(0, n_qblocks, step):
            qe = min(n_qblocks, qs + step)
            cq = qe - qs
            q_sub = q_u[:, :, qs:qe, :, :].reshape(b, hkv, cq * groups * q_block, d)
            dots = (
                torch.matmul(q_sub, k_pad.transpose(-2, -1))
                .float()
                .view(b, hkv, cq, groups * q_block, n_leaves, kv_block)
            )
            max_kp = qb_max_kp[qs:qe]
            valid_tok = (
                (k_pos_all[None, :] >= SINK_TOKENS)
                & (k_pos_all[None, :] <= max_kp[:, None])
                & (k_pos_all[None, :] < tk)
            )
            dots.masked_fill_(~valid_tok.view(1, 1, cq, 1, n_leaves, kv_block), float("-inf"))
            dots.masked_fill_(~tok_ok[qs:qe].view(1, 1, cq, groups * q_block, 1, 1), float("-inf"))
            blk_s = dots.amax(dim=-1).amax(dim=3)
            vals, idx = torch.topk(blk_s, k=min(k_dyn, n_leaves), dim=-1)
            dyn = torch.where(
                torch.isfinite(vals), idx.to(torch.int32), torch.tensor(-1, device=q.device, dtype=torch.int32)
            )
            s_ok = (sink_ids[None, :] * kv_block) <= max_kp[:, None]
            s_blk = torch.where(s_ok, sink_ids[None, :], torch.tensor(-1, device=q.device, dtype=torch.int32))
            result[:, :, qs:qe, :n_sink] = s_blk.view(1, 1, cq, n_sink).expand(b, hkv, -1, -1)
            result[:, :, qs:qe, n_sink : n_sink + dyn.shape[-1]] = dyn

        out_far, lse2_far = triton_inkling_far_sparse_attn(
            q, k, v, result, orig_pos=None, rel_extent=rel_extent,
            scaling=scaling, q_offset=q_offset, q_block=q_block, kv_block=kv_block,
        )
        return merge_local_and_far(out_loc, lse2_loc, out_far, lse2_far)

    full_attn_modules = [
        (name, mod)
        for name, mod in model.named_modules()
        if type(mod).__name__ == "Inkling2LoopFullAttention"
    ]

    def make_hook(mod):
        def fwd(
            self,
            hidden_states,
            key_hidden_states,
            value_hidden_states,
            attention_mask,
            relative_distance,
            conv_mask=None,
            cache=None,
            cache_offset=0,
            **kwargs,
        ):
            cache_layer_idx = self.layer_idx + cache_offset
            input_shape = hidden_states.shape[:-1]
            position_ids = kwargs["position_ids"]

            query_states = self.q_proj(hidden_states, position_ids)
            key_states = self.k_proj(
                key_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
            )
            value_states = self.v_proj(
                value_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
            )
            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, cache_layer_idx, kwargs=kwargs)

            tq, tk = query_states.shape[2], key_states.shape[2]
            q_offset = tk - tq
            rpb = self.relative_position_bias
            rel_states = rpb.norm(
                rpb.linear(hidden_states).view(*hidden_states.shape[:-1], rpb.num_heads, -1), position_ids
            )
            rel_proj = rpb.proj
            sinks = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)

            mode = state["mode"]
            q_block = 1 if tq <= 128 else 16
            eff_budget = 10_000_000 if mode == "dense" else state["budget"]

            adapter = adapters_v3.get(cache_layer_idx) if mode == "v3_with_lora" else None
            gate = 0.0
            sinks_use = sinks
            if adapter is not None and tk > (REL_EXTENT + eff_budget):
                gate = min(1.0, (tk - REL_EXTENT - eff_budget) / float(max(1, eff_budget)))
                ds = adapter.sink_shift(hidden_states, gate)
                if ds is not None:
                    sinks_use = sinks + ds

            torch.cuda.synchronize()
            ta = time.perf_counter()
            if mode == "oracle":
                out = oracle_block_sparse_forward(
                    query_states, key_states, value_states, rel_states, rel_proj, sinks_use,
                    budget_tokens=eff_budget, scaling=self.scaling, q_offset=q_offset, q_block=q_block, kv_block=16,
                )
            else:
                cached = state["indices"].get(cache_layer_idx)
                idx_obj = None
                if cached is not None and tq <= 128 and (tk - cached[0]) < 512:
                    idx_obj = cached[1]

                if mode == "v3_frozen" or mode == "v3_with_lora":
                    imap = maps_v3[cache_layer_idx]
                elif mode == "unmasked_v2":
                    imap = maps_v2[cache_layer_idx]
                else:
                    imap = None

                out, new_idx = inkling_ssa_forward(
                    query_states, key_states, value_states, rel_states, rel_proj, sinks_use,
                    budget_tokens=eff_budget, sink_tokens=SINK_TOKENS, beam_width=96,
                    kv_block=16, q_block=q_block, top_max_nodes=16384,
                    use_ward=False, spread_z=0.0, scaling=self.scaling,
                    q_offset=q_offset, index=idx_obj, index_map=imap,
                )
                if idx_obj is None:
                    state["indices"][cache_layer_idx] = (tk, new_idx)

            torch.cuda.synchronize()
            state["global_ms"] += (time.perf_counter() - ta) * 1000.0

            attn_concat = out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            attn_out = self.o_proj(attn_concat, hidden_states)
            if adapter is not None and gate > 0.0:
                od = adapter.output_delta(attn_concat, gate)
                if od is not None:
                    attn_out = attn_out + od
            return attn_out, None

        return types.MethodType(fwd, mod)

    for _, mod in full_attn_modules:
        mod.forward = make_hook(mod)

    def fmt_prompt(user_text: str) -> torch.Tensor:
        base = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False, add_generation_prompt=False, reasoning_effort="none",
        )
        return tokenizer(
            base + "<|message_model|><|content_text|>", return_tensors="pt", add_special_tokens=False
        ).input_ids.to(device)

    stop_ids = {tokenizer.convert_tokens_to_ids(t) for t in ["<|end_message|>", "<|content_model_end_sampling|>"]}
    raw_eos = model.config.eos_token_id
    stop_ids |= ({raw_eos} if isinstance(raw_eos, int) else set(raw_eos or []))

    @torch.inference_mode()
    def run_single(ids: torch.Tensor, mode: str, max_new_tokens: int = 16, chunk_size: int = 4096):
        state["mode"] = mode
        state["budget"] = eval_budget
        state["indices"].clear()
        state["global_ms"] = 0.0
        T = ids.shape[1]
        cache = None

        torch.cuda.synchronize()
        t_s = time.perf_counter()
        body_end = max(0, T - 128)
        ranges = [(s, min(body_end, s + chunk_size)) for s in range(0, body_end, chunk_size)]
        if body_end < T:
            ranges.append((body_end, T))
        last_logits = None
        for s, e in ranges:
            pos = torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=ids[:, s:e], position_ids=pos, cache=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            if e == T:
                last_logits = out.logits[:, -1, :].float()
        torch.cuda.synchronize()
        pre_s = time.perf_counter() - t_s
        glob_pre_s = state["global_ms"] / 1000.0

        t_d = time.perf_counter()
        gen = []
        nt = last_logits.argmax(dim=-1, keepdim=True)
        cp = T
        for _ in range(max_new_tokens):
            tv = nt.item()
            if tv in stop_ids:
                break
            gen.append(tv)
            out = model(
                input_ids=nt, position_ids=torch.tensor([[cp]], device=device),
                cache=cache, use_cache=True, logits_to_keep=1,
            )
            cache = out.past_key_values
            nt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cp += 1
        torch.cuda.synchronize()
        dec_s = time.perf_counter() - t_d
        text = tokenizer.decode(gen, skip_special_tokens=True).strip()
        del cache
        torch.cuda.empty_cache()
        return {
            "text": text,
            "tokens": int(T),
            "prefill_s": round(pre_s, 4),
            "decode_s": round(dec_s, 4),
            "total_s": round(pre_s + dec_s, 4),
            "global_s": round(glob_pre_s, 4),
            "decode_tps": round(max(1, len(gen)) / max(dec_s, 1e-4), 3),
            "gen_tokens": len(gen),
        }

    def summarize(records):
        n = len(records)
        hits = sum(int(r["ok"]) for r in records)
        totals = [r["total_s"] for r in records]
        prefs = [r["prefill_s"] for r in records]
        globs = [r["global_s"] for r in records]
        dtps = [r["decode_tps"] for r in records]
        return {
            "n": n,
            "hits": hits,
            "acc_pct": round(100.0 * hits / max(1, n), 2),
            "median_total_s": round(float(np.median(totals)), 3),
            "p25_total_s": round(float(np.percentile(totals, 25)), 3),
            "p75_total_s": round(float(np.percentile(totals, 75)), 3),
            "mean_total_s": round(float(np.mean(totals)), 3),
            "median_prefill_s": round(float(np.median(prefs)), 3),
            "mean_prefill_s": round(float(np.mean(prefs)), 3),
            "median_global_s": round(float(np.median(globs)), 3),
            "mean_global_s": round(float(np.mean(globs)), 3),
            "median_decode_tps": round(float(np.median(dtps)), 2),
            "mean_decode_tps": round(float(np.mean(dtps)), 2),
        }

    def eval_babilong(ltag: str, n1: int, n2: int, modes: list[str]):
        ds1 = load_dataset("RMT-team/babilong", ltag, split=f"qa1[:{n1}]")
        ds2 = load_dataset("RMT-team/babilong", ltag, split=f"qa2[:{n2}]")
        prompts = []
        for i, (tn, ex) in enumerate([("qa1", e) for e in ds1] + [("qa2", e) for e in ds2]):
            msg = (
                f"Read the text carefully and answer the question with ONLY the exact short answer (1-2 words).\n\n"
                f"Text:\n{ex['input']}\n\nQuestion: {ex['question']}\nAnswer:"
            )
            prompts.append((i, tn, ex["target"], fmt_prompt(msg)))
        avg_t = sum(p[3].shape[1] for p in prompts) // len(prompts)
        print(f"[{job_name}] BABILong {ltag} | n={len(prompts)} ({n1} qa1 + {n2} qa2) | avg={avg_t:,} tok | modes={modes}")

        # Warmup 1 short call to compile Triton kernels before timing!
        _ = run_single(prompts[0][3][:, :2048], mode="v3_frozen", max_new_tokens=2)

        out_obj = {"dataset": f"babilong_{ltag}", "n_qa1": n1, "n_qa2": n2, "avg_tokens": avg_t, "methods": {}}
        for m in modes:
            recs = []
            for idx_i, tn, tgt, ids in prompts:
                r = run_single(ids, mode=m, max_new_tokens=16)
                ok = tgt.lower() in r["text"].lower()
                r.update({"idx": idx_i, "task": tn, "target": tgt, "ok": ok})
                recs.append(r)
            s_all = summarize(recs)
            s_q1 = summarize([r for r in recs if r["task"] == "qa1"])
            s_q2 = summarize([r for r in recs if r["task"] == "qa2"])
            out_obj["methods"][m] = {"summary": s_all, "qa1": s_q1, "qa2": s_q2, "samples": recs}
            print(
                f"  [{job_name}] {m:13s} | acc={s_all['acc_pct']:5.1f}% ({s_all['hits']}/{s_all['n']} | "
                f"qa1={s_q1['hits']}/{s_q1['n']}, qa2={s_q2['hits']}/{s_q2['n']}) | "
                f"med_task={s_all['median_total_s']:6.2f}s (IQR {s_all['p25_total_s']:.2f}-{s_all['p75_total_s']:.2f}s) | "
                f"med_glob={s_all['median_global_s']:5.2f}s | dec={s_all['median_decode_tps']:.1f} tok/s"
            )
        return out_obj

    def eval_longbench(n_limit: int, modes: list[str]):
        lb_ds = load_dataset("zai-org/LongBench-v2", split="train")
        prompts = []
        for row in lb_ds:
            clen = len(row["context"])
            if 100_000 <= clen <= 460_000:
                msg = (
                    f"Read the following document/codebase carefully and answer the multiple-choice question.\n\n"
                    f"{row['context']}\n\nQuestion: {row['question']}\n"
                    f"A. {row['choice_A']}\nB. {row['choice_B']}\nC. {row['choice_C']}\nD. {row['choice_D']}\n\n"
                    f"Reply with ONLY the single letter (A, B, C, or D)."
                )
                ids = fmt_prompt(msg)
                if ids.shape[1] <= 135_000:
                    prompts.append((len(prompts), row["_id"], row["domain"], row["answer"], ids))
            if len(prompts) >= n_limit:
                break
        avg_t = sum(p[4].shape[1] for p in prompts) // max(1, len(prompts))
        med_t = int(np.median([p[4].shape[1] for p in prompts]))
        print(f"[{job_name}] LongBench-v2 | n={len(prompts)} | avg={avg_t:,} med={med_t:,} tok | modes={modes}")

        _ = run_single(prompts[0][4][:, :2048], mode="v3_frozen", max_new_tokens=2)

        out_obj = {"dataset": "longbench_v2", "n": len(prompts), "avg_tokens": avg_t, "median_tokens": med_t, "methods": {}}
        for m in modes:
            recs = []
            for idx_i, ex_id, dom, ans, ids in prompts:
                r = run_single(ids, mode=m, max_new_tokens=16)
                mt = re.search(r"\b([ABCD])\b", r["text"].upper())
                pred = mt.group(1) if mt else (r["text"].strip()[:1].upper() if r["text"].strip() else "?")
                ok = pred == ans.strip().upper()
                r.update({"idx": idx_i, "id": ex_id, "domain": dom, "target": ans, "pred": pred, "ok": ok})
                recs.append(r)
            s_all = summarize(recs)
            out_obj["methods"][m] = {"summary": s_all, "samples": recs}
            print(
                f"  [{job_name}] {m:13s} | acc={s_all['acc_pct']:5.1f}% ({s_all['hits']}/{s_all['n']}) | "
                f"med_task={s_all['median_total_s']:6.2f}s (IQR {s_all['p25_total_s']:.2f}-{s_all['p75_total_s']:.2f}s) | "
                f"med_glob={s_all['median_global_s']:5.2f}s"
            )
        return out_obj

    if job_name == "ablation_32k_a":
        modes = ["dense", "zeroshot"] + (["unmasked_v2"] if maps_v2 else [])
        res = eval_babilong("32k", 15, 15, modes)
    elif job_name == "ablation_32k_b":
        modes = (["v3_with_lora"] if adapters_v3 else []) + ["v3_frozen", "oracle"]
        res = eval_babilong("32k", 15, 15, modes)
    elif job_name == "babilong_64k":
        res = eval_babilong("64k", 12, 12, ["dense", "v3_frozen"])
    elif job_name == "babilong_128k":
        res = eval_babilong("128k", 8, 8, ["dense", "v3_frozen"])
    elif job_name == "longbench_v2":
        res = eval_longbench(36, ["dense", "v3_frozen"])
    else:
        raise ValueError(f"Unknown job_name: {job_name}")

    out_path = f"/models/paper_eval_{job_name}.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    model_vol.commit()
    print(f"[{job_name}] Saved full per-sample results to {out_path}")
    return job_name, res


@app.local_entrypoint()
def main(eval_budget: int = 4096):
    jobs = [
        "ablation_32k_a",
        "ablation_32k_b",
        "babilong_64k",
        "babilong_128k",
        "longbench_v2",
    ]
    print(f"Launching {len(jobs)} parallel H200 verification workers (budget={eval_budget})...")
    combined = {}
    for job_name, res in run_worker.map(jobs, kwargs={"eval_budget": eval_budget}):
        combined[job_name] = res
        print(f"✓ Completed worker: {job_name}")

    with open("paper_eval_results.json", "w") as f:
        json.dump(combined, f, indent=2)
    print("\nSaved combined results to paper_eval_results.json")
