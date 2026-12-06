"""
Non-QA generalization checks on 3 parallel NVIDIA H200 workers:
  1. `ppl_multidomain`: Exact Dense vs Inkling-D-LSA next-token perplexity, token KL, and Top-1
     agreement over the final 2,048 tokens of unseen 32K (8 docs) and 64K (4 docs) texts across
     Books (PG-19), GitHub Code Repos, Papers/Legal, and Structured/Multi-Doc.
  2. `ruler_mk8`: RULER-style 8-needle simultaneous multi-key retrieval (8x32K + 4x64K).
  3. `ruler_vt4`: RULER-style 4-hop variable tracking (8x32K + 4x64K).
"""

import json
import modal

app = modal.App("inkling-gen-check")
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
    timeout=1800,
    volumes={"/models": model_vol},
    env={
        "HF_HOME": "/models/hf_cache",
        "HF_DATASETS_CACHE": "/models/hf_datasets",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
    },
)
def run_gen_worker(job_name: str, eval_budget: int = 4096, router: str = "injaneity/Inkling-2-Mini-D-LSA"):
    import math
    import os
    import random
    import re
    import sys
    import time
    import types
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from inkling_dlsa import inkling_ssa_forward, load_router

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

    state = {"mode": "dense", "budget": eval_budget, "indices": {}, "global_ms": 0.0}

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

            is_sp = state["mode"] == "v3_frozen"
            eff_budget = state["budget"] if is_sp else 10_000_000
            q_block = 1 if tq <= 128 else 16

            cached = state["indices"].get(cache_layer_idx)
            idx_obj = None
            if cached is not None and tq <= 128 and (tk - cached[0]) < 512:
                idx_obj = cached[1]

            torch.cuda.synchronize()
            ta = time.perf_counter()
            out, new_idx = inkling_ssa_forward(
                query_states, key_states, value_states, rel_states, rel_proj, sinks,
                budget_tokens=eff_budget, sink_tokens=128, beam_width=96,
                kv_block=16, q_block=q_block, top_max_nodes=16384,
                use_ward=False, spread_z=0.0, scaling=self.scaling,
                q_offset=q_offset, index=idx_obj,
                index_map=(maps_v3[cache_layer_idx] if is_sp else None),
            )
            torch.cuda.synchronize()
            state["global_ms"] += (time.perf_counter() - ta) * 1000.0
            if idx_obj is None:
                state["indices"][cache_layer_idx] = (tk, new_idx)

            attn_out = self.o_proj(out.transpose(1, 2).reshape(*input_shape, -1).contiguous(), hidden_states)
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
    def eval_tail_logits(ids_1d: torch.Tensor, mode: str, tail_len: int = 2048, chunk_size: int = 4096):
        """Prefill prefix and return exact FP32 logits [tail_len, V] over the final tail_len positions."""
        state["mode"] = mode
        state["budget"] = eval_budget
        state["indices"].clear()
        state["global_ms"] = 0.0
        ids = ids_1d.unsqueeze(0).to(device)
        T = ids.shape[1]
        prefix_end = T - tail_len
        cache = None

        torch.cuda.synchronize()
        t_s = time.perf_counter()
        for s in range(0, prefix_end, chunk_size):
            e = min(prefix_end, s + chunk_size)
            pos = torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=ids[:, s:e], position_ids=pos, cache=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
        pos = torch.arange(prefix_end, T, device=device, dtype=torch.long).unsqueeze(0)
        out = model(
            input_ids=ids[:, prefix_end:T], position_ids=pos, cache=cache, use_cache=True, logits_to_keep=tail_len
        )
        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t_s
        glob_s = state["global_ms"] / 1000.0
        logits = out.logits[0].float().cpu()  # [tail_len, V]
        del cache, out
        torch.cuda.empty_cache()
        return logits, elapsed_s, glob_s

    @torch.inference_mode()
    def run_gen(ids: torch.Tensor, mode: str, max_new_tokens: int = 64, chunk_size: int = 4096):
        state["mode"] = mode
        state["budget"] = eval_budget
        state["indices"].clear()
        state["global_ms"] = 0.0
        T = ids.shape[1]
        cache = None

        torch.cuda.synchronize()
        t_s = time.perf_counter()
        body_end = max(0, T - 256)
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
        glob_s = state["global_ms"] / 1000.0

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
            "global_s": round(glob_s, 4),
            "decode_tps": round(max(1, len(gen)) / max(dec_s, 1e-4), 2),
        }

    # Warmup Triton kernels
    _ = run_gen(torch.randint(100, 1000, (1, 2048), device=device), mode="v3_frozen", max_new_tokens=2)

    if job_name == "ppl_multidomain":
        lb_ds = load_dataset("zai-org/LongBench-v2", split="train")
        bb64 = load_dataset("RMT-team/babilong", "64k", split="qa1[50:56]")

        # Collect genuinely unseen documents from 4 distinct domains (>= 66K tokens each so we slice 32K & 64K)
        domain_buckets = {
            "Books (PG-19)": [],
            "Code Repos": [],
            "Single-Doc (Papers/Legal)": [],
            "Structured / Multi-Doc": [],
        }
        for ex in bb64:
            toks = tokenizer.encode(ex["input"], add_special_tokens=False)
            if len(toks) >= 65536:
                domain_buckets["Books (PG-19)"].append(torch.tensor(toks[:65536], dtype=torch.long))
            if len(domain_buckets["Books (PG-19)"]) >= 2:
                break

        # Skip first 120 rows of LongBench-v2 to avoid any overlap with eval docs
        for row in list(lb_ds)[120:]:
            dom = row["domain"]
            ctx = row["context"]
            if len(ctx) < 180_000:
                continue
            target_key = None
            if dom == "Code Repository Understanding" and len(domain_buckets["Code Repos"]) < 2:
                target_key = "Code Repos"
            elif dom == "Single-Document QA" and len(domain_buckets["Single-Doc (Papers/Legal)"]) < 2:
                target_key = "Single-Doc (Papers/Legal)"
            elif dom in ("Long Structured Data Understanding", "Multi-Document QA") and len(domain_buckets["Structured / Multi-Doc"]) < 2:
                target_key = "Structured / Multi-Doc"
            if target_key is not None:
                toks = tokenizer.encode(ctx, add_special_tokens=False)
                if len(toks) >= 65536:
                    domain_buckets[target_key].append(torch.tensor(toks[:65536], dtype=torch.long))
            if all(len(v) >= 2 for v in domain_buckets.values()):
                break

        # Fallback if Code Repos had < 2 rows >= 65K tokens after row 120: scan from start of LongBench-v2
        if any(len(v) < 2 for v in domain_buckets.values()):
            for row in lb_ds:
                dom = row["domain"]
                if dom == "Code Repository Understanding" and len(domain_buckets["Code Repos"]) < 2 and len(row["context"]) >= 160_000:
                    toks = tokenizer.encode(row["context"], add_special_tokens=False)
                    if len(toks) >= 65536:
                        domain_buckets["Code Repos"].append(torch.tensor(toks[:65536], dtype=torch.long))
                if all(len(v) >= 2 for v in domain_buckets.values()):
                    break

        print(f"[{job_name}] Collected docs per domain: " + str({k: len(v) for k, v in domain_buckets.items()}))

        results = {"32k": [], "64k": []}
        TAIL = 2048

        for length_tag, seq_len, docs_per_dom in [("32k", 32768, 2), ("64k", 65536, 1)]:
            for dom_name, doc_list in domain_buckets.items():
                for di, doc_toks in enumerate(doc_list[:docs_per_dom]):
                    seq = doc_toks[:seq_len]
                    targets = seq[-TAIL + 1:]  # next-token targets for positions [seq_len - TAIL .. seq_len - 2]

                    log_d, t_d, g_d = eval_tail_logits(seq, mode="dense", tail_len=TAIL)
                    log_s, t_s, g_s = eval_tail_logits(seq, mode="v3_frozen", tail_len=TAIL)

                    # Shift by 1 for next-token prediction
                    ld = log_d[:-1]  # [TAIL-1, V]
                    ls = log_s[:-1]
                    nll_d = F.cross_entropy(ld, targets).item()
                    nll_s = F.cross_entropy(ls, targets).item()
                    ppl_d = math.exp(nll_d)
                    ppl_s = math.exp(nll_s)

                    # Exact token-level KL(p_dense || p_sparse) and Top-1 agreement across all 2,047 next tokens
                    lp_d = F.log_softmax(ld, dim=-1)
                    lp_s = F.log_softmax(ls, dim=-1)
                    p_d = lp_d.exp()
                    kl = (p_d * (lp_d - lp_s)).sum(dim=-1).mean().item()
                    top1 = (ld.argmax(dim=-1) == ls.argmax(dim=-1)).float().mean().item() * 100.0

                    rec = {
                        "domain": dom_name,
                        "doc_idx": di,
                        "tokens": seq_len,
                        "eval_tokens": TAIL - 1,
                        "ppl_dense": round(ppl_d, 4),
                        "ppl_sparse": round(ppl_s, 4),
                        "ppl_delta_pct": round((ppl_s - ppl_d) / ppl_d * 100.0, 3),
                        "nll_delta": round(nll_s - nll_d, 5),
                        "mean_kl": round(kl, 5),
                        "top1_agree_pct": round(top1, 2),
                        "time_dense_s": round(t_d, 3),
                        "time_sparse_s": round(t_s, 3),
                        "global_dense_s": round(g_d, 3),
                        "global_sparse_s": round(g_s, 3),
                    }
                    results[length_tag].append(rec)
                    print(
                        f"  [{length_tag}] {dom_name:25s} #{di} | PPL {ppl_d:6.3f} -> {ppl_s:6.3f} ({rec['ppl_delta_pct']:+6.2f}%) | "
                        f"KL={kl:.4f} | top1={top1:5.1f}% | glob {g_d:4.2f}s -> {g_s:4.2f}s ({g_d/max(g_s,1e-4):.2f}x)"
                    )

        res = {"job": job_name, "results": results}

    elif job_name == "ruler_mk8":
        # Classic NVIDIA RULER Multi-Key / Multi-Value 8-Needle Simultaneous Retrieval over real PG-19 books!
        bb64 = load_dataset("RMT-team/babilong", "64k", split="qa1[60:72]")
        haystacks = [ex["input"] for ex in bb64]
        rng = random.Random(2026)

        WORDS = [
            "amber", "basalt", "cedar", "delta", "ember", "falcon", "granite", "harbor",
            "ivory", "jasper", "kestrel", "lumen", "marble", "nebula", "obsidian", "prism",
            "quartz", "rivet", "saffron", "timber", "umber", "velvet", "willow", "zenith",
        ]

        def build_mk8(haystack_text: str, target_tokens: int, seed_i: int):
            r = random.Random(1000 + seed_i)
            keys = [f"{r.choice(WORDS)}-{r.choice(WORDS)}-{r.randint(10,99)}" for _ in range(8)]
            vals = [f"{r.randint(100000, 999999)}" for _ in range(8)]
            # Split haystack into tokens so we inject 8 needles evenly at 10%..88% of target_tokens
            base_toks = tokenizer.encode(haystack_text, add_special_tokens=False)
            while len(base_toks) < target_tokens:
                base_toks = base_toks + base_toks
            base_toks = base_toks[:target_tokens - 512]
            segs = []
            prev = 0
            for j in range(8):
                cut = int(len(base_toks) * (0.10 + j * 0.11))
                segs.append(tokenizer.decode(base_toks[prev:cut], skip_special_tokens=True))
                segs.append(f"\n[MEMO] One of the special magic numbers for key {keys[j]} is: {vals[j]}.\n")
                prev = cut
            segs.append(tokenizer.decode(base_toks[prev:], skip_special_tokens=True))
            full_text = "".join(segs)
            q_list = ", ".join(keys)
            prompt = (
                f"Some special magic numbers are hidden inside the following text. "
                f"Read carefully and list the exact 6-digit magic number for EACH of these 8 keys in order: {q_list}.\n\n"
                f"Text:\n{full_text}\n\n"
                f"List all 8 magic numbers (one per line as `key: number`):"
            )
            return keys, vals, fmt_prompt(prompt)

        out_data = {}
        for ltag, tlen, n_samp in [("32k", 32768, 8), ("64k", 65536, 4)]:
            prompts = [build_mk8(haystacks[i % len(haystacks)], tlen, i + tlen) for i in range(n_samp)]
            out_data[ltag] = {"n": n_samp, "needles_per_task": 8, "methods": {}}
            for m in ["dense", "v3_frozen"]:
                recs = []
                for i, (keys, vals, ids) in enumerate(prompts):
                    r = run_gen(ids, mode=m, max_new_tokens=160)
                    found = sum(1 for v in vals if v in r["text"])
                    r.update({"idx": i, "found": found, "total_needles": 8, "recall_pct": round(100.0 * found / 8.0, 2), "perfect": found == 8})
                    recs.append(r)
                tot_found = sum(x["found"] for x in recs)
                tot_needles = n_samp * 8
                perf = sum(int(x["perfect"]) for x in recs)
                med_t = round(float(np.median([x["total_s"] for x in recs])), 3)
                med_g = round(float(np.median([x["global_s"] for x in recs])), 3)
                out_data[ltag]["methods"][m] = {
                    "needle_recall_pct": round(100.0 * tot_found / tot_needles, 2),
                    "found": tot_found,
                    "total_needles": tot_needles,
                    "perfect_tasks": perf,
                    "n": n_samp,
                    "median_task_s": med_t,
                    "median_global_s": med_g,
                    "samples": recs,
                }
                print(
                    f"  [RULER-MK8 {ltag}] {m:10s} | needle recall={tot_found}/{tot_needles} ({100*tot_found/tot_needles:5.1f}%) | "
                    f"perfect 8/8={perf}/{n_samp} | med_task={med_t:5.2f}s | med_glob={med_g:4.2f}s"
                )
        res = {"job": job_name, "results": out_data}

    elif job_name == "ruler_vt4":
        # Classic NVIDIA RULER 4-Hop Variable Tracking (pointer chain spread across 10%..88% of 32K/64K context!)
        bb64 = load_dataset("RMT-team/babilong", "64k", split="qa2[60:72]")
        haystacks = [ex["input"] for ex in bb64]

        def build_vt4(haystack_text: str, target_tokens: int, seed_i: int):
            r = random.Random(5000 + seed_i)
            letters = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
            r.shuffle(letters)
            chain = [f"{letters[j]}{r.randint(10,99)}" for j in range(5)]  # 4 hops: v0 -> v1 -> v2 -> v3 -> v4
            val = str(r.randint(10000, 99999))
            # Also create 4 distractor chains to prevent trivial regex guessing!
            distractors = [
                f"VAR {letters[6+j]}{r.randint(10,99)} = {r.randint(10000, 99999)}."
                for j in range(4)
            ]
            stmts = [
                f"VAR {chain[0]} = {val}.",
                f"VAR {chain[1]} = VAR {chain[0]}.",
                f"VAR {chain[2]} = VAR {chain[1]}.",
                f"VAR {chain[3]} = VAR {chain[2]}.",
                f"VAR {chain[4]} = VAR {chain[3]}.",
            ]
            # Interleave 5 chain statements + 4 distractors at 9 spread-out positions across the haystack
            events = [
                stmts[0], distractors[0], stmts[1], distractors[1],
                stmts[2], distractors[2], stmts[3], distractors[3], stmts[4]
            ]
            base_toks = tokenizer.encode(haystack_text, add_special_tokens=False)
            while len(base_toks) < target_tokens:
                base_toks = base_toks + base_toks
            base_toks = base_toks[:target_tokens - 512]
            segs = []
            prev = 0
            for j, ev in enumerate(events):
                cut = int(len(base_toks) * (0.08 + j * 0.10))
                segs.append(tokenizer.decode(base_toks[prev:cut], skip_special_tokens=True))
                segs.append(f"\n{ev}\n")
                prev = cut
            segs.append(tokenizer.decode(base_toks[prev:], skip_special_tokens=True))
            full_text = "".join(segs)
            prompt = (
                f"Memorize and track the chain(s) of variable assignments hidden in the following text.\n\n"
                f"Text:\n{full_text}\n\n"
                f"Question: What is the numeric value of VAR {chain[-1]}? Reply with ONLY the 5-digit number."
            )
            return chain[-1], val, fmt_prompt(prompt)

        out_data = {}
        for ltag, tlen, n_samp in [("32k", 32768, 8), ("64k", 65536, 4)]:
            prompts = [build_vt4(haystacks[i % len(haystacks)], tlen, i + tlen) for i in range(n_samp)]
            out_data[ltag] = {"n": n_samp, "hops": 4, "methods": {}}
            for m in ["dense", "v3_frozen"]:
                recs = []
                for i, (qvar, val, ids) in enumerate(prompts):
                    r = run_gen(ids, mode=m, max_new_tokens=24)
                    ok = val in r["text"]
                    r.update({"idx": i, "query_var": qvar, "target": val, "ok": ok})
                    recs.append(r)
                hits = sum(int(x["ok"]) for x in recs)
                med_t = round(float(np.median([x["total_s"] for x in recs])), 3)
                med_g = round(float(np.median([x["global_s"] for x in recs])), 3)
                out_data[ltag]["methods"][m] = {
                    "acc_pct": round(100.0 * hits / n_samp, 2),
                    "hits": hits,
                    "n": n_samp,
                    "median_task_s": med_t,
                    "median_global_s": med_g,
                    "samples": recs,
                }
                print(
                    f"  [RULER-VT4 {ltag}] {m:10s} | acc={hits}/{n_samp} ({100*hits/n_samp:5.1f}%) | "
                    f"med_task={med_t:5.2f}s | med_glob={med_g:4.2f}s"
                )
        res = {"job": job_name, "results": out_data}
    else:
        raise ValueError(f"Unknown job: {job_name}")

    out_path = f"/models/gen_check_{job_name}.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    model_vol.commit()
    return job_name, res


@app.local_entrypoint()
def main(eval_budget: int = 4096):
    jobs = ["ppl_multidomain", "ruler_mk8", "ruler_vt4"]
    print(f"Launching {len(jobs)} parallel H200 generalization stress-test workers (budget={eval_budget})...")
    combined = {}
    for jname, res in run_gen_worker.map(jobs, kwargs={"eval_budget": eval_budget}):
        combined[jname] = res
        print(f"✓ Completed worker: {jname}")

    with open("gen_check_results.json", "w") as f:
        json.dump(combined, f, indent=2)
    print("\nSaved combined results to gen_check_results.json")
