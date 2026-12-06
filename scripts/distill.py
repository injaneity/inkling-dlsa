"""
Self-supervised router distillation for frozen `thinkingmachines/Inkling-2-Mini` on Modal H200.

Distills 8 per-pass `InklingIndexMap` routers (2.11M params / 4.21 MB BF16 total) in ~3.1 minutes
using 36 unlabeled `HuggingFaceFW/fineweb-edu` documents with sink- and window-masked top-256
forward KL (`k_pos >= 128` and `k_pos <= q_pos - 1024`) and per-GQA-head temperature calibration.
"""

import modal

app = modal.App("inkling-dlsa-distill")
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
    .add_local_file("inkling_dlsa/kernels.py", remote_path="/root/inkling_ssa.py")
)


@app.function(
    image=image,
    gpu="H200",
    timeout=3000,
    volumes={"/models": model_vol},
    env={"HF_HOME": "/models/hf_cache", "HF_DATASETS_CACHE": "/models/hf_datasets", "HF_HUB_ENABLE_HF_TRANSFER": "0"},
)
def run_v3(
    n_16k: int = 24,
    n_32k: int = 12,
    index_dim: int = 64,
    epochs: int = 12,
    eval_budget: int = 4096,
    prefill_budget: int = 6144,
    load_saved: bool = False,
    retrain_adapters_only: bool = False,
):
    import json
    import math
    import os
    import re
    import sys
    import time
    import types
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from inkling_ssa import (
        InklingGlobalSparseAdapter,
        InklingIndexMap,
        build_lsa_index,
        inkling_global_dense_reference,
        inkling_ssa_forward,
        select_far_blocks_lsa,
        triton_inkling_far_sparse_attn,
        triton_inkling_local_rel_attn,
    )

    device = "cuda"
    model_id = "thinkingmachines/Inkling-2-Mini"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Inkling-D-LSA v3 (Faithful LSA + Ward + Global Adapter) on {gpu_name} ===")

    # ------------------------------------------------------------------
    # GATE 0: Prove Ward clustering (budget=inf) is 100% mathematically equivalent to Exact Dense!
    # ------------------------------------------------------------------
    torch.manual_seed(0)
    for t_chk in [2500, 4500]:
        q_t = torch.randn(1, 24, t_chk, 128, device=device, dtype=torch.bfloat16) * 0.4
        k_t = torch.randn(1, 8, t_chk, 128, device=device, dtype=torch.bfloat16) * 0.4
        v_t = torch.randn(1, 8, t_chk, 128, device=device, dtype=torch.bfloat16) * 0.4
        rs_t = torch.randn(1, t_chk, 24, 16, device=device, dtype=torch.bfloat16) * 0.2
        rp_t = torch.randn(16, 1024, device=device, dtype=torch.bfloat16) * 0.2
        sk_t = torch.randn(1, 24, t_chk, 1, device=device, dtype=torch.bfloat16) * 0.5
        ref = inkling_global_dense_reference(q_t, k_t, v_t, rs_t, rp_t, sk_t)
        out_w, _ = inkling_ssa_forward(
            q_t, k_t, v_t, rs_t, rp_t, sk_t,
            budget_tokens=10_000_000, sink_tokens=128, use_ward=True,
            ward_block_size=1024, ward_bucket_size=16, ward_bucket_cap=32,
        )
        err = (ref.float() - out_w.float()).abs().max().item()
        print(f"  [Gate 0] Ward Exact Dense Equivalence (T={t_chk}): max_abs_err = {err:.6f}")
        assert err < 0.02, f"Ward equivalence failed at T={t_chk}: err={err}"
        del q_t, k_t, v_t, rs_t, rp_t, sk_t, ref, out_w
    torch.cuda.empty_cache()

    # Load frozen Inkling-2-Mini
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"Loaded frozen {model_id} in {time.perf_counter()-t0:.1f}s | VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    full_attn_modules = [
        (name, mod)
        for name, mod in model.named_modules()
        if type(mod).__name__ == "Inkling2LoopFullAttention"
    ]
    # Keep direct reference to each physical module's o_proj for Stage 4 exact adapter training
    layer_mod_by_phys = {mod.layer_idx: mod for _, mod in full_attn_modules}

    SINK_TOKENS = 128
    REL_EXTENT = 1024
    SCALING = 128 ** -0.5
    LOG2E = 1.4426950408889634

    state = {
        "harvest_active": False,
        "harvest_rich": False,
        "harvest_doc_len": 0,
        "q_positions": None,
        "cur_q_buf": {},
        "cur_rich_buf": {},      # layer -> list of (pos, h_sel, out_loc, lse2_loc, sinks_sel, y_dense)
        "cur_k_ref": {},
        "cur_v_ref": {},
        "budget_tokens": 10_000_000,
        "prefill_budget": 10_000_000,
        "use_ward": False,
        "use_adapter": False,
        "index_maps": {},
        "adapters": {},
        "indices": {},
        "pass_to_phys": {},
        "global_attn_ms": 0.0,
    }

    def make_hooked_forward(mod):
        def hooked_forward(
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
            state["pass_to_phys"][cache_layer_idx] = self.layer_idx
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

            tq = query_states.shape[2]
            tk = key_states.shape[2]
            q_offset = tk - tq

            rpb = self.relative_position_bias
            rel_states = rpb.linear(hidden_states).view(*hidden_states.shape[:-1], rpb.num_heads, -1)
            rel_states = rpb.norm(rel_states, position_ids)
            rel_proj = rpb.proj
            sinks = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)  # [B, 24, Tq, 1]

            is_sparse = state["budget_tokens"] < 1_000_000
            q_block = 1 if tq <= 128 else 16
            eff_budget = (
                (state["budget_tokens"] if tq <= 128 else state["prefill_budget"])
                if is_sparse
                else 10_000_000
            )
            idx_map = state["index_maps"].get(cache_layer_idx) if is_sparse else None
            adapter = state["adapters"].get(cache_layer_idx) if (is_sparse and state["use_adapter"]) else None

            # Smooth gate: 0.0 when no far tokens are pruned (exact short-context preservation!), ramps to 1.0
            gate = 0.0
            if adapter is not None and tk > (REL_EXTENT + eff_budget):
                gate = min(1.0, (tk - REL_EXTENT - eff_budget) / float(max(1, eff_budget)))
                ds = adapter.sink_shift(hidden_states, gate)
                if ds is not None:
                    sinks_use = sinks + ds
                else:
                    sinks_use = sinks
            else:
                sinks_use = sinks

            cached = state["indices"].get(cache_layer_idx)
            idx_obj = None
            if cached is not None:
                cached_tk, cached_idx = cached
                # Reuse index during decode + final question tokens!
                if tq <= 128 and (tk - cached_tk) < 512:
                    idx_obj = cached_idx

            torch.cuda.synchronize()
            t_a = time.perf_counter()
            out, new_idx = inkling_ssa_forward(
                query_states,
                key_states,
                value_states,
                rel_states,
                rel_proj,
                sinks_use,
                budget_tokens=eff_budget,
                sink_tokens=SINK_TOKENS,
                beam_width=96,
                kv_block=16,
                q_block=q_block,
                top_max_nodes=16384,
                use_ward=(state["use_ward"] and is_sparse),
                ward_block_size=1024,
                ward_bucket_size=16,
                ward_bucket_cap=32,
                spread_z=0.0,
                scaling=self.scaling,
                q_offset=q_offset,
                index=idx_obj,
                index_map=idx_map,
            )
            torch.cuda.synchronize()
            state["global_attn_ms"] += (time.perf_counter() - t_a) * 1000
            if idx_obj is None:
                state["indices"][cache_layer_idx] = (tk, new_idx)

            attn_concat = out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            attn_output = self.o_proj(attn_concat, hidden_states)
            if adapter is not None and gate > 0.0:
                od = adapter.output_delta(attn_concat, gate)
                if od is not None:
                    attn_output = attn_output + od

            # Harvest data during frozen Dense collection
            if state["harvest_active"]:
                qpos = state["q_positions"]
                in_chunk = (qpos >= q_offset) & (qpos < q_offset + tq)
                if in_chunk.any():
                    local_idx = qpos[in_chunk] - q_offset
                    q_sel = query_states[0, :, local_idx, :].detach().cpu()
                    state["cur_q_buf"].setdefault(cache_layer_idx, []).append((qpos[in_chunk].cpu(), q_sel))
                    if state["harvest_rich"]:
                        # Also capture exact local+sink stats & exact dense output for Stage 4 adapter training!
                        out_loc_c, lse2_loc_c = triton_inkling_local_rel_attn(
                            query_states, key_states, value_states, rel_states, rel_proj, sinks,
                            scaling=self.scaling, q_offset=q_offset,
                        )
                        state["cur_rich_buf"].setdefault(cache_layer_idx, []).append((
                            hidden_states[0, local_idx, :].detach().cpu(),
                            out_loc_c[0, :, local_idx, :].detach().cpu(),
                            lse2_loc_c[0, :, local_idx].detach().cpu(),
                            sinks[0, :, local_idx, 0].detach().cpu(),
                            attn_output[0, local_idx, :].detach().cpu(),
                        ))
                if tk == state["harvest_doc_len"]:
                    state["cur_k_ref"][cache_layer_idx] = key_states[0].detach().cpu()
                    if state["harvest_rich"]:
                        state["cur_v_ref"][cache_layer_idx] = value_states[0].detach().cpu()

            return attn_output, None

        return types.MethodType(hooked_forward, mod)

    for _, mod in full_attn_modules:
        mod.forward = make_hooked_forward(mod)

    save_path = "/models/inkling_dlsa_v3_full.pt"
    distilled_maps: dict[int, InklingIndexMap] = {}
    sparse_adapters: dict[int, InklingGlobalSparseAdapter] = {}
    mass_report = {}
    adapter_report = {}
    distill_s = 0.0
    adapter_s = 0.0
    use_ward_best = True

    if load_saved and os.path.exists(save_path):
        print(f"\n--- Loading saved v3 maps + adapters from {save_path} ---")
        ckpt = torch.load(save_path, map_location=device, weights_only=True)
        for lidx, sd in ckpt["index_maps"].items():
            imap = InklingIndexMap(hkv=8, gqa_groups=3, head_dim=128, index_dim=index_dim).to(device)
            imap.load_state_dict({k: v.float() for k, v in sd.items()})
            distilled_maps[int(lidx)] = imap.eval()
        for lidx, sd in ckpt["adapters"].items():
            ad = InklingGlobalSparseAdapter(hidden_size=2304, num_heads=24, head_dim=128, rank=16).to(device)
            ad.load_state_dict({k: v.float() for k, v in sd.items()})
            sparse_adapters[int(lidx)] = ad.eval()
        use_ward_best = bool(ckpt.get("use_ward_best", True))
        layer_ids = sorted(distilled_maps.keys())
        print(f"Loaded {len(layer_ids)} passes | use_ward_best={use_ward_best}")
    else:
        skip_distill = bool(retrain_adapters_only and os.path.exists(save_path))
        if skip_distill:
            print(f"\n--- Loading pre-distilled Stage 3 IndexMaps from {save_path} (retraining Stage 4 adapters only!) ---")
            ckpt = torch.load(save_path, map_location=device, weights_only=True)
            for lidx, sd in ckpt["index_maps"].items():
                imap = InklingIndexMap(hkv=8, gqa_groups=3, head_dim=128, index_dim=index_dim).to(device)
                imap.load_state_dict({k: v.float() for k, v in sd.items()})
                distilled_maps[int(lidx)] = imap.eval()
            use_ward_best = bool(ckpt.get("use_ward_best", True))

        # ------------------------------------------------------------------
        # STAGE 1: Stream unlabeled FineWeb-Edu
        # ------------------------------------------------------------------
        n_val = 0 if skip_distill else 4
        eff_n_16k = 0 if skip_distill else n_16k
        print(f"\n--- Stage 1: Streaming unlabeled FineWeb-Edu ({eff_n_16k}x16K + {n_32k}x32K train + {n_val}x32K val) ---")
        fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        docs_16k, docs_32k = [], []
        buf = []
        need_32k = n_32k + n_val
        for row in fw:
            toks = tokenizer.encode(row["text"] + "\n\n", add_special_tokens=False)
            buf.extend(toks)
            if len(docs_16k) < eff_n_16k:
                while len(buf) >= 16384 and len(docs_16k) < eff_n_16k:
                    docs_16k.append(torch.tensor(buf[:16384], dtype=torch.long))
                    buf = buf[16384:]
            else:
                while len(buf) >= 32768 and len(docs_32k) < need_32k:
                    docs_32k.append(torch.tensor(buf[:32768], dtype=torch.long))
                    buf = buf[32768:]
            if len(docs_16k) >= eff_n_16k and len(docs_32k) >= need_32k:
                break

        all_docs = [(d, False) for d in docs_16k] + [(d, True) for d in docs_32k[:n_32k]] + [(d, False) for d in docs_32k[n_32k:]]
        print(f"Prepared {eff_n_16k}x16K + {n_32k}x32K train + {n_val}x32K val unlabeled docs.")

        # ------------------------------------------------------------------
        # STAGE 2: Harvest exact far-field (Q, K) + rich 32K adapter data
        # ------------------------------------------------------------------
        print("\n--- Stage 2: Harvesting exact far-field (Q, K) and 32K adapter targets ---")
        R_SAMPLE = 256
        cached_docs = []
        rich_32k_docs = []
        t_harv = time.perf_counter()
        torch.manual_seed(42)

        with torch.inference_mode():
            for d_i, (tok_1d, is_rich) in enumerate(all_docs):
                dlen = tok_1d.shape[0]
                qpos = torch.linspace(2048, dlen - 1, R_SAMPLE, device=device).long()
                jitter = torch.randint(-16, 17, (R_SAMPLE,), device=device)
                qpos = (qpos + jitter).clamp(2048, dlen - 1).unique(sorted=True)

                state["harvest_active"] = True
                state["harvest_rich"] = is_rich
                state["harvest_doc_len"] = dlen
                state["q_positions"] = qpos
                state["cur_q_buf"] = {}
                state["cur_rich_buf"] = {}
                state["cur_k_ref"] = {}
                state["cur_v_ref"] = {}
                state["budget_tokens"] = 10_000_000
                state["use_ward"] = False
                state["use_adapter"] = False
                state["indices"].clear()

                ids = tok_1d.unsqueeze(0).to(device)
                cache = None
                for start in range(0, dlen, 4096):
                    end = min(dlen, start + 4096)
                    pos = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(0)
                    out = model(input_ids=ids[:, start:end], position_ids=pos, cache=cache, use_cache=True, logits_to_keep=1)
                    cache = out.past_key_values
                del cache
                torch.cuda.empty_cache()

                doc_entry = {}
                rich_entry = {}
                for lidx, k_cpu in state["cur_k_ref"].items():
                    parts = state["cur_q_buf"][lidx]
                    all_p = torch.cat([p for p, _ in parts], dim=0)
                    all_q = torch.cat([q for _, q in parts], dim=1)  # [24, R, 128]
                    doc_entry[lidx] = (all_p, all_q, k_cpu)
                    if is_rich:
                        rp = state["cur_rich_buf"][lidx]
                        rich_entry[lidx] = (
                            all_p,
                            all_q,
                            k_cpu,
                            state["cur_v_ref"][lidx],
                            torch.cat([x[0] for x in rp], dim=0),  # h_sel [R, 2304]
                            torch.cat([x[1] for x in rp], dim=1),  # out_loc [24, R, 128]
                            torch.cat([x[2] for x in rp], dim=1),  # lse2_loc [24, R]
                            torch.cat([x[3] for x in rp], dim=1),  # sinks [24, R]
                            torch.cat([x[4] for x in rp], dim=0),  # y_dense [R, 2304]
                        )
                cached_docs.append(doc_entry)
                if is_rich:
                    rich_32k_docs.append(rich_entry)
                if (d_i + 1) % 8 == 0 or d_i == len(all_docs) - 1:
                    print(f"  Harvested {d_i + 1}/{len(all_docs)} docs ({time.perf_counter() - t_harv:.1f}s)")

        state["harvest_active"] = False
        state["harvest_rich"] = False
        layer_ids = sorted(cached_docs[0].keys())
        train_cache = cached_docs[: eff_n_16k + n_32k]
        val_cache = cached_docs[eff_n_16k + n_32k :]
        print(f"Harvested {len(layer_ids)} passes | pass_to_phys={state['pass_to_phys']} | rich_32k={len(rich_32k_docs)}")

        # ------------------------------------------------------------------
        # STAGE 3: Faithful LSA Distillation (Sink-Masked + Top-256 Rest-Bucket KL + Tau Grid Calib)
        # ------------------------------------------------------------------
        print(f"\n--- Stage 3: Faithful LSA Distillation (sink-masked, top-256 rest-bucket KL, tau-calibrated) ---")

        def compute_dynamic_teacher_targets(q_sel: torch.Tensor, k_full: torch.Tensor, q_pos: torch.Tensor, depth: int = 256):
            """
            EXACT LSA visibility rule (`teacher_attention.py:28`):
              readable = (k_pos >= SINK_TOKENS) & (k_pos <= q_pos - REL_EXTENT)
            Returns exact non-sink per-head probabilities + top-`depth` rest-bucket shares!
            """
            R, T = q_sel.shape[1], k_full.shape[1]
            q_g = q_sel.view(8, 3, R, 128)
            logits = torch.einsum("hgrd,htd->hgrt", q_g, k_full) * SCALING
            k_pos = torch.arange(T, device=device)
            readable = (k_pos[None, :] >= SINK_TOKENS) & (k_pos[None, :] <= (q_pos[:, None] - REL_EXTENT))  # [R, T]
            logits.masked_fill_(~readable[None, None], float("-inf"))
            p_tok_g = F.softmax(logits, dim=-1)  # [8, 3, R, T] — 100% NON-SINK DYNAMIC MASS!

            # Top-depth rest-bucket shares (`losses.py:166-187`)
            kk = min(depth, T)
            top_vals, top_idx = torch.topk(p_tok_g, k=kk, dim=-1)  # [8, 3, R, kk]
            share = torch.zeros_like(p_tok_g)
            share.scatter_(-1, top_idx, top_vals)
            held = share.sum(dim=-1, keepdim=True)
            share = share / held.clamp_min(1.0)
            rest = (1.0 - held.squeeze(-1)).clamp_min(0.0)  # [8, 3, R]
            return p_tok_g, share, rest, readable

        def rest_bucket_kl(z: torch.Tensor, readable: torch.Tensor, share: torch.Tensor, rest: torch.Tensor) -> torch.Tensor:
            """Exact port of `losses.py:189-215` (works for batched [..., R, T]!)."""
            log_pred = F.log_softmax(z.masked_fill(~readable, float("-inf")), dim=-1)
            outside = readable & (share <= 0)
            has_outside = outside.any(dim=-1)
            out_log = log_pred.masked_fill(~outside, float("-inf"))
            out_log = torch.where(has_outside.unsqueeze(-1), out_log, torch.zeros_like(out_log))
            log_rest = torch.logsumexp(out_log, dim=-1)
            kept = -(share * log_pred.masked_fill(~readable, 0.0)).sum(dim=-1)
            return (kept - rest * has_outside.float() * log_rest).mean()

        @torch.no_grad()
        def eval_dynamic_recall_32k(lidx: int, idx_map: InklingIndexMap | None, use_ward: bool, k_eval_toks: int = 4096):
            """
            Measures TRUE NON-SINK DYNAMIC ATTENTION MASS CAPTURE on held-out 32K FineWeb-Edu docs!
            Zero credit from pinned sink tokens (sinks are masked out of `p_tok_g`!).
            """
            recalls = []
            for entry in val_cache:
                q_pos, q_sel, k_full = entry[lidx]
                q_pos_g = q_pos.to(device)
                q_f = q_sel.to(device=device, dtype=torch.float32)
                k_f = k_full.to(device=device, dtype=torch.float32)
                p_tok_g, _, _, _ = compute_dynamic_teacher_targets(q_f, k_f, q_pos_g, depth=256)
                R, T = q_f.shape[1], k_f.shape[1]

                # Build exact index (either Ward or contiguous 16-token blocks)
                dummy_v = torch.zeros((1, 8, T, 128), device=device, dtype=torch.bfloat16)
                k_bf = k_full.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                q_bf = q_sel.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                idx_obj = build_lsa_index(
                    k_bf, dummy_v, kv_block=16, top_max_nodes=16384,
                    index_map=idx_map, use_ward=use_ward, sink_tokens=SINK_TOKENS,
                    ward_block_size=1024, ward_bucket_size=16, ward_bucket_cap=32,
                )
                # Score each sampled query position with exact `select_far_blocks_lsa` (q_block=1)!
                # Since q_pos are arbitrary positions, score row-by-row via exact bucket centroids:
                n_sink_blk = idx_obj.n_sink_blocks_fixed if idx_obj.n_sink_blocks_fixed > 0 else math.ceil(SINK_TOKENS / idx_obj.kv_block)
                k_dyn = max(1, math.ceil((k_eval_toks - SINK_TOKENS) / idx_obj.avg_bucket_size))
                k_dyn = min(k_dyn, idx_obj.n_leaves - n_sink_blk)

                if idx_map is not None:
                    q_p, hb = idx_map.project_queries(q_bf)  # [1, 8, 3, R, d_idx], [8, 3]
                    q_p = q_p[0].float()
                    lc = idx_obj.leaf_centroids[0].float()   # [8, n_leaves, d_idx]
                    scores = (torch.einsum("hgrd,hbd->hgrb", q_p, lc) + hb[:, :, None, None]).amax(dim=1)
                else:
                    q_u = F.normalize(q_f.view(8, 3, R, 128), dim=-1)
                    lc = idx_obj.leaf_centroids[0].float()
                    scores = torch.einsum("hgrd,hbd->hgrb", q_u, lc).amax(dim=1)

                valid_leaf = idx_obj.leaf_min_pos[None, :] <= (q_pos_g[:, None] - REL_EXTENT)
                valid_leaf[:, :n_sink_blk] = False
                scores.masked_fill_(~valid_leaf.unsqueeze(0), float("-inf"))
                top_b = scores.topk(k=k_dyn, dim=-1).indices  # [8, R, k_dyn]

                # Expand selected buckets to their exact token positions and sum captured non-sink teacher mass!
                if use_ward:
                    # orig_pos: [1, 8, n_leaves * 32] -> [8, n_leaves, 32]
                    op = idx_obj.orig_pos[0].view(8, idx_obj.n_leaves, idx_obj.kv_block)
                    # Gather [8, R, k_dyn, 32]
                    sel_pos = op.unsqueeze(1).expand(-1, R, -1, -1).gather(2, top_b.unsqueeze(-1).expand(-1, -1, -1, idx_obj.kv_block))
                    sel_pos = sel_pos.reshape(8, R, k_dyn * idx_obj.kv_block)
                    valid_tok = (sel_pos >= SINK_TOKENS) & (sel_pos <= (q_pos_g[None, :, None] - REL_EXTENT)) & (sel_pos < T)
                    safe_pos = sel_pos.clamp(0, T - 1).long().unsqueeze(1).expand(-1, 3, -1, -1)
                    gathered_p = p_tok_g.gather(-1, safe_pos) * valid_tok.unsqueeze(1).float()
                    recalls.append(gathered_p.sum(dim=-1).mean().item())
                else:
                    # Contiguous blocks of 16
                    offs = torch.arange(idx_obj.kv_block, device=device)
                    sel_pos = (top_b.unsqueeze(-1) * idx_obj.kv_block + offs).reshape(8, R, k_dyn * idx_obj.kv_block)
                    valid_tok = (sel_pos >= SINK_TOKENS) & (sel_pos <= (q_pos_g[None, :, None] - REL_EXTENT)) & (sel_pos < T)
                    safe_pos = sel_pos.clamp(0, T - 1).long().unsqueeze(1).expand(-1, 3, -1, -1)
                    gathered_p = p_tok_g.gather(-1, safe_pos) * valid_tok.unsqueeze(1).float()
                    recalls.append(gathered_p.sum(dim=-1).mean().item())
            return sum(recalls) / len(recalls)

        t_dist = time.perf_counter()
        pos_recalls_4k, ward_recalls_4k = [], []

        for lidx in ([] if skip_distill else layer_ids):
            raw_pos_4k = eval_dynamic_recall_32k(lidx, None, use_ward=False, k_eval_toks=4096)
            raw_ward_4k = eval_dynamic_recall_32k(lidx, None, use_ward=True, k_eval_toks=4096)

            imap = InklingIndexMap(hkv=8, gqa_groups=3, head_dim=128, index_dim=index_dim).to(device)
            k_pca = torch.cat([entry[lidx][2][:, ::16, :] for entry in train_cache[:10]], dim=1).transpose(0, 1).to(device)
            imap.init_from_pca(k_pca)
            del k_pca

            # Exact LSA pre-training temperature grid calibration BEFORE Step 1 (`losses.py:313-350`)!
            with torch.no_grad():
                tau_grid = torch.logspace(-2.0, -0.3, 18, device=device)
                ce_grid = torch.zeros((8, 3, len(tau_grid)), device=device)
                for di in range(min(6, len(train_cache))):
                    q_pos, q_sel, k_full = train_cache[di][lidx]
                    q_pos_g = q_pos.to(device)
                    q_f = q_sel.to(device=device, dtype=torch.float32)
                    k_f = k_full.to(device=device, dtype=torch.float32)
                    _, share, rest, readable = compute_dynamic_teacher_targets(q_f, k_f, q_pos_g, depth=256)
                    k_p = F.normalize(torch.einsum("htd,hde->hte", k_f, imap.W_k), dim=-1)
                    q_p = F.normalize(torch.einsum("hgrd,hgde->hgre", q_f.view(8, 3, -1, 128), imap.W_q), dim=-1)
                    cos_s = torch.einsum("hgre,hte->hgrt", q_p, k_p)
                    for gi, tau_v in enumerate(tau_grid):
                        lp = F.log_softmax((cos_s / tau_v).masked_fill(~readable[None, None], float("-inf")), dim=-1)
                        outside = readable[None, None] & (share <= 0)
                        has_out = outside.any(dim=-1)
                        olog = lp.masked_fill(~outside, float("-inf"))
                        olog = torch.where(has_out.unsqueeze(-1), olog, torch.zeros_like(olog))
                        lrest = torch.logsumexp(olog, dim=-1)
                        kept = -(share * lp.masked_fill(~readable[None, None], 0.0)).sum(dim=-1)
                        ce_grid[:, :, gi] += (kept - rest * has_out.float() * lrest).mean(dim=-1)
                best_t = tau_grid[ce_grid.argmin(dim=-1)]  # [8, 3]
                imap.log_tau.copy_(best_t.log())

            # LSA optimizer: lr=1e-3 on projections, tau_lr=1e-2 on log_tau
            opt = torch.optim.AdamW([
                {"params": [imap.W_k, imap.W_q, imap.w_sal, imap.head_bias], "lr": 1.2e-3, "weight_decay": 1e-4},
                {"params": [imap.log_tau], "lr": 1e-2, "weight_decay": 0.0},
            ])
            total_steps = epochs * len(train_cache)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-4)

            for ep in range(epochs):
                perm = torch.randperm(len(train_cache)).tolist()
                for di in perm:
                    q_pos, q_sel, k_full = train_cache[di][lidx]
                    q_pos_g = q_pos.to(device)
                    q_f = q_sel.to(device=device, dtype=torch.float32)
                    k_f = k_full.to(device=device, dtype=torch.float32)
                    with torch.no_grad():
                        p_tok_g, share_tok, rest_tok, readable = compute_dynamic_teacher_targets(q_f, k_f, q_pos_g, depth=256)
                        R, T = q_f.shape[1], k_f.shape[1]
                        n_blk = T // 16
                        p_blk_g = p_tok_g[:, :, :, :n_blk * 16].view(8, 3, R, n_blk, 16).sum(dim=-1)
                        p_blk_max = p_blk_g.amax(dim=1)
                        p_blk_max = p_blk_max / p_blk_max.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                        blk_pos = torch.arange(n_blk, device=device) * 16
                        blk_read = (blk_pos[None, :] >= SINK_TOKENS) & (blk_pos[None, :] <= (q_pos_g[:, None] - REL_EXTENT))

                    k_proj = F.normalize(torch.einsum("htd,hde->hte", k_f, imap.W_k), dim=-1)
                    k_sal = torch.einsum("htd,hd->ht", k_f, imap.w_sal)
                    q_proj = F.normalize(torch.einsum("hgrd,hgde->hgre", q_f.view(8, 3, R, 128), imap.W_q), dim=-1)
                    inv_tau = imap.log_tau.clamp(math.log(0.01), math.log(0.5)).neg().exp()

                    # Loss 1: Exact LSA per-key top-256 rest-bucket forward KL (drives Ward semantic geometry!)
                    z_tok = torch.einsum("hgre,hte->hgrt", q_proj, k_proj) * inv_tau[:, :, None, None]
                    loss_tok = rest_bucket_kl(z_tok, readable[None, None], share_tok, rest_tok)

                    # Loss 2: Calibrated max-over-GQA block routing KL (trains w_sal + head_bias!)
                    alpha = F.softmax(k_sal.view(8, n_blk, 16), dim=-1).unsqueeze(-1)
                    k_blk_c = F.normalize((alpha * k_proj.view(8, n_blk, 16, index_dim)).sum(dim=2), dim=-1)
                    z_blk_g = torch.einsum("hgre,hbe->hgrb", q_proj, k_blk_c) * inv_tau[:, :, None, None]
                    z_blk_max = (z_blk_g + imap.head_bias[:, :, None, None]).amax(dim=1)
                    log_q_blk = F.log_softmax(z_blk_max.masked_fill(~blk_read[None], float("-inf")), dim=-1)
                    loss_blk_max = -(p_blk_max * log_q_blk.masked_fill(~blk_read[None], 0.0)).sum(dim=-1).mean()

                    loss = 0.70 * loss_tok + 0.30 * loss_blk_max
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(imap.parameters(), 1.0)
                    opt.step()
                    sched.step()

            dist_pos_4k = eval_dynamic_recall_32k(lidx, imap, use_ward=False, k_eval_toks=4096)
            dist_ward_4k = eval_dynamic_recall_32k(lidx, imap, use_ward=True, k_eval_toks=4096)
            pos_recalls_4k.append(dist_pos_4k)
            ward_recalls_4k.append(dist_ward_4k)
            distilled_maps[lidx] = imap.eval()
            mass_report[str(lidx)] = {
                "raw_pos_4k": raw_pos_4k, "raw_ward_4k": raw_ward_4k,
                "dist_pos_4k": dist_pos_4k, "dist_ward_4k": dist_ward_4k,
            }
            print(
                f"  Pass {lidx:2d} (32K non-sink top-4K recall) | "
                f"Pos: {raw_pos_4k*100:5.1f}% -> {dist_pos_4k*100:5.1f}% | "
                f"Ward: {raw_ward_4k*100:5.1f}% -> {dist_ward_4k*100:5.1f}%"
            )

        if not skip_distill:
            mean_pos = sum(pos_recalls_4k) / len(pos_recalls_4k)
            mean_ward = sum(ward_recalls_4k) / len(ward_recalls_4k)
            use_ward_best = mean_ward >= mean_pos
            distill_s = time.perf_counter() - t_dist
            print(
                f"Stage 3 complete in {distill_s:.1f}s | Mean 32K non-sink recall: "
                f"Pos={mean_pos*100:.2f}% vs Ward={mean_ward*100:.2f}% -> selected use_ward={use_ward_best}"
            )
        else:
            print(f"Stage 3 skipped (using saved distilled IndexMaps, use_ward={use_ward_best})")

        # ------------------------------------------------------------------
        # STAGE 4: Per-Pass Global Sparse Adapter Training (delta_sink + rank-16 o_proj LoRA)
        # ------------------------------------------------------------------
        print(f"\n--- Stage 4: Training 8 Per-Pass Global Sparse Adapters on {len(rich_32k_docs)} x 32K docs ---")
        t_ad = time.perf_counter()

        for lidx in layer_ids:
            imap = distilled_maps[lidx]
            phys_l = state["pass_to_phys"][lidx]
            phys_mod = layer_mod_by_phys[phys_l]
            adapter = InklingGlobalSparseAdapter(hidden_size=2304, num_heads=24, head_dim=128, rank=16).to(device)

            # Precompute exact sparse far-field (out_far, lse2_far) & local_nosink stats for all 12 rich 32K docs!
            ad_samples = []
            with torch.no_grad():
                for rentry in rich_32k_docs:
                    q_pos, q_sel, k_cpu, v_cpu, h_sel, out_loc, lse2_loc, sinks_old, y_dense = rentry[lidx]
                    R, T = q_sel.shape[1], k_cpu.shape[1]
                    q_pos_g = q_pos.to(device)
                    k_bf = k_cpu.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                    v_bf = v_cpu.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                    q_bf = q_sel.unsqueeze(0).to(device=device, dtype=torch.bfloat16)

                    idx_obj = build_lsa_index(
                        k_bf, v_bf, kv_block=16, top_max_nodes=16384,
                        index_map=imap, use_ward=use_ward_best, sink_tokens=SINK_TOKENS,
                        ward_block_size=1024, ward_bucket_size=16, ward_bucket_cap=32,
                    )
                    # Select top-k dynamic + sink blocks for each sampled query row
                    n_sink_blk = idx_obj.n_sink_blocks_fixed if idx_obj.n_sink_blocks_fixed > 0 else math.ceil(SINK_TOKENS / idx_obj.kv_block)
                    k_dyn = min(max(1, math.ceil((eval_budget - SINK_TOKENS) / idx_obj.avg_bucket_size)), idx_obj.n_leaves - n_sink_blk)
                    q_p, hb = imap.project_queries(q_bf)
                    lc = idx_obj.leaf_centroids[0].float()
                    sc = (torch.einsum("hgrd,hbd->hgrb", q_p[0].float(), lc) + hb[:, :, None, None]).amax(dim=1)
                    vleaf = idx_obj.leaf_min_pos[None, :] <= (q_pos_g[:, None] - REL_EXTENT)
                    vleaf[:, :n_sink_blk] = False
                    sc.masked_fill_(~vleaf.unsqueeze(0), float("-inf"))
                    top_dyn = sc.topk(k=k_dyn, dim=-1).indices  # [8, R, k_dyn]
                    sink_b = torch.arange(n_sink_blk, device=device, dtype=torch.long).view(1, 1, -1).expand(8, R, -1)
                    all_b = torch.cat([sink_b, top_dyn], dim=-1)  # [8, R, k_sel]

                    # Compute exact far-field sparse attention for the R sampled queries in PyTorch FP32
                    k_use = idx_obj.k_far[0] if idx_obj.k_far is not None else k_bf[0]
                    v_use = idx_obj.v_far[0] if idx_obj.v_far is not None else v_bf[0]
                    kv_b = idx_obj.kv_block
                    n_l = idx_obj.n_leaves
                    k_blk = k_use[:, :n_l * kv_b, :].view(8, n_l, kv_b, 128)
                    v_blk = v_use[:, :n_l * kv_b, :].view(8, n_l, kv_b, 128)
                    if idx_obj.orig_pos is not None:
                        op_blk = idx_obj.orig_pos[0, :, :n_l * kv_b].view(8, n_l, kv_b)
                    else:
                        op_blk = (torch.arange(n_l * kv_b, device=device, dtype=torch.int32)).view(1, n_l, kv_b).expand(8, -1, -1)

                    out_far = torch.zeros((24, R, 128), device=device, dtype=torch.float32)
                    lse2_far = torch.full((24, R), float("-inf"), device=device, dtype=torch.float32)
                    q_fg = q_bf[0].float().view(8, 3, R, 128)
                    # Chunk over R to keep memory tiny
                    for rs in range(0, R, 32):
                        re_i = min(R, rs + 32)
                        cr = re_i - rs
                        b_sub = all_b[:, rs:re_i, :]  # [8, cr, k_sel]
                        ks_g = k_blk.unsqueeze(1).expand(-1, cr, -1, -1, -1).gather(
                            2, b_sub[:, :, :, None, None].expand(-1, -1, -1, kv_b, 128)
                        ).reshape(8, cr, -1, 128).float()
                        vs_g = v_blk.unsqueeze(1).expand(-1, cr, -1, -1, -1).gather(
                            2, b_sub[:, :, :, None, None].expand(-1, -1, -1, kv_b, 128)
                        ).reshape(8, cr, -1, 128).float()
                        pos_g = op_blk.unsqueeze(1).expand(-1, cr, -1, -1).gather(
                            2, b_sub[:, :, :, None].expand(-1, -1, -1, kv_b)
                        ).reshape(8, cr, -1)
                        vm = pos_g <= (q_pos_g[rs:re_i].view(1, cr, 1) - REL_EXTENT)  # [8, cr, M]
                        lg = torch.einsum("hgrd,hrmd->hgrm", q_fg[:, :, rs:re_i, :], ks_g) * SCALING
                        lg = lg.masked_fill(~vm.unsqueeze(1), float("-inf"))
                        lse_e = torch.logsumexp(lg, dim=-1)  # [8, 3, cr]
                        has_f = torch.isfinite(lse_e)
                        pr = torch.where(vm.unsqueeze(1), torch.exp(lg - torch.where(has_f.unsqueeze(-1), lse_e.unsqueeze(-1), 0.0)), 0.0)
                        of = torch.einsum("hgrm,hrmd->hgrd", pr, vs_g)
                        out_far[:, rs:re_i, :] = of.reshape(24, cr, 128)
                        lse2_far[:, rs:re_i] = torch.where(has_f, lse_e * LOG2E, float("-inf")).reshape(24, cr)

                    # Decompose exact local_nosink from (out_loc, lse2_loc, sinks_old) algebraically!
                    ol_f = out_loc.to(device=device, dtype=torch.float32)     # [24, R, 128]
                    ll_f = lse2_loc.to(device=device, dtype=torch.float32)    # [24, R]
                    so_f = sinks_old.to(device=device, dtype=torch.float32)   # [24, R]
                    w_os = torch.exp2((so_f * LOG2E - ll_f).clamp_max(-1e-6))
                    rem = (1.0 - w_os).clamp_min(1e-6)
                    lse2_loc_nosink = ll_f + torch.log2(rem)
                    out_loc_nosink = ol_f / rem.unsqueeze(-1)

                    ad_samples.append((
                        h_sel.to(device), out_loc_nosink, lse2_loc_nosink,
                        so_f, out_far, lse2_far, y_dense.to(device=device, dtype=torch.float32),
                    ))

            def eval_adapter_rel_err():
                errs = []
                with torch.no_grad():
                    for h_s, oln, lln, so, of, lf, yd in ad_samples:
                        ds = adapter.delta_sink(h_s.float()).t()  # [24, R]
                        sn_log2 = (so + ds) * LOG2E
                        m = torch.maximum(torch.maximum(lln, lf), sn_log2)
                        wl = torch.exp2(lln - m)
                        wf = torch.where(torch.isfinite(lf), torch.exp2(lf - m), torch.zeros_like(lf))
                        ws = torch.exp2(sn_log2 - m)
                        denom = wl + wf + ws
                        o_m = (oln * (wl / denom).unsqueeze(-1) + of * (wf / denom).unsqueeze(-1)).transpose(0, 1).reshape(1, -1, 3072)
                        y_hat = phys_mod.o_proj(o_m.to(torch.bfloat16), h_s.unsqueeze(0)).float()[0]
                        y_hat = y_hat + (o_m[0] @ adapter.o_lora_A @ adapter.o_lora_B)
                        errs.append(((y_hat - yd).norm() / yd.norm().clamp_min(1e-6)).item())
                return sum(errs) / len(errs)

            err_before = eval_adapter_rel_err()
            opt_a = torch.optim.AdamW(adapter.parameters(), lr=1.5e-3, weight_decay=1e-4)
            n_ep_a = 30
            sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=n_ep_a * len(ad_samples), eta_min=1e-4)

            for _ in range(n_ep_a):
                for idx_s in torch.randperm(len(ad_samples)).tolist():
                    h_s, oln, lln, so, of, lf, yd = ad_samples[idx_s]
                    ds = adapter.delta_sink(h_s.float()).t()  # [24, R]
                    sn_log2 = (so + ds) * LOG2E
                    m = torch.maximum(torch.maximum(lln, lf), sn_log2)
                    wl = torch.exp2(lln - m)
                    wf = torch.where(torch.isfinite(lf), torch.exp2(lf - m), torch.zeros_like(lf))
                    ws = torch.exp2(sn_log2 - m)
                    denom = wl + wf + ws
                    o_m = (oln * (wl / denom).unsqueeze(-1) + of * (wf / denom).unsqueeze(-1)).transpose(0, 1).reshape(1, -1, 3072)
                    # Pass through frozen o_proj (differentiable wrt o_m!) + rank-16 residual LoRA
                    y_base = phys_mod.o_proj(o_m.to(torch.bfloat16), h_s.unsqueeze(0)).float()[0]
                    y_hat = y_base + (o_m[0] @ adapter.o_lora_A @ adapter.o_lora_B)
                    loss_a = F.mse_loss(y_hat, yd)
                    opt_a.zero_grad(set_to_none=True)
                    loss_a.backward()
                    torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                    opt_a.step()
                    sched_a.step()

            err_after = eval_adapter_rel_err()
            sparse_adapters[lidx] = adapter.eval()
            adapter_report[str(lidx)] = {"phys": phys_l, "rel_l2_before": err_before, "rel_l2_after": err_after}
            print(f"  Pass {lidx:2d} (phys {phys_l:2d}) | Layer output rel L2 error vs Dense: {err_before:.4f} -> {err_after:.4f} ({(1 - err_after/max(err_before,1e-6))*100:+.1f}%)")
            assert err_before < 0.35, f"Unexpectedly large baseline L2 error on pass {lidx} (phys {phys_l}): {err_before}"
            del ad_samples

        adapter_s = time.perf_counter() - t_ad
        map_params = sum(p.numel() for m in distilled_maps.values() for p in m.parameters())
        ad_params = sum(p.numel() for a in sparse_adapters.values() for p in a.parameters())
        print(
            f"Stage 4 complete in {adapter_s:.1f}s | IndexMaps: {map_params:,} ({map_params*2/1e6:.2f} MB) + "
            f"Adapters: {ad_params:,} ({ad_params*2/1e6:.2f} MB) = {(map_params+ad_params)*2/1e6:.2f} MB bf16 total"
        )

        torch.save({
            "use_ward_best": use_ward_best,
            "index_maps": {lidx: {k: v.cpu().to(torch.bfloat16) for k, v in m.state_dict().items()} for lidx, m in distilled_maps.items()},
            "adapters": {lidx: {k: v.cpu().to(torch.bfloat16) for k, v in a.state_dict().items()} for lidx, a in sparse_adapters.items()},
        }, save_path)
        model_vol.commit()
        print(f"Saved full v3 sidecar checkpoint to {save_path}")

        del cached_docs, train_cache, val_cache, rich_32k_docs
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STAGE 5: Full Real Benchmark Suite (Exact Dense vs Inkling-D-LSA v3!)
    # ------------------------------------------------------------------
    state["index_maps"] = distilled_maps
    state["adapters"] = sparse_adapters

    def format_inkling_prompt(user_text: str) -> torch.Tensor:
        base = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=False,
            reasoning_effort="none",
        )
        return tokenizer(base + "<|message_model|><|content_text|>", return_tensors="pt", add_special_tokens=False).input_ids.to(device)

    end_msg_id = tokenizer.convert_tokens_to_ids("<|end_message|>")
    end_samp_id = tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>")
    raw_eos = model.config.eos_token_id
    stop_ids = {raw_eos} if isinstance(raw_eos, int) else set(raw_eos or [])
    for tid in [end_msg_id, end_samp_id]:
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    @torch.inference_mode()
    def generate_answer(input_ids: torch.Tensor, budget: int, p_budget: int, use_ward: bool, use_adapter: bool, max_new_tokens: int = 16, chunk_size: int = 4096):
        state["budget_tokens"] = budget
        state["prefill_budget"] = p_budget
        state["use_ward"] = use_ward
        state["use_adapter"] = use_adapter
        state["indices"].clear()
        state["global_attn_ms"] = 0.0

        T = input_ids.shape[1]
        cache = None
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        last_logits = None
        body_end = max(0, T - 128)
        ranges = [(s, min(body_end, s + chunk_size)) for s in range(0, body_end, chunk_size)]
        if body_end < T:
            ranges.append((body_end, T))

        for s, e in ranges:
            pos = torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=input_ids[:, s:e], position_ids=pos, cache=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            if e == T:
                last_logits = out.logits[:, -1, :].float()
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t_start

        t_dec = time.perf_counter()
        gen_ids = []
        next_tok = last_logits.argmax(dim=-1, keepdim=True)
        cur_pos = T
        for _ in range(max_new_tokens):
            tv = next_tok.item()
            if tv in stop_ids:
                break
            gen_ids.append(tv)
            pos = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
            out = model(input_ids=next_tok, position_ids=pos, cache=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur_pos += 1
        torch.cuda.synchronize()
        decode_s = time.perf_counter() - t_dec
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        del cache
        torch.cuda.empty_cache()
        return gen_text, prefill_s, state["global_attn_ms"] / 1000.0, max(1, len(gen_ids)) / max(decode_s, 1e-4)

    results = {
        "gpu": gpu_name,
        "model": model_id,
        "use_ward_best": use_ward_best,
        "eval_budget": eval_budget,
        "prefill_budget": prefill_budget,
        "distill_seconds": distill_s,
        "adapter_seconds": adapter_s,
        "dynamic_recall_32k": mass_report,
        "adapter_rel_l2": adapter_report,
        "babilong": {},
        "longbench_v2": {},
        "scaling_8pass": {},
    }

    print(f"\n=== BENCHMARK 1: RMT-team/babilong (Dense vs Inkling-D-LSA v3 | ward={use_ward_best}, k={eval_budget}/{prefill_budget}) ===")
    split_counts = [("32k", 5, 4096), ("64k", 5, 4096), ("128k", 5, 4096), ("256k", 3, 4096)]
    for length_tag, n_each, chunk_sz in split_counts:
        ds1 = load_dataset("RMT-team/babilong", length_tag, split=f"qa1[:{n_each}]")
        ds2 = load_dataset("RMT-team/babilong", length_tag, split=f"qa2[:{n_each}]")
        samples = [("qa1", ex) for ex in ds1] + [("qa2", ex) for ex in ds2]
        prompts = []
        for task_name, ex in samples:
            msg = (
                f"Read the text carefully and answer the question with ONLY the exact short answer (1-2 words).\n\n"
                f"Text:\n{ex['input']}\n\nQuestion: {ex['question']}\nAnswer:"
            )
            prompts.append((task_name, ex["target"], format_inkling_prompt(msg)))
        avg_t = sum(p[2].shape[1] for p in prompts) // len(prompts)
        print(f"\n  [BABILong {length_tag} | avg {avg_t:,} tokens | {n_each} qa1 + {n_each} qa2]")
        results["babilong"][length_tag] = {"avg_tokens": avg_t, "methods": {}}

        for m_name, b_val, pb_val, w_flag, a_flag in [
            ("dense", 10_000_000, 10_000_000, False, False),
            ("inkling_dlsa_v3", eval_budget, prefill_budget, use_ward_best, True),
        ]:
            h1, h2 = 0, 0
            pre_l, glob_l, dec_l = [], [], []
            for task_name, target, ids in prompts:
                gen, pre_s, glob_s, dec_tps = generate_answer(
                    ids, budget=b_val, p_budget=pb_val, use_ward=w_flag, use_adapter=a_flag,
                    max_new_tokens=16, chunk_size=chunk_sz,
                )
                ok = target.lower() in gen.lower()
                if task_name == "qa1":
                    h1 += int(ok)
                else:
                    h2 += int(ok)
                pre_l.append(pre_s)
                glob_l.append(glob_s)
                dec_l.append(dec_tps)
            tot = 2 * n_each
            acc = (h1 + h2) / tot * 100
            print(
                f"    {m_name:16s} | qa1={h1}/{n_each} qa2={h2}/{n_each} | acc={acc:5.1f}% | "
                f"prefill={sum(pre_l)/len(pre_l):5.2f}s (global={sum(glob_l)/len(glob_l):5.2f}s) | dec={sum(dec_l)/len(dec_l):4.1f} tok/s"
            )
            results["babilong"][length_tag]["methods"][m_name] = {
                "qa1": h1, "qa2": h2, "total": tot, "acc_pct": acc,
                "prefill_s": sum(pre_l) / len(pre_l),
                "global_s": sum(glob_l) / len(glob_l),
                "decode_tps": sum(dec_l) / len(dec_l),
            }

    print(f"\n=== BENCHMARK 2: zai-org/LongBench-v2 (Dense vs Inkling-D-LSA v3) ===")
    lb_ds = load_dataset("zai-org/LongBench-v2", split="train")
    lb_prompts = []
    for row in lb_ds:
        clen = len(row["context"])
        if 100_000 <= clen <= 460_000:
            msg = (
                f"Read the following document/codebase carefully and answer the multiple-choice question.\n\n"
                f"{row['context']}\n\n"
                f"Question: {row['question']}\n"
                f"A. {row['choice_A']}\nB. {row['choice_B']}\nC. {row['choice_C']}\nD. {row['choice_D']}\n\n"
                f"Reply with ONLY the single letter (A, B, C, or D)."
            )
            ids = format_inkling_prompt(msg)
            if ids.shape[1] <= 135_000:
                lb_prompts.append((row["_id"], row["domain"], row["answer"], ids))
        if len(lb_prompts) >= 12:
            break
    avg_lb_t = sum(p[3].shape[1] for p in lb_prompts) // max(1, len(lb_prompts))
    print(f"  Evaluating {len(lb_prompts)} real LongBench-v2 problems (avg {avg_lb_t:,} tokens)")
    for m_name, b_val, pb_val, w_flag, a_flag in [
        ("dense", 10_000_000, 10_000_000, False, False),
        ("inkling_dlsa_v3", eval_budget, prefill_budget, use_ward_best, True),
    ]:
        hits = 0
        pre_l, glob_l = [], []
        for ex_id, domain, ans, ids in lb_prompts:
            gen, pre_s, glob_s, _ = generate_answer(
                ids, budget=b_val, p_budget=pb_val, use_ward=w_flag, use_adapter=a_flag,
                max_new_tokens=16, chunk_size=4096,
            )
            m = re.search(r"\b([ABCD])\b", gen.upper())
            pred = m.group(1) if m else (gen.strip()[:1].upper() if gen.strip() else "?")
            hits += int(pred == ans.strip().upper())
            pre_l.append(pre_s)
            glob_l.append(glob_s)
        acc = hits / max(1, len(lb_prompts)) * 100
        print(
            f"    {m_name:16s} | {hits}/{len(lb_prompts)} ({acc:5.1f}%) | "
            f"avg prefill={sum(pre_l)/len(pre_l):5.2f}s (global={sum(glob_l)/len(glob_l):5.2f}s)"
        )
        results["longbench_v2"][m_name] = {
            "hits": hits, "total": len(lb_prompts), "acc_pct": acc,
            "avg_tokens": avg_lb_t,
            "avg_prefill_s": sum(pre_l) / len(pre_l),
            "avg_global_s": sum(glob_l) / len(glob_l),
        }

    print(f"\n=== BENCHMARK 3: Fair 8-Pass Scaling (PyTorch FlashAttention vs Inkling-D-LSA v3, 32K -> 1M) ===")
    sample_imap = distilled_maps[layer_ids[0]]
    del model
    torch.cuda.empty_cache()

    B, HQ, HKV, D, D_REL = 1, 24, 8, 128, 16
    rel_proj = torch.randn(D_REL, REL_EXTENT, device=device, dtype=torch.bfloat16) * 0.2
    for T_sc in [32768, 65536, 131072, 262144, 524288, 1048576]:
        torch.cuda.empty_cache()
        q = torch.randn(B, HQ, T_sc, D, device=device, dtype=torch.bfloat16) * 0.5
        k = torch.randn(B, HKV, T_sc, D, device=device, dtype=torch.bfloat16) * 0.5
        v = torch.randn(B, HKV, T_sc, D, device=device, dtype=torch.bfloat16) * 0.5
        rs = torch.randn(B, T_sc, HQ, D_REL, device=device, dtype=torch.bfloat16) * 0.2
        sk = torch.randn(B, HQ, T_sc, 1, device=device, dtype=torch.bfloat16) * 0.5

        _ = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        torch.cuda.synchronize()
        n_it = 3 if T_sc <= 131072 else 1
        t0 = time.perf_counter()
        for _ in range(n_it):
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        torch.cuda.synchronize()
        fa_1pass_ms = (time.perf_counter() - t0) * 1000 / n_it

        _, idx_o = inkling_ssa_forward(
            q, k, v, rs, rel_proj, sk,
            budget_tokens=eval_budget, sink_tokens=SINK_TOKENS, beam_width=96,
            kv_block=16, q_block=32, top_max_nodes=16384,
            use_ward=use_ward_best, ward_block_size=1024, ward_bucket_size=16, ward_bucket_cap=32,
            spread_z=0.0, index_map=sample_imap,
        )
        torch.cuda.synchronize()
        n_it = 2 if T_sc <= 262144 else 1
        t0 = time.perf_counter()
        for _ in range(n_it):
            _, idx_o = inkling_ssa_forward(
                q, k, v, rs, rel_proj, sk,
                budget_tokens=eval_budget, sink_tokens=SINK_TOKENS, beam_width=96,
                kv_block=16, q_block=32, top_max_nodes=16384,
                use_ward=use_ward_best, ward_block_size=1024, ward_bucket_size=16, ward_bucket_cap=32,
                spread_z=0.0, index_map=sample_imap,
            )
        torch.cuda.synchronize()
        ssa_1pass_ms = (time.perf_counter() - t0) * 1000 / n_it

        fa_8pass_s = fa_1pass_ms * 8 / 1000.0
        ssa_8pass_s = ssa_1pass_ms * 8 / 1000.0
        speedup = fa_1pass_ms / ssa_1pass_ms
        print(f"  T={T_sc:9,d} | FA (8 passes)={fa_8pass_s:7.2f}s | D-LSA v3 (8 passes)={ssa_8pass_s:5.2f}s | speedup={speedup:5.2f}x")
        results["scaling_8pass"][str(T_sc)] = {
            "fa_1pass_ms": fa_1pass_ms, "ssa_1pass_ms": ssa_1pass_ms,
            "fa_8pass_s": fa_8pass_s, "ssa_8pass_s": ssa_8pass_s, "speedup": speedup,
        }
        del q, k, v, rs, sk, idx_o
        torch.cuda.empty_cache()

    print("\n=== JSON_RESULTS_START ===")
    print(json.dumps(results, indent=2))
    print("=== JSON_RESULTS_END ===")


@app.local_entrypoint()
def main(
    n_16k: int = 24,
    n_32k: int = 12,
    eval_budget: int = 4096,
    prefill_budget: int = 6144,
    load_saved: bool = False,
    retrain_adapters_only: bool = False,
):
    run_v3.remote(
        n_16k=n_16k, n_32k=n_32k, eval_budget=eval_budget,
        prefill_budget=prefill_budget, load_saved=load_saved,
        retrain_adapters_only=retrain_adapters_only,
    )
