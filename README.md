# inkling-dlsa

Subquadratic Sparse Attention for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) without finetuning the base model.

`inkling-dlsa` replaces Inkling-2-Mini's 8 logical global attention passes with BF16 Triton kernels (exact local attention + sparse far-field attention) routed by a 4.21 MB (`2.11M` params, `0.008%` of backbone) self-supervised index map distilled in 3.1 minutes on 36 unlabeled `FineWeb-Edu` documents. All base weights stay frozen.

- Router weights: [`injaneity/Inkling-2-Mini-D-LSA`](https://huggingface.co/injaneity/Inkling-2-Mini-D-LSA) (`router.safetensors`, 4.21 MB, Apache 2.0)
- Base model: [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache 2.0)

<p align="center">
  <img src="assets/inkling_dlsa_benchmarks.png" width="48%" alt="Sparse beats Dense on 4/4 benchmarks" />
  <img src="assets/inkling_dlsa_scaling_summary.png" width="48%" alt="12x faster attention at 1M tokens" />
</p>

## Setup & Usage

There are two ways to use `inkling-dlsa`: drop the pre-trained 4.21 MB router directly onto `Inkling-2-Mini`, or distill your own router from scratch in ~3 minutes.

### Option 1: Drop-in inference (no training required)

**Requirements:** Linux, NVIDIA GPU with Triton support (Ampere/Hopper/Blackwell), Python 3.10+, PyTorch 2.6+, and enough VRAM for `thinkingmachines/Inkling-2-Mini` (~53 GB in BF16).

```bash
pip install git+https://github.com/injaneity/inkling-dlsa.git
```

```python
import torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer
from inkling_dlsa import patch_inkling_model

model_id = "thinkingmachines/Inkling-2-Mini"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForMultimodalLM.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="cuda"
).eval()

# Downloads router.safetensors (4.21 MB) and patches the 8 global attention passes in place.
# All Inkling-2-Mini weights stay frozen.
ctrl = patch_inkling_model(
    model,
    router="injaneity/Inkling-2-Mini-D-LSA",
    budget_tokens=4096,
)
```

What `patch_inkling_model` does at runtime:
- Finds the 4 physical `Inkling2LoopFullAttention` modules (8 logical passes across the 3x loop) and wraps their `.forward` method. All other 40 passes (local attention, `SConv`, MoE FFNs) are untouched.
- For prompts of length `<= 5,120` (`local 1,024 + far 4,096`), every token is attended to (`max_abs_err = 1.2e-4`, `KL = 5.8e-5`).
- For longer prompts, each global pass computes exact local attention (`dist < 1,024`), uses the 4.21 MB router to pick the top `4,096` far-field tokens (128 pinned initial sink tokens + 248 dynamic 16-token blocks), runs the sparse Triton kernel, and merges both branches exactly in FP32.
- Call `ctrl.reset_cache()` between unrelated prompts when reusing KV caches, or `ctrl.unpatch()` to restore stock dense attention.

### Option 2: Train your own 4.21 MB router from scratch (~3.1 min on 1x H200)

No gradients ever pass through `Inkling-2-Mini`:

1. **Harvest activations (frozen forward passes only):** Stream 36 unlabeled documents from `HuggingFaceFW/fineweb-edu` (`24 x 16K + 12 x 32K` tokens), run `Inkling-2-Mini` under `torch.inference_mode()`, and cache `(Q, K)` pairs at 256 sampled positions per document across all 8 logical global passes.
2. **Distill the 8 tiny routers offline:** On those cached `(Q, K)` pairs, train only the 8 `InklingIndexMap` modules (`263K` params/pass = `2.11M` params / `4.21 MB` BF16 total) for 12 epochs to match the frozen model's own exact far-field attention distribution (masking out the local `1,024`-token window and the `128` hard-pinned initial sink tokens so 100% of gradient goes to dynamic retrieval).
3. **Attach the resulting router:** Pass the saved checkpoint path directly to `patch_inkling_model(model, router="path/to/router.safetensors")`.

To run the full distillation pipeline on Modal:

```bash
modal run scripts/distill.py
```

## Architecture

`Inkling-2-Mini` is a 24-physical-layer looped MoE (48 logical passes, ~52.8 GB in BF16). Only 4 physical layers (`5, 11, 17, 23`) / 8 logical passes (`5, 11, 17, 23, 29, 35, 41, 47`; GQA 24 Q / 8 KV, `head_dim = 128`) run full global attention; the other 40 passes use 1,024-token sliding-window attention and `SConv`.

Text layers omit RoPE, use a bounded relative position bias (`rel_extent = 1,024`, identically `0.0` for `dist >= 1,024`), and include a query-conditioned attention sink. Global attention therefore splits algebraically into:

1. Exact local + sink BF16 Triton kernel (`dist < 1,024`).
2. `tl.int64`-indexed far-field block-sparse BF16 Triton kernel (`dist >= 1,024`): 128 pinned sink tokens plus top-248 dynamic 16-token blocks (`budget = 4,096`).
3. Exact FP32 base-2 online-softmax merge.
4. Per-pass latent router (`InklingIndexMap`: `W_k`, per-GQA-head `W_q`, `log_tau`, `head_bias`, and token salience `w_sal`), distilled on unlabeled [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) with sink- and window-masked top-256 forward KL, following [`Prefrontal-AI/latent-sparse-attention`](https://github.com/Prefrontal-AI/latent-sparse-attention).

## Benchmarks

All evaluations ran on 1x NVIDIA H200 in BF16 with frozen `Inkling-2-Mini`, `budget_tokens = 4096`, `kv_block = 16`, greedy decoding, and `reasoning_effort = "none"`.

### Long-Context QA & Reasoning

| Benchmark | `n` | Avg Tokens | Exact Dense | Inkling-D-LSA | Flips (`+W/-L`) | Median Task Time | Median Global Attn |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [BABILong 32K](https://huggingface.co/datasets/RMT-team/babilong) | 30 | 33.4K | 50.0% (15/30) | **56.7%** (17/30) | +4 / -2 | 10.55s -> 10.60s | 1.25s -> 0.97s (1.29x) |
| [BABILong 64K](https://huggingface.co/datasets/RMT-team/babilong) | 24 | 66.6K | 50.0% (12/24) | **58.3%** (14/24) | +5 / -3 | 23.22s -> 20.09s (-13.5%) | 4.70s -> 2.11s (2.23x) |
| [BABILong 128K](https://huggingface.co/datasets/RMT-team/babilong) | 16 | 130.6K | 43.8% (7/16) | **50.0%** (8/16) | +3 / -2 | 53.46s -> 39.03s (-27.0%) | 17.14s -> 4.97s (3.45x) |
| [LongBench-v2](https://huggingface.co/datasets/zai-org/LongBench-v2) | 36 | 68.5K | 38.9% (14/36) | **44.4%** (16/36) | +2 / -0 | 19.48s -> 17.43s (-10.5%) | 4.67s -> 1.93s (2.42x) |
| **Total (paired)** | **106** | — | **45.3%** (48/106) | **51.9%** (55/106) | **+14 / -7** | up to -27.0% | up to 3.45x |
| BABILong 256K (mean) | 5 | 260.7K | 60.0% (3/5) | **60.0%** (3/5) | — | 131.6s -> 78.3s prefill (-40.5%) | 65.91s -> 12.90s (5.11x) |

Real decode throughput at 256K increased from `3.1 -> 5.3 tok/s` (+71%). Across the 106 paired tasks, exact McNemar one-sided `p = 0.095` (two-sided `p = 0.189`).

### Non-QA Generalization Checks

Evaluated on strictly unseen document slices (`results/gen_check_results.json`):

- **Multi-domain perplexity (24,564 next-token predictions across Books/PG-19, GitHub Code Repos, Papers/Legal, Structured/Multi-Doc):**
  - 32K (8 docs): 8/8 docs had lower PPL than Exact Dense (mean `-0.95%`, mean `KL = 0.0172`, `95.8%` Top-1 agreement).
  - 64K (4 docs): mean `+0.09%` PPL (`-1.12%` Books, `+0.07%` Papers, `+0.60%` Code, `+0.80%` Structured; mean `KL = 0.0174`, `95.9%` Top-1 agreement, `2.02x` global attn).
- **8-Needle simultaneous retrieval (RULER-MK-8 over unseen PG-19 books):**
  - 32K (64 needles): `64/64 (100%)` vs Dense `64/64` (`-6.2%` median task time).
  - 64K (32 needles): `32/32 (100%)` vs Dense `32/32` (`-11.3%` median task time, `2.04x` global attn).

### 32K to 1M Global Attention Scaling vs. PyTorch FlashAttention

Timed across all 8 logical global passes (`B=1, Hq=24, Hkv=8, D=128`, BF16, 1x H200). Baseline is bare `F.scaled_dot_product_attention(is_causal=True, enable_gqa=True)` without Inkling's `rel_bias` or `sink`.

| Context (`T`) | KV Read | FlashAttention (8 passes) | Inkling-D-LSA (8 passes) | Speedup vs. Raw FA |
| :---: | :---: | :---: | :---: | :---: |
| 32K | 15.6% | 0.08s | 0.22s | 0.35x (native Inkling: 1.29-2.45x) |
| 64K | 7.8% | 0.34s | 0.45s | 0.77x (native Inkling: 2.23x) |
| 128K | 3.9% | 1.46s | 0.93s | 1.56x (native Inkling: 3.45x) |
| 256K | 1.95% | 6.53s | 1.85s | 3.53x (native Inkling: 5.11x) |
| 512K | 0.98% | 26.38s | 4.17s | 6.33x |
| **1M** | **0.49%** | **107.43s** | **8.97s** | **11.97x (91.6% less time)** |

## Limitations

- **KV-cache VRAM remains O(T).** This reduces attention compute and memory bandwidth (`0.49%` KV read at 1M), not KV storage.
- **Short-context overhead vs. bare FlashAttention.** Against raw SDPA (without `rel_bias`/`sink`), routing crosses over around `~90K` tokens.
- **Fixed `k = 4,096` bottleneck on uniform global aggregation.** Tasks that must count or aggregate evenly across 500K+ tokens at once cannot fit in a 4K budget.
- **Amdahl's Law.** Only 8 of 48 logical passes are global attention, so end-to-end latency gains are bounded by the remaining MoE and local layers (and by eager Python MoE overhead in Hugging Face `transformers`).
- **Architecture dependence.** Clean post-hoc splitting relies on `Inkling-2-Mini`'s NoPE + bounded `rel_extent = 1,024` + explicit sinks; RoPE-everywhere models typically need larger routers or brief continued pretraining.

## Reproducibility

```bash
modal run scripts/distill.py              # ~3.1 min on 1x H200 (unlabeled FineWeb-Edu)
modal run scripts/eval_benchmarks.py      # BABILong (32K/64K/128K) + LongBench-v2 (n=106)
modal run scripts/eval_generalization.py  # Multi-domain PPL + RULER-MK-8 / VT-4
modal run scripts/bench_scaling.py        # 32K -> 1M 8-pass FlashAttention scaling
```

Raw per-sample JSON logs are stored in [`results/paper_eval_results.json`](results/paper_eval_results.json) and [`results/gen_check_results.json`](results/gen_check_results.json).

## Credits & References

This work builds directly on open research and implementations from:

- **Latent Sparse Attention (D-LSA)** by Ales Kubicek, Andrea Caciolai, Liangzu Peng, Sukrit Sumant, Benjamin Hoover, Fraser Greenlee, Ruairidh M. Battleday, Radim Urban, Torsten Hoefler, and James C. R. Whittington (Prefrontal AI & ETH Zurich): [`Prefrontal-AI/latent-sparse-attention`](https://github.com/Prefrontal-AI/latent-sparse-attention) · [arXiv:2610.42147](https://arxiv.org/abs/2610.42147)
- **Subquadratic Sparse Attention (SSA)** (`SubQ-1.1-Small`, Subquadratic AI): [SubQ-1.1-Small Technical Report](https://subq.ai/subq-1-1-small-technical-report)
- **Base Model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines Lab (Apache 2.0)
- **Datasets & Benchmarks:** [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), [`RMT-team/babilong`](https://huggingface.co/datasets/RMT-team/babilong), [`zai-org/LongBench-v2`](https://huggingface.co/datasets/zai-org/LongBench-v2), and [NVIDIA RULER](https://github.com/NVIDIA/RULER)

```bibtex
@misc{kubicek2026latentsparseattentionsubquadratic,
  title={Latent Sparse Attention: Towards Subquadratic Ultra-Long Context Attention},
  author={Ales Kubicek and Andrea Caciolai and Liangzu Peng and Sukrit Sumant and Benjamin Hoover and Fraser Greenlee and Ruairidh M. Battleday and Radim Urban and Torsten Hoefler and James C. R. Whittington},
  year={2026},
  eprint={2610.42147},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2610.42147},
}
```

## License

Apache 2.0.
