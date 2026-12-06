"""
Drop-in Hugging Face patcher for `thinkingmachines/Inkling-2-Mini`.

Replaces the 4 physical (8 logical) global attention modules (`Inkling2LoopFullAttention`)
with exact local-relative-bias + sparse far-field BF16 Triton kernels routed by the
4.21 MB distilled `InklingIndexMap` sidecar, leaving 100% of Inkling-2-Mini weights frozen.
"""

from __future__ import annotations

import os
import types
from dataclasses import dataclass, field
from typing import Any

import torch

from .kernels import InklingIndexMap, inkling_ssa_forward

DEFAULT_GLOBAL_PASSES = (5, 11, 17, 23, 29, 35, 41, 47)


def load_router(
    router: str | os.PathLike,
    device: str | torch.device = "cuda",
    filename: str = "router.safetensors",
) -> dict[int, InklingIndexMap]:
    """
    Load the 8 per-pass `InklingIndexMap` modules (`4.21 MB` BF16) from either:
      - a Hugging Face Hub repo ID (e.g. `"injaneity/Inkling-2-Mini-D-LSA"`),
      - a local `.safetensors` file, or
      - a local `.pt` checkpoint (`inkling_dlsa_v3_full.pt`).
    """
    path = str(router)
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=path, filename=filename)

    maps: dict[int, InklingIndexMap] = {}
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        raw = load_file(path, device=str(device))
        grouped: dict[int, dict[str, torch.Tensor]] = {}
        for full_key, tensor in raw.items():
            # Expected key format: "pass_<idx>.<param_name>"
            prefix, param = full_key.split(".", 1)
            pass_idx = int(prefix.replace("pass_", ""))
            grouped.setdefault(pass_idx, {})[param] = tensor.float()
        for pass_idx, sd in sorted(grouped.items()):
            hkv, gqa_groups, head_dim, index_dim = sd["W_q"].shape
            mod = InklingIndexMap(
                hkv=hkv, gqa_groups=gqa_groups, head_dim=head_dim, index_dim=index_dim
            ).to(device)
            mod.load_state_dict(sd)
            maps[pass_idx] = mod.eval()
    else:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        src = ckpt["index_maps"] if isinstance(ckpt, dict) and "index_maps" in ckpt else ckpt
        for pass_idx, sd in sorted((int(k), v) for k, v in src.items()):
            hkv, gqa_groups, head_dim, index_dim = sd["W_q"].shape
            mod = InklingIndexMap(
                hkv=hkv, gqa_groups=gqa_groups, head_dim=head_dim, index_dim=index_dim
            ).to(device)
            mod.load_state_dict({k: v.float() for k, v in sd.items()})
            maps[pass_idx] = mod.eval()

    return maps


@dataclass
class InklingDLSAController:
    """Runtime controller returned by `patch_inkling_model`."""

    index_maps: dict[int, InklingIndexMap]
    budget_tokens: int = 4096
    sink_tokens: int = 128
    kv_block: int = 16
    prefill_q_block: int = 64
    pool_q_block: bool = True
    beam_width: int = 64
    top_max_nodes: int = 4096
    enabled: bool = True
    _indices: dict[int, tuple[int, Any]] = field(default_factory=dict, repr=False)
    _orig_forwards: list[tuple[torch.nn.Module, Any]] = field(default_factory=list, repr=False)

    def reset_cache(self) -> None:
        """Clear cached per-pass latent trees between independent sequences."""
        self._indices.clear()

    def unpatch(self) -> None:
        """Restore original `Inkling2LoopFullAttention.forward` methods."""
        for mod, orig_fwd in self._orig_forwards:
            mod.forward = orig_fwd
        self._orig_forwards.clear()
        self._indices.clear()


def patch_inkling_model(
    model: torch.nn.Module,
    router: str | os.PathLike | dict[int, InklingIndexMap],
    *,
    budget_tokens: int = 4096,
    sink_tokens: int = 128,
    kv_block: int = 16,
    prefill_q_block: int = 64,
    pool_q_block: bool = True,
    beam_width: int = 64,
    top_max_nodes: int = 4096,
    filename: str = "router.safetensors",
) -> InklingDLSAController:
    """
    Monkey-patch a loaded `thinkingmachines/Inkling-2-Mini` model in place to use
    `Inkling-D-LSA` subquadratic sparse attention across all 8 logical global passes.

    Args:
        model: Loaded `AutoModelForMultimodalLM` instance of `thinkingmachines/Inkling-2-Mini`.
        router: HF repo ID (e.g. `"injaneity/Inkling-2-Mini-D-LSA"`), path to `.safetensors`/`.pt`,
            or a pre-loaded `{pass_idx: InklingIndexMap}` dict.
        budget_tokens: Far-field sparse token budget per query (`4096` recommended; exact dense
            for sequences `<= 1024 + budget_tokens`).
        sink_tokens: Number of initial tokens always pinned (`128` recommended).
        kv_block: Far-field block size (`16` recommended).
        prefill_q_block: Query block size during long prefill (`64` for fast 1M scaling, `16` for fine prefill).
        pool_q_block: Pool queries per GQA head inside each prefill `q_block` (`True` recommended).
        beam_width: Beam width for hierarchical tree routing (`64` recommended).
        top_max_nodes: Top-level tree expansion cap (`4096` recommended).

    Returns:
        `InklingDLSAController` (call `.reset_cache()` between unrelated prompts if reusing KV state,
        or `.unpatch()` to restore exact dense attention).
    """
    device = next(model.parameters()).device
    index_maps = (
        router if isinstance(router, dict) else load_router(router, device=device, filename=filename)
    )

    controller = InklingDLSAController(
        index_maps=index_maps,
        budget_tokens=budget_tokens,
        sink_tokens=sink_tokens,
        kv_block=kv_block,
        prefill_q_block=prefill_q_block,
        pool_q_block=pool_q_block,
        beam_width=beam_width,
        top_max_nodes=top_max_nodes,
    )

    full_attn_modules = [
        mod for mod in model.modules() if type(mod).__name__ == "Inkling2LoopFullAttention"
    ]
    if not full_attn_modules:
        raise ValueError(
            "No `Inkling2LoopFullAttention` modules found. "
            "Ensure `model` is `thinkingmachines/Inkling-2-Mini`."
        )

    def make_hook(mod: torch.nn.Module):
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
                key_hidden_states,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
            value_states = self.v_proj(
                value_hidden_states,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
            if cache is not None:
                key_states, value_states = cache.update(
                    key_states, value_states, cache_layer_idx, kwargs=kwargs
                )

            tq, tk = query_states.shape[2], key_states.shape[2]
            q_offset = tk - tq
            rpb = self.relative_position_bias
            rel_states = rpb.norm(
                rpb.linear(hidden_states).view(*hidden_states.shape[:-1], rpb.num_heads, -1),
                position_ids,
            )
            rel_proj = rpb.proj
            sinks = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)

            is_sparse = controller.enabled
            eff_budget = controller.budget_tokens if is_sparse else 10_000_000
            q_block = 1 if tq <= 128 else controller.prefill_q_block

            cached = controller._indices.get(cache_layer_idx)
            idx_obj = None
            if cached is not None:
                cached_tk, cached_idx = cached
                # Reset stale index if a new shorter prompt started, otherwise reuse during decode
                if tk < cached_tk:
                    controller._indices.pop(cache_layer_idx, None)
                elif tq <= 128 and (tk - cached_tk) < 512:
                    idx_obj = cached_idx

            imap = controller.index_maps.get(cache_layer_idx) if is_sparse else None
            out, new_idx = inkling_ssa_forward(
                query_states,
                key_states,
                value_states,
                rel_states,
                rel_proj,
                sinks,
                budget_tokens=eff_budget,
                sink_tokens=controller.sink_tokens,
                beam_width=controller.beam_width,
                kv_block=controller.kv_block,
                q_block=q_block,
                pool_q_block=(controller.pool_q_block and tq > 128),
                top_max_nodes=controller.top_max_nodes,
                use_ward=False,
                spread_z=0.0,
                scaling=self.scaling,
                q_offset=q_offset,
                index=idx_obj,
                index_map=imap,
            )
            if idx_obj is None and new_idx is not None:
                controller._indices[cache_layer_idx] = (tk, new_idx)

            attn_out = self.o_proj(
                out.transpose(1, 2).reshape(*input_shape, -1).contiguous(), hidden_states
            )
            return attn_out, None

        return types.MethodType(fwd, mod)

    for mod in full_attn_modules:
        controller._orig_forwards.append((mod, mod.forward))
        mod.forward = make_hook(mod)

    return controller
