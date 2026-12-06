"""
Inkling-D-LSA: Open-source Subquadratic Sparse Attention for `thinkingmachines/Inkling-2-Mini`.

Drop-in usage:
    from inkling_dlsa import patch_inkling_model
    patch_inkling_model(model, router="injaneity/Inkling-2-Mini-D-LSA", budget_tokens=4096)
"""

from .kernels import (
    InklingGlobalSparseAdapter,
    InklingIndexMap,
    inkling_ssa_forward,
    merge_local_and_far,
    triton_inkling_far_sparse_attn,
    triton_inkling_local_rel_attn,
)
from .patch import InklingDLSAController, load_router, patch_inkling_model

__all__ = [
    "InklingDLSAController",
    "InklingGlobalSparseAdapter",
    "InklingIndexMap",
    "inkling_ssa_forward",
    "load_router",
    "merge_local_and_far",
    "patch_inkling_model",
    "triton_inkling_far_sparse_attn",
    "triton_inkling_local_rel_attn",
]
