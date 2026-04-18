"""Polysemantic head detection.

A head is called *polysemantic* if it contains BOTH a significant
fraction of invariant edges (``|SU| > threshold_invariant``) AND a
significant fraction of contested edges (``|SU| < threshold_contested``).
The polysemantic fraction is the GATE 2 condition: SURE's novelty claim
(edge-level > head-level) requires ``≥ 30%`` of heads to be polysemantic.

Assumes ``W_g`` shape ``[num_heads, d_h, d_h]`` — SU scores inherit this
shape, so we flatten over the ``d_h × d_h`` slot per head.
"""
from __future__ import annotations

from typing import Any, Dict, List

import torch
from torch import Tensor


def detect_polysemantic_heads(
    su_scores: Tensor | List[Tensor],
    threshold_invariant: float = 0.8,
    threshold_contested: float = 0.3,
    min_fraction: float = 0.15,
) -> Dict[str, Any]:
    """Identify polysemantic heads from SU scores.

    Args:
        su_scores: Tensor of shape ``[num_heads, ...]`` or a list where
            the first element has that shape. Values in ``[-1, 1]``.
        threshold_invariant: ``|SU|`` above this counts as an invariant edge.
        threshold_contested: ``|SU|`` below this counts as a contested edge.
        min_fraction: Minimum fraction of edges in both categories for a
            head to be labelled polysemantic.

    Returns:
        Dict with per-head stats and overall polysemantic fraction.
    """
    if isinstance(su_scores, list):
        su = su_scores[0]
    else:
        su = su_scores

    per_head: Dict[int, Dict[str, float]] = {}
    num_poly = 0
    num_heads = su.shape[0]
    for h in range(num_heads):
        su_h = su[h].flatten()
        frac_inv = float((su_h.abs() > threshold_invariant).float().mean())
        frac_con = float((su_h.abs() < threshold_contested).float().mean())
        frac_int = max(0.0, 1.0 - frac_inv - frac_con)
        is_poly = (frac_inv >= min_fraction) and (frac_con >= min_fraction)
        if is_poly:
            num_poly += 1
        per_head[h] = {
            "frac_invariant": frac_inv,
            "frac_contested": frac_con,
            "frac_intermediate": frac_int,
            "is_polysemantic": bool(is_poly),
        }

    return {
        "per_head": per_head,
        "num_heads": int(num_heads),
        "num_polysemantic": int(num_poly),
        "fraction_polysemantic": num_poly / max(1, num_heads),
    }
