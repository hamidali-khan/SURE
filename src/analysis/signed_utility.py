"""Signed Utility score computation.

Given per-domain gradients of the CE loss w.r.t. edge gate parameters,
aggregate the sign agreement across domains::

    SU_{ij} = (1/K) * sum_d sign(grad_d_{ij})

Interpretation (see ``knowledge_base/theory_and_math.md`` §4.2):

- ``SU ≈ +1``: every domain agrees edge is harmful → candidate for suppression
- ``SU ≈ -1``: every domain agrees edge is helpful → preserve
- ``SU ≈ 0``: domains disagree → contested / domain-specific edge
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping

import torch
from torch import Tensor


def compute_signed_utility(
    domain_grads: Mapping[str, List[Tensor]],
    threshold_invariant: float = 0.8,
    threshold_contested: float = 0.3,
) -> Dict[str, Any]:
    """Compute SU scores and edge classification.

    Args:
        domain_grads: Output of :func:`compute_per_domain_gradients`.
        threshold_invariant: ``|SU|`` above this is 'invariant'.
        threshold_contested: ``|SU|`` below this is 'contested'.

    Returns:
        Dict with:

        - ``su_scores``: list of tensors, one per gate param, values in ``[-1, 1]``.
        - ``conflict``: ``1 - |SU|``, domain disagreement level.
        - ``classification``: integer codes — 0=invariant, 1=contested, 2=intermediate.
        - ``summary``: global fractions of each class.
    """
    domains = list(domain_grads.keys())
    K = len(domains)
    if K == 0:
        raise ValueError("No domains in domain_grads")
    num_params = len(next(iter(domain_grads.values())))

    su_list: List[Tensor] = []
    conflict_list: List[Tensor] = []
    classification_list: List[Tensor] = []

    for i in range(num_params):
        stacked_signs = torch.stack(
            [torch.sign(domain_grads[d][i]) for d in domains], dim=0
        )  # [K, *shape]
        su = stacked_signs.mean(dim=0)
        conflict = 1.0 - su.abs()
        classification = torch.where(
            su.abs() > threshold_invariant,
            torch.tensor(0),
            torch.where(
                su.abs() < threshold_contested,
                torch.tensor(1),
                torch.tensor(2),
            ),
        )
        su_list.append(su)
        conflict_list.append(conflict)
        classification_list.append(classification)

    all_cls = torch.cat([c.flatten() for c in classification_list])
    summary = {
        "frac_invariant": float((all_cls == 0).float().mean()),
        "frac_contested": float((all_cls == 1).float().mean()),
        "frac_intermediate": float((all_cls == 2).float().mean()),
        "num_domains": K,
        "num_params": num_params,
    }

    return {
        "su_scores": su_list,
        "conflict": conflict_list,
        "classification": classification_list,
        "summary": summary,
    }
