"""Per-domain gradient probing of edge gate parameters.

Phase 1 of the SURE execution plan. Given a model with injected
:class:`EdgeGate` modules and one data loader per source domain, compute
the gradient of the cross-entropy loss with respect to the edge gate
parameters, averaged across a fixed number of batches per domain.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def compute_per_domain_gradients(
    model: nn.Module,
    dataloaders_by_domain: Mapping[str, Iterable],
    gate_params: List[nn.Parameter],
    num_batches: int = 10,
    device: str = "cuda",
) -> Dict[str, List[Tensor]]:
    """Average gradient of CE loss w.r.t. gate params, per domain.

    Args:
        model: Forward-callable returning logits.
        dataloaders_by_domain: ``{domain_name: DataLoader}`` for each source.
        gate_params: Edge gate parameters to probe (e.g. each ``W_g``).
        num_batches: Number of minibatches to average per domain.
        device: Device to run the forward pass on.

    Returns:
        Mapping ``domain_name -> [avg_grad_per_param]``. Each tensor has
        the same shape as its matching entry in ``gate_params`` and lives
        on CPU.
    """
    model.eval()
    domain_grads: Dict[str, List[Tensor]] = {}
    for domain_name, loader in dataloaders_by_domain.items():
        accum = [torch.zeros_like(p, device="cpu") for p in gate_params]
        count = 0
        for batch_idx, batch in enumerate(loader):
            if batch_idx >= num_batches:
                break
            x, y = batch
            x = x.to(device)
            y = y.to(device)
            for p in gate_params:
                if p.grad is not None:
                    p.grad = None
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            grads = torch.autograd.grad(
                loss, gate_params, retain_graph=False, create_graph=False
            )
            for i, g in enumerate(grads):
                accum[i] = accum[i] + g.detach().cpu()
            count += 1
        if count == 0:
            raise RuntimeError(f"No batches consumed for domain {domain_name}")
        domain_grads[domain_name] = [g / count for g in accum]
    return domain_grads
