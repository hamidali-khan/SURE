"""SURE as a DomainBed-compatible Algorithm.

Wraps :class:`ViTWithEdgeGates` and adds the three SURE loss terms:

1. Standard cross-entropy on the concatenated minibatch.
2. Fishr-on-edges: cross-domain variance of per-domain gradient variances
   of the CE loss with respect to the edge gate parameters.
3. Coverage regularisation: an entropy floor applied to the *gated*
   attention distribution of each gated block.

The class is intentionally decoupled from the cloned ``domainbed``
package at import time — we try to inherit from
``domainbed.algorithms.Algorithm`` if it is on the path, otherwise we
fall back to a minimal stub so the module can be unit-tested standalone.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..models.vit_with_gates import ViTWithEdgeGates

try:  # pragma: no cover - runtime branch depends on environment
    from domainbed.algorithms import Algorithm as _DBAlgorithm  # type: ignore
except Exception:  # pragma: no cover

    class _DBAlgorithm(nn.Module):
        """Minimal stand-in for ``domainbed.algorithms.Algorithm``."""

        def __init__(
            self,
            input_shape: Tuple[int, ...],
            num_classes: int,
            num_domains: int,
            hparams: Dict[str, Any],
        ) -> None:
            super().__init__()
            self.input_shape = input_shape
            self.num_classes = num_classes
            self.num_domains = num_domains
            self.hparams = hparams


class SURE(_DBAlgorithm):
    """Signed Utility Relation Editing.

    Args:
        input_shape: Expected input shape ``(3, 224, 224)``.
        num_classes: Number of classification targets.
        num_domains: Number of source domains (for Fishr).
        hparams: DomainBed-style hparams dict. Expected keys:
            ``lr``, ``weight_decay``, ``gate_layers``, ``gate_alpha``,
            ``gate_lr``, ``lambda_fishr``, ``lambda_cov``, ``entropy_floor``.
    """

    def __init__(
        self,
        input_shape: Tuple[int, ...],
        num_classes: int,
        num_domains: int,
        hparams: Dict[str, Any],
    ) -> None:
        super().__init__(input_shape, num_classes, num_domains, hparams)

        self.featurizer = ViTWithEdgeGates(
            gate_layers=hparams.get("gate_layers", [11]),
            gate_alpha=hparams.get("gate_alpha", 0.15),
            pretrained=hparams.get("pretrained", True),
        )
        self.classifier = nn.Linear(self.featurizer.n_outputs, num_classes)
        self.network = nn.Sequential(self.featurizer, self.classifier)

        gate_param_ids = {id(p) for p in self.featurizer.gate_parameters()}
        gate_params = [
            p for p in self.network.parameters() if id(p) in gate_param_ids
        ]
        other_params = [
            p for p in self.network.parameters() if id(p) not in gate_param_ids
        ]
        self.optimizer = torch.optim.AdamW(
            [
                {"params": other_params, "lr": hparams.get("lr", 5e-5)},
                {"params": gate_params, "lr": hparams.get("gate_lr", 1e-4)},
            ],
            weight_decay=hparams.get("weight_decay", 0.05),
        )

        self.lambda_fishr = hparams.get("lambda_fishr", 0.1)
        self.lambda_cov = hparams.get("lambda_cov", 0.01)
        self.entropy_floor = hparams.get("entropy_floor", 2.0)

    # ------------------------------------------------------------------
    # DomainBed interface
    # ------------------------------------------------------------------
    def predict(self, x: Tensor) -> Tensor:
        """Return class logits for input batch ``x``."""
        return self.network(x)

    def update(
        self,
        minibatches: List[Tuple[Tensor, Tensor]],
        unlabeled: Optional[List[Tensor]] = None,
    ) -> Dict[str, float]:
        """One SURE training step.

        ``minibatches`` is a list of ``(x, y)`` pairs, one per source
        domain, as produced by DomainBed's data loaders.
        """
        device = next(self.network.parameters()).device
        minibatches = [(x.to(device), y.to(device)) for x, y in minibatches]

        # Cross-entropy on the concatenated minibatch.
        all_x = torch.cat([x for x, _ in minibatches], dim=0)
        all_y = torch.cat([y for _, y in minibatches], dim=0)
        logits = self.predict(all_x)
        loss_ce = F.cross_entropy(logits, all_y)

        # Coverage loss reads cached gated attention from the forward we
        # just ran, so it must be called BEFORE the separate Fishr passes
        # overwrite the cache.
        loss_cov = self._coverage_loss()

        # Fishr-on-edges penalty.
        loss_fishr = self._fishr_on_edges(minibatches)

        loss = loss_ce + self.lambda_fishr * loss_fishr + self.lambda_cov * loss_cov

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

        return {
            "loss": float(loss.detach()),
            "loss_ce": float(loss_ce.detach()),
            "loss_fishr": float(loss_fishr.detach()),
            "loss_cov": float(loss_cov.detach()),
        }

    # ------------------------------------------------------------------
    # Loss components
    # ------------------------------------------------------------------
    def _coverage_loss(self) -> Tensor:
        """Entropy-floor penalty on gated attention distributions."""
        total = torch.zeros((), device=next(self.network.parameters()).device)
        count = 0
        for attn in self.featurizer.get_gated_attention_probs():
            entropy = -(attn * (attn + 1e-8).log()).sum(dim=-1)  # [B, H, N]
            violation = F.relu(self.entropy_floor - entropy)
            total = total + violation.mean()
            count += 1
        if count == 0:
            return total
        return total / count

    def _fishr_on_edges(
        self, minibatches: List[Tuple[Tensor, Tensor]]
    ) -> Tensor:
        """Variance across domains of per-domain gradient-variance scalars.

        For each source domain we compute the CE loss on that domain's
        minibatch, take gradients w.r.t. the edge gate parameters with
        ``create_graph=True``, and collapse the gradient tensor to the
        scalar ``E[g^2]``. The Fishr penalty is the variance of these
        scalars across domains, mirroring the double-variance structure
        described in ``knowledge_base/theory_and_math.md`` §4.3.
        """
        gate_params = self.featurizer.gate_parameters()
        if not gate_params:
            return torch.zeros((), device=next(self.network.parameters()).device)

        per_domain_scalars = []
        for x_d, y_d in minibatches:
            logits_d = self.predict(x_d)
            loss_d = F.cross_entropy(logits_d, y_d)
            grads_d = torch.autograd.grad(
                loss_d,
                gate_params,
                create_graph=True,
                retain_graph=True,
                allow_unused=False,
            )
            scalar = sum((g ** 2).mean() for g in grads_d)
            per_domain_scalars.append(scalar)

        stacked = torch.stack(per_domain_scalars)
        if stacked.numel() < 2:
            return torch.zeros((), device=stacked.device)
        return stacked.var(unbiased=False)
