"""ERM++ baseline: plain ERM with Model Parameter Averaging (MPA).

Follows Arpit et al. (2022) and Cha et al. (SWAD): keep an exponential
moving average of the model parameters starting from a warmup step, and
use the averaged parameters at evaluation time.

This is the primary baseline SURE must beat: any DG gain that vanishes
against a properly tuned ERM++ is illusory (see
``references/competitors.md``).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..models.vit_with_gates import ViTWithEdgeGates

try:  # pragma: no cover
    from domainbed.algorithms import Algorithm as _DBAlgorithm  # type: ignore
except Exception:  # pragma: no cover

    class _DBAlgorithm(nn.Module):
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


class ModelParameterAveraging:
    """Exponential moving average of model parameters.

    Args:
        model: Module whose parameters are averaged.
        decay: EMA decay factor. Larger = slower averaging.
        start_step: Number of optimiser steps to warm up before EMA begins.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, start_step: int = 1000) -> None:
        self.model = model
        self.decay = decay
        self.start_step = start_step
        self.shadow: Dict[str, Tensor] = {
            n: p.detach().clone() for n, p in model.named_parameters()
        }
        self.backup: Dict[str, Tensor] = {}
        self.step = 0

    def update(self) -> None:
        self.step += 1
        if self.step < self.start_step:
            for n, p in self.model.named_parameters():
                self.shadow[n].copy_(p.data)
            return
        for n, p in self.model.named_parameters():
            self.shadow[n].mul_(self.decay).add_(p.data, alpha=1 - self.decay)

    def apply_shadow(self) -> None:
        self.backup = {n: p.data.clone() for n, p in self.model.named_parameters()}
        for n, p in self.model.named_parameters():
            p.data.copy_(self.shadow[n])

    def restore(self) -> None:
        for n, p in self.model.named_parameters():
            p.data.copy_(self.backup[n])
        self.backup = {}


class ERMPlus(_DBAlgorithm):
    """ERM with Model Parameter Averaging on a ViT-B/16 backbone.

    The backbone is :class:`ViTWithEdgeGates` with ``gate_layers=[]`` so
    no gating is applied — this gives an apples-to-apples comparison of
    the SURE edge-gate contribution.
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
            gate_layers=[],
            pretrained=hparams.get("pretrained", True),
        )
        self.classifier = nn.Linear(self.featurizer.n_outputs, num_classes)
        self.network = nn.Sequential(self.featurizer, self.classifier)

        self.optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=hparams.get("lr", 5e-5),
            weight_decay=hparams.get("weight_decay", 0.05),
        )
        self.mpa = ModelParameterAveraging(
            self.network,
            decay=hparams.get("mpa_decay", 0.999),
            start_step=hparams.get("mpa_start_step", 1000),
        )

    def predict(self, x: Tensor) -> Tensor:
        return self.network(x)

    def update(
        self,
        minibatches: List[Tuple[Tensor, Tensor]],
        unlabeled: Optional[List[Tensor]] = None,
    ) -> Dict[str, float]:
        device = next(self.network.parameters()).device
        all_x = torch.cat([x.to(device) for x, _ in minibatches], dim=0)
        all_y = torch.cat([y.to(device) for _, y in minibatches], dim=0)
        logits = self.predict(all_x)
        loss = F.cross_entropy(logits, all_y)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.mpa.update()

        return {"loss": float(loss.detach())}
