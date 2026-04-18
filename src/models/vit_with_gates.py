"""ViT-B/16 wrapper with injectable EdgeGate modules.

Loads a timm ViT-B/16 (CLIP-pretrained by default) and replaces the
``Attention`` module in specified transformer blocks with a gated variant
that applies an :class:`EdgeGate` to attention logits before softmax.

This is the backbone consumed by SURE. A non-gated control can be
obtained by passing ``gate_layers=[]``.
"""
from __future__ import annotations

from typing import List, Optional

import timm
import torch
from torch import Tensor, nn

from .gate_modules import EdgeGate


class GatedAttention(nn.Module):
    """timm-compatible ViT Attention with an :class:`EdgeGate` injected.

    Mirrors the forward pass of ``timm.models.vision_transformer.Attention``
    but exposes Q and K to an :class:`EdgeGate` before softmax, and caches
    the gated attention probabilities for analysis and the coverage loss.
    """

    def __init__(self, base_attn: nn.Module, edge_gate: EdgeGate) -> None:
        super().__init__()
        self.num_heads = base_attn.num_heads
        self.head_dim = base_attn.head_dim if hasattr(base_attn, "head_dim") else (
            base_attn.qkv.in_features // base_attn.num_heads
        )
        self.scale = getattr(base_attn, "scale", self.head_dim ** -0.5)
        self.qkv = base_attn.qkv
        self.proj = base_attn.proj
        self.attn_drop = base_attn.attn_drop
        self.proj_drop = base_attn.proj_drop
        self.q_norm = getattr(base_attn, "q_norm", nn.Identity())
        self.k_norm = getattr(base_attn, "k_norm", nn.Identity())
        self.edge_gate = edge_gate
        self._last_gated_probs: Optional[Tensor] = None

    def forward(self, x: Tensor, attn_mask: Optional[Tensor] = None, **_kwargs) -> Tensor:
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)  # each [B, H, N, d_h]
        q = self.q_norm(q)
        k = self.k_norm(k)

        attn_logits = (q @ k.transpose(-2, -1)) * self.scale
        attn_logits = self.edge_gate(q, k, attn_logits)
        if attn_mask is not None:
            attn_logits = attn_logits + attn_mask
        attn = attn_logits.softmax(dim=-1)
        self._last_gated_probs = attn.detach() if not self.training else attn
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class ViTWithEdgeGates(nn.Module):
    """ViT-B/16 backbone with EdgeGate modules injected in chosen blocks.

    Args:
        gate_layers: Block indices where an :class:`EdgeGate` is inserted.
            Default ``[11]`` means only the final transformer block.
        gate_alpha: Gate strength for the injected EdgeGates.
        pretrained: Whether to load pretrained (CLIP) weights.
        model_name: timm model name. Defaults to the CLIP ViT-B/16.
        num_classes: If ``None``, the backbone acts purely as a featurizer
            and exposes ``n_outputs``. Otherwise it exposes ``forward`` as
            a classifier.
    """

    def __init__(
        self,
        gate_layers: List[int] = (11,),
        gate_alpha: float = 0.15,
        pretrained: bool = True,
        model_name: str = "vit_base_patch16_clip_224",
        num_classes: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.gate_layers = list(gate_layers)
        self.gate_alpha = gate_alpha

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # featurizer mode; classifier is separate
        )
        self.n_outputs = self.backbone.num_features

        # Inject EdgeGate modules into the chosen attention blocks.
        self.edge_gates = nn.ModuleDict()
        for layer_idx in self.gate_layers:
            block = self.backbone.blocks[layer_idx]
            base_attn = block.attn
            num_heads = base_attn.num_heads
            dim_head = (
                base_attn.head_dim
                if hasattr(base_attn, "head_dim")
                else base_attn.qkv.in_features // num_heads
            )
            gate = EdgeGate(
                dim_head=dim_head,
                num_heads=num_heads,
                alpha=gate_alpha,
            )
            gated = GatedAttention(base_attn, gate)
            block.attn = gated
            self.edge_gates[str(layer_idx)] = gate

        if num_classes is not None:
            self.head = nn.Linear(self.n_outputs, num_classes)
        else:
            self.head = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        feats = self.backbone(x)
        return self.head(feats)

    def forward_features(self, x: Tensor) -> Tensor:
        """Return pooled CLS features (pre-head)."""
        return self.backbone(x)

    def get_gated_attention_probs(self) -> List[Tensor]:
        """Return cached gated attention probs from each gated block.

        Each entry has shape ``[B, num_heads, N, N]``. The cache is
        populated during the most recent forward pass.
        """
        probs = []
        for layer_idx in self.gate_layers:
            block = self.backbone.blocks[layer_idx]
            p = block.attn._last_gated_probs
            if p is not None:
                probs.append(p)
        return probs

    def gate_parameters(self) -> List[nn.Parameter]:
        """Return the list of EdgeGate ``W_g`` parameters."""
        return [g.W_g for g in self.edge_gates.values()]
