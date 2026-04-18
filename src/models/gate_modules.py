"""Edge and head gating modules for SURE.

Implements the bilinear edge gate and scalar head gate specified in
``knowledge_base/method_specification.md``. The edge gate is the core
novelty of SURE: it produces per-edge gating on attention logits via a
bilinear router over per-head queries and keys.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class EdgeGate(nn.Module):
    """Bilinear router producing per-edge gates on attention logits.

    For each layer and head, given queries ``q`` and keys ``k``, the gate
    logit for edge ``(i, j)`` is::

        g_{ij} = q_i^T W_g k_j / sqrt(d_h)

    and the gate is applied additively to the attention logits *before*
    softmax::

        A_gated = A + alpha * log(sigmoid(g) + eps)

    ``W_g`` is initialised to zero so the initial gate is ``sigmoid(0) = 0.5``
    — a neutral starting point that avoids perturbing the pretrained
    attention pattern.

    Args:
        dim_head: Per-head feature dimension (64 for ViT-B/16).
        num_heads: Number of attention heads (12 for ViT-B/16).
        alpha: Gate strength. Controls how strongly the gate can bias
            attention logits.
        eps: Numerical stability constant inside ``log(sigmoid(g) + eps)``.
    """

    def __init__(
        self,
        dim_head: int = 64,
        num_heads: int = 12,
        alpha: float = 0.15,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.dim_head = dim_head
        self.num_heads = num_heads
        self.alpha = alpha
        self.eps = eps
        # Per-head bilinear router. Zero init -> neutral gate at start.
        self.W_g = nn.Parameter(torch.zeros(num_heads, dim_head, dim_head))

    def _gate_logits(self, q: Tensor, k: Tensor) -> Tensor:
        """Compute bilinear gate logits g_{ij} of shape [B, H, N, N]."""
        # q, k: [B, H, N, d_h]; W_g: [H, d_h, d_h]
        # Wk[b,h,n,d] = sum_e W_g[h,d,e] * k[b,h,n,e]
        Wk = torch.einsum("hde,bhne->bhnd", self.W_g, k)
        # g[b,h,m,n] = sum_d q[b,h,m,d] * Wk[b,h,n,d]
        gate_logits = torch.einsum("bhmd,bhnd->bhmn", q, Wk)
        return gate_logits / (self.dim_head ** 0.5)

    def forward(self, q: Tensor, k: Tensor, attn_logits: Tensor) -> Tensor:
        """Apply edge gate to attention logits.

        Args:
            q: Queries of shape ``[B, num_heads, N, dim_head]``.
            k: Keys of shape ``[B, num_heads, N, dim_head]``.
            attn_logits: Pre-softmax attention logits ``[B, num_heads, N, N]``.

        Returns:
            Gated attention logits of shape ``[B, num_heads, N, N]``.
        """
        g = self._gate_logits(q, k)
        bias = self.alpha * torch.log(torch.sigmoid(g) + self.eps)
        return attn_logits + bias

    def get_gate_probs(self, q: Tensor, k: Tensor) -> Tensor:
        """Return ``sigmoid(g)`` for analysis. Shape ``[B, H, N, N]``."""
        return torch.sigmoid(self._gate_logits(q, k))


class HeadGate(nn.Module):
    """Per-head scalar gate for the head-level ablation variant.

    ``g_h`` is a learnable scalar per attention head. It is applied
    multiplicatively to per-head outputs::

        out_h = sigmoid(g_h) * head_output_h

    Args:
        num_heads: Number of attention heads.
    """

    def __init__(self, num_heads: int = 12) -> None:
        super().__init__()
        self.gate_logits = nn.Parameter(torch.zeros(num_heads))

    def forward(self, head_outputs: Tensor) -> Tensor:
        """Apply head gates.

        Args:
            head_outputs: Tensor of shape ``[B, N, num_heads, d_h]``.

        Returns:
            Gated outputs of the same shape.
        """
        gates = torch.sigmoid(self.gate_logits)
        return head_outputs * gates[None, None, :, None]

    def get_gate_probs(self) -> Tensor:
        """Return the ``sigmoid`` of the head gate logits ``[num_heads]``."""
        return torch.sigmoid(self.gate_logits)
