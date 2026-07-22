from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from .fast_attention import FastAttention


def exists(value) -> bool:
    return value is not None


def default(value, fallback):
    return value if exists(value) else fallback


def empty(tensor: torch.Tensor) -> bool:
    return tensor.numel() == 0


def shift(tensor: torch.Tensor, amount: int, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if amount == 0:
        return tensor
    if exists(mask):
        tensor = tensor.masked_fill(~mask[..., None], 0.0)
    return F.pad(tensor, (0, 0, amount, -amount), value=0.0)


class PreShiftTokens(nn.Module):
    def __init__(self, shifts, fn: nn.Module):
        super().__init__()
        self.shifts = tuple(shifts)
        self.fn = fn

    def forward(self, x, **kwargs):
        mask = kwargs.get("mask")
        segments = len(self.shifts)
        feats_per_shift = x.shape[-1] // segments
        split = x.split(feats_per_shift, dim=-1)
        shifted = [shift(part, amount, mask=mask) for part, amount in zip(split[:segments], self.shifts)]
        x = torch.cat([*shifted, *split[segments:]], dim=-1)
        return self.fn(x, **kwargs)


def rotate_every_two(x: torch.Tensor) -> torch.Tensor:
    x = x.reshape(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, sinu_pos: torch.Tensor):
    sinu_pos = sinu_pos[:, : q.shape[1]]
    if sinu_pos.shape[0] == 1 and q.shape[0] != 1:
        sinu_pos = sinu_pos.expand(q.shape[0], -1, -1)
    sin, cos = sinu_pos.reshape(sinu_pos.shape[0], sinu_pos.shape[1], 2, -1).unbind(dim=2)
    sin = sin.repeat_interleave(2, dim=-1)[:, :, None, :]
    cos = cos.repeat_interleave(2, dim=-1)[:, :, None, :]
    return (q * cos) + (rotate_every_two(q) * sin), (k * cos) + (rotate_every_two(k) * sin)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        causal: bool = False,
        heads: int = 8,
        dim_head: int = 64,
        local_heads: int = 0,
        local_attn_heads: Optional[int] = None,
        local_window_size: int = 256,
        nb_features: Optional[int] = None,
        feature_redraw_interval: int = 1000,
        generalized_attention: bool = False,
        kernel_fn: Optional[nn.Module] = None,
        dropout: float = 0.0,
        no_projection: bool = False,
        qkv_bias: bool = False,
        attn_out_bias: bool = True,
        causal_backend: str = "auto",
        ortho_scaling: int = 0,
    ):
        super().__init__()
        del feature_redraw_interval
        local_heads = local_heads if local_attn_heads is None else local_attn_heads
        if heads <= 0:
            raise ValueError(f"heads must be positive, got {heads}")
        if dim % heads != 0:
            raise ValueError("dimension must be divisible by number of heads")
        if dim_head <= 0:
            raise ValueError(f"dim_head must be positive, got {dim_head}")
        if local_heads < 0 or local_heads > heads:
            raise ValueError("local heads must be between 0 and total heads")

        inner_dim = dim_head * heads
        self.heads = heads
        self.global_heads = heads - local_heads
        self.dim_head = dim_head
        self.fast_attention = FastAttention(
            dim_head,
            nb_features,
            ortho_scaling=ortho_scaling,
            causal=causal,
            generalized_attention=generalized_attention,
            kernel_fn=kernel_fn,
            no_projection=no_projection,
            causal_backend=causal_backend,
        )
        if local_heads > 0:
            try:
                from local_attention import LocalAttention
            except ImportError as exc:
                raise ImportError("local_heads > 0 requires the local-attention package") from exc
            self.local_attn = LocalAttention(
                window_size=local_window_size,
                causal=causal,
                autopad=True,
                dropout=dropout,
                look_forward=int(not causal),
                rel_pos_emb_config=(dim_head, local_heads),
            )
        else:
            self.local_attn = None
        self.to_q = nn.Linear(dim, inner_dim, bias=qkv_bias)
        self.to_k = nn.Linear(dim, inner_dim, bias=qkv_bias)
        self.to_v = nn.Linear(dim, inner_dim, bias=qkv_bias)
        self.to_out = nn.Linear(inner_dim, dim, bias=attn_out_bias)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        b, n, _ = tensor.shape
        return tensor.reshape(b, n, self.heads, self.dim_head)

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        del kwargs
        b, n, _ = x.shape
        cross_attend = exists(context)
        context = default(context, x)
        context_mask = context_mask if cross_attend else default(context_mask, mask)

        q = self._split_heads(self.to_q(x))
        k = self._split_heads(self.to_k(context))
        v = self._split_heads(self.to_v(context))

        gh = self.global_heads
        q_global, q_local = q[:, :, :gh], q[:, :, gh:]
        k_global, k_local = k[:, :, :gh], k[:, :, gh:]
        v_global, v_local = v[:, :, :gh], v[:, :, gh:]

        attn_outs = []
        if not empty(q_global):
            if exists(context_mask):
                v_global = v_global.masked_fill(~context_mask[:, :, None, None], 0.0)
            if exists(pos_emb) and not cross_attend:
                q_global, k_global = apply_rotary_pos_emb(q_global, k_global, pos_emb)
            attn_outs.append(self.fast_attention(q_global, k_global, v_global))

        if not empty(q_local):
            if cross_attend:
                raise ValueError("local attention is not compatible with cross attention")
            local_out = self.local_attn(
                q_local.transpose(1, 2),
                k_local.transpose(1, 2),
                v_local.transpose(1, 2),
                input_mask=mask,
            )
            attn_outs.append(local_out.transpose(1, 2))

        out = torch.cat(attn_outs, dim=2)
        out = out.reshape(b, n, self.heads * self.dim_head)
        return self.dropout(self.to_out(out))


class SelfAttention(Attention):
    def forward(self, *args, context=None, **kwargs):
        if context is not None:
            raise ValueError("self attention should not receive context")
        return super().forward(*args, **kwargs)


class CrossAttention(Attention):
    def forward(self, *args, context=None, **kwargs):
        if context is None:
            raise ValueError("cross attention should receive context")
        return super().forward(*args, context=context, **kwargs)
