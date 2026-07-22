from __future__ import annotations

import torch


def linear_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, eps: float = 1e-6):
    k_sum = k.sum(dim=1)
    den = torch.einsum("bthm,bhm->bth", q, k_sum).unsqueeze(-1)
    context = torch.einsum("bthm,bthv->bhmv", k, v)
    num = torch.einsum("bthm,bhmv->bthv", q, context)
    return num / den.clamp(min=eps)


def causal_linear_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    kv = torch.einsum("bthm,bthv->bthmv", k, v)
    cumulative = kv.cumsum(dim=1)
    if initial_state is not None:
        cumulative = cumulative + initial_state[:, None].to(device=cumulative.device, dtype=cumulative.dtype)
    out = torch.einsum("bthm,bthmv->bthv", q, cumulative)
    final_state = cumulative[:, -1].contiguous() if output_final_state else None
    return out, final_state


def dense_causal_linear_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if q.shape[1] != k.shape[1]:
        raise ValueError("dense causal reference requires q and k to have the same sequence length")
    scores = torch.einsum("bthm,bshm->bths", q, k)
    t = q.shape[1]
    causal_mask = torch.ones((t, t), device=q.device, dtype=torch.bool).tril()
    scores = scores.masked_fill(~causal_mask[None, :, None, :], 0.0)
    num = torch.einsum("bths,bshv->bthv", scores, v)
    den = scores.sum(dim=-1, keepdim=True)
    return num / den.clamp(min=eps)


def dense_exp_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
) -> torch.Tensor:
    scores = torch.einsum("bthd,bshd->bths", q, k) * (q.shape[-1] ** -0.5)
    if causal:
        t, s = q.shape[1], k.shape[1]
        mask = torch.ones((t, s), device=q.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~mask[None, :, None, :], torch.finfo(scores.dtype).min)
    probs = scores.softmax(dim=-1)
    return torch.einsum("bths,bshv->bthv", probs, v)
