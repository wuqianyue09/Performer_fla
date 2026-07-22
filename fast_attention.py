from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from .feature_maps import GeneralizedFeatureMap, NoProjectionFeatureMap, SoftmaxFeatureMap
from .naive import causal_linear_attention
from .ortho import default_nb_features


@dataclass
class FastAttentionState:
    attn_state: torch.Tensor
    key_stabilizer: Optional[torch.Tensor] = None


class FastAttention(nn.Module):
    def __init__(
        self,
        dim_heads: int,
        nb_features: Optional[int] = None,
        ortho_scaling: int = 0,
        causal: bool = False,
        generalized_attention: bool = False,
        kernel_fn: Optional[nn.Module] = None,
        no_projection: bool = False,
        kernel_epsilon: float = 1e-3,
        softmax_eps: float = 1e-4,
        eps: float = 1e-6,
        causal_backend: str = "auto",
        key_stabilizer: str = "global",
        fixed_key_stabilizer=None,
    ):
        super().__init__()
        if dim_heads <= 0:
            raise ValueError(f"dim_heads must be positive, got {dim_heads}")
        if causal_backend not in {"auto", "fla", "torch"}:
            raise ValueError("causal_backend must be 'auto', 'fla', or 'torch'")
        if key_stabilizer not in {"global", "fixed"}:
            raise ValueError("key_stabilizer must be 'global' or 'fixed'")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")

        self.dim_heads = dim_heads
        self.nb_features = default_nb_features(dim_heads) if nb_features is None else nb_features
        if self.nb_features <= 0:
            raise ValueError(f"nb_features must be positive, got {self.nb_features}")
        self.ortho_scaling = ortho_scaling
        self.causal = causal
        self.generalized_attention = generalized_attention
        self.no_projection = no_projection
        self.eps = eps
        self.causal_backend = causal_backend
        self.key_stabilizer = key_stabilizer
        fixed_buffer = (
            None
            if fixed_key_stabilizer is None
            else torch.as_tensor(fixed_key_stabilizer, dtype=torch.float32).clone().detach()
        )
        self.register_buffer("fixed_key_stabilizer", fixed_buffer)

        if no_projection:
            self.feature_map = NoProjectionFeatureMap(causal=causal)
        elif generalized_attention:
            self.feature_map = GeneralizedFeatureMap(
                dim_heads=dim_heads,
                nb_features=self.nb_features,
                ortho_scaling=ortho_scaling,
                kernel_fn=kernel_fn,
                kernel_epsilon=kernel_epsilon,
            )
        else:
            self.feature_map = SoftmaxFeatureMap(
                dim_heads=dim_heads,
                nb_features=self.nb_features,
                ortho_scaling=ortho_scaling,
                eps=softmax_eps,
            )

    @torch.no_grad()
    def redraw_projection_matrix(self, device=None) -> None:
        if hasattr(self.feature_map, "redraw_projection_matrix"):
            self.feature_map.redraw_projection_matrix(device=device)

    def set_fixed_key_stabilizer_(self, value) -> None:
        device = value.device if torch.is_tensor(value) else None
        if self.fixed_key_stabilizer is not None:
            device = self.fixed_key_stabilizer.device
        value = torch.as_tensor(value, device=device, dtype=torch.float32).clone().detach()
        if self.fixed_key_stabilizer is None:
            self.fixed_key_stabilizer = value
        else:
            self.fixed_key_stabilizer.resize_(value.shape).copy_(value)

    def _require_fixed_key_stabilizer(self, value):
        if value is None:
            raise ValueError(
                "key_stabilizer='fixed' requires fixed_key_stabilizer or a prefill FastAttentionState"
            )
        return value

    def _check_shapes(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError(
                "FastAttention expects q, k, v in [B, T, H, D] layout; "
                f"got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
            )
        if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
            raise ValueError("q, k, v must have the same batch size")
        if q.shape[2] != k.shape[2] or q.shape[2] != v.shape[2]:
            raise ValueError("q, k, v must have the same number of heads")
        if q.shape[-1] != self.dim_heads or k.shape[-1] != self.dim_heads:
            raise ValueError(f"q and k head dim must be {self.dim_heads}")
        if k.shape[1] != v.shape[1]:
            raise ValueError("k and v must have the same sequence length")
        if self.causal and q.shape[1] != k.shape[1]:
            raise ValueError("causal attention requires q and k to have the same sequence length")

    def _state_parts(self, state) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if state is None:
            return None, None
        if isinstance(state, FastAttentionState):
            return state.attn_state, state.key_stabilizer
        if torch.is_tensor(state):
            return state, None
        raise TypeError("state must be None, a tensor, or FastAttentionState")

    def _features(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        *,
        recurrent_decode: bool,
        state_key_stabilizer=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self.no_projection:
            return (*self.feature_map(q, k), None)

        if self.generalized_attention:
            return self.feature_map(q), self.feature_map(k), None

        q_features = self.feature_map(q, is_query=True)
        if recurrent_decode:
            fixed = state_key_stabilizer if state_key_stabilizer is not None else self.fixed_key_stabilizer
            fixed = self._require_fixed_key_stabilizer(fixed)
            k_features, stabilizer = self.feature_map(
                k,
                is_query=False,
                key_stabilizer="fixed",
                fixed_key_stabilizer=fixed,
                return_stabilizer=True,
            )
        else:
            k_mode = self.key_stabilizer
            fixed = self.fixed_key_stabilizer if k_mode == "fixed" else None
            if k_mode == "fixed":
                fixed = self._require_fixed_key_stabilizer(fixed)
            k_features, stabilizer = self.feature_map(
                k,
                is_query=False,
                key_stabilizer=k_mode,
                fixed_key_stabilizer=fixed,
                return_stabilizer=True,
            )
        return q_features, k_features, stabilizer

    def _noncausal_raw(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        k_sum = k.sum(dim=1)
        den = torch.einsum("bthm,bhm->bth", q, k_sum).unsqueeze(-1)
        context = torch.einsum("bthm,bthv->bhmv", k, v)
        num = torch.einsum("bthm,bhmv->bthv", q, context)
        return num, den

    def _should_use_fla(self, q: torch.Tensor) -> bool:
        if self.causal_backend == "torch":
            return False
        if self.causal_backend == "fla" and not q.is_cuda:
            raise RuntimeError("causal_backend='fla' requires CUDA tensors")
        if self.causal_backend == "auto" and not q.is_cuda:
            return False
        try:
            import fla.ops.linear_attn  # noqa: F401
        except Exception as exc:
            if self.causal_backend == "fla":
                raise ImportError("causal_backend='fla' requires flash-linear-attention") from exc
            return False
        return True

    def _fla_raw(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v_aug: torch.Tensor,
        *,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        recurrent_decode: bool,
    ):
        if recurrent_decode:
            from fla.ops.linear_attn import fused_recurrent_linear_attn

            return fused_recurrent_linear_attn(
                q=q,
                k=k,
                v=v_aug,
                scale=1.0,
                initial_state=initial_state,
                output_final_state=output_final_state,
                normalize=False,
            )

        from fla.ops.linear_attn import chunk_linear_attn

        return chunk_linear_attn(
            q=q,
            k=k,
            v=v_aug,
            scale=1.0,
            normalize=False,
            initial_state=initial_state,
            output_final_state=output_final_state,
        )

    def _causal_raw(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        recurrent_decode: bool,
    ):
        ones = torch.ones((*v.shape[:-1], 1), device=v.device, dtype=v.dtype)
        v_aug = torch.cat((v, ones), dim=-1)
        if self._should_use_fla(q):
            return self._fla_raw(
                q,
                k,
                v_aug,
                initial_state=initial_state,
                output_final_state=output_final_state,
                recurrent_decode=recurrent_decode,
            )
        return causal_linear_attention(
            q,
            k,
            v_aug,
            initial_state=initial_state,
            output_final_state=output_final_state,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        state=None,
        return_state: bool = False,
        return_num_den: bool = False,
    ):
        self._check_shapes(q, k, v)
        initial_state, state_key_stabilizer = self._state_parts(state)
        recurrent_decode = self.causal and (initial_state is not None or (return_state and q.shape[1] == 1))
        q_features, k_features, key_stabilizer = self._features(
            q,
            k,
            recurrent_decode=recurrent_decode,
            state_key_stabilizer=state_key_stabilizer,
        )

        if not self.causal:
            num, den = self._noncausal_raw(q_features, k_features, v)
            final_state = None
        else:
            raw, final_state = self._causal_raw(
                q_features,
                k_features,
                v,
                initial_state=initial_state,
                output_final_state=return_state,
                recurrent_decode=recurrent_decode,
            )
            num, den = raw[..., :-1], raw[..., -1:]

        result = (num, den) if return_num_den else num / den.clamp(min=self.eps)
        if not return_state:
            return result

        next_state = None
        if self.causal:
            next_state = FastAttentionState(final_state, key_stabilizer)
        return result, next_state
