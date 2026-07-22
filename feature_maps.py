from __future__ import annotations

from contextlib import contextmanager, nullcontext
from typing import Optional

import torch
from torch import nn

from .ortho import default_nb_features, gaussian_orthogonal_random_matrix


@contextmanager
def _autocast_disabled(device: torch.device):
    if device.type in {"cpu", "cuda"}:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
        return
    with nullcontext():
        yield


def _validate_bthd(data: torch.Tensor, dim_heads: int) -> None:
    if data.ndim != 4:
        raise ValueError(f"expected [B, T, H, D] tensor, got shape {tuple(data.shape)}")
    if data.shape[-1] != dim_heads:
        raise ValueError(f"expected head dim {dim_heads}, got {data.shape[-1]}")


class SoftmaxFeatureMap(nn.Module):
    """FAVOR+ positive softmax random features from the Performer reference."""

    def __init__(
        self,
        dim_heads: int,
        nb_features: Optional[int] = None,
        ortho_scaling: int = 0,
        eps: float = 1e-4,
        normalize_data: bool = True,
    ):
        super().__init__()
        if eps < 0:
            raise ValueError(f"eps must be non-negative, got {eps}")
        self.dim_heads = dim_heads
        self.nb_features = default_nb_features(dim_heads) if nb_features is None else nb_features
        if self.nb_features <= 0:
            raise ValueError(f"nb_features must be positive, got {self.nb_features}")
        self.ortho_scaling = ortho_scaling
        self.eps = eps
        self.normalize_data = normalize_data

        projection_matrix = gaussian_orthogonal_random_matrix(
            self.nb_features,
            dim_heads,
            scaling=ortho_scaling,
        )
        self.register_buffer("projection_matrix", projection_matrix)

    @torch.no_grad()
    def redraw_projection_matrix(self, device=None) -> None:
        device = self.projection_matrix.device if device is None else torch.device(device)
        projections = gaussian_orthogonal_random_matrix(
            self.nb_features,
            self.dim_heads,
            scaling=self.ortho_scaling,
            device=device,
            dtype=self.projection_matrix.dtype,
        )
        self.projection_matrix.copy_(projections)

    def _project(self, data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        data_float = data.to(torch.float32)
        projection = self.projection_matrix.to(device=data.device, dtype=torch.float32)
        data_normalizer = (self.dim_heads ** -0.25) if self.normalize_data else 1.0
        data_dash = torch.einsum("bthd,md->bthm", data_normalizer * data_float, projection)
        diag_data = data_float.pow(2).sum(dim=-1, keepdim=True)
        diag_data = (diag_data / 2.0) * (data_normalizer**2)
        return data_dash, diag_data

    def _fixed_stabilizer(self, value, data_dash: torch.Tensor) -> torch.Tensor:
        if value is None:
            return torch.zeros((1, 1, 1, 1), device=data_dash.device, dtype=data_dash.dtype)
        if not torch.is_tensor(value):
            value = torch.tensor(value, device=data_dash.device, dtype=data_dash.dtype)
        value = value.to(device=data_dash.device, dtype=data_dash.dtype).detach()
        while value.ndim < 4:
            value = value.unsqueeze(0)
        return value

    def forward(
        self,
        data: torch.Tensor,
        *,
        is_query: bool,
        key_stabilizer: str = "global",
        fixed_key_stabilizer=None,
        return_stabilizer: bool = False,
    ):
        _validate_bthd(data, self.dim_heads)
        if key_stabilizer not in {"global", "fixed"}:
            raise ValueError("key_stabilizer must be 'global' or 'fixed'")

        original_dtype = data.dtype
        with _autocast_disabled(data.device):
            data_dash, diag_data = self._project(data)
            if is_query:
                stabilizer = torch.amax(data_dash, dim=-1, keepdim=True).detach()
            elif key_stabilizer == "global":
                stabilizer = torch.amax(data_dash, dim=(1, 3), keepdim=True).detach()
            else:
                stabilizer = self._fixed_stabilizer(fixed_key_stabilizer, data_dash)

            ratio = self.nb_features ** -0.5
            features = ratio * (torch.exp(data_dash - diag_data - stabilizer) + self.eps)

        features = features.to(dtype=original_dtype)
        if return_stabilizer:
            return features, stabilizer.detach()
        return features


class GeneralizedFeatureMap(nn.Module):
    def __init__(
        self,
        dim_heads: int,
        nb_features: Optional[int] = None,
        ortho_scaling: int = 0,
        kernel_fn: Optional[nn.Module] = None,
        kernel_epsilon: float = 1e-3,
        normalize_data: bool = True,
    ):
        super().__init__()
        if kernel_epsilon < 0:
            raise ValueError(f"kernel_epsilon must be non-negative, got {kernel_epsilon}")
        self.dim_heads = dim_heads
        self.nb_features = default_nb_features(dim_heads) if nb_features is None else nb_features
        if self.nb_features <= 0:
            raise ValueError(f"nb_features must be positive, got {self.nb_features}")
        self.ortho_scaling = ortho_scaling
        self.kernel_fn = nn.ReLU() if kernel_fn is None else kernel_fn
        self.kernel_epsilon = kernel_epsilon
        self.normalize_data = normalize_data
        projection_matrix = gaussian_orthogonal_random_matrix(
            self.nb_features,
            dim_heads,
            scaling=ortho_scaling,
        )
        self.register_buffer("projection_matrix", projection_matrix)

    @torch.no_grad()
    def redraw_projection_matrix(self, device=None) -> None:
        device = self.projection_matrix.device if device is None else torch.device(device)
        projections = gaussian_orthogonal_random_matrix(
            self.nb_features,
            self.dim_heads,
            scaling=self.ortho_scaling,
            device=device,
            dtype=self.projection_matrix.dtype,
        )
        self.projection_matrix.copy_(projections)

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        _validate_bthd(data, self.dim_heads)
        original_dtype = data.dtype
        with _autocast_disabled(data.device):
            data_float = data.to(torch.float32)
            projection = self.projection_matrix.to(device=data.device, dtype=torch.float32)
            data_normalizer = (self.dim_heads ** -0.25) if self.normalize_data else 1.0
            data_dash = torch.einsum("bthd,md->bthm", data_normalizer * data_float, projection)
            data_prime = self.kernel_fn(data_dash) + self.kernel_epsilon
        return data_prime.to(dtype=original_dtype)


class NoProjectionFeatureMap(nn.Module):
    def __init__(self, causal: bool):
        super().__init__()
        self.causal = causal

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = q.softmax(dim=-1)
        k = torch.exp(k) if self.causal else k.softmax(dim=1)
        return q, k
