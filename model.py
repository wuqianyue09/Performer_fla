from __future__ import annotations

import math
import weakref
from functools import partial
from typing import Optional

import torch
from torch.autograd.function import Function
from torch import nn
from torch.utils.checkpoint import get_device_states, set_device_states

from .attention import CrossAttention, PreShiftTokens, SelfAttention
from .fast_attention import FastAttention


def exists(value) -> bool:
    return value is not None


def default(value, fallback):
    return value if exists(value) else fallback


def cast_tuple(value):
    return (value,) if not isinstance(value, tuple) else value


def find_modules(module: nn.Module, module_type):
    return [m for m in module.modules() if isinstance(m, module_type)]


def get_module_device(module: nn.Module) -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def route_args(router, args, depth: int):
    routed_args = [(dict(), dict()) for _ in range(depth)]
    matched_keys = [key for key in args.keys() if key in router]
    for key in matched_keys:
        val = args[key]
        for layer_index, ((f_args, g_args), routes) in enumerate(zip(routed_args, router[key])):
            new_f_args, new_g_args = ({key: val} if routes[0] else {}), ({key: val} if routes[1] else {})
            routed_args[layer_index] = ({**f_args, **new_f_args}, {**g_args, **new_g_args})
    return routed_args


class Deterministic(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net
        self.cpu_state = None
        self.cuda_in_fwd = None
        self.gpu_devices = None
        self.gpu_states = None

    def record_rng(self, *args):
        self.cpu_state = torch.get_rng_state()
        if torch.cuda._initialized:
            self.cuda_in_fwd = True
            self.gpu_devices, self.gpu_states = get_device_states(*args)

    def forward(self, *args, record_rng: bool = False, set_rng: bool = False, **kwargs):
        if record_rng:
            self.record_rng(*args)
        if not set_rng:
            return self.net(*args, **kwargs)

        rng_devices = self.gpu_devices if self.cuda_in_fwd else []
        with torch.random.fork_rng(devices=rng_devices, enabled=True):
            torch.set_rng_state(self.cpu_state)
            if self.cuda_in_fwd:
                set_device_states(self.gpu_devices, self.gpu_states)
            return self.net(*args, **kwargs)


class ReversibleBlock(nn.Module):
    def __init__(self, f: nn.Module, g: nn.Module):
        super().__init__()
        self.f = Deterministic(f)
        self.g = Deterministic(g)

    def forward(self, x, f_args=None, g_args=None):
        f_args = {} if f_args is None else f_args
        g_args = {} if g_args is None else g_args
        x1, x2 = torch.chunk(x, 2, dim=2)
        with torch.no_grad():
            y1 = x1 + self.f(x2, record_rng=self.training, **f_args)
            y2 = x2 + self.g(y1, record_rng=self.training, **g_args)
        return torch.cat([y1, y2], dim=2)

    def backward_pass(self, y, dy, f_args=None, g_args=None):
        f_args = {} if f_args is None else f_args
        g_args = {} if g_args is None else g_args
        y1, y2 = torch.chunk(y, 2, dim=2)
        dy1, dy2 = torch.chunk(dy, 2, dim=2)

        with torch.enable_grad():
            y1.requires_grad = True
            gy1 = self.g(y1, set_rng=True, **g_args)
            torch.autograd.backward(gy1, dy2)

        with torch.no_grad():
            x2 = y2 - gy1
            dx1 = dy1 + y1.grad
            y1.grad = None

        with torch.enable_grad():
            x2.requires_grad = True
            fx2 = self.f(x2, set_rng=True, **f_args)
            torch.autograd.backward(fx2, dx1, retain_graph=True)

        with torch.no_grad():
            x1 = y1 - fx2
            dx2 = dy2 + x2.grad
            x2.grad = None
            x = torch.cat([x1, x2.detach()], dim=2)
            dx = torch.cat([dx1, dx2], dim=2)
        return x, dx


class _ReversibleFunction(Function):
    @staticmethod
    def forward(ctx, x, blocks, args):
        ctx.args = args
        for block, kwargs in zip(blocks, args):
            x = block(x, **kwargs)
        ctx.y = x.detach()
        ctx.blocks = blocks
        return x

    @staticmethod
    def backward(ctx, dy):
        y = ctx.y
        args = ctx.args
        for block, kwargs in zip(ctx.blocks[::-1], args[::-1]):
            y, dy = block.backward_pass(y, dy, **kwargs)
        return dy, None, None


class SequentialSequence(nn.Module):
    def __init__(self, layers: nn.ModuleList, args_route=None):
        super().__init__()
        args_route = {} if args_route is None else args_route
        if not all(len(route) == len(layers) for route in args_route.values()):
            raise ValueError("each argument route map must match the number of layers")
        self.layers = layers
        self.args_route = args_route

    def forward(self, x, **kwargs):
        args = route_args(self.args_route, kwargs, len(self.layers))
        for (f, g), (f_args, g_args) in zip(self.layers, args):
            x = x + f(x, **f_args)
            x = x + g(x, **g_args)
        return x


class ReversibleSequence(nn.Module):
    def __init__(self, blocks: nn.ModuleList, args_route=None):
        super().__init__()
        args_route = {} if args_route is None else args_route
        if not all(len(route) == len(blocks) for route in args_route.values()):
            raise ValueError("each argument route map must match the number of reversible blocks")
        self.args_route = args_route
        self.blocks = nn.ModuleList([ReversibleBlock(f=f, g=g) for f, g in blocks])

    def forward(self, x, **kwargs):
        x = torch.cat([x, x], dim=-1)
        args = route_args(self.args_route, kwargs, len(self.blocks))
        args = [{"f_args": f_args, "g_args": g_args} for f_args, g_args in args]
        out = _ReversibleFunction.apply(x, self.blocks, args)
        return torch.stack(out.chunk(2, dim=-1)).sum(dim=0)


class Always(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, *args, **kwargs):
        del args, kwargs
        return self.value


class ReZero(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.g = nn.Parameter(torch.tensor(1e-3))
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) * self.g


class PreScaleNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module, eps: float = 1e-5):
        super().__init__()
        self.fn = fn
        self.g = nn.Parameter(torch.ones(1))
        self.eps = eps

    def forward(self, x, **kwargs):
        norm = torch.norm(x, dim=-1, keepdim=True).clamp(min=self.eps)
        return self.fn(x / norm * self.g, **kwargs)


class PreLayerNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class Chunk(nn.Module):
    def __init__(self, chunks: int, fn: nn.Module, along_dim: int = -1):
        super().__init__()
        if chunks <= 0:
            raise ValueError(f"chunks must be positive, got {chunks}")
        self.chunks = chunks
        self.fn = fn
        self.dim = along_dim

    def forward(self, x, **kwargs):
        if self.chunks == 1:
            return self.fn(x, **kwargs)
        return torch.cat([self.fn(chunk, **kwargs) for chunk in x.chunk(self.chunks, dim=self.dim)], dim=self.dim)


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        mult: int = 4,
        dropout: float = 0.0,
        activation=None,
        glu: bool = False,
    ):
        super().__init__()
        activation = default(activation, nn.GELU)
        self.glu = glu
        self.w1 = nn.Linear(dim, dim * mult * (2 if glu else 1))
        self.act = activation()
        self.dropout = nn.Dropout(dropout)
        self.w2 = nn.Linear(dim * mult, dim)

    def forward(self, x, **kwargs):
        del kwargs
        if self.glu:
            x, gate = self.w1(x).chunk(2, dim=-1)
            x = self.act(x) * gate
        else:
            x = self.act(self.w1(x))
        return self.w2(self.dropout(x))


class ProjectionUpdater(nn.Module):
    def __init__(self, instance: nn.Module, feature_redraw_interval: Optional[int]):
        super().__init__()
        if feature_redraw_interval is not None and feature_redraw_interval < 0:
            raise ValueError("feature_redraw_interval must be non-negative or None")
        self._instance_ref = weakref.ref(instance)
        self.feature_redraw_interval = feature_redraw_interval
        self.register_buffer("calls_since_last_redraw", torch.tensor(0))

    def fix_projections_(self):
        self.feature_redraw_interval = None

    @torch.no_grad()
    def redraw_projections(self):
        if not self.training:
            return
        if self.feature_redraw_interval is None:
            return
        if self.calls_since_last_redraw >= self.feature_redraw_interval:
            instance = self._instance_ref()
            if instance is None:
                return
            device = get_module_device(instance)
            for fast_attention in find_modules(instance, FastAttention):
                fast_attention.redraw_projection_matrix(device=device)
            self.calls_since_last_redraw.zero_()
            return
        self.calls_since_last_redraw += 1

    def forward(self, x):
        raise NotImplementedError


class AbsolutePositionalEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int):
        super().__init__()
        self.emb = nn.Embedding(max_seq_len, dim)

    def forward(self, x):
        positions = torch.arange(x.shape[1], device=x.device)
        return self.emb(positions)[None, :, :]


class FixedPositionalEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("rotary positional embedding dimension must be even")
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        position = torch.arange(0, max_seq_len, dtype=torch.float)
        sinusoid_inp = torch.einsum("i,j->ij", position, inv_freq)
        emb = torch.cat((sinusoid_inp.sin(), sinusoid_inp.cos()), dim=-1)
        self.register_buffer("emb", emb)

    def forward(self, x):
        return self.emb[None, : x.shape[1], :].to(device=x.device, dtype=x.dtype)


class Performer(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int = 64,
        local_attn_heads=0,
        local_window_size: int = 256,
        causal: bool = False,
        ff_mult: int = 4,
        nb_features: Optional[int] = None,
        feature_redraw_interval: Optional[int] = 1000,
        reversible: bool = False,
        ff_chunks: int = 1,
        generalized_attention: bool = False,
        kernel_fn: Optional[nn.Module] = None,
        use_scalenorm: bool = False,
        use_rezero: bool = False,
        ff_glu: bool = False,
        ff_dropout: float = 0.0,
        attn_dropout: float = 0.0,
        cross_attend: bool = False,
        no_projection: bool = False,
        auto_check_redraw: bool = True,
        qkv_bias: bool = True,
        attn_out_bias: bool = True,
        shift_tokens: bool = False,
        causal_backend: str = "auto",
    ):
        super().__init__()
        if depth <= 0:
            raise ValueError(f"depth must be positive, got {depth}")
        local_attn_heads = cast_tuple(local_attn_heads)
        local_attn_heads = local_attn_heads * depth if len(local_attn_heads) == 1 else local_attn_heads
        if len(local_attn_heads) != depth:
            raise ValueError("local_attn_heads tuple length must equal depth")
        if any(local < 0 or local > heads for local in local_attn_heads):
            raise ValueError("each local_attn_heads value must be between 0 and heads")

        if use_scalenorm:
            wrapper_fn = partial(PreScaleNorm, dim)
        elif use_rezero:
            wrapper_fn = ReZero
        else:
            wrapper_fn = partial(PreLayerNorm, dim)

        layers = nn.ModuleList()
        for local_heads in local_attn_heads:
            attn = SelfAttention(
                dim,
                causal=causal,
                heads=heads,
                dim_head=dim_head,
                local_heads=local_heads,
                local_window_size=local_window_size,
                nb_features=nb_features,
                generalized_attention=generalized_attention,
                kernel_fn=kernel_fn,
                dropout=attn_dropout,
                no_projection=no_projection,
                qkv_bias=qkv_bias,
                attn_out_bias=attn_out_bias,
                causal_backend=causal_backend,
            )
            ff = Chunk(ff_chunks, FeedForward(dim, mult=ff_mult, dropout=ff_dropout, glu=ff_glu), along_dim=1)
            if shift_tokens:
                shifts = (0, 1) if causal else (-1, 0, 1)
                attn = PreShiftTokens(shifts, attn)
                ff = PreShiftTokens(shifts, ff)
            layers.append(nn.ModuleList([wrapper_fn(attn), wrapper_fn(ff)]))

            if cross_attend:
                cross = CrossAttention(
                    dim,
                    heads=heads,
                    dim_head=dim_head,
                    nb_features=nb_features,
                    generalized_attention=generalized_attention,
                    kernel_fn=kernel_fn,
                    dropout=attn_dropout,
                    no_projection=no_projection,
                    qkv_bias=qkv_bias,
                    attn_out_bias=attn_out_bias,
                    causal_backend=causal_backend,
                )
                cross_ff = Chunk(ff_chunks, FeedForward(dim, mult=ff_mult, dropout=ff_dropout, glu=ff_glu), along_dim=1)
                layers.append(nn.ModuleList([wrapper_fn(cross), wrapper_fn(cross_ff)]))

        execute_type = ReversibleSequence if reversible else SequentialSequence
        route_attn = ((True, False),) * len(layers)
        attn_route_map = {"mask": route_attn, "pos_emb": route_attn}
        context_route_map = {}
        if cross_attend:
            route_context = ((False, False), (True, False)) * depth
            context_route_map = {"context": route_context, "context_mask": route_context}
        self.net = execute_type(layers, args_route={**attn_route_map, **context_route_map})

        self.auto_check_redraw = auto_check_redraw
        self.proj_updater = ProjectionUpdater(self.net, feature_redraw_interval)

    def fast_attentions(self):
        return find_modules(self.net, FastAttention)

    def fix_projection_matrices_(self):
        self.proj_updater.fix_projections_()

    def check_redraw_projections(self):
        self.proj_updater.redraw_projections()

    def forward(self, x, **kwargs):
        if self.auto_check_redraw:
            self.proj_updater.redraw_projections()
        return self.net(x, **kwargs)


class PerformerLM(nn.Module):
    def __init__(
        self,
        *,
        num_tokens: int,
        max_seq_len: int,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int = 64,
        local_attn_heads=0,
        local_window_size: int = 256,
        causal: bool = False,
        ff_mult: int = 4,
        nb_features: Optional[int] = None,
        feature_redraw_interval: Optional[int] = 1000,
        reversible: bool = False,
        ff_chunks: int = 1,
        ff_glu: bool = False,
        emb_dropout: float = 0.0,
        ff_dropout: float = 0.0,
        attn_dropout: float = 0.0,
        generalized_attention: bool = False,
        kernel_fn: Optional[nn.Module] = None,
        use_scalenorm: bool = False,
        use_rezero: bool = False,
        cross_attend: bool = False,
        no_projection: bool = False,
        tie_embed: bool = False,
        rotary_position_emb: bool = True,
        axial_position_emb: bool = False,
        axial_position_shape=None,
        auto_check_redraw: bool = True,
        qkv_bias: bool = False,
        attn_out_bias: bool = False,
        shift_tokens: bool = False,
        causal_backend: str = "auto",
    ):
        super().__init__()
        if num_tokens <= 0:
            raise ValueError(f"num_tokens must be positive, got {num_tokens}")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")

        self.max_seq_len = max_seq_len
        self.token_emb = nn.Embedding(num_tokens, dim)
        if rotary_position_emb:
            self.pos_emb = FixedPositionalEmbedding(dim, max_seq_len)
            self.layer_pos_emb = FixedPositionalEmbedding(dim_head, max_seq_len)
        elif axial_position_emb:
            try:
                from axial_positional_embedding import AxialPositionalEmbedding
            except ImportError as exc:
                raise ImportError(
                    "axial_position_emb=True requires the axial-positional-embedding package"
                ) from exc
            axial_position_shape = default(axial_position_shape, (math.ceil(max_seq_len / 64), 64))
            self.pos_emb = AxialPositionalEmbedding(dim, axial_position_shape)
            self.layer_pos_emb = Always(None)
        else:
            self.pos_emb = AbsolutePositionalEmbedding(dim, max_seq_len)
            self.layer_pos_emb = Always(None)

        self.dropout = nn.Dropout(emb_dropout)
        self.performer = Performer(
            dim,
            depth,
            heads,
            dim_head,
            local_attn_heads,
            local_window_size,
            causal,
            ff_mult,
            nb_features,
            feature_redraw_interval,
            reversible,
            ff_chunks,
            generalized_attention,
            kernel_fn,
            use_scalenorm,
            use_rezero,
            ff_glu,
            ff_dropout,
            attn_dropout,
            cross_attend,
            no_projection,
            auto_check_redraw,
            qkv_bias,
            attn_out_bias,
            shift_tokens,
            causal_backend,
        )
        self.norm = nn.LayerNorm(dim)
        self.to_out = None if tie_embed else nn.Linear(dim, num_tokens)

    def check_redraw_projections(self):
        self.performer.check_redraw_projections()

    def fix_projection_matrices_(self):
        self.performer.fix_projection_matrices_()

    def forward(self, x, return_encodings: bool = False, **kwargs):
        _, n = x.shape
        if n > self.max_seq_len:
            raise ValueError(f"sequence length {n} must be <= max_seq_len {self.max_seq_len}")
        x = self.token_emb(x)
        x = x + self.pos_emb(x)
        x = self.dropout(x)
        layer_pos_emb = self.layer_pos_emb(x)
        x = self.performer(x, pos_emb=layer_pos_emb, **kwargs)
        x = self.norm(x)
        if return_encodings:
            return x
        if self.to_out is not None:
            return self.to_out(x)
        return x @ self.token_emb.weight.t()
