# performer_fla

`performer_fla` is a compact PyTorch implementation of Performer-style linear attention with optional Flash-Linear-Attention (FLA) backends.

## Main components

- FAVOR+ softmax and generalized random feature maps
- Causal and non-causal linear attention
- Optional CUDA acceleration through `flash-linear-attention`
- Performer and PerformerLM building blocks

The public entry points are exposed from `performer_fla/__init__.py`. The `nb_features` argument controls the number of random features used to approximate the attention kernel.

## Scope

This repository contains only the `performer_fla` package. Tests, experiment scripts, datasets, and generated files from the parent project are intentionally outside this repository.
