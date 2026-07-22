import math

import torch


def default_nb_features(dim_heads: int) -> int:
    if dim_heads <= 0:
        raise ValueError(f"dim_heads must be positive, got {dim_heads}")
    return max(1, int(dim_heads * math.log(dim_heads)))


def orthogonal_matrix_chunk(cols: int, device=None, dtype=None) -> torch.Tensor:
    if cols <= 0:
        raise ValueError(f"cols must be positive, got {cols}")

    device = torch.device("cpu") if device is None else torch.device(device)
    work_dtype = torch.float32
    unstructured_block = torch.randn((cols, cols), device=device, dtype=work_dtype)
    q, _ = torch.linalg.qr(unstructured_block, mode="reduced")
    q = q.t().contiguous()
    return q if dtype is None else q.to(dtype=dtype)


def gaussian_orthogonal_random_matrix(
    nb_rows: int,
    nb_columns: int,
    scaling: int = 0,
    device=None,
    dtype=None,
) -> torch.Tensor:
    if nb_rows <= 0:
        raise ValueError(f"nb_rows must be positive, got {nb_rows}")
    if nb_columns <= 0:
        raise ValueError(f"nb_columns must be positive, got {nb_columns}")
    if scaling not in (0, 1):
        raise ValueError(f"Invalid scaling {scaling}; expected 0 or 1")

    device = torch.device("cpu") if device is None else torch.device(device)
    work_dtype = torch.float32
    nb_full_blocks = nb_rows // nb_columns
    block_list = [
        orthogonal_matrix_chunk(nb_columns, device=device, dtype=work_dtype)
        for _ in range(nb_full_blocks)
    ]

    remaining_rows = nb_rows - nb_full_blocks * nb_columns
    if remaining_rows > 0:
        q = orthogonal_matrix_chunk(nb_columns, device=device, dtype=work_dtype)
        block_list.append(q[:remaining_rows])

    final_matrix = torch.cat(block_list, dim=0)
    if scaling == 0:
        multiplier = torch.randn((nb_rows, nb_columns), device=device, dtype=work_dtype).norm(dim=1)
    else:
        multiplier = math.sqrt(float(nb_columns)) * torch.ones((nb_rows,), device=device, dtype=work_dtype)

    matrix = multiplier[:, None] * final_matrix
    return matrix if dtype is None else matrix.to(dtype=dtype)
