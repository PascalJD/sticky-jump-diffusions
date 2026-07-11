from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

__all__ = [
    "gaussian_position_kernel",
    "gaussian_2d_position_kernel",
    "sudoku_constraint_kernel",
    "blur_means",
    "blurred_posterior_mean",
    "sinusoidal_value_embedding",
    "blur_values",
    "blurred_value_center",
    "kernel_fingerprint",
    "build_blur_kernel",
]

# Period of the frozen sin8 CIFAR pixel embedding: features are sin/cos at
# integer freqs {1..d/2} of v/255, so E is 255-periodic in v. NOTE this means
# E(0) == E(255) — black and white alias in the embedded state (true for the
# baseline table too, not introduced by value-space blur).
SIN8_VALUE_PERIOD = 255.0


def gaussian_position_kernel(
    seq_len: int,
    sigma: float,
    include_self: bool = True,
    dtype=jnp.float32,
) -> Array:
    # include_self=True: W[i,i]==1 after diagonal rescale, rows do NOT sum to 1;
    # include_self=False: diagonal masked to -inf, rows sum to 1 (row-stochastic).
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")

    idx = jnp.arange(seq_len, dtype=dtype)
    diff_sq = (idx[None, :] - idx[:, None]) ** 2  # (L, L)
    logits = -diff_sq / (2.0 * sigma * sigma)

    if not include_self:
        eye_mask = jnp.eye(seq_len, dtype=jnp.bool_)
        logits = jnp.where(eye_mask, -jnp.inf, logits)

    W = jax.nn.softmax(logits, axis=-1)
    if include_self:
        W = W / jnp.diagonal(W)[:, None]
    return W.astype(dtype)


def sudoku_constraint_kernel(
    sigma: float,
    include_row: bool = True,
    include_col: bool = True,
    include_box: bool = True,
    dtype=jnp.float32,
) -> Array:
    # Non-uniform weights within each constraint group are essential: a
    # uniform-within-group kernel is a no-op on valid Sudokus (each row/col/box
    # is a permutation of {1..9}, so the averaged anchor embedding is invariant).
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")

    N = 81
    idx = jnp.arange(N)
    rows = idx // 9
    cols = idx % 9
    boxes = (rows // 3) * 3 + (cols // 3)

    same_row = rows[:, None] == rows[None, :]
    same_col = cols[:, None] == cols[None, :]
    same_box = boxes[:, None] == boxes[None, :]
    # Box-exclusive (shares box but not row/col) avoids double-counting and
    # ensures include_row=False zeros out pure-row pairs.
    box_exclusive = same_box & ~same_row & ~same_col

    neighbor = jnp.zeros((N, N), dtype=jnp.bool_)
    if include_row:
        neighbor = neighbor | same_row
    if include_col:
        neighbor = neighbor | same_col
    if include_box:
        neighbor = neighbor | box_exclusive

    # Always allow the diagonal so we can rescale W[i,i] -> 1.
    eye_mask = jnp.eye(N, dtype=jnp.bool_)
    neighbor = neighbor | eye_mask

    dr = (rows[:, None] - rows[None, :]).astype(dtype)
    dc = (cols[:, None] - cols[None, :]).astype(dtype)
    dist_sq = dr * dr + dc * dc
    logits = -dist_sq / (2.0 * sigma * sigma)
    logits = jnp.where(neighbor, logits, -jnp.inf)

    W = jax.nn.softmax(logits, axis=-1)
    W = W / jnp.diagonal(W)[:, None]
    # Zero masked (-inf) positions: softmax + division can leave subnormal residue.
    W = jnp.where(neighbor, W, jnp.zeros_like(W))
    return W.astype(dtype)


def gaussian_2d_position_kernel(
    height: int,
    width: int,
    sigma: float,
    dtype=jnp.float32,
) -> Array:
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    H, W = int(height), int(width)
    idx = jnp.arange(H * W)
    r = (idx // W).astype(dtype)
    c = (idx % W).astype(dtype)
    d2 = (r[:, None] - r[None, :]) ** 2 + (c[:, None] - c[None, :]) ** 2  # (HW, HW)
    logits = -d2 / (2.0 * sigma * sigma)
    K = jax.nn.softmax(logits, axis=-1)  # row-stochastic
    return K.astype(dtype)


def blur_means(
    e: Array,
    kernel: Array,
) -> Array:
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1]:
        raise ValueError(
            f"kernel must be square (N, N); got shape {tuple(kernel.shape)}"
        )
    if e.ndim == 3:  # (B, N, d)
        if kernel.shape[0] != e.shape[1]:
            raise ValueError(
                f"kernel.shape[0] ({kernel.shape[0]}) must equal e.shape[1] "
                f"({e.shape[1]})"
            )
        return jnp.einsum("ij,bjd->bid", kernel, e)
    raise NotImplementedError(
        f"blur_means supports e.ndim == 3; got e.shape={tuple(e.shape)} "
        f"(ndim={e.ndim})."
    )


def blurred_posterior_mean(
    *,
    probs_mean: Array,
    committed_mask: Array,
    committed_idx: Array,
    a_table: Array,
    kernel: Array,
) -> Array:
    # The -1 uncommitted sentinel in committed_idx clips to 0; the bogus
    # gathered anchor is discarded by the committed_mask select below.
    # Caller invariant: committed_mask=True sites must carry committed_idx >= 0.
    safe_idx = jnp.clip(committed_idx, 0, a_table.shape[0] - 1)
    committed_vec = a_table[safe_idx]
    e_hat = jnp.where(committed_mask[..., None], committed_vec, probs_mean)
    return blur_means(e_hat, kernel)


def sinusoidal_value_embedding(
    values: Array,
    *,
    num_freqs: int = 4,
    period: float = SIN8_VALUE_PERIOD,
) -> Array:
    # Same sin/cos column construction and order as the frozen cifar_sin8.npz
    # table, evaluated at continuous v; ||E(v)||_2 == sqrt(num_freqs) for all v.
    if num_freqs < 1:
        raise ValueError(f"num_freqs must be >= 1, got {num_freqs}")
    if not (float(period) > 0.0):
        raise ValueError(f"period must be positive, got {period}")
    v = jnp.asarray(values, dtype=jnp.float32)
    freqs = jnp.arange(1, num_freqs + 1, dtype=jnp.float32)  # (F,)
    ang = (2.0 * jnp.pi / jnp.asarray(float(period), dtype=jnp.float32)) * (
        v[..., None] * freqs
    )  # (..., F)
    sc = jnp.stack([jnp.sin(ang), jnp.cos(ang)], axis=-1)  # (..., F, 2)
    return sc.reshape(v.shape + (2 * num_freqs,))


def blur_values(
    values: Array,
    kernel: Array,
) -> Array:
    v = jnp.asarray(values, dtype=jnp.float32)
    if kernel.ndim != 2 or kernel.shape[0] != kernel.shape[1]:
        raise ValueError(
            f"kernel must be square (N, N); got shape {tuple(kernel.shape)}"
        )
    if v.ndim == 2:  # (B, N)
        if kernel.shape[0] != v.shape[1]:
            raise ValueError(
                f"kernel.shape[0] ({kernel.shape[0]}) must equal "
                f"values.shape[1] ({v.shape[1]})"
            )
        return jnp.einsum("ij,bj->bi", kernel, v)
    if v.ndim == 4:  # (B, H, W, C) image field
        B, H, W, C = v.shape
        if kernel.shape[0] != H * W:
            raise ValueError(
                f"kernel.shape[0] ({kernel.shape[0]}) must equal H*W "
                f"({H}*{W}={H * W}) for a 2D image field"
            )
        v2 = v.reshape(B, H * W, C)
        out = jnp.einsum("ij,bjc->bic", kernel, v2)
        return out.reshape(B, H, W, C)
    raise NotImplementedError(
        f"blur_values supports values.ndim in {{2, 4}}; got "
        f"values.shape={tuple(v.shape)} (ndim={v.ndim})."
    )


def blurred_value_center(
    *,
    values_mean: Array,
    committed_mask: Array,
    committed_idx: Array,
    kernel: Array,
    num_freqs: int,
    period: float = SIN8_VALUE_PERIOD,
) -> Array:
    # Plug-in for the exact induced mean E[E((B v)_i) | y] (intractable since
    # E is nonlinear): the outer classifier expectation is moved inside E via B.
    v_hat = jnp.where(
        committed_mask,
        jnp.asarray(committed_idx, dtype=jnp.float32),
        jnp.asarray(values_mean, dtype=jnp.float32),
    )
    return sinusoidal_value_embedding(
        blur_values(v_hat, kernel),
        num_freqs=int(num_freqs),
        period=period,
    )


def kernel_fingerprint(kernel: Array | None) -> str | None:
    # Backend-dependent bit patterns: only compare fingerprints produced on
    # the same platform.
    if kernel is None:
        return None
    import hashlib

    import numpy as np

    arr = np.ascontiguousarray(np.asarray(jax.device_get(kernel), dtype=np.float32))
    h = hashlib.sha256()
    h.update(f"float32:{tuple(arr.shape)}".encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


def build_blur_kernel(
    blur_cfg,
    *,
    seq_len: int | None = None,
    grid_shape: tuple[int, int] | None = None,
) -> Array | None:
    if blur_cfg is None or not bool(blur_cfg.get("enabled", False)):
        return None

    kind = blur_cfg.get("kind", None)

    if kind is None:
        raise ValueError("blur_cfg has enabled=True but 'kind' is not set (got None)")

    sigma = float(blur_cfg.get("sigma", 1.0))

    if kind == "gaussian_2d":
        if grid_shape is None:
            raise ValueError("gaussian_2d blur requires grid_shape=(H, W), got None")
        H, W = int(grid_shape[0]), int(grid_shape[1])
        if H < 1 or W < 1:
            raise ValueError(f"gaussian_2d blur requires H,W >= 1, got {(H, W)}")
        return gaussian_2d_position_kernel(height=H, width=W, sigma=sigma)

    if kind == "gaussian_1d":
        if seq_len is None:
            raise ValueError("gaussian_1d blur requires seq_len, got None")
        if int(seq_len) < 1:
            raise ValueError(f"gaussian_1d blur requires seq_len >= 1, got {seq_len}")
        return gaussian_position_kernel(
            seq_len=int(seq_len),
            sigma=sigma,
            include_self=bool(blur_cfg.get("include_self", True)),
        )

    if kind == "sudoku_constraint":
        return sudoku_constraint_kernel(
            sigma=sigma,
            include_row=bool(blur_cfg.get("include_row", True)),
            include_col=bool(blur_cfg.get("include_col", True)),
            include_box=bool(blur_cfg.get("include_box", True)),
        )

    raise ValueError(f"Unknown blur kind: {kind!r}")
