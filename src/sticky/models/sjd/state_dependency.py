from __future__ import annotations

from typing import Dict, Optional

import jax.numpy as jnp

from .corruption import mixture_logpdf
from .hazard import HazardSchedule
from .jump import VPMatchedGaussianJump

Array = jnp.ndarray


def _masked_mean(x: Array, mask: Array) -> Array:
    w = mask.astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(w), 1.0)
    return jnp.sum(x.astype(jnp.float32) * w) / denom


def state_dependency_metrics(
    *,
    y: Array,
    t_img: Array,
    logits: Array,
    uncommitted_mask: Array,
    anchor_table: Array,
    beta,
    jump: VPMatchedGaussianJump,
    hazard: Optional[HazardSchedule] = None,
    log_ratio_clip: float = 10.0,
    tau_grid_size: int = 32,
    anchor_log_w: Optional[Array] = None,
) -> Dict[str, Array]:
    if logits.shape[:-1] != y.shape[:-1]:
        raise ValueError(
            "Expected logits and y to share site shape, got "
            f"logits={logits.shape}, y={y.shape}"
        )
    if hazard is None:
        raise ValueError(
            "state_dependency_metrics requires a HazardSchedule to evaluate "
            "the SJD off-anchor mixture in the denominator."
        )

    a_table = jnp.asarray(anchor_table, dtype=jnp.float32)
    pred_idx = jnp.argmax(logits, axis=-1).astype(jnp.int32)
    a_pred = jnp.take(a_table, pred_idx, axis=0)

    if anchor_log_w is not None:
        log_w_per_site = jnp.take(
            jnp.asarray(anchor_log_w, dtype=jnp.float32), pred_idx, axis=0
        )
    else:
        log_w_per_site = jnp.float32(0.0)

    log_r = jump.logpdf(y, a_pred, t_img)
    log_p = mixture_logpdf(
        y=y,
        anchor=a_pred,
        t=t_img,
        beta=beta,
        hazard=hazard,
        jump=jump,
        tau_grid_size=int(tau_grid_size),
        log_w_anchor=log_w_per_site,
    )
    log_ratio = (log_r - log_p).astype(jnp.float32)
    log_ratio = jnp.clip(log_ratio, -float(log_ratio_clip), float(log_ratio_clip))

    mask = uncommitted_mask.astype(jnp.float32)
    log_ratio_mean = _masked_mean(log_ratio, mask)
    centered = log_ratio - log_ratio_mean
    log_ratio_std = jnp.sqrt(jnp.maximum(_masked_mean(centered * centered, mask), 0.0))

    return {
        "state_dep/log_ratio_mean": log_ratio_mean,
        "state_dep/log_ratio_std": log_ratio_std,
    }
