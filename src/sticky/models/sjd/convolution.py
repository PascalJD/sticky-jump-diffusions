from __future__ import annotations

from typing import Callable, Tuple

import jax.numpy as jnp

from .sdes import _expand_like, alpha_sigma

Array = jnp.ndarray


def mixture_variance(
    beta: Callable[[Array], Array],
    t: Array,
    tau: Array,
    eta: float,
    std_floor: float = 1e-3,
) -> Array:
    # v_t(tau) = sigma^2(t) - (1 - eta^2) * (alpha^2(t) / alpha^2(tau)) * sigma^2(tau)
    t = jnp.asarray(t, dtype=jnp.float32)
    tau = jnp.asarray(tau, dtype=jnp.float32)
    eta_arr = jnp.asarray(eta, dtype=jnp.float32)
    alpha_t, sigma_t = alpha_sigma(beta, t)
    alpha_tau, sigma_tau = alpha_sigma(beta, tau)
    deficit = (
        (1.0 - jnp.square(eta_arr))
        * jnp.square(alpha_t / alpha_tau)
        * jnp.square(sigma_tau)
    )
    var = jnp.square(sigma_t) - deficit
    floor = jnp.square(jnp.asarray(std_floor, dtype=jnp.float32))
    return jnp.maximum(var, floor)


def mixture_component_mean_std(
    anchor: Array,
    t: Array,
    tau: Array,
    beta: Callable[[Array], Array],
    eta: float,
    std_floor: float = 1e-3,
) -> Tuple[Array, Array]:
    t = jnp.asarray(t, dtype=jnp.float32)
    tau = jnp.asarray(tau, dtype=jnp.float32)
    alpha_t, _ = alpha_sigma(beta, t)
    alpha_t = _expand_like(alpha_t, anchor)
    mean = alpha_t * anchor
    var = mixture_variance(beta, t, tau, eta, std_floor=std_floor)
    std = jnp.sqrt(var)
    std = _expand_like(std, anchor)
    return mean, std


def mixture_component_logpdf(
    y: Array,
    anchor: Array,
    t: Array,
    tau: Array,
    beta: Callable[[Array], Array],
    eta: float,
    std_floor: float = 1e-3,
) -> Array:
    mean, std = mixture_component_mean_std(
        anchor, t, tau, beta, eta, std_floor=std_floor
    )
    diff = y - mean
    dim = diff.shape[-1]
    var = jnp.square(std)
    mahal = jnp.sum(jnp.square(diff) / (var + 1e-12), axis=-1)
    log_det = dim * jnp.log(2.0 * jnp.pi) + dim * jnp.log(var[..., 0] + 1e-12)
    return -0.5 * (log_det + mahal)
