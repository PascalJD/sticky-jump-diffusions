from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp

from sticky.rng import PRNGKey

from .sdes import alpha_sigma
from .plugin_intensity import log_lambda_hat_per_anchor

Array = jnp.ndarray
Metrics = Dict[str, Array]


def q_t_sample(
    *,
    key: PRNGKey,
    x0_anchor: Array,
    t_img: Array,
    beta,
    jump,
) -> Array:
    x0_anchor = jnp.asarray(x0_anchor, dtype=jnp.float32)
    alpha_t, sigma_t = alpha_sigma(beta, t_img)  # (B,), (B,)
    site_axes = (1,) * (x0_anchor.ndim - 1)
    alpha_b = alpha_t.reshape((-1,) + site_axes)
    sigma_b = sigma_t.reshape((-1,) + site_axes)
    if (
        getattr(jump, "blur_kernel", None) is not None
        and str(getattr(jump, "blur_space", "embedding")) == "value"
    ):
        # apply_blur below would blend EMBEDDINGS — the wrong center for a value-space forward; reject instead of mis-training.
        raise ValueError(
            "elbo_eta1 (q_t_sample) does not support blur_space='value'; "
            "use the CE objective or blur_space='embedding'."
        )
    anchor_blurred = jump.apply_blur(x0_anchor)  # identity at W=I (enforced upstream)
    eps = jax.random.normal(key, shape=x0_anchor.shape, dtype=jnp.float32)
    return alpha_b * anchor_blurred + sigma_b * eps


def elbo_eta1_loss(
    *,
    key: PRNGKey,
    params,
    apply_fn: Callable[[object, Array, Array], Tuple[Array, dict]],
    x0_anchor: Array,
    x0_idx: Array,
    beta,
    hazard,
    jump,
    T: float,
    anchor_log_w: Array,
    anchor_table: Optional[Array] = None,
    given_mask: Optional[Array] = None,
    time_sampling: str = "uniform",
    t_floor: float = 1e-3,
    rb_share_sample: bool = True,
    rb_weight: float = 1.0,
    prior_strength: float = 0.0,
    score_w_stop_gradient: bool = False,
    rb_theta_stop_gradient: bool = False,
    eps: float = 1e-8,
) -> Tuple[Array, Metrics]:
    if anchor_log_w is None:
        raise ValueError("elbo_eta1_loss requires anchor_log_w (the learned hazard).")
    if anchor_table is None:
        raise ValueError(
            "elbo_eta1_loss requires anchor_table (the NORMALIZED anchor table "
            "E(.); needed for the L_score residual ||abar_theta - E(X_0)||^2). "
            "Pass model.apply({'params': params}, method=model.anchor_table)."
        )

    x0_idx = jnp.asarray(x0_idx, dtype=jnp.int32)
    if given_mask is None:
        given_mask = jnp.zeros_like(x0_idx, dtype=jnp.bool_)
    else:
        given_mask = jnp.asarray(given_mask, dtype=jnp.bool_)
        if given_mask.shape != x0_idx.shape:
            raise ValueError(
                f"given_mask shape {given_mask.shape} != x0_idx shape {x0_idx.shape}"
            )
    suffix_mask = ~given_mask

    B = int(x0_anchor.shape[0])
    key_t, key_ce, key_rb_eps = jax.random.split(key, 3)

    # Sample t ~ Unif(0, T); clamp away from endpoints to keep lam_hat finite.
    if time_sampling == "antithetic" and B >= 2:
        half_B = (B + 1) // 2
        t_half = jax.random.uniform(key_t, shape=(half_B,), minval=0.0, maxval=float(T))
        t_img = jnp.concatenate([t_half, float(T) - t_half], axis=0)[:B]
    else:
        t_img = jax.random.uniform(key_t, shape=(B,), minval=0.0, maxval=float(T))
    t_floor_f = float(t_floor)
    t_img = jnp.clip(t_img, t_floor_f, float(T) - t_floor_f)

    log_w_table = jnp.asarray(anchor_log_w, dtype=jnp.float32)  # (K,)
    K = int(log_w_table.shape[0])

    log_w_per_site = jnp.take(log_w_table, x0_idx, axis=0)  # (B, *site)
    w_per_site = jnp.exp(log_w_per_site)

    site_axes = (1,) * (x0_idx.ndim - 1)
    H_t = jnp.asarray(hazard.cum(t_img), dtype=jnp.float32).reshape((B,) + site_axes)
    lam_t = jnp.asarray(hazard.lam(t_img), dtype=jnp.float32).reshape((B,) + site_axes)
    log_S_a = -w_per_site * H_t  # (B, *site)
    S_a = jnp.exp(log_S_a)

    # CE weight = lam(t) * w(X_0) * S_{X_0}(t), NOT lam_hat = lam*w*S/(1-S): Y ~ q_t is drawn directly (no Bernoulli filter), so S_a is absorbed into the deterministic weight.
    w_ce = lam_t * w_per_site * S_a  # (B, *site)

    # ---- L_CE ----
    Y = q_t_sample(
        key=key_ce,
        x0_anchor=x0_anchor,
        t_img=t_img,
        beta=beta,
        jump=jump,
    )
    logits, _ = apply_fn(params, Y, t_img)
    logp = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(logp, x0_idx[..., None], axis=-1).squeeze(-1)

    mask_f = suffix_mask.astype(jnp.float32)
    ce_num = jnp.sum(mask_f * w_ce * nll)
    # 1/N normalization shared with L_RB / L_score keeps the joint loss an unbiased MC estimate of the ELBO integrand for both theta and log_w gradients.
    ce_den = jnp.maximum(jnp.sum(mask_f), 1.0)
    loss_ce = ce_num / ce_den

    # ---- L_RB ----
    # ell_RB_i = (1 - S_a) * Sum_a lam_hat(a) * (P_theta(a) - 1{a=x0_i}); the deterministic (1 - S_a) weight replaces a Bernoulli filter so the w-gradient flows analytically through S_a and lam_hat (same expectation).
    if rb_share_sample:
        X_t_rb = Y
        logits_rb = logits
    else:
        X_t_rb = q_t_sample(
            key=key_rb_eps,
            x0_anchor=x0_anchor,
            t_img=t_img,
            beta=beta,
            jump=jump,
        )
        logits_rb, _ = apply_fn(params, X_t_rb, t_img)
    p_theta_rb = jax.nn.softmax(logits_rb, axis=-1)  # (B, *site, K)

    one_minus_S = 1.0 - S_a  # (B, *site); deterministic, w-differentiable.

    # Per-(B, anchor) lam_hat (eta=1 closed form), broadcast to per-site.
    log_lam_hat_BK = log_lambda_hat_per_anchor(
        t_img=t_img,
        hazard=hazard,
        log_w_table=log_w_table,
    )  # (B, K)
    lam_hat_BK = jnp.exp(log_lam_hat_BK)
    lam_hat_per_site = lam_hat_BK.reshape((B,) + site_axes + (K,))
    lam_hat_per_site = jnp.broadcast_to(lam_hat_per_site, p_theta_rb.shape)

    one_hot_x0 = jax.nn.one_hot(x0_idx, K, dtype=jnp.float32)
    # rb_theta_stop_gradient: stop-gradient P_theta so L_RB contributes zero theta-gradient; L_RB's log_w gradient (via lam_hat and one_minus_S) and the loss value are unchanged.
    p_theta_rb_for_rb = (
        jax.lax.stop_gradient(p_theta_rb) if rb_theta_stop_gradient else p_theta_rb
    )
    rb_inner = jnp.sum(
        lam_hat_per_site * (p_theta_rb_for_rb - one_hot_x0), axis=-1
    )  # (B, *site)
    rb_per_site = mask_f * one_minus_S * rb_inner
    rb_num = jnp.sum(rb_per_site)
    # Normalizer = count of active sites, w-independent (no stop_gradient needed).
    rb_count = jnp.maximum(jnp.sum(mask_f), 1.0)
    loss_rb = rb_num / rb_count

    # ---- L_score ----
    # (1 - S_a) is w-differentiable while the residual depends on theta only, so stop_gradient makes d_theta L_score = 0 (score head fit by CE) while d_w L_score != 0 pins log_w at the consistent hazard.
    # At eta=1, ||s_theta - grad log p^ac(.|X_0)||^2 reduces to (alpha^2/sigma^4) * ||abar - E(X_0)||^2 with abar = sum_a P_theta(a|Y) E(a).
    # anchor_table MUST be the NORMALIZED table (model.anchor_table()), the same space x0_anchor lives in; the raw params table would silently give a wrong L_score.
    anchor_table_E = jnp.asarray(anchor_table, dtype=jnp.float32)  # (K, d)
    # abar: (B, *site, d); under rb_share_sample=True this reuses the L_CE forward pass, costing one extra matmul.
    abar = jnp.einsum("...k,kd->...d", p_theta_rb, anchor_table_E)
    # g_t^2 = beta_VP(t) for the VP-SDE dX = -1/2 beta X dt + sqrt(beta) dW; NOT hazard.lam(t) — different schedules sharing a symbol.
    g2_t = jnp.asarray(beta(t_img), dtype=jnp.float32)  # (B,)
    alpha_t_score, sigma_t_score = alpha_sigma(beta, t_img)  # (B,), (B,)
    alpha_b = jnp.asarray(alpha_t_score, dtype=jnp.float32).reshape((B,) + site_axes)
    sigma_b = jnp.asarray(sigma_t_score, dtype=jnp.float32).reshape((B,) + site_axes)
    g2_b = g2_t.reshape((B,) + site_axes)
    ratio = (alpha_b**2) / (sigma_b**4 + eps)  # (B, *site)
    resid2 = jnp.sum(
        (abar - jnp.asarray(x0_anchor, dtype=jnp.float32)) ** 2, axis=-1
    )  # (B, *site)
    score_integrand = (g2_b / 2.0) * ratio * resid2  # (B, *site)
    # score_w_stop_gradient=False stops only the theta-dependent residual (log_w still gets a gradient via 1-S_a); True stops the full product, zeroing both gradients with the loss value unchanged.
    if score_w_stop_gradient:
        ell_score_per_site = jax.lax.stop_gradient(one_minus_S * score_integrand)
    else:
        ell_score_per_site = one_minus_S * jax.lax.stop_gradient(score_integrand)
    score_num = jnp.sum(mask_f * ell_score_per_site)
    loss_score = score_num / rb_count  # SAME 1/N normalizer as L_CE and L_RB

    # ---- Prior Omega(w) = lambda_Omega * sum_a (w(a) - 1)^2 ----
    # Finite only under the log_w clamp in TokenAnchors.log_w_float(); otherwise exp(large log_w) overflows and prior_strength * inf yields NaN even at prior_strength=0.
    w_table = jnp.exp(log_w_table)
    loss_prior = jnp.asarray(prior_strength, dtype=jnp.float32) * jnp.sum(
        (w_table - 1.0) ** 2
    )

    loss = (
        loss_ce
        + jnp.asarray(rb_weight, dtype=jnp.float32) * loss_rb
        + loss_score
        + loss_prior
    )

    metrics: Metrics = {
        "loss": loss,
        "loss/ce": loss_ce,
        "loss/rb": loss_rb,
        "loss/score": loss_score,
        "loss/prior": loss_prior,
        "loss/ce_nll_bits": loss_ce / jnp.log(2.0),
        "loss/ce_num": ce_num,
        "loss/ce_den": ce_den,
        "loss/rb_num": rb_num,
        "loss/score_num": score_num,
        "t/mean": jnp.mean(t_img),
        "t/std": jnp.std(t_img),
        "log_w/mean": jnp.mean(log_w_table),
        "log_w/std": jnp.std(log_w_table),
        "log_w/range": jnp.max(log_w_table) - jnp.min(log_w_table),
        "w/max": jnp.max(w_table),
        "w/min": jnp.min(w_table),
    }
    return loss, metrics
