from __future__ import annotations

from typing import Any, Callable

import hydra
import numpy as np
from omegaconf import DictConfig

from sticky.models.sjd.blur import build_blur_kernel


def _optional_str(value):
    if value in (None, "", "null", "None"):
        return None
    return str(value)


def _image_augment_kwargs(cfg: DictConfig) -> dict[str, Any]:
    aug_cfg = cfg.dataset.get("augment", {})
    return {
        "augment_enabled": bool(aug_cfg.get("enabled", True)),
        "augment_prob": float(aug_cfg.get("prob", 0.15)),
        "augment_rotate": bool(aug_cfg.get("rotate", True)),
        "augment_hflip": bool(aug_cfg.get("hflip", True)),
        "augment_eval": bool(aug_cfg.get("eval", False)),
    }


def _tfds_include_label(cfg: DictConfig) -> bool | str:
    include_label = cfg.dataset.get("include_label", "auto")
    if isinstance(include_label, bool):
        return bool(include_label)
    return str(include_label)


def _tfds_image_dataset_kwargs(cfg: DictConfig) -> dict[str, Any]:
    shuffle_buffer_size = cfg.dataset.get("shuffle_buffer_size", None)
    return {
        "dataset_name": str(cfg.dataset.get("tfds_name", "cifar10")),
        "train_split": str(cfg.dataset.get("train_split", "train")),
        "eval_split": str(cfg.dataset.get("eval_split", "test")),
        "include_label": _tfds_include_label(cfg),
        "data_dir": _optional_str(cfg.dataset.get("data_dir", None)),
        "batch_size": int(cfg.dataset.get("batch_size")),
        "eval_batch_size": int(
            cfg.dataset.get("eval_batch_size", cfg.dataset.batch_size)
        ),
        "data_shape": tuple(cfg.dataset.get("data_shape", (32, 32, 3))),
        "vocab_size": int(cfg.dataset.get("vocab_size", 256)),
        "num_classes": int(cfg.dataset.get("num_classes", -1)),
        "drop_remainder": bool(cfg.dataset.get("drop_remainder", True)),
        "shuffle_buffer_size": None
        if shuffle_buffer_size in (None, "", "null", "None")
        else int(shuffle_buffer_size),
        **_image_augment_kwargs(cfg),
    }


def _sudoku_board_dataset_kwargs(cfg: DictConfig) -> dict[str, Any]:
    return {
        "data_dir": _optional_str(cfg.dataset.get("data_dir", None)),
        "train_file": str(cfg.dataset.get("train_file", "Sudoku-train-data.npy")),
        "test_file": str(cfg.dataset.get("test_file", "Sudoku-test-data.npy")),
        "batch_size": int(cfg.dataset.get("batch_size")),
        "eval_batch_size": int(
            cfg.dataset.get("eval_batch_size", cfg.dataset.batch_size)
        ),
        "data_shape": tuple(cfg.dataset.get("data_shape", (81,))),
        "vocab_size": int(cfg.dataset.get("vocab_size", 10)),
        "num_classes": int(cfg.dataset.get("num_classes", -1)),
        "drop_remainder": bool(cfg.dataset.get("drop_remainder", True)),
        "shuffle": bool(cfg.dataset.get("shuffle", True)),
        "mmap": bool(cfg.dataset.get("mmap", True)),
        "max_train_examples": int(cfg.dataset.get("max_train_examples", -1)),
        "max_test_examples": int(cfg.dataset.get("max_test_examples", -1)),
        "auto_download": bool(cfg.dataset.get("auto_download", True)),
        "download_timeout_sec": int(cfg.dataset.get("download_timeout_sec", 120)),
        "download_retries": int(cfg.dataset.get("download_retries", 8)),
    }


def _validate_value_space_blur(cfg: DictConfig, blur_cfg) -> None:
    import numpy as np_  # local alias; keep module-level np for other helpers

    kind = str(blur_cfg.get("kind", None))
    if kind != "gaussian_2d":
        raise ValueError(
            f"blur_space='value' requires kind='gaussian_2d'; got kind={kind!r}."
        )
    vocab_size = int(cfg.dataset.get("vocab_size", -1))
    if vocab_size != 256:
        raise ValueError(
            f"blur_space='value' requires dataset.vocab_size=256 (anchor "
            f"index == 8-bit pixel value); got {vocab_size}."
        )
    anchor_cfg = cfg.get("model", {}).get("anchor", None)
    if anchor_cfg is None:
        raise ValueError(
            "blur_space='value' requires model.anchor (frozen sin8) config."
        )
    family = str(anchor_cfg.get("family", None))
    learnable = bool(anchor_cfg.get("learnable", True))
    normalize_at_use = bool(anchor_cfg.get("normalize_at_use", False))
    dim = int(anchor_cfg.get("dim", -1))
    if family != "pretrained" or learnable or normalize_at_use or dim != 8:
        raise ValueError(
            "blur_space='value' requires the frozen sin8 anchor "
            "(family='pretrained', learnable=false, normalize_at_use=false, "
            f"dim=8); got family={family!r}, learnable={learnable}, "
            f"normalize_at_use={normalize_at_use}, dim={dim}."
        )
    transform_cfg = anchor_cfg.get("transform", None)
    if transform_cfg is not None:
        t_center = bool(transform_cfg.get("center_columns", False))
        t_whiten = bool(transform_cfg.get("whiten", False))
        t_eq = bool(transform_cfg.get("equalize_row_norms", False))
        t_scale = float(transform_cfg.get("scale", 1.0))
        if t_center or t_whiten or t_eq or t_scale != 1.0:
            raise ValueError(
                "blur_space='value' requires the identity anchor transform "
                "(center_columns/whiten/equalize_row_norms false, scale 1.0); "
                f"got center_columns={t_center}, whiten={t_whiten}, "
                f"equalize_row_norms={t_eq}, scale={t_scale}."
            )
    pretrained_path = anchor_cfg.get("pretrained_path", None)
    if pretrained_path is None:
        raise ValueError("blur_space='value' requires anchor.pretrained_path.")
    from sticky.models.sjd.blur import sinusoidal_value_embedding
    from sticky.models.sjd.pretrained_anchors import load_pretrained_anchor_table

    table = np_.asarray(
        load_pretrained_anchor_table(
            path=str(pretrained_path),
            vocab_size=256,
            anchor_dim=8,
        ),
        dtype=np_.float32,
    )
    formula = np_.asarray(
        sinusoidal_value_embedding(np_.arange(256, dtype=np_.float32)),
        dtype=np_.float32,
    )
    max_dev = float(np_.max(np_.abs(table - formula)))
    # float32 rounding gives ~2e-6 agreement; 1e-5 rejects any different embedding without flakiness.
    if max_dev > 1e-5:
        raise ValueError(
            f"blur_space='value' anchor table {pretrained_path!r} does not "
            f"match sinusoidal_value_embedding(arange(256)) "
            f"(max|table-formula|={max_dev:.3e} > 1e-5). The continuous E "
            "used for E(B v) must be the same function the model embeds with."
        )


def _build_forward_schedule(cfg: DictConfig):
    from sticky.models.sjd.schedule import ForwardSchedule

    beta = hydra.utils.instantiate(cfg.forward.beta)
    hazard_cfg = cfg.forward.get("hazard", None)
    hazard = (
        hydra.utils.instantiate(hazard_cfg, beta=beta)
        if hazard_cfg is not None
        else None
    )
    jump_cfg = cfg.forward.get("jump", None)
    jump = (
        hydra.utils.instantiate(jump_cfg, beta=beta) if jump_cfg is not None else None
    )

    T_value = float(cfg.sampler.get("T", getattr(beta, "T", 1.0)))
    schedule = ForwardSchedule(beta=beta, hazard=hazard, jump=jump, T=T_value)

    # Blur is attached via with_blur after instantiate so VPMatchedGaussianJump never sees a `blur` kwarg.
    blur_cfg = cfg.forward.get("blur", None)
    if blur_cfg is not None and bool(blur_cfg.get("enabled", False)):
        # seq_len: prod(dataset.data_shape) for 1D tasks; 2D image tasks are guarded per-task.
        data_shape = tuple(cfg.dataset.get("data_shape", ()) or ())
        seq_len = int(np.prod(data_shape)) if data_shape else None
        grid_shape = (
            (int(data_shape[0]), int(data_shape[1])) if len(data_shape) >= 2 else None
        )
        kernel = build_blur_kernel(blur_cfg, seq_len=seq_len, grid_shape=grid_shape)
        if kernel is not None:
            blur_space = str(blur_cfg.get("blur_space", "embedding") or "embedding")
            if blur_space not in ("embedding", "value"):
                raise ValueError(
                    f"forward.blur.blur_space must be 'embedding' or 'value'; "
                    f"got {blur_space!r}."
                )
            if blur_space == "value":
                _validate_value_space_blur(cfg, blur_cfg)
            schedule = schedule.with_blur(kernel, blur_space=blur_space)

    return schedule


def _sjd_dhm_kwargs(cfg: DictConfig) -> dict[str, Any]:
    from sticky.models.sjd.freq_weighting import (
        hazard_weighting_mode,
        load_anchor_log_w,
    )

    hazard_weighting_cfg = cfg.forward.get("hazard_weighting", None)
    vocab_size = int(cfg.dataset.get("vocab_size"))
    hw_mode = hazard_weighting_mode(hazard_weighting_cfg)
    if hw_mode == "learned_e2e":
        # log_w lives in `params` under "anchors/log_w"; read inside loss_fn so gradients flow.
        anchor_log_w = None
        learn_log_w = True
    else:
        anchor_log_w = load_anchor_log_w(hazard_weighting_cfg, vocab_size=vocab_size)
        learn_log_w = False
    loss_weighting = str(cfg.training.get("loss_weighting", "uniform"))
    # 'loss_weighting' is ignored when objective='elbo_eta1' (own loss: L_CE + L_RB + Omega).
    if hw_mode == "learned_e2e":
        objective = "elbo_eta1"
    else:
        objective = "ce"
    hw = hazard_weighting_cfg
    rb_weight = float(getattr(hw, "rb_weight", 1.0)) if hw is not None else 1.0
    rb_share_sample = (
        bool(getattr(hw, "rb_share_sample", True)) if hw is not None else True
    )
    prior_strength = (
        float(getattr(hw, "prior_strength", 0.0)) if hw is not None else 0.0
    )
    # score_w_stop_gradient=True fully stop-gradients L_score (zero gradient to theta and log_w).
    score_w_stop_gradient = (
        bool(getattr(hw, "score_w_stop_gradient", False)) if hw is not None else False
    )
    # rb_theta_stop_gradient=True routes L_RB gradients to log_w only (theta stopped); loss value unchanged.
    rb_theta_stop_gradient = (
        bool(getattr(hw, "rb_theta_stop_gradient", False)) if hw is not None else False
    )
    return {
        "log_state_dependency": bool(cfg.training.get("log_state_dependency", True)),
        "state_dep_log_ratio_clip": float(
            cfg.training.get(
                "state_dep_log_ratio_clip",
                cfg.sampler.get("log_ratio_clip", 10.0),
            )
        ),
        "time_sampling": str(cfg.training.get("time_sampling", "uniform")),
        "loss_weighting": loss_weighting,
        "anchor_log_w": anchor_log_w,
        "learn_log_w": learn_log_w,
        "t_floor": float(cfg.training.get("t_floor", 1e-3)),
        "log_anchor_log_w_stats": bool(
            cfg.training.get("log_anchor_log_w_stats", True)
        ),
        "pass_noisy_mask_to_model": bool(
            cfg.get("model", {}).get("use_noisy_input_bias", False)
        ),
        "objective": objective,
        "rb_weight": rb_weight,
        "rb_share_sample": rb_share_sample,
        "prior_strength": prior_strength,
        "score_w_stop_gradient": score_w_stop_gradient,
        "rb_theta_stop_gradient": rb_theta_stop_gradient,
    }


def _build_tfds_discrete_image_task(cfg: DictConfig, *, task_name: str):
    from sticky.tasks.cifar10_discrete import CIFAR10DiscreteTask

    return CIFAR10DiscreteTask(
        task_name=task_name,
        **_tfds_image_dataset_kwargs(cfg),
    )


def _validate_image_blur_cfg(blur_cfg) -> None:
    if blur_cfg is None or not bool(blur_cfg.get("enabled", False)):
        return
    kind = blur_cfg.get("kind", None)
    if str(kind) != "gaussian_2d":
        raise ValueError(
            "For 2D image tasks (CIFAR10), only "
            "forward.blur.kind='gaussian_2d' is supported; got "
            f"kind={kind!r}. Set forward.blur.enabled=false or use gaussian_2d."
        )


def _build_tfds_sjd_task(cfg: DictConfig, *, task_name: str):
    from sticky.tasks.cifar10_sjd import CIFAR10SJDTask

    _validate_image_blur_cfg(cfg.forward.get("blur", None))

    # CIFAR10SJDTask does not accept drop_remainder / shuffle_buffer_size; strip them.
    image_kw = _tfds_image_dataset_kwargs(cfg)
    image_kw.pop("drop_remainder", None)
    image_kw.pop("shuffle_buffer_size", None)

    return CIFAR10SJDTask(
        task_name=task_name,
        **image_kw,
        forward=_build_forward_schedule(cfg),
        **_sjd_dhm_kwargs(cfg),
    )


def _build_sudoku_sjd_task(cfg: DictConfig):
    from sticky.tasks.sudoku_sjd import SudokuSJDTask

    return SudokuSJDTask(
        **_sudoku_board_dataset_kwargs(cfg),
        forward=_build_forward_schedule(cfg),
        **_sjd_dhm_kwargs(cfg),
    )


def _build_text8_sjd_task(cfg: DictConfig):
    from sticky.tasks.text8_sjd import Text8SJDTask

    return Text8SJDTask(
        task_name="text8_sjd",
        train_tokens_path=str(cfg.dataset.get("train_tokens_path")),
        eval_tokens_path=_optional_str(cfg.dataset.get("eval_tokens_path", None)),
        batch_size=int(cfg.dataset.get("batch_size")),
        eval_batch_size=int(cfg.dataset.get("eval_batch_size", cfg.dataset.batch_size)),
        seq_len=int(cfg.dataset.get("seq_len")),
        vocab_size=int(cfg.dataset.get("vocab_size")),
        num_classes=int(cfg.dataset.get("num_classes", -1)),
        drop_remainder=bool(cfg.dataset.get("drop_remainder", True)),
        shuffle=bool(cfg.dataset.get("shuffle", True)),
        mmap=bool(cfg.dataset.get("mmap", True)),
        max_train_examples=int(cfg.dataset.get("max_train_examples", -1)),
        max_eval_examples=int(cfg.dataset.get("max_eval_examples", -1)),
        forward=_build_forward_schedule(cfg),
        **_sjd_dhm_kwargs(cfg),
    )


TASK_BUILDERS: dict[str, Callable[[DictConfig], Any]] = {
    "md4_cifar10": lambda cfg: _build_tfds_discrete_image_task(
        cfg, task_name="md4_cifar10"
    ),
    "mdlm_cifar10": lambda cfg: _build_tfds_discrete_image_task(
        cfg, task_name="mdlm_cifar10"
    ),
    "bitdiff_cifar10": lambda cfg: _build_tfds_discrete_image_task(
        cfg, task_name="bitdiff_cifar10"
    ),
    "ddpm_cifar10": lambda cfg: _build_tfds_discrete_image_task(
        cfg, task_name="ddpm_cifar10"
    ),
    "sjd_cifar10": lambda cfg: _build_tfds_sjd_task(cfg, task_name="sjd_cifar10"),
    "sudoku_sjd": _build_sudoku_sjd_task,
    "text8_sjd": _build_text8_sjd_task,
}


def build_task(cfg: DictConfig):
    name = str(cfg.task.name)
    builder = TASK_BUILDERS.get(name)
    if builder is None:
        raise ValueError(f"Unknown task.name={name}")
    return builder(cfg)
