from __future__ import annotations

from typing import Any, Callable, Dict

from omegaconf import DictConfig


# Init function signature: (model, cfg, rng) -> variables_dict
InitFn = Callable[[Any, DictConfig, Any], dict]

_INIT_REGISTRY: Dict[str, InitFn] = {}


def register_init(name: str) -> Callable[[InitFn], InitFn]:
    def deco(fn: InitFn) -> InitFn:
        if name in _INIT_REGISTRY:
            raise ValueError(f"Init for {name!r} already registered.")
        _INIT_REGISTRY[name] = fn
        return fn

    return deco


def get_init(name: str) -> InitFn:
    if name not in _INIT_REGISTRY:
        raise ValueError(
            f"No init registered for model.name={name!r}. "
            f"Known: {sorted(_INIT_REGISTRY)}"
        )
    return _INIT_REGISTRY[name]
