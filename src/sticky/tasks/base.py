from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

import jax
import jax.numpy as jnp

from sticky.rng import PRNGKey

Array = jnp.ndarray
Batch = Mapping[str, Array]
Metrics = Dict[str, Array]


@dataclass(frozen=True)
class TaskSpec:
    name: str
    task_type: str  # "image" or "text"
    data_shape: tuple[int, ...]  # e.g. (32,32,3)
    vocab_size: int  # e.g. 256 for uint8 pixels
    num_classes: int  # -1 for unconditional


class Task:
    spec: TaskSpec

    def make_dataloaders(
        self, *, seed: int
    ) -> Tuple[Iterable[Batch], Optional[Iterable[Batch]]]:
        raise NotImplementedError

    def loss_fn(
        self,
        *,
        rng: PRNGKey,
        model: Any,
        params: Any,
        batch: Batch,
        train: bool,
    ) -> Tuple[Array, Metrics]:
        raise NotImplementedError

    def decode(self, x: Array) -> Array:
        return x

    def format_samples_for_logging(self, x: Array) -> list[str] | None:
        return None

    def train_num_examples(self) -> int | None:
        return None
