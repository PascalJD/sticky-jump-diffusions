from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Callable, Optional

import jax.numpy as jnp

Array = jnp.ndarray


@dataclass(frozen=True)
class ForwardSchedule:
    beta: Callable[[Array], Array]
    hazard: Any  # HazardSchedule protocol (typed as Any for now)
    jump: Any  # JumpDistribution protocol (typed as Any for now)
    T: float = 1.0

    @property
    def blur_kernel(self) -> Optional[Any]:
        return getattr(self.jump, "blur_kernel", None)

    @property
    def blur_space(self) -> str:
        # "embedding" (mu = W E(X0)) or "value" (mu = E(B v)); "embedding" when absent.
        return str(getattr(self.jump, "blur_space", "embedding"))

    def with_blur(
        self, blur_kernel: Any, blur_space: str = "embedding"
    ) -> "ForwardSchedule":
        new_jump = dataclasses.replace(
            self.jump, blur_kernel=blur_kernel, blur_space=str(blur_space)
        )
        return dataclasses.replace(self, jump=new_jump)
