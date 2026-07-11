# Loss normalization shared by the discrete baselines; mirrors
# google-deepmind/md4 utils.loss2bpt (Apache-2.0).
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def scale_bpd_components(stats, data_shape):
    num_tokens = float(np.prod(np.asarray(data_shape)))
    return jax.tree_util.tree_map(lambda x: x / num_tokens / jnp.log(2.0), stats)
