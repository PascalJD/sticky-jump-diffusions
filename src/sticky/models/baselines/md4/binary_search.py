# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

# Adapted from google-research/t5x (t5x/binary_search.py).

from typing import Callable, Sequence

import jax
from jax import lax
from jax import numpy as jnp


def int32_bsearch(
    batch_shape: Sequence[int],
    predicate: Callable[[jnp.ndarray], jnp.ndarray],
) -> int:
    current_bits = jnp.zeros(batch_shape, dtype=jnp.int32)

    # bit 31 is special, because it compares in the opposite order of all other
    # bits. we use uint32 due to numpy promotion/casting rules.
    midpoint = current_bits
    predicate_satisfied = predicate(midpoint)
    current_bits = current_bits | jnp.where(
        predicate_satisfied, jnp.uint32(1 << 31), jnp.uint32(0)
    )
    del midpoint, predicate_satisfied

    def loop_body(i, current_bits):
        bit_index = 30 - i
        bit = jnp.int32(1 << bit_index)
        midpoint = current_bits | bit
        predicate_satisfied = predicate(midpoint)
        current_bits = current_bits | jnp.where(predicate_satisfied, jnp.int32(0), bit)
        return current_bits

    return lax.fori_loop(0, 31, loop_body, current_bits)


def _monotonic_int32_to_float32_bit_pattern(x: int) -> int:
    non_sign_bits = jnp.int32((1 << 31) - 1)
    # Flip non-sign bits for negatives so int32 order matches float32 total order.
    x = x ^ jnp.where(x < 0, non_sign_bits, jnp.int32(0))
    return x


def _monotonic_int32_to_float32(x: int) -> jax.Array:
    x = _monotonic_int32_to_float32_bit_pattern(x)
    return lax.bitcast_convert_type(x, jnp.float32)


def float32_bsearch(batch_shape, predicate):
    exponent_bits = jnp.int32((1 << 31) - (1 << (31 - 8)))

    def int32_predicate(x):
        x = _monotonic_int32_to_float32_bit_pattern(x)
        is_finite = (x & exponent_bits) != exponent_bits

        # Non-finite values sit at the int32 extremes; x>=0 makes negatives False and positives True.
        predicate_on_nonfinite = x >= 0
        x_float32 = lax.bitcast_convert_type(x, jnp.float32)
        return jnp.where(is_finite, predicate(x_float32), predicate_on_nonfinite)

    # Core search runs on int32 bit patterns; float32 knowledge lives in _monotonic_int32_to_float32.
    result = int32_bsearch(batch_shape, int32_predicate)
    return _monotonic_int32_to_float32(result)


def topk_mask(x: jnp.ndarray, k: int, replace_val: jnp.ndarray) -> jnp.ndarray:
    batch_shape = tuple(list(x.shape)[:-1])  # [batch...]

    x_for_loop = x
    reduce_axis = x.ndim - 1
    if x.ndim > 1:
        # Move reduce_axis off the last (lane) dimension so repeated reductions are cheap.
        x_for_loop = jnp.swapaxes(x_for_loop, -1, -2)
        reduce_axis = x.ndim - 2

    # x: [batch..., vocab_size, batch]
    def predicate(threshold):
        # threshold: [batch...]
        # Negation flips the search: result is the smallest float32 with False predicate.
        threshold = -threshold

        threshold = lax.expand_dims(threshold, (reduce_axis,))
        # threshold: [batch..., 1, last_batch]

        # count_ge: [batch...]
        count_gt = jnp.sum(x_for_loop > threshold, axis=reduce_axis)

        return count_gt >= k

    # cutoff: [batch...]
    cutoff = float32_bsearch(batch_shape, predicate)
    cutoff = -cutoff
    # cutoff: [batch..., 1]
    cutoff = lax.expand_dims(cutoff, (cutoff.ndim,))
    return jnp.where(x >= cutoff, x, jnp.full_like(x, replace_val))


def topp_mask(logits: jnp.ndarray, p: float, replace_val: jnp.ndarray) -> jnp.ndarray:
    batch_shape = tuple(list(logits.shape)[:-1])  # [batch...]

    probs = jax.nn.softmax(logits, axis=-1)

    probs_for_reduction = probs
    reduce_axis = probs_for_reduction.ndim - 1
    if probs_for_reduction.ndim > 1:
        # Move reduce_axis off the last (lane) dimension so repeated reductions are cheap.
        probs_for_reduction = jnp.swapaxes(probs_for_reduction, -1, -2)
        reduce_axis = probs_for_reduction.ndim - 2

    # Want the largest threshold with probability mass >= p; predicate is negated (mass < p).

    # probs_for_reduction: [batch..., vocab_size, batch]
    def predicate(threshold):
        # threshold: [batch...]
        threshold = lax.expand_dims(threshold, (reduce_axis,))
        # threshold: [batch..., 1, last_batch]

        # count_ge: [batch...]
        probability_mass = jnp.sum(
            jnp.where(probs_for_reduction >= threshold, probs_for_reduction, 0.0),
            axis=reduce_axis,
        )

        return probability_mass < p

    # threshold: [batch...]
    threshold = float32_bsearch(batch_shape, predicate)
    # threshold: [batch..., 1]
    threshold = lax.expand_dims(threshold, (threshold.ndim,))
    return jnp.where(probs >= threshold, logits, jnp.full_like(logits, replace_val))
