#!/usr/bin/env python3
"""Generate the frozen sin8 CIFAR anchor table (data/anchors/cifar_sin8.npz).
Usage: python tools/gen_cifar_sin8.py [--out PATH]"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

NUM_FREQS = 4
PERIOD = 255.0
VOCAB = 256


def sin8_table() -> np.ndarray:
    v = np.arange(VOCAB, dtype=np.float64)
    freqs = np.arange(1, NUM_FREQS + 1, dtype=np.float64)
    ang = (2.0 * np.pi / PERIOD) * (v[:, None] * freqs[None, :])  # (256, 4)
    sc = np.stack([np.sin(ang), np.cos(ang)], axis=-1)  # (256, 4, 2)
    return sc.reshape(VOCAB, 2 * NUM_FREQS).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=str,
        default="data/anchors/cifar_sin8.npz",
        help="Output .npz path.",
    )
    args = parser.parse_args()

    table = sin8_table()
    norms = np.linalg.norm(table, axis=-1)
    assert table.shape == (VOCAB, 2 * NUM_FREQS)
    assert np.allclose(norms, np.sqrt(NUM_FREQS), atol=1e-5), norms

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, wte=table)
    print(f"Saved {out}: shape={table.shape}, row norm={norms.mean():.6f}")


if __name__ == "__main__":
    main()
