from __future__ import annotations

from typing import Iterator, Mapping, Optional

import numpy as np

TEXT8_CHARS = "abcdefghijklmnopqrstuvwxyz "
TEXT8_VOCAB_SIZE = len(TEXT8_CHARS)  # 27

CHAR_TO_ID: dict[str, int] = {c: i for i, c in enumerate(TEXT8_CHARS)}
ID_TO_CHAR: dict[int, str] = {i: c for i, c in enumerate(TEXT8_CHARS)}


def encode_text8(text: str) -> np.ndarray:
    return np.fromiter(
        (CHAR_TO_ID[c] for c in text if c in CHAR_TO_ID),
        dtype=np.int32,
        count=-1,
    )


def decode_ids(ids) -> str:
    arr = np.asarray(ids).reshape(-1)
    return "".join(ID_TO_CHAR[int(i)] for i in arr if int(i) in ID_TO_CHAR)


def _load_tokens(path: str, *, seq_len: int, mmap: bool) -> np.ndarray:
    tokens = np.load(path, mmap_mode="r" if mmap else None)
    if tokens.ndim != 2 or int(tokens.shape[1]) != int(seq_len):
        raise ValueError(
            f"Expected token array of shape [num_sequences, {seq_len}] at "
            f"{path!r}; got shape {tuple(tokens.shape)}."
        )
    return tokens


def make_text8_iterator(
    *,
    split: str,
    batch_size: int,
    seq_len: int,
    train_tokens_path: str,
    eval_tokens_path: Optional[str] = None,
    seed: int = 0,
    shuffle: bool = True,
    repeat: bool = False,
    drop_remainder: bool = True,
    mmap: bool = True,
    max_examples: int = -1,
) -> Optional[Iterator[Mapping[str, object]]]:
    if split == "train":
        path = train_tokens_path
    elif split == "eval":
        if eval_tokens_path in (None, "", "null", "None"):
            return None
        path = str(eval_tokens_path)
    else:
        raise ValueError(f"Unknown split {split!r}; expected 'train' or 'eval'.")

    tokens = _load_tokens(path, seq_len=int(seq_len), mmap=bool(mmap))
    num_examples = int(tokens.shape[0])
    if int(max_examples) >= 0:
        num_examples = min(num_examples, int(max_examples))
    if num_examples < 1:
        raise ValueError(f"No sequences available in {path!r}.")

    batch_size = int(batch_size)
    rng = np.random.default_rng(int(seed))

    def _iterator() -> Iterator[Mapping[str, object]]:
        while True:
            order = (
                rng.permutation(num_examples) if shuffle else np.arange(num_examples)
            )
            for start in range(0, num_examples, batch_size):
                idx = order[start : start + batch_size]
                if drop_remainder and idx.shape[0] < batch_size:
                    break
                batch = np.ascontiguousarray(tokens[idx])
                yield {"image": batch.astype(np.int32, copy=False)}
            if not repeat:
                return

    return _iterator()
