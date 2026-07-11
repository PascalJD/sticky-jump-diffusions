from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from sticky.core.paths import resolve_against_original_cwd


def load_test_vocab(path: str) -> set[str]:
    resolved = resolve_against_original_cwd(path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Text8 valid-word vocabulary not found: {resolved}. "
            "Build it with tools/prepare_text8.py (writes test_vocab_len5.json)."
        )
    words = json.loads(Path(resolved).read_text(encoding="utf-8"))
    return {str(w) for w in words}


def load_char_map(path: str) -> dict[int, str]:
    resolved = resolve_against_original_cwd(path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Text8 char map not found: {resolved}. "
            "Build it with tools/prepare_text8.py (writes char_map.json)."
        )
    char_to_id = json.loads(Path(resolved).read_text(encoding="utf-8"))
    return {int(i): str(c) for c, i in char_to_id.items()}


def decode_with_map(ids: Sequence[int], id_to_char: Mapping[int, str]) -> str:
    arr = np.asarray(ids).reshape(-1)
    return "".join(id_to_char[int(i)] for i in arr if int(i) in id_to_char)


def word_dictionary_match(text: str, vocab: set[str]) -> float:
    tokens = text.split()
    counter = len(tokens)
    if counter == 0:
        return 0.0
    gen_words = set(tokens)
    matched = len(gen_words & vocab)
    return matched / counter


def score_samples(
    samples: np.ndarray,
    *,
    id_to_char: Mapping[int, str],
    vocab: set[str],
) -> float:
    samples = np.asarray(samples)
    if samples.ndim == 1:
        samples = samples[None, :]
    if samples.shape[0] == 0:
        return 0.0
    scores = [
        word_dictionary_match(decode_with_map(row, id_to_char), vocab)
        for row in samples
    ]
    return float(np.mean(scores))


def build_threshold_vocabs(
    base_vocab: set[str], thresholds: Iterable[int]
) -> dict[int, set[str]]:
    return {int(t): {w for w in base_vocab if len(w) >= int(t)} for t in thresholds}


def valid_word_frontier_report(
    samples_by_nfe_temp: Mapping[tuple[int, float], np.ndarray],
    *,
    id_to_char: Mapping[int, str],
    vocab: set[str],
    key_prefix: str = "eval/valid_word",
) -> dict[str, float]:
    report: dict[str, float] = {}
    per_nfe: dict[int, list[float]] = {}
    for (nfe, temp), samples in sorted(samples_by_nfe_temp.items()):
        mean_score = score_samples(samples, id_to_char=id_to_char, vocab=vocab)
        report[f"{key_prefix}@nfe{int(nfe)}_temp{float(temp):g}"] = mean_score
        per_nfe.setdefault(int(nfe), []).append(mean_score)
    for nfe, scores in sorted(per_nfe.items()):
        report[f"{key_prefix}_max@nfe{int(nfe)}"] = float(max(scores))
    return report


def list_grid(cfg, key: str, default: Sequence) -> list:
    getter = getattr(cfg, "get", None)
    values = getter(key, None) if callable(getter) else None
    if values is None:
        return list(default)
    return list(values)
