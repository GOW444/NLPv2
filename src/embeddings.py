"""Optional pretrained embedding helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def load_glove(glove_path: str, vocab, embed_dim: int = 100, seed: int = 42) -> torch.Tensor:
    path = Path(glove_path)
    if not path.exists():
        raise FileNotFoundError(f"GloVe file not found: {glove_path}")

    glove: dict[str, np.ndarray] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip().split()
            if len(parts) != embed_dim + 1:
                continue
            word = parts[0]
            vector = np.asarray(parts[1:], dtype=np.float32)
            glove[word] = vector

    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, 0.1, (len(vocab), embed_dim)).astype(np.float32)
    matrix[0] = 0.0

    hits = 0
    for word, idx in vocab.word2idx.items():
        vector = glove.get(word)
        if vector is not None:
            matrix[idx] = vector
            hits += 1

    print(f"GloVe coverage: {hits}/{len(vocab)} ({100 * hits / max(1, len(vocab)):.1f}%)")
    return torch.tensor(matrix, dtype=torch.float32)


def maybe_load_glove(glove_path: str, vocab, embed_dim: int = 100, seed: int = 42) -> torch.Tensor | None:
    try:
        return load_glove(glove_path, vocab=vocab, embed_dim=embed_dim, seed=seed)
    except FileNotFoundError:
        print(f"Skipping GloVe initialization because {glove_path} does not exist.")
        return None
