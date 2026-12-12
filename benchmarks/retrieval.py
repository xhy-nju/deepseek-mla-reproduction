"""Associative-retrieval data and dense MLA teacher for the DSA experiments."""

from collections.abc import Iterator
from typing import NamedTuple

import torch
from torch import Tensor, nn

from mla import MLA, MLAConfig


CONFIG = MLAConfig(dim=128, heads=4, key_dim=16, value_dim=16, kv_rank=48,
                   rope_dim=8, q_rank=48)
K = 8
RECORDS = 64
KEY_DIM = 96
VALUE_DIM = 31
CLASSES = 16


def _vector_tables() -> tuple[Tensor, Tensor, Tensor]:
    rng = torch.Generator().manual_seed(100)
    keys = torch.randn(128, KEY_DIM, generator=rng, dtype=torch.float32)
    values = torch.randn(CLASSES, VALUE_DIM, generator=rng, dtype=torch.float32)
    fresh_keys = torch.randn(128, KEY_DIM, generator=torch.Generator().manual_seed(401),
                             dtype=torch.float32)
    return keys, values, fresh_keys


_KEYS, _VALUES, _FRESH_KEYS = _vector_tables()


class Batch(NamedTuple):
    x: Tensor
    target: Tensor  # Position of the matching record
    answer: Tensor  # Value class at that position


def sample(size: int, rng: torch.Generator, *, fresh: bool = False) -> Batch:
    """Draw independent CPU records and one terminal query per sequence."""
    if type(size) is not int or size <= 0:
        raise ValueError("Batch size must be a positive integer")
    keys = _FRESH_KEYS if fresh else _KEYS
    # Sorting independent random priorities gives an ordered sample without replacement.
    priorities = torch.rand(size, len(keys), generator=rng, dtype=torch.float64)
    ids = priorities.topk(RECORDS, sorted=True).indices
    classes = torch.randint(CLASSES, (size, RECORDS), generator=rng)
    target = torch.randint(RECORDS, (size,), generator=rng)
    rows = torch.arange(size)

    x = torch.zeros(size, RECORDS + 1, CONFIG.dim, dtype=torch.float32)
    x[:, :-1, :KEY_DIM] = keys[ids]
    x[:, :-1, KEY_DIM:-1] = _VALUES[classes]
    x[:, -1, :KEY_DIM] = keys[ids[rows, target]]
    x[:, -1, -1] = 5.0
    return Batch(x, target, classes[rows, target])


def batches(seed: int, size: int, *, fresh: bool = False) -> Iterator[Batch]:
    """Regenerate a fixed split using at most 128 sequences per batch."""
    if type(size) is not int or size <= 0:
        raise ValueError("Split size must be a positive integer")
    rng = torch.Generator().manual_seed(seed)
    for offset in range(0, size, 128):
        yield sample(min(128, size - offset), rng, fresh=fresh)


def swap(batch: Batch) -> tuple[Batch, Tensor]:
    """Swap the evidence value with the first differently valued record in each sequence."""
    x, target, answer = batch
    rows = torch.arange(len(x), device=x.device)
    values = x[:, :-1, KEY_DIM:-1]
    original = values[rows, target]
    different = (values != original[:, None]).any(dim=-1)
    changed = different.any(dim=-1)
    other = different.long().argmax(dim=-1)
    replacement = values[rows, other]
    vocabulary = _VALUES.to(device=x.device, dtype=x.dtype)
    new_class = (replacement[:, None] == vocabulary).all(dim=-1).long().argmax(dim=-1)

    updated = x.clone()
    updated[rows, target, KEY_DIM:-1] = replacement
    updated[rows, other, KEY_DIM:-1] = original
    return Batch(updated, target, torch.where(changed, new_class, answer)), changed


class Reader(nn.Module):
    """Single-layer dense teacher with supervision only at the terminal query."""

    def __init__(self):
        super().__init__()
        self.mla = MLA(CONFIG)
        self.readout = nn.Linear(CONFIG.dim, CLASSES)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        self.mla._validate_input(x)
        qc, qp, latent, kp, _ = self.mla._project_with_latent(x, 0)
        keys, values = self.mla._expand_kv(latent)
        content = torch.einsum("bhd,bshd->bhs", qc[:, -1], keys).unsqueeze(2)
        probs = self.mla._probabilities(content, qp[:, -1:], kp, start=x.size(1) - 1).squeeze(2)
        heads = torch.einsum("bhs,bshv->bhv", probs, values)
        output = self.mla.out(heads.flatten(1))
        return self.readout(output), output, probs
