from typing import NamedTuple

import torch
from torch import Tensor, nn

from .layer import MLAConfig, _rope_angles, _rotate


class Selection(NamedTuple):
    indices: Tensor
    valid: Tensor


@torch.no_grad()
def causal_topk(scores: Tensor, k: int, start: int = 0) -> Selection:
    """Select visible positions, breaking score ties by earlier absolute position.

    Return positions in chronological order. Padded slots contain zero and are invalid.
    """
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if scores.ndim != 3 or min(scores.shape) == 0 or not scores.is_floating_point():
        raise ValueError("Expected floating-point scores of shape [batch, queries, history]")
    batch, queries, history = scores.shape
    if type(start) is not int or start < 0 or start + queries > history:
        raise ValueError("Query positions must lie within the supplied history")
    width = min(k, history)
    positions = torch.arange(history, device=scores.device)
    query_positions = torch.arange(start, start + queries, device=scores.device)
    visible = positions <= query_positions.unsqueeze(-1)
    if width == history:
        valid = visible.expand(batch, -1, -1)
        return Selection(positions.expand_as(valid).masked_fill(~valid, 0), valid)

    # Resolve only the top-k boundary. No full score sort or score perturbation.
    masked = scores.masked_fill(~visible, -torch.inf)
    threshold = masked.topk(width, sorted=False).values.amin(dim=-1, keepdim=True)
    above = masked > threshold
    tied = (scores == threshold) & visible
    remaining = width - above.sum(dim=-1, keepdim=True)
    chosen = above | (tied & (tied.cumsum(dim=-1, dtype=torch.int32) <= remaining))

    # The smallest positions place selected tokens first and all placeholders last.
    ordered = torch.where(chosen, positions, history).topk(width, largest=False).values
    valid = ordered < history
    return Selection(ordered.masked_fill(~valid, 0), valid)


class LightningIndexer(nn.Module):
    """DeepSeek-V3.2 index projections and signed, multi-head ReLU scores."""

    def __init__(self, config: MLAConfig, heads: int = 4, head_dim: int = 32):
        super().__init__()
        if any(type(n) is not int or n <= 0 for n in (heads, head_dim)):
            raise ValueError("Indexer heads and head_dim must be positive integers")
        if config.rope_dim > head_dim:
            raise ValueError("rope_dim must fit within the index head")
        self.heads = heads
        self.head_dim = head_dim
        self.rope_dim = config.rope_dim
        self.wq = nn.Linear(config.q_rank, heads * head_dim, bias=False)
        self.wk = nn.Linear(config.dim, head_dim, bias=False)
        self.norm = nn.LayerNorm(head_dim, eps=config.eps)
        self.wg = nn.Linear(config.dim, heads, bias=False)
        self.scale = (heads * head_dim) ** -0.5

    def project(self, x: Tensor, z: Tensor, start: int = 0) -> tuple[Tensor, Tensor, Tensor]:
        """Project a new block; z is the normalized, shared MLA query latent."""
        if type(start) is not int or start < 0:
            raise ValueError("start must be a non-negative integer")
        if x.ndim != 3 or z.ndim != 3 or x.shape[:2] != z.shape[:2]:
            raise ValueError("x and z must share their batch and token dimensions")
        q = self.wq(z).unflatten(-1, (self.heads, self.head_dim))
        key = self.norm(self.wk(x))
        p = self.rope_dim
        angles = _rope_angles(x, start, p)
        q = torch.cat((_rotate(q[..., :p], angles, interleaved=False), q[..., p:]), dim=-1)
        key = torch.cat((_rotate(key[..., :p], angles, interleaved=False), key[..., p:]), dim=-1)
        return q, key, self.wg(x)

    def score(self, q: Tensor, key: Tensor, weights: Tensor) -> Tensor:
        """Return raw [B,Q,S] index scores before any causal mask or selection."""
        dots = torch.bmm(q.flatten(1, 2), key.transpose(1, 2)).unflatten(1, q.shape[1:3])
        return torch.einsum("bqhs,bqh->bqs", dots.relu(), weights) * self.scale
