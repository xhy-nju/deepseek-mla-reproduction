from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn

from .cache import MLACache


@dataclass(frozen=True)
class MLAConfig:
    dim: int = 256
    heads: int = 8
    key_dim: int = 32
    value_dim: int = 32
    kv_rank: int = 64
    rope_dim: int = 16
    q_rank: int = 64
    eps: float = 1e-6

    def __post_init__(self):
        dimensions = (self.dim, self.heads, self.key_dim, self.value_dim,
                      self.kv_rank, self.rope_dim, self.q_rank)
        if any(type(n) is not int or n <= 0 for n in dimensions):
            raise ValueError("All model dimensions must be positive integers")
        if self.rope_dim % 2:
            raise ValueError("rope_dim must be even for pairwise rotation")
        if not math.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("eps must be finite and positive")


def _rope_angles(x: Tensor, start: int, width: int) -> Tensor:
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    positions = torch.arange(start, start + x.size(1), device=x.device, dtype=dtype)
    indices = torch.arange(0, width, 2, device=x.device, dtype=dtype)
    return torch.outer(positions, 10000.0 ** (-indices / width))


def _rotate(x: Tensor, angles: Tensor, *, interleaved: bool = True) -> Tensor:
    """Apply RoPE to adjacent coordinates (MLA) or to pairs from two halves (DSA indexer)."""
    if interleaved:
        real, imag = x.unflatten(-1, (-1, 2)).unbind(-1)
    else:
        real, imag = x.chunk(2, dim=-1)
    # The position key is shared; the query has an additional head dimension.
    if x.ndim == 4:
        angles = angles.unsqueeze(1)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    rotated = (real * cos - imag * sin, real * sin + imag * cos)
    return torch.stack(rotated, -1).flatten(-2) if interleaved else torch.cat(rotated, -1)


def _shared_key_scores(q: Tensor, k: Tensor) -> Tensor:
    """[B,T,H,D] x [B,S,D] -> [B,H,T,S], with one shared key per token."""
    scores = torch.bmm(q.flatten(1, 2), k.transpose(1, 2))
    return scores.unflatten(1, q.shape[1:3]).transpose(1, 2)


class MLA(nn.Module):
    def __init__(self, config: MLAConfig = MLAConfig()):
        super().__init__()
        self.config = config
        c = config
        self.q_down = nn.Linear(c.dim, c.q_rank, bias=False)
        self.q_norm = nn.RMSNorm(c.q_rank, eps=c.eps)
        self.q_up = nn.Linear(c.q_rank, c.heads * (c.key_dim + c.rope_dim), bias=False)
        self.kv_down = nn.Linear(c.dim, c.kv_rank + c.rope_dim, bias=False)
        self.kv_norm = nn.RMSNorm(c.kv_rank, eps=c.eps)
        self.kv_up = nn.Linear(c.kv_rank, c.heads * (c.key_dim + c.value_dim), bias=False)
        self.out = nn.Linear(c.heads * c.value_dim, c.dim, bias=False)
        self.scale = (c.key_dim + c.rope_dim) ** -0.5

    def _validate_input(self, x: Tensor):
        if x.ndim != 3 or x.size(-1) != self.config.dim or min(x.shape[:2]) == 0:
            raise ValueError("Expected non-empty input of shape [batch, tokens, dim]")
        if x.dtype != self.q_down.weight.dtype or x.device != self.q_down.weight.device:
            raise ValueError("Input dtype and device must match the layer weights")

    def _project_with_latent(self, x: Tensor, start: int):
        c = self.config
        z = self.q_norm(self.q_down(x))
        q = self.q_up(z).unflatten(-1, (c.heads, -1))
        q_content, q_pos = q.split((c.key_dim, c.rope_dim), dim=-1)
        latent, k_pos = self.kv_down(x).split((c.kv_rank, c.rope_dim), dim=-1)

        angles = _rope_angles(x, start, c.rope_dim)
        return q_content, _rotate(q_pos, angles), self.kv_norm(latent), _rotate(k_pos, angles), z

    def _project(self, x: Tensor, start: int):
        return self._project_with_latent(x, start)[:4]

    def _expand_kv(self, latent: Tensor):
        c = self.config
        kv = self.kv_up(latent).unflatten(-1, (c.heads, -1))
        return kv.split((c.key_dim, c.value_dim), dim=-1)

    def _probabilities(self, content_scores: Tensor, q_pos: Tensor, k_pos: Tensor, start: int):
        scores = (content_scores + _shared_key_scores(q_pos, k_pos)) * self.scale
        if q_pos.size(1) > 1:
            # For row i of a new chunk, columns up to start+i are visible.
            future = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device)
            scores = scores.masked_fill(future.triu(diagonal=start + 1), -torch.inf)
        return scores.softmax(dim=-1)

    def _explicit_attention(self, q_content, q_pos, keys, values, k_pos, start):
        scores = torch.einsum("bthd,bshd->bhts", q_content, keys)
        probs = self._probabilities(scores, q_pos, k_pos, start)
        heads = torch.einsum("bhts,bshv->bthv", probs, values)
        return self.out(heads.flatten(2))

    def _latent_attention(self, q_content, q_pos, latent, k_pos, start):
        c = self.config
        weights = self.kv_up.weight.unflatten(0, (c.heads, c.key_dim + c.value_dim))
        up_key, up_value = weights.split((c.key_dim, c.value_dim), dim=1)

        # qᵀ(U_K c_j) = (U_Kᵀ q)ᵀ c_j. Each head reads the same latent history.
        q_latent = torch.einsum("bthd,hdr->bthr", q_content, up_key)
        scores = _shared_key_scores(q_latent, latent)
        probs = self._probabilities(scores, q_pos, k_pos, start)

        # Sum in latent space before projecting to each head's value space.
        # Keep [head, query] adjacent when flattening the attention matrix.
        # Transpose only the smaller pooled result back to [B,T,H,R].
        pooled = torch.bmm(probs.flatten(1, 2), latent)
        pooled = pooled.unflatten(1, probs.shape[1:3]).transpose(1, 2)
        heads = torch.einsum("bthr,hvr->bthv", pooled, up_value)
        return self.out(heads.flatten(2))

    def forward_full(self, x: Tensor) -> Tensor:
        """Explicit causal reference on a complete sequence starting at position zero."""
        self._validate_input(x)
        q_content, q_pos, latent, k_pos = self._project(x, 0)
        keys, values = self._expand_kv(latent)
        return self._explicit_attention(q_content, q_pos, keys, values, k_pos, 0)

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_full(x)

    def allocate_cache(self, mode: str, batch_size: int, capacity: int,
                       dtype: torch.dtype | None = None,
                       device: torch.device | str | None = None) -> MLACache:
        weight = self.q_down.weight
        return MLACache(self.config, mode, batch_size, capacity,
                        weight.dtype if dtype is None else dtype,
                        weight.device if device is None else device)

    @torch.inference_mode()
    def forward_chunk(self, x: Tensor, cache: MLACache) -> Tensor:
        """Append a chunk and attend causally over the prefix and the new tokens."""
        self._validate_input(x)
        if cache.mode not in ("explicit", "latent"):
            raise ValueError("MLA requires an explicit or latent cache")
        cache.validate_append(x, self.config)
        start, end = cache.length, cache.length + x.size(1)
        q_content, q_pos, latent, new_pos = self._project(x, start)
        buffers = cache.buffers
        buffers["position"][:, start:end].copy_(new_pos)
        k_pos = buffers["position"][:, :end]
        if cache.mode == "explicit":
            keys, values = self._expand_kv(latent)
            buffers["keys"][:, start:end].copy_(keys)
            buffers["values"][:, start:end].copy_(values)
            output = self._explicit_attention(q_content, q_pos, buffers["keys"][:, :end],
                                              buffers["values"][:, :end], k_pos, start)
        else:
            buffers["latent"][:, start:end].copy_(latent)
            output = self._latent_attention(q_content, q_pos, buffers["latent"][:, :end],
                                            k_pos, start)
        cache.length = end
        return output
