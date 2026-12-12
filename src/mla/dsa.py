"""Single-layer DeepSeek Sparse Attention with per-query candidate gathering."""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from .cache import MLACache
from .indexer import LightningIndexer, Selection, causal_topk
from .layer import MLA


class Attention(NamedTuple):
    output: Tensor
    selection: Selection
    logits: Tensor
    probs: Tensor
    scores: Tensor | None


def gather_candidates(c: Tensor, kp: Tensor, indices: Tensor) -> tuple[Tensor, Tensor]:
    """Read the same candidate vectors for every head, shaped [B,Q,K,R/P]."""
    batch = torch.arange(c.size(0), device=c.device)[:, None, None]
    return c[batch, indices], kp[batch, indices]


def attention_from_candidates(mla: MLA, qc: Tensor, qp: Tensor, c: Tensor, kp: Tensor,
                              valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Compute main attention over gathered vectors, with B,Q as batch dimensions."""
    cfg = mla.config
    weight = mla.kv_up.weight.unflatten(0, (cfg.heads, -1))
    up_key, up_value = weight.split((cfg.key_dim, cfg.value_dim), dim=1)
    q_latent = torch.einsum("bqhd,hdr->bqhr", qc, up_key)
    content = q_latent @ c.transpose(-1, -2)
    position = qp @ kp.transpose(-1, -2)
    logits = ((content + position) * mla.scale).transpose(1, 2)
    logits = logits.masked_fill(~valid[:, None], -torch.inf)
    probs = logits.softmax(dim=-1)
    pooled = probs.transpose(1, 2) @ c
    heads = torch.einsum("bqhr,hvr->bqhv", pooled, up_value)
    return mla.out(heads.flatten(2)), logits, probs


def selected_attention(mla: MLA, qc: Tensor, qp: Tensor, c: Tensor, kp: Tensor,
                       selection: Selection) -> tuple[Tensor, Tensor, Tensor]:
    values, positions = gather_candidates(c, kp, selection.indices)
    return attention_from_candidates(mla, qc, qp, values, positions, selection.valid)


def _validate_selection(selection: Selection, x: Tensor, k: int) -> None:
    indices, valid = selection
    if (indices.ndim != 3 or indices.shape[:2] != x.shape[:2] or indices.shape != valid.shape
            or not 0 < indices.size(-1) <= min(k, x.size(1))):
        raise ValueError("Candidate indices and valid mask must have shape [B,Q,K] within budget")
    if (indices.dtype != torch.long or valid.dtype != torch.bool
            or indices.device != x.device or valid.device != x.device):
        raise ValueError("Expected long indices and boolean valid mask on the input device")
    limits = torch.arange(x.size(1), device=x.device)[None, :, None]
    if (indices < 0).any() or (indices >= x.size(1)).any() or (valid & (indices > limits)).any():
        raise ValueError("Candidate indices must be in bounds and valid positions must be causal")
    if not valid.any(dim=-1).all():
        raise ValueError("Each query must select at least one visible position")
    ordered = indices.masked_fill(~valid, x.size(1)).sort(dim=-1).values
    if ((ordered[..., 1:] == ordered[..., :-1]) & (ordered[..., 1:] < x.size(1))).any():
        raise ValueError("Valid positions within a query must be distinct")


class DSA(nn.Module):
    def __init__(self, mla: MLA, indexer: LightningIndexer, k: int):
        super().__init__()
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        if (indexer.wq.in_features != mla.config.q_rank or indexer.wk.in_features != mla.config.dim
                or indexer.rope_dim != mla.config.rope_dim):
            raise ValueError("Indexer and MLA input, query latent and position dimensions must agree")
        self.mla = mla
        self.indexer = indexer
        self.k = k

    def _attend(self, qc, qp, c, kp, index_inputs, start, selection, details):
        outputs, choices, logits, probabilities, raw_scores = [], [], [], [], []
        for offset in range(0, qc.size(1), 128):
            block = slice(offset, min(offset + 128, qc.size(1)))
            scores = None
            if selection is None:
                iq, ik, gates = index_inputs
                # Diagnostics retain all raw columns. Ordinary execution skips future blocks.
                history = ik if details else ik[:, :start + block.stop]
                scores = self.indexer.score(iq[:, block], history, gates[:, block])
                chosen = causal_topk(scores, self.k, start + offset)
            else:
                chosen = Selection(selection.indices[:, block], selection.valid[:, block])
            y, scores_main, probs = selected_attention(self.mla, qc[:, block], qp[:, block], c, kp, chosen)
            outputs.append(y)
            if details:
                choices.append(chosen)
                logits.append(scores_main)
                probabilities.append(probs)
                if scores is not None:
                    raw_scores.append(scores)
        # Avoid an extra output allocation in the single-token decode path.
        if not details:
            return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
        candidates = Selection(torch.cat([s.indices for s in choices], dim=1),
                               torch.cat([s.valid for s in choices], dim=1))
        return Attention(torch.cat(outputs, dim=1), candidates, torch.cat(logits, dim=2),
                         torch.cat(probabilities, dim=2), torch.cat(raw_scores, dim=1) if raw_scores else None)

    def forward_full(self, x: Tensor, selection: Selection | None = None, *, details: bool = False):
        """Differentiable full sequence, optionally evaluated on a supplied causal selection."""
        self.mla._validate_input(x)
        qc, qp, c, kp, z = self.mla._project_with_latent(x, 0)
        index_inputs = None
        if selection is None:
            index_inputs = self.indexer.project(x.detach(), z.detach())
        else:
            _validate_selection(selection, x, self.k)
        return self._attend(qc, qp, c, kp, index_inputs, 0, selection, details)

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_full(x)

    def allocate_cache(self, batch_size: int, capacity: int, dtype: torch.dtype | None = None,
                       device: torch.device | str | None = None) -> MLACache:
        weight = self.mla.q_down.weight
        return MLACache(self.mla.config, "dsa", batch_size, capacity,
                        weight.dtype if dtype is None else dtype,
                        weight.device if device is None else device, index_dim=self.indexer.head_dim)

    @torch.inference_mode()
    def forward_chunk(self, x: Tensor, cache: MLACache, *, details: bool = False):
        """Append to the latent, position and index buffers using one committed length."""
        self.mla._validate_input(x)
        if cache.mode != "dsa" or cache.buffers["index"].size(-1) != self.indexer.head_dim:
            raise ValueError("DSA requires a cache with a matching index key dimension")
        cache.validate_append(x, self.mla.config)
        start, end = cache.length, cache.length + x.size(1)
        qc, qp, c, kp, z = self.mla._project_with_latent(x, start)
        iq, ik, gates = self.indexer.project(x, z, start)
        buffers = cache.buffers
        for name, chunk in (("latent", c), ("position", kp), ("index", ik)):
            buffers[name][:, start:end].copy_(chunk)
        index_inputs = iq, buffers["index"][:, :end], gates
        result = self._attend(qc, qp, buffers["latent"][:, :end], buffers["position"][:, :end],
                              index_inputs, start, None, details)
        cache.length = end
        return result
