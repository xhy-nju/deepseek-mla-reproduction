"""Scalar checks of both position conventions, the Lightning score and causal selection."""

import math

import pytest
import torch

from mla import MLA, MLAConfig
from mla.indexer import LightningIndexer, causal_topk


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def linear(layer, x):
    return [dot(row, x) for row in layer.weight.tolist()]


def rotate4(vector, position, pairs):
    """The two frequencies for rotary width four are 1 and 1/100."""
    rotated = vector.copy()
    for (left, right), frequency in zip(pairs, (1.0, 0.01), strict=True):
        a, b = vector[left], vector[right]
        angle = position * frequency
        rotated[left] = a * math.cos(angle) - b * math.sin(angle)
        rotated[right] = a * math.sin(angle) + b * math.cos(angle)
    return rotated


def assert_vector(actual, expected):
    torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.float64),
                               rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("start", [0, 15])
@torch.no_grad()
def test_fp64_project_and_score(start):
    cfg = MLAConfig(dim=3, heads=1, key_dim=2, value_dim=2, kv_rank=3, q_rank=3, rope_dim=4)
    mla = MLA(cfg).double()
    index = LightningIndexer(cfg, heads=2, head_dim=5).double()
    # Assign fixed, non-symmetric projection matrices and non-unit gains.
    for number, layer in enumerate((mla.q_down, mla.q_up, mla.kv_down, index.wq, index.wk, index.wg), 1):
        entries = [math.sin((i + 1) * (number + 0.25)) for i in range(layer.weight.numel())]
        layer.weight.copy_(torch.tensor(entries, dtype=torch.float64).reshape_as(layer.weight))
    mla.q_norm.weight.copy_(torch.tensor([0.5, 1.5, 0.75]))
    index.norm.weight.copy_(torch.tensor([1.5, 0.75, 0.5, 2.0, 1.25]))
    index.norm.bias.copy_(torch.tensor([-0.25, 0.75, 0.25, -0.5, 1.0]))

    tokens = [[1.0, -0.25, 2.0], [-1.5, 1.0, 0.5], [0.25, 2.0, -0.5]]
    x = torch.tensor([tokens], dtype=torch.float64)
    _, q_pos, _, k_pos, z = mla._project_with_latent(x, start)
    queries, keys, gates = index.project(x, z, start)
    adjacent, split_half = ((0, 1), (2, 3)), ((0, 2), (1, 3))
    scalar_q, scalar_k, scalar_g = [], [], []
    for t, token in enumerate(tokens):
        pos = start + t
        down = linear(mla.q_down, token)
        rms = math.sqrt(dot(down, down) / len(down) + cfg.eps)
        z_ref = [v * gain / rms for v, gain in zip(down, mla.q_norm.weight.tolist(), strict=True)]
        assert_vector(z[0, t], z_ref)
        main_q = linear(mla.q_up, z_ref)[cfg.key_dim:]
        main_k = linear(mla.kv_down, token)[cfg.kv_rank:]
        assert_vector(q_pos[0, t, 0], rotate4(main_q, pos, adjacent))
        assert_vector(k_pos[0, t], rotate4(main_k, pos, adjacent))

        q_flat = linear(index.wq, z_ref)
        q_heads = [rotate4(q_flat[i:i + 5], pos, split_half) for i in (0, 5)]
        k_flat = linear(index.wk, token)
        centered = [v - sum(k_flat) / len(k_flat) for v in k_flat]
        stdev = math.sqrt(dot(centered, centered) / len(k_flat) + index.norm.eps)
        affine = [v / stdev * w + b for v, w, b in zip(
            centered, index.norm.weight.tolist(), index.norm.bias.tolist(), strict=True)]
        k_ref = rotate4(affine, pos, split_half)
        g_ref = linear(index.wg, token)
        assert_vector(queries[0, t], q_heads)
        assert_vector(keys[0, t], k_ref)
        assert_vector(gates[0, t], g_ref)
        scalar_q.append(q_heads)
        scalar_k.append(k_ref)
        scalar_g.append(g_ref)

    scores = index.score(queries, keys, gates)
    expected = [[sum(g * max(0.0, dot(q, k)) for q, g in zip(q_heads, weights, strict=True))
                 / math.sqrt(2 * 5) for k in scalar_k]
                for q_heads, weights in zip(scalar_q, scalar_g, strict=True)]
    assert_vector(scores[0], expected)
    selection = causal_topk(scores, 2)
    for t, row in enumerate(expected):
        best = sorted(range(t + 1), key=lambda s: (-row[s], s))[:2]
        actual = selection.indices[0, t][selection.valid[0, t]].tolist()
        assert sorted(actual) == sorted(best)


def test_hand_computed_signed_score():
    index = LightningIndexer(MLAConfig(rope_dim=2), heads=2, head_dim=2)
    q = torch.tensor([[[[1., 0.], [0., 1.]]]]).expand(1, 2, 2, 2)
    key = torch.tensor([[[2., -1.], [1., 2.], [-1., -1.], [3., 0.]]])
    gates = torch.tensor([[[1., -1.]]]).expand(1, 2, 2)
    scores = index.score(q, key, gates)
    torch.testing.assert_close(scores[0, 0], torch.tensor([1., -0.5, 0., 1.5]),
                               rtol=1e-6, atol=1e-7)
    indices, valid = causal_topk(scores, k=2, start=2)
    assert sorted(indices[0, 0][valid[0, 0]].tolist()) == [0, 2]


@pytest.mark.parametrize("k", [1, 4, 9])
def test_causal_cutoff_ties_and_padding(k):
    # High scores on future keys must have no effect, including for all-negative prefixes.
    scores = torch.tensor([[[-3, -3, -3, 90, 90], [0, 4, 4, 4, 90], [3, 1, 1, 1, 2]],
                           [[ 0,  2,  2, 99, 99], [3, 2, 1, 0, 99], [1, 1, 1, 1, 1]]],
                          dtype=torch.float32)
    indices, valid = causal_topk(scores, k, start=2)
    assert indices.shape == valid.shape == (2, 3, min(k, 5))
    assert valid.dtype == torch.bool and indices.dtype == torch.long
    assert ((indices >= 0) & (indices < 5)).all()
    for b in range(2):
        for t in range(3):
            row = scores[b, t].tolist()
            best = sorted(range(t + 3), key=lambda s: (-row[s], s))[:k]
            actual = indices[b, t][valid[b, t]].tolist()
            assert sorted(actual) == sorted(best)


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_budget(k):
    with pytest.raises(ValueError):
        causal_topk(torch.zeros(1, 1, 1), k)


def test_invalid_rotary_and_index_dimensions():
    with pytest.raises(ValueError):
        MLAConfig(rope_dim=3)
    for heads, width in ((2, 3), (0, 4), (2, 0)):
        with pytest.raises(ValueError):
            LightningIndexer(MLAConfig(rope_dim=4), heads=heads, head_dim=width)
