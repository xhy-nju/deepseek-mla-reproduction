import math

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from benchmarks.dsa_verify import masked_reference
from mla import MLA, MLAConfig, LightningIndexer, Selection
from mla.dsa import DSA


FP64 = {"rtol": 1e-9, "atol": 1e-10}
FP32 = {"rtol": 1e-4, "atol": 1e-5}


def make_model(k, dtype=torch.float64):
    torch.manual_seed(2)
    cfg = MLAConfig(dim=19, heads=3, key_dim=3, value_dim=5, kv_rank=7, q_rank=9, rope_dim=4)
    return DSA(MLA(cfg), LightningIndexer(cfg, heads=4, head_dim=6), k).to(dtype=dtype).eval()


def fixed_selection():
    # The padded slots and a real candidate both use index 0. The samples disagree at t=3 and 4.
    indices = torch.tensor([[[0, 0, 0], [0, 1, 0], [0, 1, 2], [0, 2, 3], [1, 2, 4]],
                            [[0, 0, 0], [0, 1, 0], [0, 1, 2], [0, 1, 2], [0, 2, 3]]])
    counts = torch.tensor([1, 2, 3, 3, 3])
    valid = (torch.arange(3) < counts[:, None]).expand_as(indices)
    return Selection(indices, valid)


def scalar_output(mla, x, selection):
    """From already tested projections, evaluate explicit K/V and each selected head with Python floats."""
    cfg = mla.config
    qc, qp, latent, kp = [t.tolist() for t in mla._project(x, 0)]
    up, out = mla.kv_up.weight.tolist(), mla.out.weight.tolist()
    rows = []

    def dot(a, b):
        return sum(u * v for u, v in zip(a, b, strict=True))

    for b in range(x.size(0)):
        sample = []
        for t in range(x.size(1)):
            positions = selection.indices[b, t][selection.valid[b, t]].tolist()
            joined = []
            for h in range(cfg.heads):
                offset = h * (cfg.key_dim + cfg.value_dim)
                w_key = up[offset:offset + cfg.key_dim]
                w_value = up[offset + cfg.key_dim:offset + cfg.key_dim + cfg.value_dim]
                logits = []
                values = []
                for s in positions:
                    key = [dot(row, latent[b][s]) for row in w_key]
                    values.append([dot(row, latent[b][s]) for row in w_value])
                    logits.append((dot(qc[b][t][h], key) + dot(qp[b][t][h], kp[b][s]))
                                  / math.sqrt(cfg.key_dim + cfg.rope_dim))
                weights = [math.exp(score - max(logits)) for score in logits]
                for component in zip(*values, strict=True):
                    joined.append(dot(weights, component) / sum(weights))
            sample.append([dot(row, joined) for row in out])
        rows.append(sample)
    return torch.tensor(rows, dtype=x.dtype)


def check_against_masked(model, x, result, tolerance):
    y, logits, probs = masked_reference(model.mla, x, result.selection)
    torch.testing.assert_close(result.output, y, **tolerance)
    torch.testing.assert_close(result.logits, logits, **tolerance)
    torch.testing.assert_close(result.probs, probs, **tolerance)
    invalid = (~result.selection.valid).unsqueeze(1).expand_as(result.probs)
    assert torch.isneginf(result.logits[invalid]).all()
    assert torch.count_nonzero(result.probs[invalid]) == 0
    sums = result.probs.sum(-1)
    torch.testing.assert_close(sums, torch.ones_like(sums), **tolerance)


@torch.inference_mode()
def test_injected_sets_against_scalar_output_and_masked_reference():
    model = make_model(k=3)
    x = torch.randn(2, 5, 19, dtype=torch.float64)
    selected = fixed_selection()
    result = model.forward_full(x, selection=selected, details=True)
    assert result.scores is None
    assert torch.equal(result.selection.indices, selected.indices)
    assert torch.equal(result.selection.valid, selected.valid)
    assert result.logits.shape == result.probs.shape == (2, 3, 5, 3)
    check_against_masked(model, x, result, FP64)
    torch.testing.assert_close(result.output, scalar_output(model.mla, x, selected), **FP64)


@pytest.mark.parametrize("k", [1, 3, 17, 18])
@torch.inference_mode()
def test_indexed_attention_against_same_set(k):
    model = make_model(k, torch.float32)
    x = torch.randn(2, 17, 19)
    result = model.forward_full(x, details=True)
    assert result.scores.shape == (2, 17, 17)
    assert result.logits.shape == (2, 3, 17, min(k, 17))
    check_against_masked(model, x, result, FP32)
    if k >= 17:
        torch.testing.assert_close(result.output, model.mla.forward_full(x), **FP32)


@pytest.mark.parametrize("chunks", [(17,), (1,) * 17, (5, 7, 5), (15, 1, 1)])
@torch.inference_mode()
def test_incremental_selections_and_outputs(chunks):
    model = make_model(k=3)
    x = torch.randn(2, 17, 19, dtype=torch.float64)
    full = model.forward_full(x, details=True)
    # This seeded fixture has a separated boundary; absolute index ties have their own test.
    for t in range(3, 17):
        best = full.scores[:, t, :t + 1].topk(4).values
        assert (best[:, 2] - best[:, 3] > 1e-8).all()
    cache = model.allocate_cache(2, 17, x.dtype, x.device)
    for block in x.split(chunks, dim=1):
        start = cache.length
        part = model.forward_chunk(block, cache, details=True)
        end = start + block.size(1)
        assert cache.length == end
        torch.testing.assert_close(part.output, full.output[:, start:end], **FP64)
        torch.testing.assert_close(part.scores, full.scores[:, start:end, :end], **FP64)
        for b in range(2):
            for i in range(block.size(1)):
                expected = full.selection.indices[b, start+i][full.selection.valid[b, start+i]]
                actual = part.selection.indices[b, i][part.selection.valid[b, i]]
                assert torch.equal(actual.sort().values, expected.sort().values)


@torch.inference_mode()
def test_future_perturbation():
    model = make_model(k=3)
    x = torch.randn(2, 17, 19, dtype=torch.float64)
    a = model.forward_full(x, details=True)
    x[:, 8:] = torch.randn_like(x[:, 8:])
    b = model.forward_full(x, details=True)
    assert torch.equal(a.selection.indices[:, :8], b.selection.indices[:, :8])
    torch.testing.assert_close(a.output[:, :8], b.output[:, :8], rtol=0, atol=0)
    assert not torch.equal(a.output[:, 8:], b.output[:, 8:])


@torch.inference_mode()
def test_internal_blocks_without_diagnostics():
    model = make_model(131, torch.float32)
    x = torch.randn(2, 137, 19)
    diagnostic = model.forward_full(x, details=True)
    expected = masked_reference(model.mla, x, diagnostic.selection)[0]
    torch.testing.assert_close(model.forward_full(x), expected, **FP32)
    cache = model.allocate_cache(2, 137, x.dtype, x.device)
    chunks = [model.forward_chunk(block, cache) for block in x.split([128, 9], dim=1)]
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected, **FP32)


@torch.inference_mode()
def test_cache_commit_reject_and_reuse(monkeypatch):
    model = make_model(k=3)
    x = torch.randn(2, 5, 19, dtype=torch.float64)
    cache = model.allocate_cache(2, 5, x.dtype, x.device)
    assert {name: tuple(buf.shape) for name, buf in cache.buffers.items()} == {
        "latent": (2, 5, 7), "position": (2, 5, 4), "index": (2, 5, 6)}
    pointers = [buf.untyped_storage().data_ptr() for buf in cache.buffers.values()]
    per_step = 2 * (7 + 4 + 6) * x.element_size()
    assert cache.used_bytes == cache.length == 0 and cache.allocated_bytes == per_step * 5
    model.forward_chunk(x[:, :3], cache)
    assert cache.used_bytes == per_step * 3
    saved = {name: buf[:, :3].clone() for name, buf in cache.buffers.items()}

    def check_prefix():
        assert cache.length == 3
        assert all(torch.equal(cache.buffers[name][:, :3], prefix) for name, prefix in saved.items())

    for invalid in (x[:, :3], x[:1, :1], x[:, :1].float(), x[:, :1, :-1]):
        with pytest.raises(ValueError):
            model.forward_chunk(invalid, cache)
        check_prefix()

    def fail(*args, **kwargs):
        raise RuntimeError("injected scoring error")

    with monkeypatch.context() as m:
        m.setattr(model.indexer, "score", fail)
        with pytest.raises(RuntimeError, match="injected scoring error"):
            model.forward_chunk(x[:, 3:], cache)
    check_prefix()
    tail = model.forward_chunk(x[:, 3:], cache)
    torch.testing.assert_close(tail, model.forward_full(x)[:, 3:], **FP64)
    assert cache.used_bytes == cache.allocated_bytes
    cache.reset()
    assert cache.used_bytes == cache.length == 0
    new = torch.randn_like(x[:, :2])
    torch.testing.assert_close(model.forward_chunk(new, cache), model.forward_full(new), **FP64)
    assert pointers == [buf.untyped_storage().data_ptr() for buf in cache.buffers.values()]


@torch.inference_mode()
def test_wrong_cache_rejected():
    model = make_model(k=3)
    x = torch.randn(1, 1, 19, dtype=torch.float64)
    for cache in (model.mla.allocate_cache("latent", 1, 2, x.dtype, x.device),
                  model.allocate_cache(1, 2, x.dtype, "meta")):
        with pytest.raises(ValueError):
            model.forward_chunk(x, cache)
        assert cache.length == 0


@pytest.mark.parametrize("fault", ["future", "duplicate", "empty"])
def test_invalid_injected_selection(fault):
    model = make_model(k=3)
    indices, valid = fixed_selection()
    valid = valid.clone()
    if fault == "future":
        indices[0, 2, 2] = 3
    elif fault == "duplicate":
        indices[0, 2, 2] = 0
    else:
        valid[0, 2] = False
    with pytest.raises(ValueError):
        model.forward_full(torch.zeros(2, 5, 19, dtype=torch.float64), Selection(indices, valid))


@torch.inference_mode()
def test_single_step_contractions_use_candidate_kv(monkeypatch):
    model = make_model(k=5)
    x = torch.randn(2, 43, 19, dtype=torch.float64)
    cache = model.allocate_cache(2, 43, x.dtype, x.device)
    model.forward_chunk(x[:, :-1], cache)
    monkeypatch.setattr(model.mla, "_expand_kv", lambda *_: pytest.fail("expanded per-head KV"))
    gathered, contractions = [], []

    class Shapes(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.index.Tensor:
                gathered.append(tuple(result.shape))
            if func in (torch.ops.aten.bmm.default, torch.ops.aten.matmul.default):
                contractions.append((tuple(args[0].shape[-2:]), tuple(args[1].shape[-2:])))
            return result

    with Shapes():
        part = model.forward_chunk(x[:, -1:], cache, details=True)
    assert part.logits.shape == (2, 3, 1, 5) and part.scores.shape == (2, 1, 43)
    assert {(2, 1, 5, 7), (2, 1, 5, 4)} <= set(gathered)
    # H=3, K=5, latent width 7 and position width 4 identify the two scores and value pooling.
    assert {((3, 7), (7, 5)), ((3, 4), (4, 5)), ((3, 5), (5, 7))} <= set(contractions)
    over_history = [(left, right) for left, right in contractions if 43 in (*left, *right)]
    assert over_history == [((4, 6), (6, 43))]  # Four index heads of width six scan all keys.
