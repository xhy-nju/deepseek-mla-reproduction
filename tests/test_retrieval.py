import math

import pytest
import torch
from torch.nn import functional as F

from benchmarks.retrieval import Batch, Reader, batches, sample, swap


def rng(seed):
    return torch.Generator().manual_seed(seed)


def standard_tables():
    generator = rng(100)
    return torch.randn(128, 96, generator=generator), torch.randn(16, 31, generator=generator)


def test_records_query_and_labels():
    keys, values = standard_tables()
    batch = sample(16, rng(101))
    x, target, answer = batch
    assert x.shape == (16, 65, 128) and x.dtype == torch.float32
    assert answer.shape == target.shape == (16,)
    assert answer.dtype == target.dtype == torch.long
    assert ((target >= 0) & (target < 64)).all()
    assert ((answer >= 0) & (answer < 16)).all()
    assert torch.count_nonzero(x[:, :64, -1]) == 0
    assert (x[:, -1, -1] == 5).all() and torch.count_nonzero(x[:, -1, 96:-1]) == 0

    row = torch.arange(x.size(0))
    assert torch.equal(x[row, target, :96], x[:, -1, :96])
    assert torch.equal(x[row, target, 96:-1], values[answer])
    key_assignments = (x[:, :64, None, :96] == keys[None, None]).all(dim=-1)
    assert (key_assignments.sum(-1) == 1).all()  # Every record comes from the fixed key bank.
    assert (key_assignments.sum(1) <= 1).all()   # The target identifies a unique record.
    assignments = (x[:, :64, None, 96:-1] == values[None, None]).all(dim=-1)
    assert (assignments.sum(-1) == 1).all()
    # Identical keys must not carry a persistent value that a query-only lookup could memorize.
    key_ids = key_assignments.long().argmax(-1)
    value_ids = assignments.long().argmax(-1)
    repeated = key_ids == key_ids[0, 0]
    assert value_ids[repeated].unique().numel() > 1


def test_generator_streams_and_split_replay():
    state = torch.random.get_rng_state()
    a, b = rng(101), rng(101)
    for _ in range(2):
        first, replay = sample(3, a), sample(3, b)
        assert all(torch.equal(u, v) for u, v in zip(first, replay, strict=True))
    assert torch.equal(torch.random.get_rng_state(), state)
    ordered = list(batches(201, 130))
    assert [x.x.size(0) for x in ordered] == [128, 2]
    replay = list(batches(201, 130))
    assert all(torch.equal(x.x, y.x) and torch.equal(x.target, y.target) and torch.equal(x.answer, y.answer)
               for x, y in zip(ordered, replay, strict=True))
    assert not torch.equal(ordered[0].x, next(iter(batches(301, 130))).x)


def test_fresh_keys_keep_record_ids_values_and_queries():
    standard, fresh = sample(4, rng(301)), sample(4, rng(301), fresh=True)
    old_keys, _ = standard_tables()
    new_keys = torch.randn(128, 96, generator=rng(401))
    key_ids = (standard.x[:, :, None, :96] == old_keys[None, None]).all(-1).long().argmax(-1)
    assert torch.equal(fresh.x[:, :, :96], new_keys[key_ids])
    assert torch.equal(fresh.x[:, :, 96:], standard.x[:, :, 96:])
    assert torch.equal(fresh.target, standard.target)
    assert torch.equal(fresh.answer, standard.answer)


def test_swap_changes_exactly_two_values_and_answer():
    original = sample(4, rng(301))
    x, target, answer = (part.clone() for part in original)
    _, values = standard_tables()
    # The final sequence has no valid exchange partner.
    x[-1, :64, 96:-1] = values[answer[-1]]
    batch = Batch(x, target, answer)
    before = x.clone()
    swapped, changed = swap(batch)
    assert changed.dtype == torch.bool
    assert changed.tolist() == [True, True, True, False]
    assert torch.equal(x, before) and torch.equal(swapped.target, original.target)
    expected = x.clone()
    expected_answers = original.answer.clone()
    for b in range(3):
        t = target[b].item()
        records = before[b, :64, 96:-1]
        other = (records != records[t]).any(-1).nonzero()[0].item()
        expected[b, [t, other], 96:-1] = records[[other, t]]
        expected_answers[b] = (values == records[other]).all(-1).nonzero().item()
    assert torch.equal(swapped.x, expected)
    assert torch.equal(swapped.answer, expected_answers)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_last_query_matches_full_output_probabilities_and_gradients(dtype):
    torch.manual_seed(7)
    reader = Reader().to(dtype=dtype)
    batch = sample(3, rng(101))
    x = batch.x.to(dtype=dtype).requires_grad_()
    logits, output, probs = reader(x)
    ref_output = reader.mla.forward_full(x)[:, -1]
    ref_logits = reader.readout(ref_output)
    with torch.no_grad():
        qc, qp, latent, kp = reader.mla._project(x, 0)
        keys, _ = reader.mla._expand_kv(latent)
        content = torch.einsum("bhd,bshd->bhs", qc[:, -1], keys)
        position = torch.einsum("bhd,bsd->bhs", qp[:, -1], kp)
        cfg = reader.mla.config
        ref_probs = ((content + position) / math.sqrt(cfg.key_dim + cfg.rope_dim)).softmax(-1)
    tol = {"rtol": 1e-4, "atol": 1e-5} if dtype == torch.float32 else {"rtol": 1e-9, "atol": 1e-10}
    assert probs.shape == (3, 4, 65) and logits.shape == (3, 16) and output.shape == (3, 128)
    for actual, reference in ((output, ref_output), (logits, ref_logits), (probs, ref_probs)):
        torch.testing.assert_close(actual, reference, **tol)
    # Include the input to catch paths that silently drop the contribution of early records.
    variables = (x, *reader.parameters())
    grads = torch.autograd.grad(F.cross_entropy(logits, batch.answer), variables)
    ref_grads = torch.autograd.grad(F.cross_entropy(ref_logits, batch.answer), variables)
    for grad, ref_grad in zip(grads, ref_grads, strict=True):
        assert torch.isfinite(grad).all() and grad.abs().max() > 0
        torch.testing.assert_close(grad, ref_grad, **tol)
