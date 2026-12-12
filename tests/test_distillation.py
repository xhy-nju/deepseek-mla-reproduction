import math

import pytest
import torch

from benchmarks.dsa_train import (
    adaptation_losses, checkpoint_path, choose, fingerprint, index_loss, index_scores, load, save,
)
from benchmarks.retrieval import CONFIG, Reader, sample
from mla import DSA, LightningIndexer


def test_full_kl_matches_scalar_average_and_gradient():
    scores = torch.tensor([[1.0, -1.5, 2.0], [3.0, 0.5, -2.0]], dtype=torch.float64,
                          requires_grad=True)
    teacher = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.5, 0.5]],
                            [[1.0, 0.0, 0.0], [0.2, 0.8, 0.0]]],
                           dtype=torch.float64, requires_grad=True)
    total, expected_grad = 0.0, []
    for logits, heads in zip(scores.tolist(), teacher.tolist(), strict=True):
        p = [sum(values) / len(heads) for values in zip(*heads, strict=True)]
        weights = [math.exp(x - max(logits)) for x in logits]
        q = [w / sum(weights) for w in weights]
        total += sum(a * math.log(a / b) for a, b in zip(p, q, strict=True) if a > 0.0)
        expected_grad.append([(b - a) / len(scores) for a, b in zip(p, q, strict=True)])
    loss = index_loss(scores, teacher)
    assert loss.shape == () and loss.item() == pytest.approx(total / len(scores), abs=1e-12)
    loss.backward()
    assert teacher.grad is None
    torch.testing.assert_close(scores.grad, torch.tensor(expected_grad, dtype=torch.float64),
                               rtol=1e-9, atol=1e-10)


def test_last_query_scores_and_selection_use_same_index_as_dsa():
    torch.manual_seed(7)
    reader = Reader().double()
    index = LightningIndexer(CONFIG).double()
    x = sample(3, torch.Generator().manual_seed(102)).x.double()
    with torch.no_grad():
        z = reader.mla._project_with_latent(x, 0)[-1]
        scores = index_scores(index, x, z)
        reference = DSA(reader.mla, index, 8).forward_full(x, details=True)
    torch.testing.assert_close(scores, reference.scores[:, -1], rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(choose(scores).sort(-1).values,
                               reference.selection.indices[:, -1].sort(-1).values, rtol=0, atol=0)
    tied = choose(torch.tensor([[2.0, 3.0, 2.0, 2.0, 1.0]]), k=3)
    assert sorted(tied[0].tolist()) == [0, 1, 2]


def test_warmup_step_updates_only_indexer():
    torch.manual_seed(42)
    reader = Reader().eval()
    index = LightningIndexer(CONFIG)
    x = sample(4, torch.Generator().manual_seed(102)).x.requires_grad_()
    before = {name: tensor.clone() for name, tensor in reader.state_dict().items()}
    before_index = fingerprint(index)
    # Leave the upstream graph enabled: stopping gradients is part of the loss and score interfaces.
    probs = reader(x)[2]
    z = reader.mla._project_with_latent(x, 0)[-1]
    z.retain_grad()
    optimizer = torch.optim.AdamW(index.parameters(), lr=0.003)
    scores = index_scores(index, x, z)
    index_loss(scores, probs).backward()
    assert x.grad is None and z.grad is None
    assert all(param.grad is None for param in reader.parameters())
    for param in index.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().max() > 0
    optimizer.step()
    assert fingerprint(index) != before_index
    assert all(torch.equal(before[name], tensor) for name, tensor in reader.state_dict().items())


def test_reload_initial_and_warm_snapshot(tmp_path):
    torch.manual_seed(0)
    reader, index = Reader(), LightningIndexer(CONFIG)
    x = sample(2, torch.Generator().manual_seed(201)).x
    expected = {}
    for stage in ("initial", "warm"):
        with torch.no_grad():
            if stage == "warm":
                index.wg.weight.add_(0.125)
            z = reader.mla._project_with_latent(x, 0)[-1]
            expected[stage] = index_scores(index, x, z)
        save(tmp_path, {"seed": 0, "stage": stage}, reader, index)
    assert not torch.equal(expected["initial"], expected["warm"])
    for stage, scores in expected.items():
        restored, restored_index, row = load(tmp_path, 0, stage)
        assert fingerprint(restored, restored_index) == row["checkpoint"]
        with torch.no_grad():
            z = restored.mla._project_with_latent(x, 0)[-1]
            torch.testing.assert_close(index_scores(restored_index, x, z), scores, rtol=0, atol=0)

    path = checkpoint_path(tmp_path, 0, "warm")
    data = torch.load(path, weights_only=True, map_location="cpu")
    data["indexer"]["wg.weight"].zero_()
    torch.save(data, path)
    with pytest.raises(ValueError):
        load(tmp_path, 0, "warm")


@pytest.fixture
def adaptation_case():
    torch.manual_seed(1)
    reader = Reader().double()
    index = LightningIndexer(CONFIG).double()
    batch = sample(4, torch.Generator().manual_seed(103))
    return reader, index, batch._replace(x=batch.x.double().requires_grad_())


def test_adaptation_matches_full_sparse_model(adaptation_case):
    reader, index, batch = adaptation_case
    actual_ce, actual_kl = adaptation_losses(reader, index, batch, k=8)
    with torch.no_grad():
        ref = DSA(reader.mla, index, 8).forward_full(batch.x, details=True)
        log_answers = reader.readout(ref.output[:, -1]).log_softmax(-1)
        ce = -log_answers.gather(1, batch.answer[:, None]).mean()
        indices = ref.selection.indices[:, -1]
        assert ref.selection.valid[:, -1].all()
        scores = ref.scores[:, -1].gather(1, indices)
        # Each main head already normalized over its eight selected entries.
        p = ref.probs[:, :, -1].mean(1)
        kl = (p * (p.log() - scores.log_softmax(-1))).sum(-1).mean()
    assert ce > 0 and kl > 0
    torch.testing.assert_close(actual_ce, ce, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(actual_kl, kl, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("loss_name", ["ce", "kl"])
def test_adaptation_gradient_isolation(adaptation_case, loss_name):
    reader, index, batch = adaptation_case
    reader_before, index_before = fingerprint(reader), fingerprint(index)
    ce, kl = adaptation_losses(reader, index, batch)
    if loss_name == "ce":
        loss, active, inactive = ce, reader, index
    else:
        loss, active, inactive = kl, index, reader
    loss.backward()
    for param in active.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().max() > 0
    assert all(param.grad is None for param in inactive.parameters())
    if loss_name == "ce":
        assert batch.x.grad is not None and torch.isfinite(batch.x.grad).all()
        assert batch.x.grad.abs().max() > 0
    else:
        assert batch.x.grad is None
    torch.optim.SGD(active.parameters(), lr=0.01).step()
    assert (fingerprint(reader) != reader_before) == (loss_name == "ce")
    assert (fingerprint(index) != index_before) == (loss_name == "kl")


def test_adapt_backbone_with_frozen_indexer(adaptation_case):
    reader, index, batch = adaptation_case
    index.requires_grad_(False)
    reader_before, index_before = fingerprint(reader), fingerprint(index)
    ce, kl = adaptation_losses(reader, index, batch)
    assert ce.requires_grad and not kl.requires_grad
    ce.backward()
    torch.optim.AdamW(reader.parameters(), lr=3e-4).step()
    assert fingerprint(reader) != reader_before and fingerprint(index) == index_before


def test_single_candidate_has_zero_index_loss_and_gradient(adaptation_case):
    reader, index, batch = adaptation_case
    ce, kl = adaptation_losses(reader, index, batch, k=1)
    assert torch.isfinite(ce) and ce > 0
    assert kl.item() == 0.0
    kl.backward()
    for param in index.parameters():
        assert param.grad is not None and torch.count_nonzero(param.grad) == 0
