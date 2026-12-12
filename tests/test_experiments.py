from copy import deepcopy
import json
from statistics import median, quantiles

import pytest
import torch

from benchmarks.dsa_quality import evaluate_seed
from benchmarks import dsa_profile
from benchmarks.dsa_train import save
from benchmarks.dsa_verify import masked_reference
from benchmarks.retrieval import CONFIG, Reader, sample
from mla import MLA, LightningIndexer, Selection


@torch.inference_mode()
def test_profile_raw_samples_storage_and_main_slots(monkeypatch):
    monkeypatch.setattr(dsa_profile, "REPEATS", 4)
    monkeypatch.setattr(dsa_profile, "WARMUP", 1)
    x = torch.randn(2, 130, CONFIG.dim)
    rows = dsa_profile.profile_case(MLA(CONFIG), LightningIndexer(CONFIG), x, 8, {})
    assert len(rows) == 4
    for r in rows:
        samples = json.loads(r["samples_ms"])
        assert len(samples) == 4 and min(samples) > 0
        assert r["median_ms"] == median(samples)
        assert r["p90_ms"] == quantiles(samples, n=10, method="inclusive")[8]
        sparse = r["path"] == "dsa"
        stride = 2 * 4 * (48 + 8 + 32 * sparse)
        assert r["allocated_bytes"] == stride * 130
        if r["phase"] == "prefill":
            assert r["used_bytes"] == stride * 129
            assert r["padded_slots"] == (129 * 8 if sparse else 128**2 + 129)
        else:
            assert r["valid_pairs"] == (8 if sparse else 130)
            assert json.loads(r["lifecycle_json"])["reset"]["used_bytes"] == 0
            assert r["used_bytes"] == r["allocated_bytes"]


@pytest.fixture(scope="module")
def evaluation(tmp_path_factory):
    root = tmp_path_factory.mktemp("quality")
    torch.manual_seed(0)
    teacher, initial = Reader(), LightningIndexer(CONFIG)
    warm = deepcopy(initial)
    backbone = deepcopy(teacher)
    joint = deepcopy(warm)
    with torch.no_grad():
        warm.wg.weight.neg_()
        backbone.mla.q_down.weight.neg_()  # Upstream adaptation changes a frozen indexer's inputs.
        backbone.mla.kv_up.weight.mul_(1.5)
        joint.wk.weight.neg_()
    teacher_row = {"seed": 0, "stage": "teacher", "parent": ""}
    save(root, teacher_row, teacher)
    for stage, index in (("initial", initial), ("warm", warm)):
        row = {"seed": 0, "stage": stage, "parent": teacher_row["checkpoint"]}
        save(root, row, teacher, index)
    for stage, index in (("backbone", warm), ("joint", joint)):
        save(root, {"seed": 0, "stage": stage, "parent": row["checkpoint"]}, backbone, index)
    size = 13
    records = list(evaluate_seed(root, 0, size=size))
    rows = {(r["split"], r["strategy"], r["k"], r["distance"]): r for r in records}
    assert len(records) == len(rows)
    return size, rows, teacher, warm, backbone, joint


def test_quality_grid_and_budget_invariants(evaluation):
    size, rows, *_ = evaluation
    scan = ("random", "recent", "initial", "warm", "oracle")
    budgets = (1, 4, 8, 16, 32, 65)
    bins = ("1-16", "17-32", "33-48", "49-64")
    expected = set()
    for split in ("test", "fresh"):
        dense = rows[split, "dense", 65, "all"]
        assert dense["hits"] == dense["n"] == size and dense["error_sum"] == 0
        for strategy in scan:
            series = [rows[split, strategy, k, "all"] for k in budgets]
            for k, r in zip(budgets, series, strict=True):
                expected.add((split, strategy, k, "all"))
                assert r["n"] == size and r["seed"] == 0
                assert r["mass_sum"] <= rows[split, "oracle", k, "all"]["mass_sum"] + 1e-5
                assert r["correct_hit"] + r["correct_miss"] == r["correct"]
            for small, large in zip(series, series[1:]):
                assert small["hits"] <= large["hits"]
                assert small["mass_sum"] <= large["mass_sum"] + 1e-5
            full = series[-1]
            assert full["hits"] == size and full["correct"] == dense["correct"]
            assert full["mass_sum"] == pytest.approx(size, abs=1e-5)
            assert full["error_sum"] / size < 1e-5
        for strategy in (*scan, "backbone", "joint", "dense"):
            k = 65 if strategy == "dense" else 8
            expected.update((split, strategy, k, d) for d in ("all", *bins))
            combined = rows[split, strategy, k, "all"]
            groups = [rows[split, strategy, k, d] for d in bins]
            for name in ("n", "hits", "correct", "correct_hit", "correct_miss", "mass_sum", "error_sum"):
                assert sum(g[name] for g in groups) == pytest.approx(combined[name], abs=1e-5)
    assert set(rows) == expected


def last_selection(mla, index, x):
    z = mla.q_norm(mla.q_down(x))
    scores = index.score(*index.project(x, z))[:, -1]
    return scores.argsort(dim=-1, descending=True, stable=True)[:, :8]


@torch.no_grad()
@pytest.mark.parametrize("split", ["test", "fresh"])
def test_paired_quality_against_per_sample_reference(evaluation, split):
    size, rows, teacher, warm, backbone, joint = evaluation
    batch = sample(size, torch.Generator().manual_seed(301), fresh=split == "fresh")
    _, _, head_probs = teacher(batch.x)
    target = head_probs.mean(1)
    random_stream = torch.Generator().manual_seed(501)
    warm_set = last_selection(teacher.mla, warm, batch.x)
    # Each row uses the same samples, with original teacher probabilities for retained mass.
    choices = {
        "random": torch.stack([torch.randperm(65, generator=random_stream)[:8] for _ in range(size)]),
        "recent": torch.arange(57, 65).expand(size, -1),
        "oracle": target.argsort(dim=-1, descending=True, stable=True)[:, :8],
        "warm": warm_set,
        "backbone": last_selection(backbone.mla, warm, batch.x),
        "joint": last_selection(backbone.mla, joint, batch.x),
    }
    for strategy, positions in choices.items():
        reader = backbone if strategy in ("backbone", "joint") else teacher
        dense_y = reader.mla.forward_full(batch.x)[:, -1]
        # Only the terminal row is task-labelled. Let earlier queries select key zero.
        inds = torch.zeros(size, 65, 8, dtype=torch.long)
        valid = torch.zeros_like(inds, dtype=torch.bool)
        valid[:, :, 0] = True
        inds[:, -1] = positions
        valid[:, -1] = True
        y = masked_reference(reader.mla, batch.x, Selection(inds, valid))[0][:, -1]
        retained = target.gather(1, positions).sum(-1)
        relative = (dense_y - y).norm(dim=-1) / dense_y.norm(dim=-1).clamp_min(1e-8)
        hit = (positions == batch.target[:, None]).any(-1)
        correct = reader.readout(y).argmax(-1) == batch.answer
        row = rows[split, strategy, 8, "all"]
        assert (row["hits"], row["correct"], row["correct_hit"], row["correct_miss"]) == (
            hit.sum().item(), correct.sum().item(), (hit & correct).sum().item(), (~hit & correct).sum().item())
        assert row["mass_sum"] == pytest.approx(retained.sum().item(), abs=1e-5)
        assert row["error_sum"] == pytest.approx(relative.sum().item(), abs=2e-5)
        if strategy in ("warm", "backbone", "joint"):
            replaced = sum(1 - len(set(a) & set(b)) / 8 for a, b in zip(
                positions.tolist(), warm_set.tolist(), strict=True))
            assert row["replaced_sum"] == pytest.approx(replaced)
        for start in (1, 17, 33, 49):
            distances = 64 - batch.target
            inside = (distances >= start) & (distances < start + 16)
            group = rows[split, strategy, 8, f"{start}-{start+15}"]
            assert group["n"] == inside.sum().item()
            assert group["hits"] == (inside & hit).sum().item()
