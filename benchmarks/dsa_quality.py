"""Paired retrieval evaluation on familiar and unseen key vectors."""

from collections import defaultdict

import torch

from .common import metadata, write_rows
from .dsa_train import choose, fingerprint, index_scores, load, sparse_read
from .retrieval import CONFIG, K, RECORDS, batches

BUDGETS = (1, 4, 8, 16, 32, RECORDS + 1)
STAGES = ("teacher", "initial", "warm", "backbone", "joint")


def load_cohort(root, seed):
    models = {stage: load(root, seed, stage) for stage in STAGES}
    for stage in STAGES[1:]:
        parent = "teacher" if stage in ("initial", "warm") else "warm"
        reader, indexer, row = models[stage]
        if row["parent"] != models[parent][2]["checkpoint"] or indexer is None:
            raise ValueError(f"Seed {seed} {stage} is missing its matching {parent} checkpoint")
        if parent == "teacher" and fingerprint(reader) != row["parent"]:
            raise ValueError("The teacher changed during warm-up")
    return models


def observations(models, batch, permutation):
    x, target, answer = batch
    reader = models["teacher"][0]
    dense_logits, dense, probs = reader(x)
    projected = reader.mla._project_with_latent(x, 0)
    reference = probs.mean(1)
    width = x.size(1)
    recent = torch.arange(width - 1, -1, -1).expand(len(x), -1)
    scores = {stage: index_scores(models[stage][1], x, projected[-1]) for stage in ("initial", "warm")}
    original = choose(scores["warm"])

    def measure(strategy, indices, logits, output, full):
        hit = (indices == target[:, None]).any(1)
        correct = logits.argmax(1) == answer
        mass = reference.gather(1, indices).double().sum(1)
        error = (output - full).norm(dim=1) / full.norm(dim=1).clamp_min(1e-8)
        values = dict(hits=hit, correct=correct, correct_hit=correct & hit,
                      correct_miss=correct & ~hit, mass_sum=mass, error_sum=error.double())
        if indices.size(1) == K and strategy in ("warm", "backbone", "joint"):
            common = (indices[:, :, None] == original[:, None, :]).any(-1)
            values["replaced_sum"] = 1 - common.double().mean(1)
        return strategy, indices.size(1), values

    yield measure("dense", recent, dense_logits, dense, dense)
    for k in BUDGETS:
        selections = {"random": permutation[:, :k], "recent": recent[:, :k],
                      "oracle": choose(reference, k),
                      **{name: choose(score, k) for name, score in scores.items()}}
        for name, indices in selections.items():
            logits, output, _ = sparse_read(reader, projected, indices.sort(1).values)
            if k == width:
                torch.testing.assert_close(output, dense, rtol=1e-4, atol=1e-5)
            yield measure(name, indices, logits, output, dense)
    for name in ("backbone", "joint"):
        adapted, indexer, _ = models[name]
        full = adapted(x)[1]
        state = adapted.mla._project_with_latent(x, 0)
        indices = choose(index_scores(indexer, x, state[-1]))
        logits, output, _ = sparse_read(adapted, state, indices)
        yield measure(name, indices, logits, output, full)


@torch.inference_mode()
def evaluate_seed(root, seed, size=2048):
    models = load_cohort(root, seed)
    run = metadata(torch.device("cpu"), seed, CONFIG)
    rng = torch.Generator().manual_seed(501)
    permutation = torch.stack([torch.randperm(RECORDS + 1, generator=rng) for _ in range(size)])
    for split in ("test", "fresh"):
        totals = defaultdict(lambda: defaultdict(int))
        offset = 0
        for batch in batches(301, size, fresh=split == "fresh"):
            order = permutation[offset:offset + len(batch.x)]
            offset += len(batch.x)
            distance = RECORDS - batch.target
            groups = {"all": torch.ones_like(distance, dtype=torch.bool)}
            for start in range(1, RECORDS, 16):
                groups[f"{start}-{start+15}"] = (distance >= start) & (distance < start+16)
            for strategy, k, values in observations(models, batch, order):
                for label, mask in groups.items():
                    if label != "all" and k != K and strategy != "dense":
                        continue
                    counts = totals[strategy, k, label]
                    counts["n"] += mask.sum().item()
                    for name, value in values.items():
                        counts[name] += value[mask].sum().item()
        for (strategy, k, label), counts in totals.items():
            stage = strategy if strategy in models else "teacher"
            hits, misses = counts["hits"], counts["n"] - counts["hits"]
            yield {**run, "split": split, "split_seed": 301, "book_seed": 401 if split == "fresh" else 100,
                   "value_book_seed": 100, "random_seed": 501, "index_heads": 4, "index_dim": 32,
                   "checkpoint": models[stage][2]["checkpoint"],
                   "teacher": models["teacher"][2]["checkpoint"], "strategy": strategy,
                   "k": k, "distance": label, **counts, "replaced_sum": counts.get("replaced_sum", ""),
                   "accuracy_hit": counts["correct_hit"]/hits if hits else "",
                   "accuracy_miss": counts["correct_miss"]/misses if misses else ""}


def evaluate(args):
    rows = [row for seed in args.seeds for row in evaluate_seed(args.output_dir, seed)]
    write_rows(args.output_dir / "quality.csv", rows)
    print("seed split strategy Hit@8 mass accuracy rel_error")
    for r in rows:
        if r["distance"] == "all" and (r["k"] == K or r["strategy"] == "dense"):
            values = " ".join(f"{r[c]/r['n']:.5f}" for c in ("hits", "mass_sum", "correct", "error_sum"))
            print(f"{r['seed']:4} {r['split']:5} {r['strategy']:9} {values}")
