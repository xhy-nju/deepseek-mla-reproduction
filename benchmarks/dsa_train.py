"""Train and validate the single-layer reader on independent synthetic streams."""

import hashlib
from copy import deepcopy
from dataclasses import asdict

import torch
from torch.nn import functional as F

from mla import LightningIndexer, Selection, causal_topk
from mla.dsa import selected_attention
from .common import metadata, write_rows
from .retrieval import CONFIG, K, Reader, batches, sample, swap


BATCH = 32
PROTOCOL = dict(config=asdict(CONFIG), index_heads=4, index_dim=32, k=K, book_seed=100,
                records=64, classes=16, batch_size=BATCH, validation_seed=201, validation_size=1024)


def fingerprint(*models):
    checksum = hashlib.sha256()
    for model in models:
        if model is not None:
            for name, tensor in model.state_dict().items():
                checksum.update(name.encode())
                checksum.update(tensor.detach().contiguous().numpy().tobytes())
    return checksum.hexdigest()[:16]


def checkpoint_path(root, seed, stage):
    return root / "checkpoints" / str(seed) / f"{stage}.pt"


def save(root, row, reader, indexer=None):
    path = checkpoint_path(root, row["seed"], row["stage"])
    path.parent.mkdir(parents=True, exist_ok=True)
    row["checkpoint"] = fingerprint(reader, indexer)
    torch.save(dict(protocol=PROTOCOL, row=row, reader=reader.state_dict(),
                    indexer=indexer.state_dict() if indexer is not None else None), path)


def load(root, seed, stage):
    path = checkpoint_path(root, seed, stage)
    if not path.is_file():
        raise FileNotFoundError(f"Run train for seed {seed} in {root} before loading {stage}")
    data = torch.load(path, weights_only=True, map_location="cpu")
    row = data["row"]
    if data["protocol"] != PROTOCOL or row["seed"] != seed or row["stage"] != stage:
        raise ValueError(f"Incompatible checkpoint: {path}")
    reader = Reader().eval().requires_grad_(False)
    reader.load_state_dict(data["reader"])
    indexer = None
    if data["indexer"] is not None:
        indexer = LightningIndexer(CONFIG).eval().requires_grad_(False)
        indexer.load_state_dict(data["indexer"])
    if fingerprint(reader, indexer) != row["checkpoint"]:
        raise ValueError(f"Checkpoint weights do not match the recorded identifier: {path}")
    return reader, indexer, row


def train_row(run, stage, step, stream, lr, **metrics):
    return {**run, "stage": stage, "step": step, "train_seed": stream,
            "batch_size": BATCH, "reader_lr": lr, "index_lr": 0., "weight_decay": .01,
            "book_seed": 100, "split_seed": 201, "samples": 1024, "k": K,
            "index_heads": 4, "index_dim": 32, "ce": "", "full_kl": "", "subset_kl": "",
            "hit": "", "mass": "", "accuracy": "", "replaced": "",
            "swap_n": "", "swap_correct": "", "swap_followed": "",
            "parent": "", "checkpoint": "", "selected": False, **metrics}


@torch.no_grad()
def teacher_metrics(reader, validation):
    correct = hit = swapped = followed = swap_n = n = 0
    loss = mass = 0.
    for batch in validation:
        logits, _, probs = reader(batch.x)
        target = probs.mean(1)
        top = target.topk(K)
        hit += (top.indices == batch.target[:, None]).any(-1).sum().item()
        mass += top.values.sum().item()
        loss += F.cross_entropy(logits, batch.answer, reduction="sum").item()
        right = logits.argmax(-1) == batch.answer
        correct += right.sum().item()
        other, changed = swap(batch)
        new_right = reader(other.x)[0].argmax(-1) == other.answer
        swapped += (new_right & changed).sum().item()
        followed += (right & new_right & changed).sum().item()
        swap_n += changed.sum().item()
        n += len(batch.x)
    return dict(ce=loss/n, hit=hit/n, mass=mass/n, accuracy=correct/n,
                swap_n=swap_n, swap_correct=swapped, swap_followed=followed)


def train_teacher(root, run, validation):
    torch.manual_seed(run["seed"])
    reader = Reader()
    optimizer = torch.optim.AdamW(reader.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(101)
    rows = []
    best = None
    for step in range(401):
        if step:
            reader.train()
            batch = sample(BATCH, rng)
            loss = F.cross_entropy(reader(batch.x)[0], batch.answer)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if step % 50 == 0:
            metrics = teacher_metrics(reader.eval(), validation)
            row = train_row(run, "teacher", step, 101, .003, **metrics)
            rows.append(row)
            if best is None or row["accuracy"] > best["accuracy"]:
                best = row
                weights = deepcopy(reader.state_dict())
    if best["accuracy"] < .90 or best["hit"] < .90:
        raise RuntimeError(f"Teacher failed validation: {best}")
    reader.load_state_dict(weights)
    best["selected"] = True
    save(root, best, reader)
    restored, _, _ = load(root, run["seed"], "teacher")
    if teacher_metrics(restored, validation) != {k: best[k] for k in metrics}:
        raise AssertionError("Restored teacher metrics changed")
    print(f"seed {run['seed']} teacher step {best['step']}: accuracy {best['accuracy']:.4f}, "
          f"Hit@8 {best['hit']:.4f}, both answers correct {best['swap_followed']}/{best['swap_n']}",
          flush=True)
    return rows


def index_scores(indexer, x, z):
    """Only the terminal query has a label. Its keys include the query itself."""
    q, key, weights = indexer.project(x.detach(), z.detach())
    return indexer.score(q[:, -1:], key, weights[:, -1:]).squeeze(1)


def choose(scores, k=K):
    return causal_topk(scores[:, None], k, scores.size(1) - 1).indices[:, 0]


def index_loss(scores, probs):
    """KL(mean head probabilities || index softmax) on a common support."""
    target = probs.detach().mean(1)
    return F.kl_div(scores.log_softmax(-1), target, reduction="batchmean")


def sparse_read(reader, projected, indices):
    qc, qp, latent, kp, _ = projected
    chosen = Selection(indices[:, None], torch.ones_like(indices[:, None], dtype=torch.bool))
    y, _, probs = selected_attention(reader.mla, qc[:, -1:], qp[:, -1:], latent, kp, chosen)
    return reader.readout(y[:, 0]), y[:, 0], probs[:, :, 0]


@torch.no_grad()
def validate_index(reader, indexer, validation, baseline=None):
    n = hit = correct = 0
    kl = mass = ce = subset = replaced = 0.
    for i, (x, target, answer) in enumerate(validation):
        probs = reader(x)[2] if baseline is None else baseline[i][0]
        projected = reader.mla._project_with_latent(x, 0)
        scores = index_scores(indexer, x, projected[-1])
        indices = choose(scores)
        logits, _, sparse_probs = sparse_read(reader, projected, indices)
        if baseline is not None:
            initial = baseline[i][1]
            replaced += (~(indices[:, :, None] == initial[:, None, :]).any(-1)).sum().item()
            subset += index_loss(scores.gather(1, indices), sparse_probs).item() * len(x)
        n += len(x)
        kl += index_loss(scores, probs).item() * len(x)
        hit += (indices == target[:, None]).any(1).sum().item()
        mass += probs.mean(1).gather(1, indices).sum().item()
        correct += (logits.argmax(1) == answer).sum().item()
        ce += F.cross_entropy(logits, answer, reduction="sum").item()
    metrics = dict(full_kl=kl/n, hit=hit/n, mass=mass/n, accuracy=correct/n, ce=ce/n)
    if baseline is not None:
        metrics.update(subset_kl=subset/n, replaced=replaced/(n*K))
    return metrics


def warmup(root, run, validation):
    seed = run["seed"]
    reader, _, parent = load(root, seed, "teacher")
    torch.manual_seed(seed)
    indexer = LightningIndexer(CONFIG)
    optimizer = torch.optim.AdamW(indexer.parameters(), lr=.003)
    rng = torch.Generator().manual_seed(102)
    best = None
    rows = []
    for step in range(401):
        if step:
            indexer.train()
            x = sample(BATCH, rng).x
            _, _, target = reader(x)
            z = reader.mla.q_norm(reader.mla.q_down(x))
            loss = index_loss(index_scores(indexer, x, z), target)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite full-history KL")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if step % 50 == 0:
            metrics = validate_index(reader, indexer.eval(), validation)
            row = train_row(run, "warm" if step else "initial", step, 102, 0.,
                            index_lr=.003, parent=parent["checkpoint"], **metrics)
            rows.append(row)
            if step == 0:
                save(root, row, reader, indexer)
            if best is None or row["full_kl"] < best["full_kl"]:
                best = row
                weights = deepcopy(indexer.state_dict())
    if fingerprint(reader) != parent["checkpoint"] or fingerprint(reader, indexer) == rows[0]["checkpoint"]:
        raise AssertionError("Warm-up must update only the indexer")
    indexer.load_state_dict(weights)
    best["selected"] = True
    save(root, {**best, "stage": "warm"}, reader, indexer)
    best["checkpoint"] = fingerprint(reader, indexer)
    for stage, reference in [("initial", rows[0]), ("warm", best)]:
        frozen, restored, _ = load(root, seed, stage)
        if validate_index(frozen, restored, validation) != {k: reference[k] for k in metrics}:
            raise AssertionError(f"Restored {stage} metrics changed")
    print(f"seed {seed} warm step {best['step']}: KL {rows[0]['full_kl']:.4f} -> "
          f"{best['full_kl']:.4f}, Hit@8 {rows[0]['hit']:.4f} -> {best['hit']:.4f}, "
          f"mass {best['mass']:.4f}, accuracy {best['accuracy']:.4f}", flush=True)
    return rows


def adaptation_losses(reader, indexer, batch, k=K):
    projected = reader.mla._project_with_latent(batch.x, 0)
    scores = index_scores(indexer, batch.x, projected[-1])
    indices = choose(scores, k)
    logits, _, probs = sparse_read(reader, projected, indices)
    ce = F.cross_entropy(logits, batch.answer)
    # The indices are discrete. The index loss needs the original differentiable scores.
    kl = index_loss(scores.gather(1, indices), probs)
    return ce, kl


def adapt(root, run, validation):
    seed = run["seed"]
    frozen, warm, parent = load(root, seed, "warm")
    baseline = []
    for batch in validation:
        x = batch.x
        z = frozen.mla.q_norm(frozen.mla.q_down(x))
        baseline.append((frozen(x)[2], choose(index_scores(warm, x, z))))
    rows = []
    for stage in ("backbone", "joint"):
        reader = deepcopy(frozen).requires_grad_(True)
        indexer = deepcopy(warm).requires_grad_(stage == "joint")
        rng = torch.Generator().manual_seed(103)
        main_opt = torch.optim.AdamW(reader.parameters(), lr=.0003)
        index_opt = torch.optim.AdamW(indexer.parameters(), lr=.001) if stage == "joint" else None
        for step in range(201):
            if step:
                reader.train()
                indexer.train(index_opt is not None)
                ce, kl = adaptation_losses(reader, indexer, sample(BATCH, rng))
                if not torch.isfinite(ce + kl):
                    raise ValueError("Non-finite adaptation loss")
                main_opt.zero_grad(set_to_none=True)
                ce.backward()
                if index_opt:
                    index_opt.zero_grad(set_to_none=True)
                    kl.backward()
                    index_opt.step()
                main_opt.step()
            if step % 50 == 0:
                metrics = validate_index(reader.eval(), indexer.eval(), validation, baseline)
                row = train_row(run, stage, step, 103, .0003, index_lr=.001 if index_opt else 0.,
                                parent=parent["checkpoint"], selected=step == 200, **metrics)
                if step == 0 and (row["replaced"] or row["accuracy"] != parent["accuracy"]):
                    raise AssertionError("Adaptation did not start from the warm checkpoint")
                rows.append(row)
        if (fingerprint(indexer) == fingerprint(warm)) != (stage == "backbone"):
            raise AssertionError("Unexpected update to the indexer")
        if fingerprint(reader) == fingerprint(frozen):
            raise AssertionError("No adaptation of the reader")
        save(root, row, reader, indexer)
        print(f"seed {seed} {stage} step 200: subset KL {row['subset_kl']:.4f}, "
              f"Hit@8 {row['hit']:.4f}, mass {row['mass']:.4f}, "
              f"accuracy {row['accuracy']:.4f}, replaced {row['replaced']:.4f}", flush=True)
    return rows


def train(args):
    validation = list(batches(201, 1024))
    rows = []
    for seed in args.seeds:
        run = metadata(args.device, seed, CONFIG)
        rows.extend(train_teacher(args.output_dir, run, validation))
        rows.extend(warmup(args.output_dir, run, validation))
        rows.extend(adapt(args.output_dir, run, validation))
    write_rows(args.output_dir / "training.csv", rows)
