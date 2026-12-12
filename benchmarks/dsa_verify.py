"""Check candidate selection and sparse execution against full explicit attention."""

import torch

from mla import DSA, MLA, LightningIndexer, Selection
from .common import metadata, write_rows
from .verify import ATOL, RTOL, chunk_schedules


def masked_reference(mla, x, selection):
    """Materialize every main head K/V. Apply the subset mask before normalization."""
    qc, qp, latent, kp = mla._project(x, 0)
    keys, values = mla._expand_kv(latent)
    content = torch.einsum("bthd,bshd->bhts", qc, keys)
    position = torch.einsum("bthd,bsd->bhts", qp, kp)
    batch, length = x.shape[:2]
    keep = x.new_zeros((batch, length, length), dtype=torch.bool)
    indices, valid = selection
    b, t, slot = valid.nonzero(as_tuple=True)
    keep[b, t, indices[b, t, slot]] = True
    logits = ((content + position) * mla.scale).masked_fill(~keep.tril()[:, None], -torch.inf)
    probs = logits.softmax(-1)
    heads = torch.einsum("bhts,bshv->bthv", probs, values)
    output = mla.out(heads.flatten(2))
    gather = indices[:, None].expand(-1, mla.config.heads, -1, -1)
    return (output, logits.gather(-1, gather).masked_fill(~valid[:, None], -torch.inf),
            probs.gather(-1, gather).masked_fill(~valid[:, None], 0))


def oracle(scores, k):
    """Independently stable-sort every visible prefix, then order the set by time."""
    length = scores.size(-1)
    future = torch.ones_like(scores, dtype=torch.bool).triu(1)
    ranked = scores.masked_fill(future, -torch.inf).sort(descending=True, stable=True)
    chosen = ranked.indices[..., :k].sort().values
    valid = chosen <= torch.arange(length, device=scores.device)[:, None]
    gaps = ranked.values[:, k:, k - 1] - ranked.values[:, k:, k] if k < length else None
    return Selection(chosen.masked_fill(~valid, 0), valid), gaps


def check_pair(result, expected, selection, dense):
    errors = {}
    first = ""
    for label, actual, target in (
        ("positions", result.selection.indices, selection.indices),
        ("valid", result.selection.valid, selection.valid),
        ("logit", result.logits, expected[1]),
        ("prob", result.probs, expected[2]),
        ("output", result.output, expected[0]),
        ("dense", result.output, dense),
    ):
        if target is None:
            errors["max_abs_dense"] = ""
            continue
        if actual.is_floating_point():
            ok = torch.isclose(actual, target, rtol=RTOL, atol=ATOL)
            diff = torch.where(actual == target, 0., (actual - target).abs())
            errors["max_abs_" + label] = diff.max().item()
        else:
            ok = actual == target
        if not first and not ok.all():
            first = f"{label} {(~ok).nonzero()[0].tolist()}"
    return {**errors, "first_failure": first, "passed": not first}


@torch.inference_mode()
def verify_seed(seed, device):
    torch.manual_seed(seed)
    mla = MLA().eval().to(device)
    indexer = LightningIndexer(mla.config).eval().to(device)
    run = metadata(device, seed, mla.config)
    for batch in (1, 2):
        for length in (1, 17, 128):
            x = torch.randn(batch, length, mla.config.dim, device=device)
            dense = mla(x)
            z = mla.q_norm(mla.q_down(x))
            scores = indexer.score(*indexer.project(x, z))
            for k in sorted({1, 8, length, length + 1}):
                model = DSA(mla, indexer, k).eval()
                selection, gaps = oracle(scores, k)
                expected = masked_reference(mla, x, selection)
                base = {**run, "index_heads": indexer.heads, "index_dim": indexer.head_dim,
                        "batch_size": batch, "length": length, "k": k,
                        "min_gap": gaps.min().item() if gaps is not None else "",
                        "ties": int((gaps == 0).sum()) if gaps is not None else 0,
                        "rtol": RTOL, "atol": ATOL}
                for schedule, sizes in chunk_schedules(length):
                    cache = model.allocate_cache(batch, length)
                    chunks = [model.forward_chunk(part, cache, details=True)
                              for part in x.split(sizes, dim=1)]
                    if cache.length != length:
                        raise AssertionError("Incomplete DSA prefix")
                    # Early cached chunks may have fewer than k physical slots.
                    width = min(length, k)

                    def join(tensors, axis, fill=0):
                        return torch.cat([torch.nn.functional.pad(t, (0, width - t.size(-1)), value=fill)
                                          for t in tensors], dim=axis)

                    chosen = Selection(join([p.selection.indices for p in chunks], 1),
                                       join([p.selection.valid for p in chunks], 1))
                    result = chunks[0]._replace(output=torch.cat([p.output for p in chunks], 1),
                                                logits=join([p.logits for p in chunks], 2, -torch.inf),
                                                probs=join([p.probs for p in chunks], 2),
                                                selection=chosen, scores=None)
                    yield {**base, "schedule": schedule,
                           **check_pair(result, expected, selection, dense if k >= length else None)}


def verify(args):
    records = [row for seed in args.seeds for row in verify_seed(seed, args.device)]
    write_rows(args.output_dir / "verify.csv", records)
    failures = [r for r in records if not r["passed"]]
    worst = max(r["max_abs_output"] for r in records)
    print(f"{len(records) - len(failures)}/{len(records)} passed, max output error {worst:.6g}")
    if failures:
        raise SystemExit(f"First failing case: {failures[0]}")
