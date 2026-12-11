"""Compare every output coordinate with the full-sequence FP32 reference."""

import argparse
from pathlib import Path

import torch

from mla import MLA, MLAConfig
from .common import MODES, metadata, write_rows


RTOL = 1e-4
ATOL = 1e-5


def chunk_schedules(length):
    yield "full", (length,)
    if length > 1:
        yield "token", (1,) * length
    if length == 17:
        yield "5+7+5", (5, 7, 5)
        yield "15+1+1", (15, 1, 1)


@torch.inference_mode()
def verify_seed(seed, device):
    torch.manual_seed(seed)
    config = MLAConfig()
    model = MLA(config).to(device=device, dtype=torch.float32).eval()
    run = metadata(device, seed, config)
    for batch in (1, 2):
        for length in (1, 17, 128):
            x = torch.randn(batch, length, config.dim, device=device)
            expected = model.forward_full(x)
            for mode in MODES:
                for schedule, sizes in chunk_schedules(length):
                    cache = model.allocate_cache(mode, batch, length, x.dtype, x.device)
                    chunks = [model.forward_chunk(part, cache) for part in x.split(sizes, dim=1)]
                    actual = torch.cat(chunks, dim=1)
                    if actual.shape != expected.shape or cache.length != length:
                        raise RuntimeError(f"shape or cache length mismatch: {seed=} {schedule=} {mode=}")
                    err = (actual - expected).abs()
                    b, t, d = torch.unravel_index(err.argmax(), err.shape)
                    yield {
                        **run, "batch_size": batch, "length": length, "mode": mode,
                        "schedule": schedule,
                        "rtol": RTOL, "atol": ATOL, "max_abs": err.max().item(),
                        "mean_abs": err.mean().item(), "worst_batch": b.item(),
                        "worst_token": t.item(), "worst_feature": d.item(),
                        "passed": torch.allclose(actual, expected, rtol=RTOL, atol=ATOL),
                    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, help="test one seed (default: 0, 1 and 42)")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seeds = (0, 1, 42) if args.seed is None else (args.seed,)
    records = [r for seed in seeds for r in verify_seed(seed, torch.device(args.device))]
    path = args.output_dir / "verify.csv"
    write_rows(path, records)
    print("mode      cases   max_abs")
    for mode in MODES:
        rows = [row for row in records if row["mode"] == mode]
        print(f"{mode:8s}  {len(rows):5d}   {max(r['max_abs'] for r in rows):.6e}")
    failures = [r for r in records if not r["passed"]]
    print(f"{len(records) - len(failures)}/{len(records)} passed; raw errors in {path}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
