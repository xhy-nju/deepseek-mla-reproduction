"""Time prompt prefill and one-token decoding on an identical prefix."""

from statistics import median, quantiles
from time import perf_counter_ns

import torch

from mla import MLA, MLAConfig
from .common import (
    COLORS, LABELS, MODES, metadata, parser, positive_int, read_rows, setup, write_rows,
)


def time_chunk(model, x, cache):
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    start = perf_counter_ns()
    model.forward_chunk(x, cache)
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    return (perf_counter_ns() - start) / 1_000_000


def summarize(samples):
    p90 = (quantiles(samples, n=10, method="inclusive")[8]
           if len(samples) > 1 else samples[0])
    return median(samples), p90


def measure_pair(model, prefix, token, warmup, repeats):
    batch, length, _ = prefix.shape
    caches = {
        mode: model.allocate_cache(mode, batch, length + 1, prefix.dtype, prefix.device)
        for mode in MODES
    }
    samples = {(mode, phase): [] for mode in MODES for phase in ("prefill", "decode")}
    for trial in range(-warmup, repeats):
        # Each recorded pair sees the same model/input. Alternate which mode goes first.
        order = MODES if trial % 2 == 0 else reversed(MODES)
        for mode in order:
            cache = caches[mode]
            cache.reset()
            prefill = time_chunk(model, prefix, cache)
            if cache.length != length:
                raise AssertionError(f"prefill produced length {cache.length}; expected {length}")
            decode = time_chunk(model, token, cache)
            if cache.length != length + 1:
                raise AssertionError("decode did not append exactly one token")
            if trial >= 0:
                samples[mode, "prefill"].append(prefill)
                samples[mode, "decode"].append(decode)
    return samples


@torch.inference_mode()
def measure(args):
    device = setup(args)
    config = MLAConfig()
    model = MLA(config).to(device=device, dtype=torch.float32).eval()
    context = metadata(device, args.seed, config)
    rows = []
    for batch in args.batches:
        for length in args.lengths:
            # A case also reproduces when selected in isolation with --lengths/--batches.
            generator = torch.Generator(device=device).manual_seed(args.seed)
            prefix = torch.randn(batch, length, config.dim, dtype=torch.float32,
                                 device=device, generator=generator)
            token = torch.randn(batch, 1, config.dim, dtype=torch.float32,
                                device=device, generator=generator)
            samples = measure_pair(model, prefix, token, args.warmup, args.repeats)
            for (mode, phase), times in samples.items():
                midpoint, p90 = summarize(times)
                row = {
                    "batch": batch, "prefix_length": length, "capacity": length + 1,
                    "mode": mode, "phase": phase, "warmup": args.warmup,
                    "repeats": len(times), "median_ms": f"{midpoint:.7f}",
                    "p90_ms": f"{p90:.7f}",
                }
                row.update(context)
                row.update({f"sample_{i}_ms": f"{value:.6f}"
                            for i, value in enumerate(times, start=1)})
                rows.append(row)
    return rows


def plot(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_rows(path)
    batches = sorted({int(row["batch"]) for row in rows})
    fig, axes = plt.subplots(len(batches), 2, figsize=(9, 2.9 * len(batches) + 0.6),
                             squeeze=False, layout="constrained")
    for batch, panels in zip(batches, axes):
        for phase, ax in zip(("prefill", "decode"), panels):
            for mode in MODES:
                records = [r for r in rows if int(r["batch"]) == batch
                           and r["phase"] == phase and r["mode"] == mode]
                records.sort(key=lambda r: int(r["prefix_length"]))
                lengths, midpoints, upper = [], [], []
                for row in records:
                    samples = [float(row[f"sample_{i}_ms"])
                               for i in range(1, int(row["repeats"]) + 1)]
                    midpoint, p90 = summarize(samples)
                    lengths.append(int(row["prefix_length"]))
                    midpoints.append(midpoint)
                    upper.append(p90 - midpoint)
                ax.errorbar(lengths, midpoints, yerr=([0] * len(upper), upper),
                            marker="o", markersize=4, capsize=3, color=COLORS[mode],
                            label=LABELS[mode])
            ax.set(title=f"{phase.capitalize()}, B = {batch}", xlabel="Prompt length (tokens)",
                   ylabel="Latency (ms)", yscale="log")
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Median latency with upper bars at P90")
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def main():
    cmd = parser(__doc__)
    cmd.add_argument("--warmup", type=int, default=10)
    cmd.add_argument("--repeats", type=positive_int, default=50)
    args = cmd.parse_args()
    if args.warmup < 0:
        cmd.error("--warmup must be non-negative")
    path = args.output_dir / "latency.csv"
    if not args.plot_only:
        rows = measure(args)
        write_rows(path, rows)
        print(f"Saved {len(rows)} latency records with {args.repeats} samples each to {path}")
    plot(path)


if __name__ == "__main__":
    main()
