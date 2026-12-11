"""Measure occupied and reserved KV storage against the per-token formula."""

import torch

from mla import MLA, MLAConfig
from .common import COLORS, LABELS, MODES, metadata, parser, read_rows, setup, write_rows


def snapshot(cache, bytes_per_step, length, batch, mode, experiment):
    expected_used = length * bytes_per_step
    expected_reserved = cache.capacity * bytes_per_step
    used, reserved = cache.used_bytes, cache.allocated_bytes
    if (cache.length, used, reserved) != (length, expected_used, expected_reserved):
        raise AssertionError(
            f"{experiment} {mode} B={batch} T={length}: "
            f"length/used/reserved={(cache.length, used, reserved)}, "
            f"expected={(length, expected_used, expected_reserved)}"
        )
    return {
        "experiment": experiment, "batch": batch, "mode": mode,
        "length": length, "capacity": cache.capacity,
        "used_bytes": used, "allocated_bytes": reserved,
        "theoretical_used_bytes": expected_used,
        "theoretical_allocated_bytes": expected_reserved,
    }


@torch.inference_mode()
def measure(args):
    device = setup(args)
    config = MLAConfig()
    model = MLA(config).to(device=device, dtype=torch.float32).eval()
    context = metadata(device, args.seed, config)
    rows = []
    capacity = max(args.lengths)
    checkpoints = set(args.lengths)
    for batch in args.batches:
        x = torch.randn(batch, capacity, config.dim, dtype=torch.float32, device=device)
        for mode in MODES:
            content = (config.heads * (config.key_dim + config.value_dim)
                       if mode == "explicit" else config.kv_rank)
            bytes_per_step = batch * (content + config.rope_dim) * x.element_size()
            for length in args.lengths:
                cache = model.allocate_cache(mode, batch, length, x.dtype, device)
                model.forward_chunk(x[:, :length], cache)
                row = snapshot(cache, bytes_per_step, length, batch, mode, "exact_capacity")
                rows.append(row | context)

            cache = model.allocate_cache(mode, batch, capacity, x.dtype, device)
            for length in range(capacity + 1):
                if length:
                    model.forward_chunk(x[:, length - 1:length], cache)
                row = snapshot(cache, bytes_per_step, length, batch, mode, "fixed_capacity")
                if length == 0 or length in checkpoints:
                    rows.append(row | context)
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
        for ax, experiment in zip(panels, ("exact_capacity", "fixed_capacity")):
            for mode in MODES:
                points = [r for r in rows if int(r["batch"]) == batch and
                          r["experiment"] == experiment and r["mode"] == mode]
                points.sort(key=lambda r: int(r["length"]))
                lengths = [int(r["length"]) for r in points]
                used = [int(r["used_bytes"]) / 2**20 for r in points]
                ax.plot(lengths, used, color=COLORS[mode], marker="o", markersize=4,
                        label=LABELS[mode])
                if experiment == "fixed_capacity":
                    reserved = [int(r["allocated_bytes"]) / 2**20 for r in points]
                    ax.plot(lengths, reserved, color=COLORS[mode], linestyle="--")
            description = ("Capacity equals length" if experiment == "exact_capacity"
                           else "Fixed capacity (dashes = reserved)")
            ax.set(title=f"{description}, B = {batch}", xlabel="Valid length (tokens)",
                   ylabel="KV storage (MiB)", ylim=(0, None))
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False)
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def main():
    args = parser(__doc__).parse_args()
    path = args.output_dir / "cache.csv"
    if not args.plot_only:
        rows = measure(args)
        write_rows(path, rows)
        print(f"Cache storage matched both formulas. Saved {len(rows)} checkpoints to {path}")
    plot(path)


if __name__ == "__main__":
    main()
