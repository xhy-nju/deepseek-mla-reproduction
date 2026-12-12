"""Regenerate training, retrieval and resource figures from the archived CSVs."""

from collections import defaultdict
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import read_rows


TEAL = "#09706C"
PURPLE = "#7854A0"
BLUE = "#397AB2"
ORANGE = "#B56A26"
GRAY = "#62727A"
STRATEGIES = {
    "warm": ("Trained index", TEAL, "o", "-"),
    "oracle": ("Teacher top-k", PURPLE, "^", "--"),
    "initial": ("Untrained index", BLUE, "D", ":"),
    "recent": ("Recent", ORANGE, "s", "-."),
    "random": ("Random", GRAY, "x", "--"),
}


def curve(ax, rows, xfield, value, label, color, marker="o", linestyle="-"):
    """Each input row supplies one model seed's result for a given x."""
    groups = defaultdict(list)
    for row in rows:
        groups[int(row[xfield])].append(value(row))
    xs = sorted(groups)
    ys = [mean(groups[x]) for x in xs]
    errors = [stdev(groups[x]) if len(groups[x]) > 1 else 0 for x in xs]
    ax.errorbar(xs, ys, yerr=errors, color=color, marker=marker, linestyle=linestyle,
                markersize=4, linewidth=1.7, elinewidth=1, capsize=2, label=label)


def model_note(row):
    precision = row["dtype"].replace("float", "fp").upper()
    threads = "1 intra-op thread" if row["threads"] == "1" else f"{row['threads']} intra-op threads"
    return (f"{row['device'].upper()}, {precision}  ·  {threads}  ·  Hidden size {row['dim']}"
            f"  ·  {row['heads']} MLA heads  ·  {row['index_heads']} index heads × {row['index_dim']} dimensions")


def save(fig, path, title, note, *, config, legend):
    fig.suptitle(title, y=.98, fontsize=15, fontweight="semibold")
    fig.text(.5, .875, f"{model_note(config)}\n{note}", ha="center", va="center",
             fontsize=9, linespacing=1.45)
    handles, labels = legend
    fig.legend(handles, labels, loc="lower center", ncols=len(labels), frameon=False)
    fig.tight_layout(rect=(0, .12, 1, .91), w_pad=1.6)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def seed_note(rows):
    count = len({r["seed"] for r in rows})
    return f"mean ± 1 sample SD across {count} model seeds" if count > 1 else "one model seed"


def training_figure(root):
    rows = read_rows(root / "training.csv")
    groups = defaultdict(list)
    for row in rows:
        groups[row["stage"]].append(row)
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.0))
    for field, label, color in (("accuracy", "Answer accuracy", BLUE), ("hit", "Teacher Hit@8", PURPLE)):
        curve(axes[0], groups["teacher"], "step", lambda r: 100 * float(r[field]), label, color)
    curve(axes[1], groups["initial"] + groups["warm"], "step", lambda r: float(r["full_kl"]),
          "Index warm-up KL", TEAL)
    for stage, label, color in (("backbone", "Adapt reader only", GRAY),
                                ("joint", "Adapt reader + index", ORANGE)):
        curve(axes[2], groups[stage], "step", lambda r: float(r["subset_kl"]), label, color)
    for ax, title, ylabel in zip(axes, ("Dense teacher", "Index warm-up", "Sparse adaptation"),
                                 ("Validation rate (%)", "Full-history KL (nats)", "Selected-set KL (nats)")):
        ax.set(title=title, xlabel="Training step", ylabel=ylabel)
    axes[0].set_ylim(-3, 105)
    handles, labels = [], []
    for ax in axes:
        lines, names = ax.get_legend_handles_labels()
        handles.extend(lines)
        labels.extend(names)
    note = (f"64 records per query  ·  k = 8  ·  {int(rows[0]['samples']):,} validation examples"
            f"  ·  {seed_note(rows)}")
    save(fig, root / "training.png", "Learning to retrieve a record", note, config=rows[0],
         legend=(handles, labels))


def quality_figure(root):
    rows = [r for r in read_rows(root / "quality.csv") if r["split"] == "test" and r["distance"] == "all"]
    groups = defaultdict(list)
    for row in rows:
        groups[row["strategy"]].append(row)
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.0))
    for ax, field, title in zip(axes, ("hits", "mass_sum", "correct"),
                                ("Evidence hit rate", "Teacher attention retained", "Answer accuracy")):
        for strategy, style in STRATEGIES.items():
            curve(ax, groups[strategy], "k", lambda r: 100 * float(r[field]) / int(r["n"]), *style)
        budgets = sorted({int(r["k"]) for r in groups["warm"]})
        ax.set(xscale="log", xticks=budgets, xticklabels=budgets, ylim=(-4, 105), ylabel="Percent",
               title=title, xlabel="Candidate budget (k)")
        ax.minorticks_off()
    dense = mean(100 * float(r["correct"]) / int(r["n"]) for r in groups["dense"])
    axes[-1].axhline(dense, color="black", linestyle=":", lw=1.2, label="Dense accuracy")
    note = (f"Frozen teacher  ·  64 records + 1 query  ·  {int(rows[0]['n']):,} test examples"
            f"  ·  {seed_note(rows)}")
    save(fig, root / "quality.png", "Retrieval quality across candidate budgets", note, config=rows[0],
         legend=axes[-1].get_legend_handles_labels())


def profile_figure(root):
    rows = [r for r in read_rows(root / "profile.csv")
            if r["setup"] == "synthetic" and int(r["batch"]) == 1 and int(r["k"]) == 32]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.0))
    for path, label, color, marker in (("latent", "Dense MLA", GRAY, "s"), ("dsa", "DSA", TEAL, "o")):
        for ax, phase in zip(axes[:2], ("prefill", "decode")):
            points = sorted((r for r in rows if r["path"] == path and r["phase"] == phase),
                            key=lambda r: int(r["prefix_length"]))
            xs = [int(r["prefix_length"]) for r in points]
            med = [float(r["median_ms"]) for r in points]
            upper = [float(r["p90_ms"]) - m for r, m in zip(points, med)]
            ax.errorbar(xs, med, yerr=([0] * len(xs), upper), color=color, marker=marker, label=label,
                        markersize=5, capsize=3)
            if phase == "decode":
                axes[2].plot(xs, [int(r["used_bytes"]) / 2**20 for r in points],
                             color=color, marker=marker, markersize=5, label=label)
    lengths = sorted({int(r["prefix_length"]) for r in rows})
    for ax, title in zip(axes, ("Prompt prefill", "Single-token decode", "KV cache after decode")):
        ax.set(xscale="log", xticks=lengths, xticklabels=lengths, xlabel="Prefix length (tokens)", title=title)
        ax.minorticks_off()
    for ax in axes[:2]:
        ax.set(yscale="log", ylabel="Latency (ms)")
    axes[2].set(ylabel="Occupied storage (MiB)", ylim=(0, None))
    note = (f"Synthetic inputs  ·  B = 1, k = 32  ·  {rows[0]['repeats']} timed runs per point"
            "  ·  latency points show the median and upper bars show P90")
    save(fig, root / "profile.png", "Context length, latency and cache size", note, config=rows[0],
         legend=axes[2].get_legend_handles_labels())


def plot(args):
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "axes.grid.axis": "y", "axes.axisbelow": True, "grid.alpha": .2,
                         "font.size": 9, "axes.titlesize": 11, "legend.fontsize": 8}):
        training_figure(args.output_dir)
        quality_figure(args.output_dir)
        profile_figure(args.output_dir)
