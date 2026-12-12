"""Reproduce DeepSeek Sparse Attention on CPU."""

import argparse
from pathlib import Path

import torch

from .dsa_verify import verify
from .dsa_train import train
from .dsa_quality import evaluate
from .dsa_profile import profile


def plot(args):
    from .dsa_plot import plot as draw
    draw(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for run in (verify, train, evaluate, profile, plot):
        sub = commands.add_parser(run.__name__)
        sub.set_defaults(run=run)
        sub.add_argument("--device", choices=["cpu"], default="cpu")
        sub.add_argument("--output-dir", type=Path, default=Path("results/dsa"))
        if run in (verify, train, evaluate):
            sub.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 42])
        elif run == profile:
            sub.add_argument("--quick", action="store_true", help="only B=1, P=128, k=32")
    args = parser.parse_args()
    args.device = torch.device(args.device)
    if hasattr(args, "seeds") and len(set(args.seeds)) != len(args.seeds):
        parser.error("Specify each model seed only once")
    torch.set_num_threads(3 if args.run in (train, evaluate) else 1)
    torch.set_num_interop_threads(1)
    args.run(args)


if __name__ == "__main__":
    main()
