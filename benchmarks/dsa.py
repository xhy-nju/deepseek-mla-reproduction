"""Reproduce DeepSeek Sparse Attention on CPU."""

import argparse
from pathlib import Path

import torch

from .dsa_verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for run in (verify,):
        sub = commands.add_parser(run.__name__)
        sub.set_defaults(run=run)
        sub.add_argument("--device", choices=["cpu"], default="cpu", type=str)
        sub.add_argument("--output-dir", type=Path, default=Path("results/dsa"))
        sub.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 42])
    args = parser.parse_args()
    args.device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.run(args)


if __name__ == "__main__":
    main()
