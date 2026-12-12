"""Shared command-line settings and measurement provenance."""

import argparse
import csv
import platform
import subprocess
from pathlib import Path

import torch

from mla import MLAConfig


MODES = ("explicit", "latent")
COLORS = {"explicit": "#963F25", "latent": "#176476"}
LABELS = {"explicit": "Explicit K/V", "latent": "Latent cache"}
ROOT = Path(__file__).resolve().parents[1]


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parser(description):
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    result.add_argument("--lengths", type=positive_int, nargs="+",
                        default=[16, 64, 128, 256, 512, 1024])
    result.add_argument("--batches", type=positive_int, nargs="+", default=[1, 4])
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--output-dir", type=Path, default=Path("results"))
    result.add_argument("--plot-only", action="store_true",
                        help="redraw the figure from the existing CSV")
    return result


def setup(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this environment")
    args.lengths = sorted(set(args.lengths))
    args.batches = sorted(set(args.batches))
    return torch.device(args.device)


def cpu_name():
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            field, _, value = line.partition(":")
            if field.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def git_output(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def metadata(device, seed, config: MLAConfig):
    revision = git_output("rev-parse", "HEAD")
    changes = git_output("status", "--porcelain")
    return {
        "device": str(device),
        "cpu": cpu_name(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "",
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "dtype": "float32",
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "seed": seed,
        "dim": config.dim,
        "heads": config.heads,
        "key_dim": config.key_dim,
        "value_dim": config.value_dim,
        "rope_dim": config.rope_dim,
        "kv_rank": config.kv_rank,
        "q_rank": config.q_rank,
        "git_commit": revision or "unknown",
        "git_dirty": "unknown" if changes is None else bool(changes),
    }


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))
