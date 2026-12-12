"""Paired CPU timings and KV/working-tensor accounting for latent MLA and DSA."""

from collections import defaultdict
from contextlib import ExitStack
import json
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import torch

from mla import DSA, MLA, LightningIndexer
import mla.dsa as kernels
from .common import metadata, write_rows
from .dsa_train import fingerprint, load
from .latency import summarize
from .retrieval import batches


BLOCK, WARMUP, REPEATS = 128, 10, 50
PATHS = ("latent", "dsa")
CASES = [(1, p, 32) for p in (128, 512, 1024, 4096)] + [
    (1, 1024, 8), (1, 1024, 128), (4, 1024, 32),
]


def time_phase(model, chunks, cache):
    start = perf_counter_ns()
    for chunk in chunks:
        model.forward_chunk(chunk, cache)
    return (perf_counter_ns() - start) / 1e6


def sample_latencies(models, caches, prefix, token):
    timings = {(path, phase): [] for path in PATHS for phase in ("prefill", "decode")}
    chunks = prefix.split(BLOCK, 1)
    for trial in range(-WARMUP, REPEATS):
        for path in (PATHS if trial % 2 == 0 else reversed(PATHS)):
            cache = caches[path]
            cache.reset()
            prefill = time_phase(models[path], chunks, cache)
            if cache.length != prefix.size(1):
                raise AssertionError("Incorrect prefill length")
            decode = time_phase(models[path], (token,), cache)
            if cache.length != prefix.size(1) + 1:
                raise AssertionError("Incorrect decode length")
            if trial >= 0:
                timings[path, "prefill"].append(prefill)
                timings[path, "decode"].append(decode)
    return timings


def snapshot(cache, length, bytes_per_position):
    used, allocated = cache.used_bytes, cache.allocated_bytes
    if (cache.length, used, allocated) != (
        length, length * bytes_per_position, cache.capacity * bytes_per_position
    ):
        raise AssertionError("Cache length or storage disagrees with tensor budget")
    return {"length": length, "used_bytes": used, "allocated_bytes": allocated}


def diagnose(model, chunks, cache, path, k, heads):
    """Replay the actual kernels off the timing path. Retain metadata, never outputs."""
    stages = defaultdict(float)
    workspace = {}
    selected = 0
    computed = 0

    def watch(owner, method, stage, names=()):
        original = getattr(owner, method)

        def observed(*args, **kwargs):
            nonlocal selected, computed
            start = perf_counter_ns()
            result = original(*args, **kwargs)
            stages[stage] += (perf_counter_ns() - start) / 1e6
            outputs = result if isinstance(result, tuple) else (result,)
            for name, tensor in zip(names, outputs):
                if not name:
                    continue
                workspace[name] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                                   "bytes": tensor.numel() * tensor.element_size()}
                if name == "valid":
                    selected += int(tensor.sum())
                if name == "main_probs":
                    computed += tensor.numel()
            return result
        return patch.object(owner, method, observed)

    start = cache.length
    dense_pairs = valid_pairs = padded_slots = 0
    batch = chunks[0].size(0)
    with ExitStack() as hooks:
        if path == "dsa":
            hooks.enter_context(watch(model.mla, "_project_with_latent", "main_projection"))
            hooks.enter_context(watch(model.indexer, "project", "index_projection"))
            hooks.enter_context(watch(model.indexer, "score", "index_score", ("index_scores",)))
            hooks.enter_context(watch(kernels, "causal_topk", "topk", ("indices", "valid")))
            hooks.enter_context(watch(kernels, "gather_candidates", "gather",
                                      ("candidate_latent", "candidate_position")))
            hooks.enter_context(watch(kernels, "attention_from_candidates", "main_attention",
                                      (None, "main_logits", "main_probs")))
        else:
            hooks.enter_context(watch(model, "_probabilities", "probabilities", ("main_probs",)))
        for chunk in chunks:
            q = chunk.size(1)
            end = start + q
            model.forward_chunk(chunk, cache)
            if cache.length != end:
                raise AssertionError("Append did not advance by the chunk length")
            visible = range(start + 1, end + 1)
            dense_pairs += sum(visible)
            if path == "dsa":
                valid_pairs += sum(min(s, k) for s in visible)
                padded_slots += q * min(k, end)
            else:
                valid_pairs += sum(visible)
                padded_slots += q * end
            start = end
    if computed != batch * heads * padded_slots:
        raise AssertionError("Unexpected main attention width")
    if path == "dsa" and selected != batch * valid_pairs:
        raise AssertionError("Unexpected effective candidate count")
    return {
        "dense_pairs": dense_pairs, "valid_pairs": valid_pairs, "padded_slots": padded_slots,
        "candidate_ratio": valid_pairs / dense_pairs, "workspace_json": json.dumps(workspace),
        "stage_ms_json": json.dumps(stages),
    }


def profile_case(mla, indexer, x, k, context):
    batch, capacity, _ = x.shape
    length = capacity - 1
    prefix, token = x[:, :length].contiguous(), x[:, length:].contiguous()
    sparse = DSA(mla, indexer, k).eval()
    models = {"latent": mla, "dsa": sparse}
    caches = {"latent": mla.allocate_cache("latent", batch, capacity),
              "dsa": sparse.allocate_cache(batch, capacity)}
    timings = sample_latencies(models, caches, prefix, token)
    rows = []
    for path, model in models.items():
        cache = caches[path]
        cfg = mla.config
        width = cfg.kv_rank + cfg.rope_dim + (indexer.head_dim if path == "dsa" else 0)
        stride = batch * width * x.element_size()
        cache.reset()
        lifecycle = {"empty": snapshot(cache, 0, stride)}
        half = capacity // 2
        for chunk in prefix[:, :half].split(BLOCK, 1):
            model.forward_chunk(chunk, cache)
        lifecycle["half"] = snapshot(cache, half, stride)
        cache.reset()
        for phase, chunks in (("prefill", prefix.split(BLOCK, 1)), ("decode", (token,))):
            diagnostics = diagnose(model, chunks, cache, path, k, cfg.heads)
            state = snapshot(cache, length if phase == "prefill" else capacity, stride)
            if phase == "decode":
                lifecycle["full"] = state
                cache.reset()
                lifecycle["reset"] = snapshot(cache, 0, stride)
            samples = timings[path, phase]
            midpoint, p90 = summarize(samples)
            rows.append({
                **context, "batch": batch, "prefix_length": length, "k": k, "path": path,
                "phase": phase, "capacity": capacity, "block_size": BLOCK,
                "index_heads": indexer.heads, "index_dim": indexer.head_dim,
                "warmup": WARMUP, "repeats": len(samples), "samples_ms": json.dumps(samples),
                "median_ms": midpoint, "p90_ms": p90,
                "speedup": median(timings["latent", phase]) / median(timings["dsa", phase]),
                **state, "theory_used_bytes": state["length"] * stride,
                "theory_allocated_bytes": capacity * stride,
                "lifecycle_json": json.dumps(lifecycle) if phase == "decode" else "",
                "workspace_scope": "last query block; named tensor numel * element_size; logical bytes",
                "stage_scope": "one independent replay; cumulative named kernel calls (ms)",
                **diagnostics,
            })
    return rows


@torch.inference_mode()
def profile(args):
    if (args.device.type != "cpu" or torch.get_num_threads() != 1
            or torch.get_num_interop_threads() != 1):
        raise ValueError("The paired profile requires CPU and one intra/inter-op thread")
    torch.manual_seed(0)
    mla = MLA().eval()
    indexer = LightningIndexer(mla.config).eval()
    run = metadata(args.device, 0, mla.config)
    context = {**run, "setup": "synthetic", "data_seed": 0, "stage": "initial",
               "checkpoint": fingerprint(mla, indexer)}
    rows = []
    for batch, length, k in (CASES[:1] if args.quick else CASES):
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(batch, length + 1, mla.config.dim, generator=generator)
        rows.extend(profile_case(mla, indexer, x, k, context))
    if not args.quick:
        reader, indexer, checkpoint = load(args.output_dir, 0, "warm")
        run = metadata(args.device, 0, reader.mla.config)
        context = {**run, "setup": "retrieval", "data_seed": 301, "stage": "warm",
                   "checkpoint": checkpoint["checkpoint"]}
        x = next(batches(301, 2048)).x[:1]
        rows.extend(profile_case(reader.mla, indexer, x, 8, context))
    path = args.output_dir / "profile.csv"
    write_rows(path, rows)
    print(f"Saved {len(rows)} paired phase records to {path}")
