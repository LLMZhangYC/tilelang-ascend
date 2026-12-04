"""Measure the two full-length branches, with inputs already resident on the NPU."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch_npu
from golden import mrope_tables, pixelumm_split_norm_rope_golden
from split_norm_rope import split_norm_rope
from validate import compare, native_chunked


def measure(fn, repeats):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    initial = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    durations = []
    for _ in range(repeats):
        a = torch.npu.Event(enable_timing=True)
        b = torch.npu.Event(enable_timing=True)
        a.record()
        y = fn()
        b.record()
        b.synchronize()
        durations.append(a.elapsed_time(b))
        del y
    return dict(
        median_ms=statistics.median(durations),
        samples_ms=durations,
        peak_above_inputs_MiB=(torch.npu.max_memory_allocated() - initial) / 2**20,
    )


def run(profile_dir):
    results = {}
    weights = [torch.randn(64, device="npu") for _ in range(4)]
    for grid in ((1, 1, 384), (1, 1, 2432), (10, 44, 80)):
        length = grid[0] * grid[1] * grid[2]
        a = torch.randn(1, length, 6144, device="npu", dtype=torch.bfloat16)
        c, s = [v.npu() for v in mrope_tables(grid, "cpu")]
        branches = [
            (a[:, :, :4096].view(1, length, 32, 128), c, s, *weights[:2], 1e-6),
            (a[:, :, 4096:5120].view(1, length, 8, 128), c, s, *weights[2:], 1e-6),
        ]
        for label, fn in (("fused", split_norm_rope), ("native", native_chunked)):
            for branch, inputs in zip(("Q", "K"), branches):
                results[f"{length}/{label}/{branch}"] = measure(lambda: fn(*inputs), 9)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = [split_norm_rope(*inputs) for inputs in branches]
        # Replay after changing inputs to distinguish fresh results from capture.
        a.neg_()
        graph.replay()
        torch.npu.synchronize()
        for branch, y, inputs in zip(("Q", "K"), captured, branches):
            metrics = compare(y, pixelumm_split_norm_rope_golden(*inputs))
            assert metrics["outside"] == 0 and metrics["nonfinite"] == 0, metrics
            results[f"{length}/graph/{branch}"] = metrics
        del captured, graph
        if profile_dir and length == 35200:
            from torch_npu import profiler

            with profiler.profile(
                activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                on_trace_ready=profiler.tensorboard_trace_handler(str(profile_dir)),
            ) as prof:
                outputs = [split_norm_rope(*inputs) for inputs in branches]
                torch.npu.synchronize()
                prof.step()
            del outputs
        print("measured", length, flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--profile-dir", type=Path)
    args = p.parse_args()
    with torch.no_grad():
        args.report.write_text(json.dumps(run(args.profile_dir), indent=2))
