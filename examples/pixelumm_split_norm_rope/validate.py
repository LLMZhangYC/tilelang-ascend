"""Single-operator validation against the unmodified PixelUMM golden and NPU ops."""

import json
import math
from pathlib import Path

import torch
import torch_npu

from golden import mrope_tables, pixelumm_split_norm_rope_golden
from split_norm_rope import split_norm_rope


def native_chunked(x, cos, sin, wt, whw, eps):
    """Reconstruct the documented chunked A3 path (16 MiB FP32 input budget)."""
    batch, length, heads, dim = x.shape
    size = max(1, 16 * 2**20 // (4 * batch * heads * dim))
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    unit = torch.ones(64, dtype=torch.float32, device=x.device)
    for start in range(0, length, size):
        end = min(start + size, length)
        u = x[:, start:end].float().reshape(batch, end - start, heads, 2, 64)
        norm = torch_npu.npu_rms_norm(u.contiguous(), unit, epsilon=eps)[0]
        norm = (norm * torch.stack([wt, whw])).flatten(-2)
        parts = []
        for left, right in ((0, 64), (64, 96), (96, 128)):
            parts.append(
                torch_npu.npu_rotary_mul(
                    norm[..., left:right].contiguous(),
                    cos[:, start:end, :, left:right].contiguous(),
                    sin[:, start:end, :, left:right].contiguous(),
                )
            )
        out[:, start:end].copy_(torch.cat(parts, dim=-1).bfloat16())
    return out


def compare(out, ref):
    a = out.flatten()
    b = ref.flatten()
    count = unequal = failures = nonfinite = 0
    max_abs = max_rel = 0.0
    worst_rel_ref = worst_rel_out = 0.0
    for i in range(0, a.numel(), 2**20):
        v = a[i : i + 2**20].float()
        r = b[i : i + 2**20].float()
        err = (v - r).abs()
        finite = torch.isfinite(v) & torch.isfinite(r)
        count += r.numel()
        nonfinite += (~finite).sum().item()
        # BF16 neighbors differ by <= 1/128 relative away from cancellation.
        # Allow an additional small FP32 cancellation error close to zero.
        failures += (err > (r.abs() / 128 + 5e-6)).sum().item()
        unequal += (v != r).sum().item()
        max_abs = max(max_abs, err.nan_to_num().max().item())
        rel = (err / r.abs().clamp_min(1e-7)).nan_to_num()
        block_rel, pos = rel.max(dim=0)
        if block_rel.item() > max_rel:
            max_rel = block_rel.item()
            worst_rel_ref, worst_rel_out = r[pos].item(), v[pos].item()
    return dict(
        elements=count,
        max_abs=max_abs,
        max_rel=max_rel,
        unequal=unequal,
        unequal_pct=100 * unequal / max(1, count),
        outside=failures,
        nonfinite=nonfinite,
        max_rel_reference=worst_rel_ref,
        max_rel_output=worst_rel_out,
    )


@torch.no_grad()
def run_case(batch, grid, mode="random", eps=1e-6, padded=False):
    length = math.prod(grid)
    gen = torch.Generator().manual_seed(7329 + length)
    generator = torch.Generator(device="npu").manual_seed(913 + length)
    # Add a batch gap and a nonzero Q starting offset in the padded case.
    backing = torch.randn(
        (batch, length + int(padded), 6144), device="npu", dtype=torch.bfloat16, generator=generator
    )
    packed = backing[:, int(padded) :]
    packed[..., 5120:].fill_(float("nan"))
    positions = torch.randperm(length, generator=gen)
    cos, sin = [t.npu() for t in mrope_tables(grid, "cpu", positions)]
    weights = [torch.randn(64, generator=gen).npu() for _ in range(4)]
    if mode == "independent":
        cos = torch.randn(1, length, 1, 128, generator=gen).npu()
        sin = torch.randn(1, length, 1, 128, generator=gen).npu()
    if mode in ("identity", "rotate"):
        cos.fill_(float(mode == "identity"))
        sin.fill_(float(mode == "rotate"))
        weights = [torch.ones_like(w) for w in weights]
        signs = torch.tensor([1.0, -1.0] * 64).roll(3).bfloat16().npu()
        packed[..., :5120].view(batch, length, 40, 128).copy_(signs)
        eps = 1e-10
    if mode == "extreme":
        for offset, scale in enumerate((0.0, 1e-9, 1e-4, 1.0, 6000.0, 1e12, 1e18, 1e30)):
            view = packed[:, offset::8, :5120].view(batch, -1, 40, 128)
            view[..., 0:64].mul_(scale)
            view[..., 64:128].mul_(1e-3 if scale > 1 else 5.0)
    records = []
    for branch, heads, offset, ws in (("Q", 32, 0, weights[:2]), ("K", 8, 4096, weights[2:])):
        x = packed[:, :, offset : offset + heads * 128].view(batch, length, heads, 128)
        if mode == "contiguous":
            x = x.contiguous()
        a = (x, cos, sin, *ws, eps)
        y = split_norm_rope(*a)
        ref = pixelumm_split_norm_rope_golden(*a)
        native = native_chunked(*a)
        assert y.shape == x.shape and y.is_contiguous() and y.dtype == torch.bfloat16
        result = dict(
            branch=branch,
            batch=batch,
            length=length,
            mode=mode,
            stride=x.stride(),
            offset=x.storage_offset(),
            eps=eps,
            fused_golden=compare(y, ref),
            fused_native=compare(y, native),
            native_golden=compare(native, ref),
        )
        if length <= 64:
            cpu = pixelumm_split_norm_rope_golden(
                *(v.cpu() if isinstance(v, torch.Tensor) else v for v in a)
            )
            result["fused_cpu_golden"] = compare(y, cpu.npu())
        records.append(result)
    return records


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    cases = [
        (1, (1, 1, 1), "identity"),
        (1, (1, 1, 7), "rotate"),
        (2, (1, 1, 17), "independent", 2.7e-5, True),
        (2, (2, 2, 7), "contiguous"),
        (1, (2, 3, 4), "extreme"),
        (1, (1, 1, 95)),
        (1, (1, 1, 96)),
        (1, (1, 1, 97)),
        (1, (1, 1, 384)),
        (1, (1, 1, 1023)),
        (1, (1, 1, 1024)),
        (1, (1, 1, 1025)),
        (1, (1, 1, 2432)),
        (1, (1, 1, 4095)),
        (1, (1, 1, 4096)),
        (1, (1, 1, 4097)),
        (1, (10, 44, 80)),
        (2, (1, 1, 19)),
    ]
    results = []
    for case in cases:
        rows = run_case(*case)
        results += rows
        args.report.write_text(json.dumps(results, indent=2, allow_nan=False))
        print(
            [
                (
                    r["length"],
                    r["branch"],
                    r["fused_golden"]["max_abs"],
                    r["fused_golden"]["unequal_pct"],
                    r["fused_golden"]["outside"],
                    r["fused_native"]["outside"],
                    r["fused_golden"]["nonfinite"],
                )
                for r in rows
            ],
            flush=True,
        )
    for r in results:
        for k in ("fused_golden", "fused_native", "fused_cpu_golden"):
            if k in r:
                assert not (r[k]["outside"] or r[k]["nonfinite"]), (
                    r["length"],
                    r["branch"],
                    k,
                    r[k],
                )
        if r["mode"] in ("identity", "rotate"):
            assert r["fused_golden"]["unequal"] == 0
