"""PixelUMM split RMSNorm and three-axis RoPE for Ascend A3 inference.

Adapted from examples/xllm_kernels/split_qkv_rmsnorm_mrope.py (Apache-2.0).
The input pointer starts at the first element of the Q or K view.
"""

import math
from functools import lru_cache

import torch
import tilelang
import tilelang.language as T

# Runtime offsets below are in 64-element input rows and 128-element output rows.
MAX_ROWS = 2**31 - 1
TILE_HEADS = 8
PASS_CONFIGS = {
    "tl.ascend_auto_sync": False,
    "tl.ascend_memory_planning": True,
    "tl.ascend_auto_cross_core_sync": True,
    "tl.ascend_auto_cv_combine": True,
}


@tilelang.jit(target="ascendc", pass_configs=PASS_CONFIGS)
def _build(heads, blocks):
    groups = heads // TILE_HEADS
    h = TILE_HEADS

    @T.macro
    def load_tile(job, slot, X, Cos, Sin, length, batch_pitch, token_pitch, io, c, s):
        row = job // groups
        token = row % length
        src = (row // length) * batch_pitch + token * token_pitch + (job % groups) * (2 * h)
        T.wait_flag("v", "mte2", slot)
        T.copy(X[src : src + 2 * h, :], io)
        T.copy(Cos[token, :], c[0, :])
        T.copy(Sin[token, :], s[0, :])
        T.set_flag("mte2", "v", slot)

    @T.macro
    def consume_tile(job, slot, Y, eps, io, c, s, out,
                     value, square, rms, inv, correction, scale, weights, c_heads, s_heads, rotated, val):
        T.wait_flag("mte2", "v", slot)
        T.tile.cast(value, io, "CAST_NONE", 128 * h)
        T.tile.mul(square, value, value)
        T.reduce_sum(square, rms, dim=-1)
        T.tile.mul(rms, rms, 1.0 / 64.0)
        T.tile.add(rms, rms, eps)
        # A3 vector Rsqrt is an estimate. Refine in FP32 before
        # broadcasting, while preserving both independent RMS domains.
        T.tile.rsqrt(inv, rms)
        # For overflowed sum-of-squares Rsqrt(+inf) is zero.
        # A finite multiplicand avoids inf*0 in the refinement.
        T.tile.min(rms, rms, 3.4028234663852886e38)
        for refinement in T.unroll(2):
            T.tile.mul(correction, rms, inv)
            T.tile.mul(correction, correction, inv)
            T.tile.mul(correction, correction, -0.5)
            T.tile.add(correction, correction, 1.5)
            T.tile.mul(inv, inv, correction)
        T.tile.broadcast(scale, inv)
        T.tile.mul(value, value, scale)
        # Both UB tensors have 128*h contiguous elements in head-major order.
        # Vector Mul reads the [2*h,64] buffer directly and writes [h,128].
        T.tile.mul(val, value, weights)
        for head in T.serial(h):
            T.copy(val[head, 32:64], rotated[head, 0:32])
            T.copy(val[head, 0:32], rotated[head, 32:64])
            T.copy(val[head, 80:96], rotated[head, 64:80])
            T.copy(val[head, 64:80], rotated[head, 80:96])
            T.copy(val[head, 112:128], rotated[head, 96:112])
            T.copy(val[head, 96:112], rotated[head, 112:128])
        T.tile.mul(s[0, 0:32], s[0, 0:32], -1.0)
        T.tile.mul(s[0, 64:80], s[0, 64:80], -1.0)
        T.tile.mul(s[0, 96:112], s[0, 96:112], -1.0)
        T.tile.broadcast(c_heads, c)
        T.tile.broadcast(s_heads, s)
        T.set_flag("v", "mte2", slot)
        T.tile.mul(rotated, rotated, s_heads)
        # Accumulate the lane-wise cosine product into the signed sine term.
        T.tile.mul_add_dst(rotated, val, c_heads)
        T.wait_flag("mte3", "v", slot)
        T.tile.cast(out, rotated, "CAST_RINT", 128 * h)

        T.set_flag("v", "mte3", slot)
        T.wait_flag("v", "mte3", slot)
        dst = (job // groups) * heads + (job % groups) * h
        T.copy(out, Y[dst : dst + h, :])
        T.set_flag("mte3", "v", slot)

    @T.prim_func
    def main(
        X: T.Tensor((MAX_ROWS, 64), "bfloat16"),
        Cos: T.Tensor((MAX_ROWS, 128), "float32"),
        Sin: T.Tensor((MAX_ROWS, 128), "float32"),
        Wt: T.Tensor((64,), "float32"),
        Whw: T.Tensor((64,), "float32"),
        Y: T.Tensor((MAX_ROWS, 128), "bfloat16"),
        length: T.int32,
        jobs: T.int32,
        batch_pitch: T.int32,
        token_pitch: T.int32,
        eps: T.float32,
    ):
        with T.Kernel(blocks, is_npu=True) as (cid, vid):
            worker = cid * 2 + vid
            with T.Scope("V"):
                io_a = T.alloc_shared((2 * h, 64), "bfloat16")
                io_b = T.alloc_shared((2 * h, 64), "bfloat16")
                value = T.alloc_shared((2 * h, 64), "float32")
                square = T.alloc_shared((2 * h, 64), "float32")
                rms = T.alloc_shared((2 * h,), "float32")
                inv = T.alloc_shared((2 * h,), "float32")
                correction = T.alloc_shared((2 * h,), "float32")
                scale = T.alloc_shared((2 * h, 64), "float32")
                weight = T.alloc_shared((1, 128), "float32")
                weights = T.alloc_shared((h, 128), "float32")
                c_a = T.alloc_shared((1, 128), "float32")
                c_b = T.alloc_shared((1, 128), "float32")
                s_a = T.alloc_shared((1, 128), "float32")
                s_b = T.alloc_shared((1, 128), "float32")
                c_heads = T.alloc_shared((h, 128), "float32")
                s_heads = T.alloc_shared((h, 128), "float32")
                rotated = T.alloc_shared((h, 128), "float32")
                val = T.alloc_shared((h, 128), "float32")
                out_a = T.alloc_shared((h, 128), "bfloat16")
                out_b = T.alloc_shared((h, 128), "bfloat16")
                T.copy(Wt[0:64], weight[0, 0:64])
                T.copy(Whw[0:64], weight[0, 64:128])
                T.set_flag("mte2", "v", 0)
                T.wait_flag("mte2", "v", 0)
                T.tile.broadcast(weights, weight)
                # Event IDs 1 and 2 belong to the ping and pong slots.
                # V frees X/cos/sin after their last read. MTE3 frees the output
                # separately, so an old store cannot block an unrelated input.
                for slot in T.unroll(2):
                    T.set_flag("v", "mte2", slot + 1)
                    T.set_flag("mte3", "v", slot + 1)
                if worker < jobs:
                    load_tile(worker, 1, X, Cos, Sin, length, batch_pitch, token_pitch, io_a, c_a, s_a)
                for pair in T.serial(T.ceildiv(jobs, blocks * 4)):
                    first = pair * (blocks * 4) + worker
                    second = first + blocks * 2
                    following = first + blocks * 4
                    if second < jobs:
                        load_tile(second, 2, X, Cos, Sin, length, batch_pitch, token_pitch, io_b, c_b, s_b)
                    if first < jobs:
                        consume_tile(first, 1, Y, eps, io_a, c_a, s_a, out_a,
                                     value, square, rms, inv, correction, scale, weights, c_heads, s_heads, rotated, val)
                    if following < jobs:
                        load_tile(following, 1, X, Cos, Sin, length, batch_pitch, token_pitch, io_a, c_a, s_a)
                    if second < jobs:
                        consume_tile(second, 2, Y, eps, io_b, c_b, s_b, out_b,
                                     value, square, rms, inv, correction, scale, weights, c_heads, s_heads, rotated, val)
                for slot in T.unroll(2):
                    T.wait_flag("v", "mte2", slot + 1)
                    T.wait_flag("mte3", "v", slot + 1)

    return main.with_attr("global_symbol", f"pixelumm_split_norm_rope_h{heads}")


@lru_cache(maxsize=None)
def _compiled(heads, blocks):
    return _build(heads, blocks)


def split_norm_rope(x, cos, sin, weight_t, weight_hw, eps=1e-6):
    """Run one full-length Q or K branch. Position tables are shared across batches."""
    if x.device.type != "npu" or x.dtype != torch.bfloat16 or x.ndim != 4:
        raise ValueError("expected an NPU BF16 tensor [B,L,heads,128]")
    batch, length, heads, dim = x.shape
    if heads not in (8, 32) or dim != 128 or x.stride()[-2:] != (128, 1):
        raise ValueError("expected 8 or 32 contiguous 128-element heads")
    for operand, shape in (
        (cos, (1, length, 1, 128)),
        (sin, (1, length, 1, 128)),
        (weight_t, (64,)),
        (weight_hw, (64,)),
    ):
        if (
            operand.shape != shape
            or operand.dtype != torch.float32
            or operand.device != x.device
            or not operand.is_contiguous()
        ):
            raise ValueError(f"expected contiguous FP32 {shape} on {x.device}")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, cos, sin, weight_t, weight_hw)):
        raise ValueError("PixelUMM is an inference-only kernel")
    if not torch.npu.get_device_name(x.device).startswith("Ascend910_93"):
        raise ValueError("PixelUMM requires an Ascend A3 device")
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if not batch or not length:
        return y
    bs, ts = x.stride()[:2]
    if (
        bs % 64
        or ts % 64
        or ts < heads * 128
        or (batch > 1 and bs < (length - 1) * ts + heads * 128)
    ):
        raise ValueError("unsupported batch or token stride")
    # The backend flattens global addresses with signed 32-bit element indexing.
    span = (batch - 1) * bs + (length - 1) * ts + heads * 128
    if max(bs // 64, ts // 64, span, batch * length * heads * 128, length * 128) > MAX_ROWS:
        raise ValueError("tensor exceeds the backend's 32-bit element offset range")
    # The launcher requires a contiguous handle. This metadata-only alias starts
    # at x.storage_offset(); the kernel applies the original token/batch strides.
    storage_span = x.as_strided((span,), (1,))
    jobs = batch * length * (heads // TILE_HEADS)
    with torch.npu.device(x.device):
        props = torch.npu.get_device_properties(x.device)
        cores = getattr(props, "vector_core_num", 0) or getattr(props, "aiv_core_num", 0) or 48
        blocks = max(1, int(cores) // 2)
        _compiled(heads, blocks)(
            storage_span,
            cos,
            sin,
            weight_t,
            weight_hw,
            y,
            length,
            jobs,
            bs // 64,
            ts // 64,
            float(eps),
        )
    return y
