"""Standalone PyTorch golden for PixelUMM's A3 Q/K norm + MRoPE path.

Extracted from GenAttention._split_norm/_prepare_qk, apply_mrope and
DCAEVPixelUMMDecoder.prepare_npu. This is a mathematical reference, not an NPU kernel.
Only PyTorch is required. Projection, V, attention and tile reordering are out
of scope; qkv and position tables are already in the same token order.
"""

import torch


Q_HEADS = 32
KV_HEADS = 8
HEAD_DIM = 128
SECTIONS = (64, 32, 32)  # T, H, W; each section rotates within itself.
EPS = 1e-6


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _split_norm(
    x: torch.Tensor, weight_t: torch.Tensor, weight_hw: torch.Tensor, eps: float
) -> torch.Tensor:
    # Same two independent 64-wide FP32 reductions as the current A3 path.
    x = x.float()
    parts = x.reshape(*x.shape[:-1], 2, 64)
    normalized = parts * torch.rsqrt(parts.square().mean(dim=-1, keepdim=True) + eps)
    weights = torch.stack((weight_t.float(), weight_hw.float()))
    return (normalized * weights).reshape_as(x)


def _apply_mrope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rotated = torch.cat(
        [_rotate_half(part) for part in x.split(SECTIONS, dim=-1)], dim=-1
    )
    return x * cos + rotated * sin


def pixelumm_split_norm_rope_golden(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    weight_t: torch.Tensor,
    weight_hw: torch.Tensor,
    eps: float = EPS,
) -> torch.Tensor:
    """Golden for one Q or K view, with variable token length L.

    x: BF16 [B,L,32,128] for Q or [B,L,8,128] for K. It may be a
    noncontiguous Q/K view of packed QKV with token stride 6144.
    L is the full decoder sequence, as in the target fused path.
    cos/sin: FP32 [1,L,1,128] in exactly the same token order.
    Return a contiguous BF16 tensor with the same shape as x.
    """
    if x.dtype != torch.bfloat16 or x.ndim != 4 or x.shape[-2] not in (Q_HEADS, KV_HEADS) or x.shape[-1] != HEAD_DIM:
        raise ValueError("x must be BF16 [B,L,32,128] or [B,L,8,128]")
    length = x.shape[1]
    if cos.shape != (1, length, 1, HEAD_DIM) or sin.shape != cos.shape:
        raise ValueError("cos and sin must be [1,L,1,128]")
    if cos.dtype != torch.float32 or sin.dtype != torch.float32:
        raise ValueError("cos and sin must be FP32")
    if weight_t.shape != (64,) or weight_hw.shape != (64,):
        raise ValueError("T and HW weights must each have 64 elements")
    if any(t.device != x.device for t in (weight_t, weight_hw, cos, sin)):
        raise ValueError("all inputs must be on the same device")
    normalized = _split_norm(x, weight_t, weight_hw, eps)
    return _apply_mrope(normalized, cos, sin).to(torch.bfloat16).contiguous()


def pixelumm_qk_golden(
    qkv: torch.Tensor,
    q_weight_t: torch.Tensor,
    q_weight_hw: torch.Tensor,
    k_weight_t: torch.Tensor,
    k_weight_hw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convenience wrapper for a whole packed projection.

    qkv: BF16 [B,N,6144] in Q|K|V order. Q/K views are strided by 6144
    elements across tokens. cos/sin: FP32 [1,N,1,128], same token order.
    Each full-length Q/K view is evaluated once by
    pixelumm_split_norm_rope_golden; V is untouched.
    """
    if qkv.dtype != torch.bfloat16 or qkv.ndim != 3 or qkv.shape[-1] != 6144:
        raise ValueError("qkv must be BF16 [B,N,6144] in Q|K|V order")
    batch, tokens, _ = qkv.shape
    if cos.shape != (1, tokens, 1, HEAD_DIM) or sin.shape != cos.shape:
        raise ValueError("cos and sin must be [1,N,1,128]")
    if cos.dtype != torch.float32 or sin.dtype != torch.float32:
        raise ValueError("cos and sin must be FP32")
    weights = (q_weight_t, q_weight_hw, k_weight_t, k_weight_hw)
    if any(weight.shape != (64,) for weight in weights):
        raise ValueError("each Q/K T/HW weight must have 64 elements")
    if any(t.device != qkv.device for t in (*weights, cos, sin)):
        raise ValueError("all inputs must be on the same device")

    q_flat, k_flat, _ = qkv.split((4096, 1024, 1024), dim=-1)
    q = q_flat.view(batch, tokens, Q_HEADS, HEAD_DIM)
    k = k_flat.view(batch, tokens, KV_HEADS, HEAD_DIM)
    q_out = pixelumm_split_norm_rope_golden(q, cos, sin, q_weight_t, q_weight_hw, eps)
    k_out = pixelumm_split_norm_rope_golden(k, cos, sin, k_weight_t, k_weight_hw, eps)
    return q_out, k_out


def mrope_tables(
    grid: tuple[int, int, int], device: torch.device | str,
    token_order: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate the model's FP32 T/H/W tables for examples and tests.

    grid is (T,H,W). token_order optionally maps tile-major tokens to their
    original THW position. Production callers can pass their existing tables.
    """
    if token_order is None:
        positions = torch.meshgrid(
            *(torch.arange(n, device=device) for n in grid), indexing="ij"
        )
    else:
        _, height, width = grid
        positions = (
            token_order // (height * width),
            (token_order // width) % height,
            token_order % width,
        )
    cos_parts, sin_parts = [], []
    for position, dim, theta in zip(positions, SECTIONS, (1_000_000.0, 10_000.0, 10_000.0)):
        inv_freq = theta ** (-torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
        angles = position.flatten().float()[:, None] * inv_freq[None]
        angles = torch.cat((angles, angles), dim=-1)
        cos_parts.append(angles.cos())
        sin_parts.append(angles.sin())
    return (
        torch.cat(cos_parts, dim=-1)[None, :, None, :],
        torch.cat(sin_parts, dim=-1)[None, :, None, :],
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    device = "cpu"
    weights = [torch.randn(64, device=device) for _ in range(4)]
    for grid in ((1, 1, 7), (2, 2, 2), (1, 3, 6)):
        tokens = grid[0] * grid[1] * grid[2]
        qkv = torch.randn((1, tokens, 6144), device=device).to(torch.bfloat16)
        order = torch.randperm(tokens, device=device)
        cos, sin = mrope_tables(grid, device, token_order=order)
        q, k = pixelumm_qk_golden(qkv, *weights, cos, sin)
        assert q.shape == (1, tokens, 32, 128)
        assert k.shape == (1, tokens, 8, 128)
        assert q.dtype == k.dtype == torch.bfloat16
        assert q.is_contiguous() and k.is_contiguous()
    # One profiled PixelUMM call has B=1 and grid=(10,44,80).
    # Meta validates the full runtime shape without allocating ~1 GiB on CPU.
    seq_len = 35200
    full_qkv = torch.empty((1, seq_len, 6144), dtype=torch.bfloat16, device="meta")
    full_cos = torch.empty((1, seq_len, 1, 128), dtype=torch.float32, device="meta")
    full_sin = torch.empty_like(full_cos)
    full_weights = [torch.empty(64, device="meta") for _ in range(4)]
    full_q, full_k = pixelumm_qk_golden(
        full_qkv, *full_weights, full_cos, full_sin
    )
    assert full_q.shape == (1, seq_len, 32, 128)
    assert full_k.shape == (1, seq_len, 8, 128)
    q_view, k_view, _ = full_qkv.split((4096, 1024, 1024), dim=-1)
    for view, heads in ((q_view.view(1, seq_len, 32, 128), 32),
                        (k_view.view(1, seq_len, 8, 128), 8)):
        assert view.stride(1) == 6144
        out = pixelumm_split_norm_rope_golden(
            view, full_cos, full_sin, full_weights[0], full_weights[1]
        )
        assert out.shape == (1, seq_len, heads, 128)
    print("PixelUMM Q/K golden smoke passed")
