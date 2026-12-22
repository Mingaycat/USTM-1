"""
Calculator-co-designed native MXFP4 (E2M1 + E8M0 block-32) & INT8 activation QAT.

E2M1 representable magnitudes: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} with sign bit.
On an integer calculator CPU, 2 * E2M1 = {0, 1, 2, 3, 4, 6, 8, 12} (16-entry LUT),
and E8M0 shared power-of-2 block scales (1 byte per 32 weights) are pure bit-shifts.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def mxfp4_quantize_ste(w: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Block-N E2M1 quantization with power-of-2 E8M0 shared scale + STE (fp16-safe!)."""
    orig_shape = w.shape
    orig_dtype = w.dtype
    flat = w.float().reshape(-1, block_size)
    amax = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    exp = torch.ceil(torch.log2(amax / 6.0)).clamp(min=-126.0, max=127.0)
    scale = torch.exp2(exp)
    x = (flat / scale).clamp(-6.0, 6.0)
    sign = torch.sign(x)
    ax = x.abs()
    # Midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    # {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}
    q = torch.where(
        ax < 0.25, 0.0,
        torch.where(
            ax < 0.75, 0.5,
            torch.where(
                ax < 1.25, 1.0,
                torch.where(
                    ax < 1.75, 1.5,
                    torch.where(
                        ax < 2.5, 2.0,
                        torch.where(
                            ax < 3.5, 3.0,
                            torch.where(ax < 5.0, 4.0, 6.0),
                        ),
                    ),
                ),
            ),
        ),
    )
    deq = (sign * q * scale).reshape(orig_shape).to(orig_dtype)
    return w + (deq - w).detach()


def act_int8_ste(x: torch.Tensor) -> torch.Tensor:
    """Per-token symmetric INT8 activation fake-quantization with STE (fp16-safe!)."""
    orig_dtype = x.dtype
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    q = (torch.round(xf / scale).clamp(-127.0, 127.0) * scale).to(orig_dtype)
    return x + (q - x).detach()


def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """
    Orthonormal Fast Walsh-Hadamard Transform along the last dimension (must be power of 2).
    Uses only add/sub + final 1/sqrt(N) scaling -> zero parameters, spreads outliers for FP4!
    """
    n = x.shape[-1]
    assert n > 0 and (n & (n - 1)) == 0, f"FWHT requires power-of-2 dim, got {n}"
    h = x
    step = 1
    while step < n:
        h_view = h.reshape(*h.shape[:-1], n // (2 * step), 2, step)
        a = h_view[..., 0, :]
        b = h_view[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2).reshape(h.shape)
        step *= 2
    return h * (1.0 / math.sqrt(n))


class MXFP4Linear(nn.Module):
    """Linear layer with native MXFP4 W4A8 QAT and optional Walsh-Hadamard rotation."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        block_size: int = 32,
        use_hadamard: bool = False,
    ):
        super().__init__()
        assert (in_features * out_features) % block_size == 0, (
            f"Weight count {in_features}x{out_features} not divisible by block_size={block_size}"
        )
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size
        # Only enable FWHT when in_features is a power of 2
        self.use_hadamard = use_hadamard and ((in_features & (in_features - 1)) == 0)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.qat_enabled: bool = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if self.use_hadamard:
            # Orthogonal H^T H = I: (x H) @ (w H)^T = x w^T while spreading outliers!
            x = fwht_last_dim(x)
            w = fwht_last_dim(w)
        if self.qat_enabled:
            x = act_int8_ste(x)
            w = mxfp4_quantize_ste(w, self.block_size)
        return F.linear(x, w)


def set_qat_enabled(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, MXFP4Linear):
            m.qat_enabled = enabled
        elif hasattr(m, "qat_enabled"):
            m.qat_enabled = enabled
        if hasattr(m, "emb_qat_enabled"):
            m.emb_qat_enabled = enabled


def estimate_packed_bytes(model: nn.Module) -> dict[str, float]:
    """Exact storage footprint separating active backbone (MXFP4+INT8+FP16) and Engram N-gram table."""
    fp4_params = 0
    int8_params = 0
    int8_rows = 0
    fp16_params = 0
    engram_params = 0
    emb_int8 = bool(getattr(getattr(model, "cfg", None), "emb_int8", False))
    for name, p in model.named_parameters():
        n = p.numel()
        if "engram_table" in name:
            engram_params += n
        elif emb_int8 and name == "emb.weight":
            int8_params += n
            int8_rows += p.shape[0]
        elif p.ndim == 2 and n % 32 == 0 and "attn_res" not in name and "loop_emb" not in name and "conv_w" not in name and "w_abg" not in name and "w_gate" not in name:
            fp4_params += n
        else:
            fp16_params += n
    fp4_bytes = fp4_params * 4.25 / 8.0
    int8_bytes = int8_params + int8_rows  # 1 byte per weight + 1 E8M0 scale per row
    fp16_bytes = fp16_params * 2.0
    active_bytes = fp4_bytes + int8_bytes + fp16_bytes
    engram_info = model.engram.estimate_engram_bytes() if getattr(model, "engram", None) is not None else {
        "engram_params": 0, "engram_slots": 0, "engram_kb": 0.0
    }
    total_kb = round(active_bytes / 1024.0 + engram_info["engram_kb"], 2)
    return {
        "active_params": fp4_params + int8_params + fp16_params,
        "total_params": fp4_params + int8_params + fp16_params + engram_params,
        "fp4_params": fp4_params,
        "int8_params": int8_params,
        "fp16_params": fp16_params,
        "engram_params": engram_info["engram_params"],
        "engram_slots": engram_info["engram_slots"],
        "fp4_kb": round(fp4_bytes / 1024.0, 2),
        "int8_kb": round(int8_bytes / 1024.0, 2),
        "fp16_kb": round(fp16_bytes / 1024.0, 2),
        "active_kb": round(active_bytes / 1024.0, 2),
        "engram_kb": engram_info["engram_kb"],
        "total_kb": total_kb,
    }
