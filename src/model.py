"""
CalcSeek-K3-150k: Modular 150k-parameter conversational LLM architecture
combining DeepSeek-V4 & Kimi K3 innovations scaled for calculator deployment:
  - Factorized tied embeddings (V=768, d_emb=32 -> d_model=64)
  - MXFP4 (E2M1+E8M0) W4A8 QAT linear layers (+ optional FWHT rotation)
  - Gated GQA with QK-Norm & RoPE (or NoPE)
  - Kimi K3 Gated DeltaNet / KDA linear recurrent attention (chunked parallel)
  - SwiGLU (DeepSeek-V4 clamped) or calculator-friendly ReLU^2
  - DeepSeek-V4 mHC (2-stream doubly-stochastic hyper-connections)
  - Kimi K3 AttnRes (attention-weighted depth residuals)
  - Optional layer looping (e.g., 4 unique layers x 2 loops = 8 effective layers)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.quant import MXFP4Linear, act_int8_ste, mxfp4_quantize_ste


@dataclass
class CalcSeekConfig:
    name: str = "calcseek_150k"
    vocab_size: int = 768
    d_emb: int = 32
    d_model: int = 64
    n_unique_layers: int = 4
    n_loops: int = 2
    n_q_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 96
    ffn_type: str = "swiglu"          # "swiglu" | "relu2"
    attn_pattern: str = "gqa"         # "gqa" | "kda_hybrid" (3 KDA : 1 GQA)
    use_rope: bool = True
    use_attn_gate: bool = True        # Kimi K3 per-head sigmoid output gate
    use_attn_res: bool = True         # Kimi K3 Attention Residuals across depth
    use_mhc: bool = True              # DeepSeek-V4 2-stream Manifold-Constrained Hyper-Connections
    use_qk_conv: bool = False         # Optional 4-tap causal depthwise conv on Q/K (KDA/Primer style)
    use_hadamard: bool = False        # Optional FWHT outlier rotation before MXFP4
    emb_mxfp4: bool = True            # Quantize embedding table to MXFP4 too
    swiglu_clamp: float = 6.0         # DeepSeek-V4 SwiGLU clamping for FP4 stability
    max_seq_len: int = 256
    kda_chunk_size: int = 32
    kda_bf16_state: bool = False
    # v2 Engram N-Gram Conditional Memory & Backbone Refinements (all default False for 100% v1 compat!)
    use_engram: bool = False
    engram_params: int = 524288
    engram_d_ng: int = 16
    engram_orders: tuple[int, ...] = (2, 3)
    engram_num_hashes: int = 2
    engram_quant: str = "mxfp4_b16"   # "mxfp4_b16" | "mxfp4_b32" | "int8" | "fp8_e4m3" | "none"
    engram_hash_mode: str = "raw"     # "raw" | "canon" | "hybrid"
    engram_inject: str = "layer1"     # "input" | "layer1" | "dual" | "output"
    engram_dropout: float = 0.10
    use_v_res: bool = False           # Qwen3.5 / modded-nanogpt Layer-0 Value Residual (+8 params!)
    emb_int8: bool = False            # Optional INT8 emb.weight instead of MXFP4

    @property
    def n_effective_layers(self) -> int:
        return self.n_unique_layers * self.n_loops

    def to_dict(self) -> dict:
        d = asdict(self)
        d["n_effective_layers"] = self.n_effective_layers
        return d


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def precompute_rope(d_head: int, max_seq_len: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    T = x.shape[2]
    c = cos[:T].to(x.dtype)[None, None, :, :]
    s = sin[:T].to(x.dtype)[None, None, :, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class GatedGQA(nn.Module):
    """Lean GQA with QK-Norm, RoPE, and optional Kimi-K3 per-head output gate."""

    def __init__(self, cfg: CalcSeekConfig):
        super().__init__()
        self.n_q = cfg.n_q_heads
        self.n_kv = cfg.n_kv_heads
        self.d_head = cfg.d_model // cfg.n_q_heads
        self.use_rope = cfg.use_rope
        self.use_gate = cfg.use_attn_gate
        self.use_qk_conv = cfg.use_qk_conv

        if self.use_qk_conv:
            self.conv_w = nn.Parameter(torch.randn(4, cfg.d_model) * 0.1)
            self.conv_b = nn.Parameter(torch.zeros(cfg.d_model))
            with torch.no_grad():
                self.conv_w[0].fill_(1.0)

        self.wq = MXFP4Linear(cfg.d_model, self.n_q * self.d_head, use_hadamard=cfg.use_hadamard)
        self.wk = MXFP4Linear(cfg.d_model, self.n_kv * self.d_head, use_hadamard=cfg.use_hadamard)
        self.wv = MXFP4Linear(cfg.d_model, self.n_kv * self.d_head, use_hadamard=cfg.use_hadamard)
        self.wo = MXFP4Linear(cfg.d_model, cfg.d_model, use_hadamard=cfg.use_hadamard)
        if self.use_gate:
            # Tiny per-head scalar gate: 64 -> n_q (only 256 params!)
            self.w_gate = nn.Linear(cfg.d_model, self.n_q, bias=True)
            nn.init.zeros_(self.w_gate.weight)
            nn.init.constant_(self.w_gate.bias, 1.0)  # start near open (~0.73)

    def forward(
        self,
        h: torch.Tensor,
        q_norm: RMSNorm,
        k_norm: RMSNorm,
        rope_cos: torch.Tensor | None,
        rope_sin: torch.Tensor | None,
        v_first: torch.Tensor | None = None,
        v_lambda: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = h.shape
        if self.use_qk_conv:
            hp = F.pad(h, (0, 0, 3, 0))
            h_qk = F.silu(
                hp[:, 3:] * self.conv_w[0]
                + hp[:, 2:-1] * self.conv_w[1]
                + hp[:, 1:-2] * self.conv_w[2]
                + hp[:, :-3] * self.conv_w[3]
                + self.conv_b
            )
        else:
            h_qk = h
        q = q_norm(self.wq(h_qk).view(B, T, self.n_q, self.d_head)).transpose(1, 2)
        k = k_norm(self.wk(h_qk).view(B, T, self.n_kv, self.d_head)).transpose(1, 2)
        v_raw = self.wv(h).view(B, T, self.n_kv, self.d_head)
        if v_first is not None and v_lambda is not None:
            lam = torch.sigmoid(v_lambda)
            v_use = (1.0 - lam) * v_raw + lam * v_first
        else:
            v_use = v_raw
        v = v_use.transpose(1, 2)
        if self.use_rope and rope_cos is not None:
            q = apply_rope(q, rope_cos, rope_sin)
            k = apply_rope(k, rope_cos, rope_sin)
        if self.n_kv != self.n_q:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.use_gate:
            g = torch.sigmoid(self.w_gate(h)).transpose(1, 2).unsqueeze(-1)  # (B, H, T, 1)
            y = y * g
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(y), v_raw


class KimiDeltaAttention(nn.Module):
    """
    Kimi K3-inspired Gated DeltaNet / KDA linear recurrent attention.
    Fixed calculator state size: (n_heads, d_head, d_head) = 4 x 16 x 16 = 1,024 elements (~2 KB)!
    Uses short causal depthwise conv1d + chunked delta-rule state update for fast ROCm training.
    """

    def __init__(self, cfg: CalcSeekConfig):
        super().__init__()
        self.n_q = cfg.n_q_heads
        self.n_kv = cfg.n_kv_heads
        self.d_head = cfg.d_model // cfg.n_q_heads
        self.chunk_size = cfg.kda_chunk_size
        self.kda_bf16_state = cfg.kda_bf16_state
        self.use_gate = cfg.use_attn_gate

        self.wq = MXFP4Linear(cfg.d_model, self.n_q * self.d_head, use_hadamard=cfg.use_hadamard)
        self.wk = MXFP4Linear(cfg.d_model, self.n_kv * self.d_head, use_hadamard=cfg.use_hadamard)
        self.wv = MXFP4Linear(cfg.d_model, self.n_kv * self.d_head, use_hadamard=cfg.use_hadamard)
        self.wo = MXFP4Linear(cfg.d_model, cfg.d_model, use_hadamard=cfg.use_hadamard)

        # Short causal depthwise conv1d (k=4) implemented via shift-multiply (zero MIOpen fallback, fuses cleanly!)
        self.conv_w = nn.Parameter(torch.randn(4, cfg.d_model) * 0.1)
        self.conv_b = nn.Parameter(torch.zeros(cfg.d_model))
        with torch.no_grad():
            self.conv_w[0].fill_(1.0)  # start near identity on current token
        # Per-head decay (alpha in (0,1)), delta-rule step size (beta in (0,1)), and output gate
        self.w_abg = nn.Linear(cfg.d_model, self.n_q * 3, bias=True)
        nn.init.zeros_(self.w_abg.weight)
        with torch.no_grad():
            # alpha bias -> ~0.92 decay; beta bias -> ~0.25 write rate; gate bias -> ~0.73
            self.w_abg.bias[0 : self.n_q].fill_(2.4)
            self.w_abg.bias[self.n_q : 2 * self.n_q].fill_(-1.1)
            self.w_abg.bias[2 * self.n_q : 3 * self.n_q].fill_(1.0)

    def forward(
        self,
        h: torch.Tensor,
        q_norm: RMSNorm,
        k_norm: RMSNorm,
        rope_cos: torch.Tensor | None,
        rope_sin: torch.Tensor | None,
        v_first: torch.Tensor | None = None,
        v_lambda: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = h.shape
        # Short causal depthwise conv (k=4) on h before Q/K projection
        hp = F.pad(h, (0, 0, 3, 0))
        h_conv = F.silu(
            hp[:, 3:] * self.conv_w[0]
            + hp[:, 2:-1] * self.conv_w[1]
            + hp[:, 1:-2] * self.conv_w[2]
            + hp[:, :-3] * self.conv_w[3]
            + self.conv_b
        )
        q = self.wq(h_conv).view(B, T, self.n_q, self.d_head)
        k = self.wk(h_conv).view(B, T, self.n_kv, self.d_head)
        v_raw = self.wv(h).view(B, T, self.n_kv, self.d_head)
        if v_first is not None and v_lambda is not None:
            lam = torch.sigmoid(v_lambda)
            v = (1.0 - lam) * v_raw + lam * v_first
        else:
            v = v_raw

        abg = self.w_abg(h).view(B, T, self.n_q, 3)

        # Exact Chunked Parallel Gated DeltaNet (WY representation, chunk_size=16 or 32)
        # MUST disable autocast here so fp16 autocast does not downcast matmul/@ in the WY inverse to fp16!
        C_chk = self.chunk_size
        assert T % C_chk == 0, f"seq_len {T} must be divisible by kda_chunk_size {C_chk}"
        n_chunks = T // C_chk
        dt = torch.bfloat16 if self.kda_bf16_state else torch.float32
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            q_n = F.normalize(q_norm(q.float()), dim=-1, eps=1e-6)
            k_n = F.normalize(k_norm(k.float()), dim=-1, eps=1e-6)
            v_f = v.float()
            if self.n_kv != self.n_q:
                rep = self.n_q // self.n_kv
                k_n = k_n.repeat_interleave(rep, dim=2)
                v_f = v_f.repeat_interleave(rep, dim=2)

            abg_f = abg.float()
            alpha = torch.sigmoid(abg_f[..., 0])          # (B, T, H) decay
            beta = torch.sigmoid(abg_f[..., 1])           # (B, T, H) delta step
            gate = torch.sigmoid(abg_f[..., 2])           # (B, T, H) output gate

            # Cumulative log-decay always in fp32 for exact decay accuracy
            log_a = torch.log(alpha.clamp(min=1e-4)).transpose(1, 2).reshape(B, self.n_q, n_chunks, C_chk)
            g = torch.cumsum(log_a, dim=-1)  # (B, H, n_chunks, C)
            idx_c = torch.arange(C_chk, device=h.device)
            tril_mask = idx_c[:, None] >= idx_c[None, :]
            strict_tril = idx_c[:, None] > idx_c[None, :]
            g_diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp(max=0.0)
            L_causal = torch.where(tril_mask, torch.exp(g_diff), torch.zeros_like(g_diff)).to(dt)
            L_strict = torch.where(strict_tril, torch.exp(g_diff), torch.zeros_like(g_diff)).to(dt)

            q_c = q_n.to(dt).transpose(1, 2).reshape(B, self.n_q, n_chunks, C_chk, self.d_head)
            k_c = k_n.to(dt).transpose(1, 2).reshape(B, self.n_q, n_chunks, C_chk, self.d_head)
            v_c = v_f.to(dt).transpose(1, 2).reshape(B, self.n_q, n_chunks, C_chk, self.d_head)
            b_c = beta.to(dt).transpose(1, 2).reshape(B, self.n_q, n_chunks, C_chk)

            # Exact inverse of (I + M) for strictly lower-triangular M:
            # C=16 -> M^16=0 (4 steps); C=32 -> M^32=0 (5 steps)
            kk = torch.matmul(k_c, k_c.transpose(-1, -2))  # (B, H, n_chunks, C, C)
            M = (b_c.unsqueeze(-1) * L_strict) * kk
            eye = torch.eye(C_chk, device=h.device, dtype=dt)
            M2 = M @ M
            M4 = M2 @ M2
            M8 = M4 @ M4
            if C_chk == 32:
                M16 = M8 @ M8
                A = (eye - M) @ (eye + M2) @ (eye + M4) @ (eye + M8) @ (eye + M16)
            elif C_chk == 16:
                A = (eye - M) @ (eye + M2) @ (eye + M4) @ (eye + M8)
            else:
                raise ValueError(f"Unsupported kda_chunk_size: {C_chk}")

            gamma = torch.exp(g).to(dt)                                  # (B, H, n_chunks, C) in (0, 1]
            W = torch.matmul(A, k_c * (b_c * gamma).unsqueeze(-1))       # (B, H, n_chunks, C, D)
            U = torch.matmul(A, v_c * b_c.unsqueeze(-1))                 # (B, H, n_chunks, C, D)
            qk_intra = torch.matmul(q_c, k_c.transpose(-1, -2)) * L_causal  # (B, H, n_chunks, C, C)
            g_end = g[..., -1:]                                          # (B, H, n_chunks, 1)
            decay_to_end = torch.exp((g_end - g).clamp(max=0.0)).to(dt)  # (B, H, n_chunks, C)
            k_end_scaled = k_c * decay_to_end.unsqueeze(-1)
            chunk_decay = torch.exp(g_end).to(dt).unsqueeze(-1)          # (B, H, n_chunks, 1, 1)
            q_gamma = q_c * gamma.unsqueeze(-1)

            S = torch.zeros(B, self.n_q, self.d_head, self.d_head, device=h.device, dtype=dt)
            outs = []
            for ci in range(n_chunks):
                v_new = U[:, :, ci] - torch.matmul(W[:, :, ci], S)       # (B, H, C, D)
                o_chunk = torch.matmul(q_gamma[:, :, ci], S) + torch.matmul(qk_intra[:, :, ci], v_new)
                outs.append(o_chunk)
                S = chunk_decay[:, :, ci] * S + torch.matmul(k_end_scaled[:, :, ci].transpose(-1, -2), v_new)

            y = torch.cat(outs, dim=2).transpose(1, 2)                   # (B, T, H, D)
            if self.use_gate:
                y = y * gate.unsqueeze(-1)
            y = y.to(h.dtype).reshape(B, T, C)
        return self.wo(y), v_raw


class TinyFFN(nn.Module):
    def __init__(self, cfg: CalcSeekConfig):
        super().__init__()
        self.ffn_type = cfg.ffn_type
        self.clamp = cfg.swiglu_clamp
        if self.ffn_type == "swiglu":
            self.wg = MXFP4Linear(cfg.d_model, cfg.d_ff, use_hadamard=cfg.use_hadamard)
            self.wu = MXFP4Linear(cfg.d_model, cfg.d_ff, use_hadamard=cfg.use_hadamard)
            self.wd = MXFP4Linear(cfg.d_ff, cfg.d_model, use_hadamard=cfg.use_hadamard)
        elif self.ffn_type == "relu2":
            self.wu = MXFP4Linear(cfg.d_model, cfg.d_ff, use_hadamard=cfg.use_hadamard)
            self.wd = MXFP4Linear(cfg.d_ff, cfg.d_model, use_hadamard=cfg.use_hadamard)
        else:
            raise ValueError(f"Unknown ffn_type: {self.ffn_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ffn_type == "swiglu":
            g = F.silu(self.wg(x).clamp(-self.clamp, self.clamp))
            u = self.wu(x).clamp(-self.clamp, self.clamp)
            return self.wd(g * u)
        else:
            u = F.relu(self.wu(x)).clamp(max=self.clamp)
            return self.wd(u * u)


class SharedLayerBody(nn.Module):
    """Heavy MXFP4 weights shared across loops (attention + FFN)."""

    def __init__(self, cfg: CalcSeekConfig, is_kda: bool):
        super().__init__()
        self.attn = KimiDeltaAttention(cfg) if is_kda else GatedGQA(cfg)
        self.ffn = TinyFFN(cfg)


class PassAdapter(nn.Module):
    """
    Lightweight per-effective-layer parameters (norms, QK-Norm, mHC 2-stream mixing,
    AttnRes query, and loop bias) so looped passes specialize cleanly at tiny param cost.
    """

    def __init__(self, cfg: CalcSeekConfig, pass_idx: int):
        super().__init__()
        d_head = cfg.d_model // cfg.n_q_heads
        self.norm1 = RMSNorm(cfg.d_model)
        self.norm2 = RMSNorm(cfg.d_model)
        self.q_norm = RMSNorm(d_head)
        self.k_norm = RMSNorm(d_head)
        self.use_mhc = cfg.use_mhc
        self.use_attn_res = cfg.use_attn_res

        if cfg.n_loops > 1:
            self.loop_bias = nn.Parameter(torch.zeros(cfg.d_model))
        else:
            self.register_parameter("loop_bias", None)

        if self.use_attn_res:
            self.attn_res_q = nn.Parameter(torch.zeros(cfg.d_model))
        if self.use_mhc:
            # 2-stream doubly-stochastic mixing:
            # M = [[p, 1-p], [1-p, p]] with p = sigmoid(logit_p) (exact Birkhoff polytope for n=2!)
            # Plus read weights w_in (softmax over 2 streams) & write weights w_out (sigmoid over 2 streams).
            self.mhc_p = nn.Parameter(torch.tensor(2.2))              # starts ~0.90 identity
            self.mhc_in = nn.Parameter(torch.tensor([1.0, 0.0]))      # read blend
            self.mhc_out = nn.Parameter(torch.tensor([0.5, 0.5]))     # write scale
        if cfg.use_v_res and pass_idx > 0:
            self.v_lambda = nn.Parameter(torch.tensor(-2.0))          # starts near 0.12 blend
        else:
            self.register_parameter("v_lambda", None)


class CalcSeekModel(nn.Module):
    def __init__(self, cfg: CalcSeekConfig, canon_lut: list[int] | None = None):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_emb)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        self.emb_proj = MXFP4Linear(cfg.d_emb, cfg.d_model, use_hadamard=cfg.use_hadamard)
        self.emb_qat_enabled: bool = cfg.emb_mxfp4

        if cfg.use_engram:
            # v1 does not include src/engram.py; import it only when v2 is enabled.
            from src.engram import EngramMemory

            self.engram = EngramMemory(
                vocab_size=cfg.vocab_size,
                d_model=cfg.d_model,
                total_params=cfg.engram_params,
                d_ng=cfg.engram_d_ng,
                orders=cfg.engram_orders,
                num_hashes=cfg.engram_num_hashes,
                quant_mode=cfg.engram_quant,
                hash_mode=cfg.engram_hash_mode,
                inject_mode=cfg.engram_inject,
                engram_dropout=cfg.engram_dropout,
                canon_lut=canon_lut,
            )
        else:
            self.engram = None

        # Decide which unique layers are KDA vs GQA
        layers = []
        for i in range(cfg.n_unique_layers):
            if cfg.attn_pattern == "kda_hybrid":
                # Kimi K3 hybrid: every 4th layer (when mult of 4) or last unique block is full Gated GQA
                if cfg.n_unique_layers % 4 == 0:
                    is_kda = ((i + 1) % 4 != 0)
                else:
                    is_kda = (i != cfg.n_unique_layers - 1)
            else:
                is_kda = False
            layers.append(SharedLayerBody(cfg, is_kda=is_kda))
        self.layers = nn.ModuleList(layers)

        self.passes = nn.ModuleList(
            [PassAdapter(cfg, p) for p in range(cfg.n_effective_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model)

        if cfg.use_rope:
            cos, sin = precompute_rope(cfg.d_model // cfg.n_q_heads, cfg.max_seq_len)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.register_buffer("rope_cos", None, persistent=False)
            self.register_buffer("rope_sin", None, persistent=False)

    def _quant_emb(self) -> torch.Tensor:
        if not self.emb_qat_enabled:
            return self.emb.weight
        if self.cfg.emb_int8:
            from src.engram import quant_engram_int8_row_ste
            return quant_engram_int8_row_ste(self.emb.weight)
        if self.cfg.emb_mxfp4:
            return mxfp4_quantize_ste(self.emb.weight)
        return self.emb.weight

    def _embed(self, idx: torch.Tensor) -> torch.Tensor:
        w = self._quant_emb()
        e = F.embedding(idx, w)
        return self.emb_proj(e)

    def _lm_head(self, x: torch.Tensor) -> torch.Tensor:
        # Tied factorized head: x (B,T,d_model) -> d_emb -> vocab
        if self.emb_proj.qat_enabled:
            x = act_int8_ste(x)
            w_proj = mxfp4_quantize_ste(self.emb_proj.weight)
        else:
            w_proj = self.emb_proj.weight
        h_emb = F.linear(x, w_proj.t())
        w_emb = self._quant_emb()
        if self.emb_proj.qat_enabled:
            h_emb = act_int8_ste(h_emb)
        return F.linear(h_emb, w_emb)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self._embed(idx)
        e_early = None
        e_late = None
        if self.engram is not None:
            if self.cfg.engram_hash_mode == "dual_canon_raw":
                e_early = self.engram.lookup(idx, hash_mode_override="canon")
                e_late = self.engram.lookup(idx, hash_mode_override="raw")
            else:
                e_early = self.engram.lookup(idx)
                e_late = e_early
        if e_early is not None and self.cfg.engram_inject == "input":
            x = self.engram.inject_early(x, e_early)

        # mHC maintains 2 parallel residual streams (s0, s1) initialized from x
        s0 = x
        s1 = x
        # AttnRes stores a compact list of past depth checkpoints (initial + each layer output)
        history = [x]
        inv_sqrt_d = 1.0 / math.sqrt(self.cfg.d_model)
        v_first = None

        pass_idx = 0
        for _ in range(self.cfg.n_loops):
            for body in self.layers:
                adp = self.passes[pass_idx]
                cur_pass = pass_idx
                pass_idx += 1

                if adp.use_mhc:
                    # Exact 2x2 doubly-stochastic mixing (Birkhoff manifold)
                    p = torch.sigmoid(adp.mhc_p)
                    ns0 = p * s0 + (1.0 - p) * s1
                    ns1 = (1.0 - p) * s0 + p * s1
                    s0, s1 = ns0, ns1
                    win = torch.softmax(adp.mhc_in, dim=0)
                    h_stream = win[0] * s0 + win[1] * s1
                else:
                    h_stream = s0

                if adp.use_attn_res:
                    # Kimi K3 AttnRes over depth history
                    S = torch.stack(history, dim=0)  # (K, B, T, C)
                    scores = (S.float() * adp.attn_res_q.float()).sum(dim=-1, keepdim=True) * inv_sqrt_d
                    weights = torch.softmax(scores, dim=0).to(S.dtype)
                    h_in = 0.5 * h_stream + 0.5 * (weights * S).sum(dim=0)
                else:
                    h_in = h_stream

                if adp.loop_bias is not None:
                    h_in = h_in + adp.loop_bias

                # DeepSeek-V4 Layer-1 context-gated Engram injection (right after Layer 0!)
                if e_early is not None and cur_pass == 1 and self.cfg.engram_inject in ("layer1", "dual"):
                    h_in = self.engram.inject_early(h_in, e_early)

                # Sub-block 1: Attention
                attn_out, v_raw = body.attn(
                    adp.norm1(h_in), adp.q_norm, adp.k_norm, self.rope_cos, self.rope_sin,
                    v_first=(v_first if self.cfg.use_v_res else None),
                    v_lambda=adp.v_lambda,
                )
                if cur_pass == 0 and self.cfg.use_v_res:
                    v_first = v_raw
                h_mid = h_in + attn_out
                # Sub-block 2: FFN
                ffn_out = body.ffn(adp.norm2(h_mid))
                delta = attn_out + ffn_out

                if adp.use_mhc:
                    wout = torch.sigmoid(adp.mhc_out) * 2.0  # centered around ~1.0
                    s0 = s0 + wout[0] * delta
                    s1 = s1 + wout[1] * delta
                    layer_out = 0.5 * (s0 + s1)
                else:
                    s0 = s0 + delta
                    layer_out = s0

                if adp.use_attn_res:
                    history.append(layer_out)

        out = 0.5 * (s0 + s1) if self.cfg.use_mhc else s0
        if e_late is not None and self.cfg.engram_inject in ("output", "dual"):
            out = self.engram.inject_late(out, e_late)
        logits = self._lm_head(self.final_norm(out))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def make_preset(preset: str) -> CalcSeekConfig:
    """Standard ~150k parameter ablation presets (all dims multiples of 32/16)."""
    if preset == "A1_dense5_swiglu":
        return CalcSeekConfig(
            name=preset, n_unique_layers=5, n_loops=1, n_q_heads=4, n_kv_heads=2,
            d_ff=64, ffn_type="swiglu", attn_pattern="gqa",
        )
    if preset == "A2_dense5_relu2":
        # Exact same param count as A1 (2*64*96 == 3*64*64 == 12,288/layer)!
        return CalcSeekConfig(
            name=preset, n_unique_layers=5, n_loops=1, n_q_heads=4, n_kv_heads=2,
            d_ff=96, ffn_type="relu2", attn_pattern="gqa",
        )
    if preset == "A3_loop4x2_swiglu":
        return CalcSeekConfig(
            name=preset, n_unique_layers=4, n_loops=2, n_q_heads=4, n_kv_heads=2,
            d_ff=96, ffn_type="swiglu", attn_pattern="gqa",
        )
    if preset == "A4_kimi_kda_hybrid":
        # Kimi K3 3:1 KDA + Gated GQA, looped x2 = 6 KDA + 2 GQA, NoPE!
        return CalcSeekConfig(
            name=preset, n_unique_layers=4, n_loops=2, n_q_heads=4, n_kv_heads=2,
            d_ff=96, ffn_type="swiglu", attn_pattern="kda_hybrid", use_rope=False,
        )
    if preset == "A3_loop4x2_relu2":
        return CalcSeekConfig(
            name=preset, n_unique_layers=4, n_loops=2, n_q_heads=4, n_kv_heads=2,
            d_ff=128, ffn_type="relu2", attn_pattern="gqa",
        )
    if preset == "A3_loop4x3_swiglu":
        return CalcSeekConfig(
            name=preset, n_unique_layers=4, n_loops=3, n_q_heads=4, n_kv_heads=2,
            d_ff=96, ffn_type="swiglu", attn_pattern="gqa",
        )
    raise ValueError(f"Unknown preset: {preset}")
