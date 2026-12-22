#!/usr/bin/env python3
"""Verify that the deployed v1 weight arrays match the trained checkpoint best.pt."""
from __future__ import annotations

import re
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import CalcSeekConfig, CalcSeekModel


def parse_u8_array(text: str, name: str) -> bytes:
    m = re.search(rf"const\s+\w+\s+{name}\[(\d+)\]\s*=\s*\{{(.*?)\}};", text, re.S)
    vals = [int(v, 0) & 0xFF for v in re.findall(r"0x[0-9A-Fa-f]+|-?\d+", m.group(2))]
    assert len(vals) == int(m.group(1)), name
    return bytes(vals)


def quantize_mxfp4_blocks(w_tensor: torch.Tensor, block_size: int = 32):
    w = w_tensor.detach().float().cpu().numpy()
    flat = w.reshape(-1, block_size)
    amax = np.maximum(np.max(np.abs(flat), axis=-1, keepdims=True), 1e-12)
    exp = np.clip(np.ceil(np.log2(amax / 6.0)), -126.0, 127.0).astype(np.int8)
    scale = np.exp2(exp.astype(np.float32))
    x = np.clip(flat / scale, -6.0, 6.0)
    neg = x < 0.0
    ax = np.abs(x)
    code = np.zeros_like(ax, dtype=np.uint8)
    for thresh, val in ((0.25, 1), (0.75, 2), (1.25, 3), (1.75, 4), (2.50, 5), (3.50, 6), (5.00, 7)):
        code = np.where(ax >= thresh, val, code)
    nib = np.where(neg & (code != 0), code | 8, code).astype(np.uint8)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    return packed.tobytes(), exp.reshape(-1).tobytes()


def main() -> None:
    ckpt_path = ROOT / "pytorch_reference" / "best.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    print("checkpoint keys:", sorted(ck.keys()))
    cfg_dict = dict(ck["config"])
    cfg_dict.pop("n_effective_layers", None)
    cfg = CalcSeekConfig(**cfg_dict)
    print("checkpoint config:", {k: v for k, v in cfg.to_dict().items() if k in (
        "name", "vocab_size", "d_emb", "d_model", "n_unique_layers", "n_loops",
        "n_q_heads", "n_kv_heads", "d_ff", "ffn_type", "attn_pattern", "use_rope",
        "use_attn_gate", "use_attn_res", "use_mhc", "swiglu_clamp", "use_engram")})

    model = CalcSeekModel(cfg).eval()
    model.load_state_dict(ck["model"])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"checkpoint param count: {n_params:,}")
    assert n_params == 155472, n_params
    assert not cfg.use_engram, "checkpoint unexpectedly enables v2 engram"

    # Rebuild MXFP4 arrays in exact exporter order.
    mxfp4_specs = [("emb", model.emb.weight), ("emb_proj", model.emb_proj.weight)]
    for li, body in enumerate(model.layers):
        mxfp4_specs.extend([
            (f"l{li}_wq", body.attn.wq.weight),
            (f"l{li}_wk", body.attn.wk.weight),
            (f"l{li}_wv", body.attn.wv.weight),
            (f"l{li}_wo", body.attn.wo.weight),
            (f"l{li}_wg", body.ffn.wg.weight),
            (f"l{li}_wu", body.ffn.wu.weight),
            (f"l{li}_wd", body.ffn.wd.weight),
        ])
    nib_buf = bytearray()
    exp_buf = bytearray()
    for _, w in mxfp4_specs:
        nb, eb = quantize_mxfp4_blocks(w)
        nib_buf.extend(nb)
        exp_buf.extend(eb)

    # Rebuild FP16 array in exact exporter order.
    fp16_vals: list[int] = []

    def add_fp16(t: torch.Tensor):
        arr = t.detach().float().cpu().numpy().astype(np.float16).view(np.uint16).reshape(-1)
        fp16_vals.extend(int(v) for v in arr)

    for li, body in enumerate(model.layers):
        if li < 3:
            add_fp16(body.attn.conv_w)
            add_fp16(body.attn.conv_b)
            add_fp16(body.attn.w_abg.weight)
            add_fp16(body.attn.w_abg.bias)
        else:
            add_fp16(body.attn.w_gate.weight)
            add_fp16(body.attn.w_gate.bias)
    for adp in model.passes:
        add_fp16(adp.norm1.weight)
        add_fp16(adp.norm2.weight)
        add_fp16(adp.q_norm.weight)
        add_fp16(adp.k_norm.weight)
        add_fp16(adp.loop_bias)
        add_fp16(adp.attn_res_q)
        add_fp16(torch.cat([adp.mhc_p.reshape(1), adp.mhc_in.reshape(2), adp.mhc_out.reshape(2)]))
    add_fp16(model.final_norm.weight)

    weights_c = (ROOT / "native" / "calcseek_weights.c").read_text(encoding="utf-8")
    exp_nib = parse_u8_array(weights_c, "cs_mxfp4_nib")
    exp_exp = parse_u8_array(weights_c, "cs_mxfp4_exp")

    bin_blob = (ROOT / "native" / "calcseek_model.bin").read_bytes()
    n_nib, n_exp, n_fp16, _ = struct.unpack("<IIII", bin_blob[4:20])
    bin_nib = bin_blob[20 : 20 + n_nib]
    bin_exp = bin_blob[20 + n_nib : 20 + n_nib + n_exp]
    bin_fp16 = np.frombuffer(bin_blob[20 + n_nib + n_exp : 20 + n_nib + n_exp + n_fp16 * 2], dtype="<u2")

    print(f"nibbles match C array : {bytes(nib_buf) == exp_nib} ({len(nib_buf):,} B)")
    print(f"exps match C array    : {bytes(exp_buf) == exp_exp} ({len(exp_buf):,} B)")
    print(f"nibbles match .bin    : {bytes(nib_buf) == bin_nib}")
    print(f"exps match .bin       : {bytes(exp_buf) == bin_exp}")
    print(f"fp16 match .bin       : {np.array_equal(np.array(fp16_vals, dtype='<u2'), bin_fp16)} ({len(fp16_vals):,} params)")
    assert bytes(nib_buf) == exp_nib and bytes(exp_buf) == exp_exp
    assert bytes(nib_buf) == bin_nib and bytes(exp_buf) == bin_exp
    assert np.array_equal(np.array(fp16_vals, dtype="<u2"), bin_fp16)
    print("CHECKPOINT MATCHES DEPLOYED WEIGHTS EXACTLY")


if __name__ == "__main__":
    main()
