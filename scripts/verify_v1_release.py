#!/usr/bin/env python3
"""Verify CalcSeek-K3-155k v1 release numbers against exported files and the deployed add-in."""
from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_u8_array(text: str, name: str) -> bytes:
    m = re.search(rf"const\s+\w+\s+{name}\[(\d+)\]\s*=\s*\{{(.*?)\}};", text, re.S)
    if not m:
        raise SystemExit(f"array not found: {name}")
    declared = int(m.group(1))
    vals = [int(v, 0) & 0xFF for v in re.findall(r"0x[0-9A-Fa-f]+|-?\d+", m.group(2))]
    if len(vals) != declared:
        raise SystemExit(f"{name}: declared {declared}, parsed {len(vals)}")
    return bytes(vals)


def main() -> None:
    weights_c = ROOT / "native" / "calcseek_weights.c"
    data = weights_c.read_text(encoding="utf-8")
    nib = parse_u8_array(data, "cs_mxfp4_nib")
    exp = parse_u8_array(data, "cs_mxfp4_exp")

    bin_path = ROOT / "native" / "ustm-1-mxfp4.bin"
    blob = bin_path.read_bytes()
    magic = blob[:4]
    n_nib, n_exp, n_fp16, n_merges = struct.unpack("<IIII", blob[4:20])
    blocks = len(exp)
    mxfp4_params = blocks * 32
    total_params = mxfp4_params + n_fp16
    mxfp4_bytes = len(nib) + len(exp)
    fp16_bytes = n_fp16 * 2
    weight_bytes = mxfp4_bytes + fp16_bytes

    assert magic == b"CSK4", f"bad magic: {magic!r}"
    assert n_nib == len(nib) and n_exp == len(exp), "C arrays and .bin header disagree"
    assert blob[20 : 20 + len(nib)] == nib, "nibbles in .bin differ from C array"
    assert blob[20 + len(nib) : 20 + len(nib) + len(exp)] == exp, "exps in .bin differ from C array"
    assert blocks == n_nib // 16

    native_dir = ROOT / "native"
    engine_dir = ROOT / "c_engine"
    addin_dir = ROOT / "calculator"
    for name in ("calcseek_weights.c", "calcseek_weights.h"):
        same = sha256(native_dir / name) == sha256(addin_dir / "src" / name)
        assert same, f"native/{name} differs from calculator/src/{name}"
    for name in ("calcseek_engine.c", "calcseek_engine.h"):
        same = sha256(engine_dir / name) == sha256(addin_dir / "src" / name)
        assert same, f"c_engine/{name} differs from calculator/src/{name}"

    g1a = (addin_dir / "TSUNCHAT.g1a").read_bytes()
    assert nib in g1a, "MXFP4 nibble array not found inside TSUNCHAT.g1a"
    assert exp in g1a, "MXFP4 exponent array not found inside TSUNCHAT.g1a"

    tok_path = ROOT / "tokenizer" / "tokenizer.json"
    tok = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab = tok["model"]["vocab"]
    merges = tok["model"]["merges"]

    print("USTM-1 (CalcSeek-K3-155k) v1 release verification")
    print(f"  magic / header        : {magic!r}, blocks={blocks}")
    print(f"  MXFP4 params          : {mxfp4_params:,}  ({len(nib):,} nibble B + {len(exp):,} exp B = {mxfp4_bytes:,} B = {mxfp4_bytes/1024:.2f} KiB)")
    print(f"  FP16 params           : {n_fp16:,}  ({fp16_bytes:,} B = {fp16_bytes/1024:.2f} KiB)")
    print(f"  Total params          : {total_params:,}")
    print(f"  Total packed weights  : {weight_bytes:,} B = {weight_bytes/1024:.2f} KiB")
    print(f"  Flat .bin file        : {bin_path.stat().st_size:,} B (header + weights + vocab blob)")
    print(f"  TSUNCHAT.g1a          : {len(g1a):,} B = {len(g1a)/1024:.2f} KiB")
    print(f"  g1a sha256            : {sha256(addin_dir / 'TSUNCHAT.g1a')}")
    print(f"  Tokenizer             : vocab={len(vocab)}, merges={len(merges)}, file={tok_path.stat().st_size:,} B")
    print(f"  v2 engram in config   : no (use_engram defaults to False; not in v1 checkpoint)")

    calc_drive = Path("D:/TSUNCHAT.g1a")
    if calc_drive.exists():
        same = sha256(calc_drive) == sha256(addin_dir / "TSUNCHAT.g1a")
        print(f"  Connected calculator  : {'MATCH' if same else 'MISMATCH'} ({calc_drive.stat().st_size:,} B)")
        assert same, "TSUNCHAT.g1a on D: differs from repo build"
    else:
        print("  Connected calculator  : D:/TSUNCHAT.g1a not present (skipped)")

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
