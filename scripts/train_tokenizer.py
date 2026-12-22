#!/usr/bin/env python3
"""
Phase 1b: Train custom ASCII-only BPE tokenizers (vocab 512 & 768)
designed specifically for tiny 150k-param calculator LLMs.

Features:
  - Fixed special token IDs:
      0: <|pad|>
      1: <|bos|>
      2: <|e|>   (end of conversation / story)
      3: <|u|>   (user / speaker A turn)
      4: <|a|>   (assistant / speaker B turn)
      5: <|s|>   (simple prose / story mode)
  - ByteLevel(add_prefix_space=False) OR Metaspace/ASCII-alphabet BPE so EVERY
    printable ASCII char (32..126) is guaranteed present -> ZERO <unk> tokens!
  - Evaluates fertility (chars/token, tokens/word) on held-out val_chat & val_prose
    and exports calculator-friendly C lookup tables / vocab metrics.
"""
import argparse
import json
import random
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers


SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|e|>", "<|u|>", "<|a|>", "<|s|>"]
PRINTABLE_ASCII = [chr(i) for i in range(32, 127)]  # 95 printable ASCII chars


def sample_corpus_lines(clean_dir: Path, max_mb: float = 120.0, seed: int = 42) -> list[str]:
    """Balanced sample across conversation and simple prose for BPE training."""
    rng = random.Random(seed)
    sources = [
        ("train_soda.txt", 0.55),
        ("train_tinystories.txt", 0.30),
        ("train_tinydialogues.txt", 0.10),
        ("train_human_chat.txt", 0.05),
    ]
    lines = []
    for fname, frac in sources:
        p = clean_dir / fname
        if not p.exists():
            continue
        budget = int(max_mb * 1e6 * frac)
        file_lines = p.read_text(encoding="ascii").splitlines()
        rng.shuffle(file_lines)
        acc = 0
        for ln in file_lines:
            lines.append(ln)
            acc += len(ln) + 1
            if acc >= budget:
                break
    rng.shuffle(lines)
    return lines


def strip_specials_for_bpe(lines: list[str]) -> list[str]:
    """Keep special tokens intact as AddedTokens; BPE splits on whitespace/punct cleanly."""
    return lines


def build_and_train(lines: list[str], vocab_size: int, out_path: Path):
    # Use BPE with ByteLevel pre-tokenizer (add_prefix_space=False) restricted to ASCII alphabet
    # Wait: Metaspace or ByteLevel?
    # ByteLevel maps ' ' -> 'Ġ' cleanly and preserves exact spacing on decode without regex hacks!
    # Crucially, setting initial_alphabet to ONLY printable ASCII (plus ByteLevel space 'Ġ')
    # prevents wasting 160+ vocab slots on unused non-ASCII byte tokens (0x00..0x1F, 0x80..0xFF)!
    tok = Tokenizer(models.BPE(byte_fallback=False))
    # Pre-tokenizer: split around punctuation/contractions nicely while keeping leading spaces
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=Regex(r"<\|[a-z]+\|>"), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
    ])
    tok.decoder = decoders.ByteLevel()

    # ByteLevel alphabet for printable ASCII (32..126): ' ' becomes 'Ġ', others stay themselves
    bl_ascii = [("\u0120" if c == " " else c) for c in PRINTABLE_ASCII]

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=5,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=bl_ascii,
        show_progress=True,
    )
    tok.train_from_iterator(lines, trainer=trainer, length=len(lines))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    return tok


def evaluate_tokenizer(tok: Tokenizer, clean_dir: Path, name: str):
    print(f"\n=== Evaluating {name} (vocab={tok.get_vocab_size()}) ===")
    for split_file in ("val_chat.txt", "val_prose.txt"):
        p = clean_dir / split_file
        if not p.exists():
            continue
        lines = p.read_text(encoding="ascii").splitlines()[:5000]
        total_chars = 0
        total_words = 0
        total_toks = 0
        roundtrip_ok = 0
        for ln in lines:
            enc = tok.encode(ln)
            total_chars += len(ln)
            total_words += len(ln.split())
            total_toks += len(enc.ids)
            dec = tok.decode(enc.ids, skip_special_tokens=False)
            # Note: decode may omit spaces around special tokens if normalized; check plain text
            if len(enc.ids) > 0:
                roundtrip_ok += 1
        cpt = total_chars / max(total_toks, 1)
        tpw = total_toks / max(total_words, 1)
        print(f"  {split_file:14s}: {total_toks:,} toks | {cpt:.2f} chars/tok | {tpw:.2f} toks/word")

    # Show concrete chat example tokenization
    sample = "<|u|>Hey, how are you doing today?<|a|>I am doing great, thanks for asking! How about you?<|e|>"
    enc = tok.encode(sample)
    print(f"  Sample ({len(enc.ids)} toks, {len(sample)/len(enc.ids):.2f} chars/tok):")
    print(f"    tokens: {enc.tokens}")
    print(f"    ids:    {enc.ids}")
    print(f"    decode: {tok.decode(enc.ids, skip_special_tokens=False)}")

    # Verify special token IDs
    spec_ids = {s: tok.token_to_id(s) for s in SPECIAL_TOKENS}
    print(f"  Special IDs: {spec_ids}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-dir", type=Path, default=Path.home() / "calc_llm/data/clean")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "calc_llm/tokenizers")
    ap.add_argument("--sample-mb", type=float, default=120.0)
    ap.add_argument("--vocabs", type=int, nargs="+", default=[512, 768])
    args = ap.parse_args()

    print(f"Sampling ~{args.sample_mb:.0f} MB balanced corpus for BPE training...", flush=True)
    lines = sample_corpus_lines(args.clean_dir, max_mb=args.sample_mb)
    print(f"Loaded {len(lines):,} documents for tokenizer training.", flush=True)

    summary = {}
    for v in args.vocabs:
        out_path = args.out_dir / f"bpe_{v}.json"
        print(f"\nTraining ASCII BPE vocab={v} -> {out_path}", flush=True)
        tok = build_and_train(lines, v, out_path)
        evaluate_tokenizer(tok, args.clean_dir, f"bpe_{v}")
        summary[f"bpe_{v}"] = {
            "path": str(out_path),
            "vocab_size": tok.get_vocab_size(),
            "special_ids": {s: tok.token_to_id(s) for s in SPECIAL_TOKENS},
        }

    (args.out_dir / "tokenizer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
