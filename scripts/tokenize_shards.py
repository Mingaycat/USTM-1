#!/usr/bin/env python3
"""
Phase 1c: Tokenize cleaned English & conversational corpus into uint16
memory-mapped shards capped cleanly at --target-tokens (default 300M unique tokens),
maintaining an explicit chat/prose domain mix + separate held-out validation bins.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


def encode_lines_to_array(tok: Tokenizer, lines: list[str], batch_size: int = 8192, max_tokens: int | None = None) -> np.ndarray:
    chunks = []
    total = 0
    for i in range(0, len(lines), batch_size):
        batch = lines[i : i + batch_size]
        encs = tok.encode_batch(batch)
        for e in encs:
            ids = e.ids
            if not ids:
                continue
            arr = np.asarray(ids, dtype=np.uint16)
            chunks.append(arr)
            total += len(arr)
            if max_tokens is not None and total >= max_tokens:
                out = np.concatenate(chunks)[:max_tokens]
                return out
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-dir", type=Path, default=Path.home() / "calc_llm/data/clean")
    ap.add_argument("--tokenizer", type=Path, default=Path.home() / "calc_llm/tokenizers/bpe_768.json")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "calc_llm/data/shards_768")
    ap.add_argument("--target-tokens", type=int, default=300_000_000)
    ap.add_argument("--prose-frac", type=float, default=0.33, help="Fraction of tokens from TinyStories prose")
    ap.add_argument("--shard-size", type=int, default=50_000_000, help="Tokens per train shard")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    tok = Tokenizer.from_file(str(args.tokenizer))
    vocab_size = tok.get_vocab_size()
    assert vocab_size < 65535, "Vocab must fit in uint16"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded tokenizer {args.tokenizer.name} (vocab={vocab_size})", flush=True)

    # 1. Validation splits
    val_meta = {}
    for split_name, fname in (("val_chat", "val_chat.txt"), ("val_prose", "val_prose.txt")):
        p = args.clean_dir / fname
        lines = p.read_text(encoding="ascii").splitlines()
        arr = encode_lines_to_array(tok, lines)
        out_bin = args.out_dir / f"{split_name}.bin"
        arr.tofile(out_bin)
        val_meta[split_name] = {"tokens": int(len(arr)), "docs": len(lines), "file": out_bin.name}
        print(f"[VAL] {split_name:10s}: {len(arr):10,} tokens ({len(lines):,} docs) -> {out_bin.name}", flush=True)

    # 2. Load training docs by domain (all chat sources vs prose)
    chat_docs = []
    chat_sources = ["train_human_chat.txt", "train_tinydialogues.txt", "train_soda.txt"]
    source_doc_counts = {}
    for fname in chat_sources:
        p = args.clean_dir / fname
        if p.exists():
            lns = p.read_text(encoding="ascii").splitlines()
            source_doc_counts[fname] = len(lns)
            chat_docs.extend(lns)
    rng.shuffle(chat_docs)

    prose_path = args.clean_dir / "train_tinystories.txt"
    prose_docs = prose_path.read_text(encoding="ascii").splitlines() if prose_path.exists() else []
    source_doc_counts["train_tinystories.txt"] = len(prose_docs)
    rng.shuffle(prose_docs)

    prose_budget = int(args.target_tokens * args.prose_frac)
    chat_budget = args.target_tokens - prose_budget
    print(f"Target train budget: {args.target_tokens:,} tokens (chat={chat_budget:,}, prose={prose_budget:,})", flush=True)

    # Tokenize chat & prose up to exact budgets, then interleave at document level
    def collect_budget(docs: list[str], budget: int, label: str) -> tuple[list[np.ndarray], int]:
        kept = []
        tot = 0
        bs = 8192
        for i in range(0, len(docs), bs):
            encs = tok.encode_batch(docs[i : i + bs])
            for e in encs:
                if not e.ids:
                    continue
                a = np.asarray(e.ids, dtype=np.uint16)
                kept.append(a)
                tot += len(a)
                if tot >= budget:
                    print(f"  [{label}] reached {tot:,} tokens across {len(kept):,} docs", flush=True)
                    return kept, tot
        print(f"  [{label}] exhausted all {len(kept):,} docs => {tot:,} tokens (budget was {budget:,})", flush=True)
        return kept, tot

    chat_arrays, chat_toks = collect_budget(chat_docs, chat_budget, "chat")
    prose_arrays, prose_toks = collect_budget(prose_docs, prose_budget, "prose")

    # If one bucket came slightly short, top up from the other if needed
    all_arrays = chat_arrays + prose_arrays
    rng.shuffle(all_arrays)
    full_train = np.concatenate(all_arrays)
    if len(full_train) > args.target_tokens:
        full_train = full_train[: args.target_tokens]

    # Write shards
    n_total = len(full_train)
    shards = []
    for idx, start in enumerate(range(0, n_total, args.shard_size)):
        end = min(start + args.shard_size, n_total)
        shard_arr = full_train[start:end]
        shard_name = f"train_{idx:03d}.bin"
        shard_arr.tofile(args.out_dir / shard_name)
        shards.append({"file": shard_name, "tokens": int(len(shard_arr))})
        print(f"[TRAIN] {shard_name}: {len(shard_arr):10,} tokens", flush=True)

    # Integrity & sanity decode check
    sample_ids = full_train[:120].tolist()
    sample_decoded = tok.decode(sample_ids, skip_special_tokens=False)
    e_id = tok.token_to_id("<|e|>")
    u_id = tok.token_to_id("<|u|>")
    a_id = tok.token_to_id("<|a|>")
    s_id = tok.token_to_id("<|s|>")
    special_counts = {
        "<|e|>": int(np.sum(full_train == e_id)),
        "<|u|>": int(np.sum(full_train == u_id)),
        "<|a|>": int(np.sum(full_train == a_id)),
        "<|s|>": int(np.sum(full_train == s_id)),
    }

    meta = {
        "tokenizer": str(args.tokenizer),
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "total_train_tokens": int(n_total),
        "chat_tokens_collected": int(chat_toks),
        "prose_tokens_collected": int(prose_toks),
        "actual_chat_frac": round(chat_toks / max(chat_toks + prose_toks, 1), 4),
        "special_token_counts": special_counts,
        "train_shards": shards,
        "val_splits": val_meta,
        "source_doc_counts": source_doc_counts,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\n=== INTEGRITY CHECK ===")
    print(f"Total train tokens: {n_total:,} ({n_total * 2 / 1e6:.1f} MB uint16)")
    print(f"Max token ID: {int(full_train.max())} (vocab_size={vocab_size})")
    print(f"Special counts: {special_counts}")
    print(f"Sample decode (first 120 toks):\n  {sample_decoded}")


if __name__ == "__main__":
    main()
