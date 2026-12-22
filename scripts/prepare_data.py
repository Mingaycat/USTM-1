#!/usr/bin/env python3
"""
Phase 1a: Download, clean, ASCII-normalize, and deduplicate ~300M+ tokens
of pure English & everyday conversational data (no web/fact dumps).

Formatting:
  - Dialogues:  <|u|> turn0 <|a|> turn1 <|u|> turn2 <|a|> turn3 <|e|>
  - Simple prose (TinyStories): <|s|> story text <|e|>

Outputs into ~/calc_llm/data/clean/:
  - train_soda.txt          (~600 MB clean everyday dialogues)
  - train_tinystories.txt   (~360 MB clean simple grammatical English)
  - train_tinydialogues.txt (~120 MB ultra-simple dialogues)
  - train_human_chat.txt    (EmpatheticDialogues + Synthetic-Persona-Chat)
  - val_chat.txt            (Held-out SODA val + EmpatheticDialogues val/test)
  - val_prose.txt           (Held-out TinyStories val)
  - stats.json
"""
import argparse
import json
import os
import re
import time
import unicodedata
from pathlib import Path

import xxhash
from datasets import load_dataset


SPECIAL_TOKENS = ("<|bos|>", "<|u|>", "<|a|>", "<|s|>", "<|e|>")

UNICODE_MAP = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u00a0": " ",
    "\u200b": "",
    "\ufeff": "",
})

BAD_PATTERNS = re.compile(
    r"(https?://|www\.|\.com\b|\.org\b|\[user\s*\d|\[person|<[^>]+>|\{|\}|```|__|@\w+)",
    re.IGNORECASE,
)
WS_RE = re.compile(r"\s+")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([?.!,;:])")
SPEAKER_PREFIX_RE = re.compile(r"^\s*\*{0,2}[A-Za-z0-9 _'-]{1,24}\*{0,2}\s*:\s*")


def normalize_ascii(text: str) -> str:
    if not text:
        return ""
    text = text.translate(UNICODE_MAP)
    text = unicodedata.normalize("NFKD", text)
    # Keep printable ASCII only (32..126) + newline normalized to space
    text = "".join(ch if 32 <= ord(ch) <= 126 else " " for ch in text)
    text = WS_RE.sub(" ", text).strip()
    text = SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    # Strip balanced outer quotes if entire utterance was quoted
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"' and text.count('"') == 2:
        text = text[1:-1].strip()
    return text


def is_clean_text(text: str, min_chars: int = 8) -> bool:
    if len(text) < min_chars:
        return False
    if BAD_PATTERNS.search(text):
        return False
    # Must be mostly letters/spaces/basic punctuation (reject digit-heavy junk)
    alpha = sum(c.isalpha() for c in text)
    if alpha < len(text) * 0.55:
        return False
    return True


def format_dialogue(turns: list[str]) -> str | None:
    cleaned = []
    for t in turns:
        c = normalize_ascii(t)
        if not c or BAD_PATTERNS.search(c):
            return None
        cleaned.append(c)
    if len(cleaned) < 2:
        return None
    joined_plain = " ".join(cleaned)
    if not is_clean_text(joined_plain, min_chars=24):
        return None
    parts = []
    for i, utt in enumerate(cleaned):
        role = "<|u|>" if i % 2 == 0 else "<|a|>"
        parts.append(f"{role}{utt}")
    return "".join(parts) + "<|e|>"


def write_docs(out_path: Path, docs_iter, target_bytes: int | None, seen_hashes: set[int], name: str):
    t0 = time.time()
    n_docs = 0
    n_bytes = 0
    n_dup = 0
    with out_path.open("w", encoding="ascii", newline="\n") as f:
        for doc in docs_iter:
            if not doc:
                continue
            h = xxhash.xxh64_intdigest(doc.encode("ascii"))
            if h in seen_hashes:
                n_dup += 1
                continue
            seen_hashes.add(h)
            line = doc + "\n"
            f.write(line)
            n_docs += 1
            n_bytes += len(line)
            if target_bytes is not None and n_bytes >= target_bytes:
                break
            if n_docs % 100_000 == 0:
                print(f"  [{name}] {n_docs:,} docs | {n_bytes / 1e6:.1f} MB | {time.time()-t0:.1f}s", flush=True)
    dt = time.time() - t0
    print(f"[DONE] {name}: {n_docs:,} unique docs (skipped {n_dup:,} dups) | {n_bytes / 1e6:.2f} MB in {dt:.1f}s", flush=True)
    return {"docs": n_docs, "bytes": n_bytes, "dups_skipped": n_dup}


def iter_soda(split: str):
    ds = load_dataset("allenai/soda", split=split, streaming=True)
    for row in ds:
        turns = row.get("dialogue")
        if isinstance(turns, list) and len(turns) >= 2:
            doc = format_dialogue(turns)
            if doc:
                yield doc


def iter_tinystories(split: str):
    ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    for row in ds:
        txt = normalize_ascii(row.get("text", ""))
        if is_clean_text(txt, min_chars=80):
            yield f"<|s|>{txt}<|e|>"


def iter_tinydialogues():
    ds = load_dataset("styfeng/TinyDialogues", split="train", streaming=True)
    for row in ds:
        raw = row.get("text", "")
        if not raw:
            continue
        lines = [ln.strip() for ln in raw.replace("\\n", "\n").splitlines() if ln.strip()]
        turns = []
        for ln in lines:
            # Only keep speaker-attributed lines
            if ":" in ln:
                utt = SPEAKER_PREFIX_RE.sub("", ln).strip()
                if utt:
                    turns.append(utt)
        if len(turns) >= 2:
            doc = format_dialogue(turns)
            if doc:
                yield doc


def iter_empathetic(split: str):
    ds = None
    for cand in ([split] if split != "valid" else ["valid", "validation"]):
        try:
            ds = load_dataset("Estwld/empathetic_dialogues_llm", split=cand, streaming=True)
            break
        except Exception:
            continue
    if ds is None:
        return
    for row in ds:
        convs = row.get("conversations")
        if isinstance(convs, list) and len(convs) >= 2:
            turns = [m.get("content", "") for m in convs if isinstance(m, dict)]
            doc = format_dialogue(turns)
            if doc:
                yield doc


def iter_persona_chat():
    ds = load_dataset("google/Synthetic-Persona-Chat", split="train", streaming=True)
    for row in ds:
        raw = row.get("Best Generated Conversation", "")
        if not raw:
            continue
        turns = []
        for ln in raw.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            utt = SPEAKER_PREFIX_RE.sub("", ln).strip()
            if utt:
                turns.append(utt)
        if len(turns) >= 2:
            doc = format_dialogue(turns)
            if doc:
                yield doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "calc_llm/data/clean")
    # Default byte caps tuned so total corpus comfortably exceeds 300M unique BPE-768 tokens (~1.05 GB total)
    ap.add_argument("--soda-mb", type=float, default=620.0)
    ap.add_argument("--tinystories-mb", type=float, default=380.0)
    ap.add_argument("--tinydialogues-mb", type=float, default=120.0)
    ap.add_argument("--val-chat-mb", type=float, default=6.0)
    ap.add_argument("--val-prose-mb", type=float, default=4.0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    seen = set()
    stats = {}

    # 1. Held-out validation FIRST so zero val docs can ever leak into train!
    print("=== Building held-out validation splits first (zero leakage) ===", flush=True)
    def val_chat_gen():
        yield from iter_empathetic("valid")
        yield from iter_empathetic("test")
        yield from iter_soda("validation")

    stats["val_chat"] = write_docs(
        args.out_dir / "val_chat.txt",
        val_chat_gen(),
        int(args.val_chat_mb * 1e6),
        seen,
        "val_chat",
    )
    stats["val_prose"] = write_docs(
        args.out_dir / "val_prose.txt",
        iter_tinystories("validation"),
        int(args.val_prose_mb * 1e6),
        seen,
        "val_prose",
    )

    # 2. Training sources (deduplicated against val + each other)
    print("=== Building training splits ===", flush=True)
    def human_chat_gen():
        yield from iter_empathetic("train")
        yield from iter_persona_chat()

    stats["train_human_chat"] = write_docs(
        args.out_dir / "train_human_chat.txt",
        human_chat_gen(),
        None,
        seen,
        "train_human_chat",
    )
    stats["train_tinydialogues"] = write_docs(
        args.out_dir / "train_tinydialogues.txt",
        iter_tinydialogues(),
        int(args.tinydialogues_mb * 1e6),
        seen,
        "train_tinydialogues",
    )
    stats["train_soda"] = write_docs(
        args.out_dir / "train_soda.txt",
        iter_soda("train"),
        int(args.soda_mb * 1e6),
        seen,
        "train_soda",
    )
    stats["train_tinystories"] = write_docs(
        args.out_dir / "train_tinystories.txt",
        iter_tinystories("train"),
        int(args.tinystories_mb * 1e6),
        seen,
        "train_tinystories",
    )

    total_train_bytes = sum(v["bytes"] for k, v in stats.items() if k.startswith("train_"))
    stats["summary"] = {
        "total_train_bytes": total_train_bytes,
        "total_train_mb": round(total_train_bytes / 1e6, 2),
        "total_unique_docs": len(seen),
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\n=== ALL CLEANED === Total train: {total_train_bytes / 1e6:.2f} MB across {len(seen):,} unique docs.")


if __name__ == "__main__":
    main()
