#!/usr/bin/env python3
"""
Stage 4D: On-Policy Native MXFP4 (W4A8) SimPO Polish for CalcSeek-K3-155k.

Pipeline:
  1. Loads best Stage 4C SFT checkpoint (native W4A8 MXFP4 QAT enabled).
  2. Samples K=4 on-policy replies per prompt across stratified user prompts
     (greetings, emotional support, banter, facts deflection, gibberish, weird/troll, dry).
  3. Automatically scores each reply on:
       - Clean EOS stop & punctuation (no mid-word cutoff)
       - Crisp target length (4-16 words)
       - Real English vocabulary validity (catches 155k subword glitches!)
       - Zero repetition loops & zero "so weird" / "weirdo" spam
       - Warm dere care on emotional/sad/tired/lonely prompts (rejects cold brush-offs)
       - Zero calculator/hardware/AI meta leaks
  4. Builds (chosen, rejected) pairs (using best on-policy vs worst on-policy, or
     gold short reply vs broken on-policy if all K=4 samples glitched).
  5. Runs lightweight native W4A8 SimPO + small SFT NLL anchor (no reference model needed!)
     and evaluates BEFORE vs AFTER on val_tsundere_500, val_s03_500, base_chat_FP4,
     and the full 18-prompt + multi-turn stress test.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.train_sft import (
    eval_base_retention,
    eval_sft_val,
    generate_reply,
    load_tsundere_splits,
    read_jsonl_any,
    run_stress_test,
)
from src.model import CalcSeekConfig, CalcSeekModel
from src.optim import HybridMuonAdamW
from src.quant import set_qat_enabled


META_BANNED = (
    "calculator", "hardware", "silicon", "processor", "microcontroller",
    "ai model", "language model", "chatbot", "artificial intelligence",
    "prompt", "system prompt", "openai", "deepseek", "kimi", "gemma",
)
SPAM_PHRASES = (
    "so weird", "weirdo", "being so weird", "so boring", "incredibly boring",
    "are you serious", "what is wrong with you",
)
COLD_EMOTIONAL = (
    "why are you telling me", "don't care", "do not care", "not my problem",
    "leave me alone", "go away", "who cares", "stop whining", "so dramatic",
)
WARM_EMOTIONAL = (
    "okay", "rest", "sleep", "here", "fine", "talk", "happen", "happened",
    "eat", "tea", "break", "sorry", "rough", "tough", "better", "company",
    "stay", "listen", "call", "care", "worry", "warm", "water", "nap",
)
WORD_RE = re.compile(r"[a-zA-Z]+(?:['-][a-zA-Z]+)*")


def load_valid_vocab(path: Path) -> set[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    vocab = set()
    with opener(path, "rt", encoding="utf-8") as f:
        for ln in f:
            w = ln.strip().lower()
            if w:
                vocab.add(w)
    return vocab


def score_reply(
    text: str,
    ended_cleanly: bool,
    bucket: str,
    valid_vocab: set[str],
) -> tuple[float, dict]:
    s = text.strip()
    low = s.lower()
    words = WORD_RE.findall(low)
    n_words = len(words)
    info = {"n_words": n_words, "ended": ended_cleanly, "oov": []}

    if not s or n_words < 2:
        return -10.0, info

    score = 0.0
    # 1. Clean stopping & punctuation
    if ended_cleanly:
        score += 2.0
    else:
        score -= 3.5
    if s[-1] in ".!?":
        score += 1.0
    else:
        score -= 1.5
    if s[0].isupper():
        score += 0.5

    # 2. Target crisp length (4-16 words)
    if 4 <= n_words <= 16:
        score += 2.0
    elif n_words <= 3:
        score -= 1.0
    elif n_words <= 20:
        score -= 0.5
    else:
        score -= 3.0

    # 3. Real English vocabulary check (catches subword hallucinations!)
    oov = []
    for w in words:
        if w in valid_vocab:
            continue
        # Allow hyphenated stammers like w-what, i-i, d-don't
        if "-" in w and all(part in valid_vocab or len(part) == 1 for part in w.split("-")):
            continue
        oov.append(w)
    info["oov"] = oov
    if not oov:
        score += 2.5
    else:
        score -= 3.0 * len(oov)

    # 4. Repetition loop check
    bigrams = list(zip(words, words[1:]))
    if bigrams and len(bigrams) != len(set(bigrams)):
        score -= 2.5
    for i in range(len(words) - 1):
        if words[i] == words[i + 1]:
            score -= 2.5
            break

    # 5. Stage direction / non-ASCII / meta leak hard reject
    if "*" in s or any(ord(ch) < 32 or ord(ch) > 126 for ch in s):
        score -= 8.0
    if any(m in low for m in META_BANNED):
        score -= 10.0

    # 6. Anti-spam check
    for sp in SPAM_PHRASES:
        if sp in low:
            score -= 2.5

    # 7. Bucket-aware warmth on emotional prompts
    if "emotional" in bucket or "dere" in bucket:
        if any(c in low for c in COLD_EMOTIONAL):
            score -= 3.5
        if any(w in words for w in WARM_EMOTIONAL):
            score += 2.0

    return score, info


def pack_pair_sequence(
    prompt_ids: list[int],
    reply_ids: list[int],
    seq_len: int,
    pad_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (x, y, mask) where mask=1 only on reply target tokens."""
    full = (prompt_ids + reply_ids)[: seq_len + 1]
    x = np.full(seq_len, pad_id, dtype=np.int64)
    y = np.full(seq_len, pad_id, dtype=np.int64)
    m = np.zeros(seq_len, dtype=np.float32)

    n = len(full) - 1
    p_end = len(prompt_ids) - 1  # position of <|a|> predicting first reply token
    for t in range(n):
        x[t] = full[t]
        y[t] = full[t + 1]
        if t >= p_end:
            m[t] = 1.0
    return x, y, m


def seq_avg_logp(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, use_bf16: bool) -> torch.Tensor:
    with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_bf16):
        logits, _ = model(x)
        logp = F.log_softmax(logits.float(), dim=-1)
        tok_logp = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        sum_logp = (tok_logp * mask).sum(dim=-1)
        denom = mask.sum(dim=-1).clamp(min=1.0)
        return sum_logp / denom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-ckpt", type=Path, required=True)
    ap.add_argument("--prompts-data", type=Path, required=True)
    ap.add_argument("--valid-vocab", type=Path, required=True)
    ap.add_argument("--val-data", type=Path, required=True)
    ap.add_argument("--extra-val-data", type=Path, default=None)
    ap.add_argument("--val-chat-bin", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run-name", type=str, default="Stage4D_simpo_polish")
    ap.add_argument("--max-prompts", type=int, default=600)
    ap.add_argument("--k-samples", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--sft-weight", type=float, default=0.15)
    ap.add_argument("--adam-lr", type=float, default=1.5e-4)
    ap.add_argument("--muon-lr", type=float, default=8e-4)
    ap.add_argument("--min-margin", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())

    tok = Tokenizer.from_file(str(args.tokenizer))
    pad_id = tok.token_to_id("<|pad|>")
    u_id = tok.token_to_id("<|u|>")
    a_id = tok.token_to_id("<|a|>")
    e_id = tok.token_to_id("<|e|>")
    valid_vocab = load_valid_vocab(args.valid_vocab)

    ck = torch.load(args.sft_ckpt, map_location=device, weights_only=False)
    cfg_dict = dict(ck["config"])
    cfg_dict.pop("n_effective_layers", None)
    cfg = CalcSeekConfig(**cfg_dict)
    cfg.name = args.run_name

    model = CalcSeekModel(cfg).to(device)
    model.load_state_dict(ck["model"])
    set_qat_enabled(model, True)

    # Load fixed val sets for exact apples-to-apples before/after eval
    _, (va_x, va_y, _, _), (ex_x, ex_y, _, _) = load_tsundere_splits(
        [args.val_data], tok, seq_len=256, val_docs=500, seed=args.seed,
        val_data_path=args.val_data, extra_val_path=args.extra_val_data,
    )

    run_dir = args.out_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    init_val_tsun = eval_sft_val(model, va_x, va_y, 64, device, qat_enabled=True)
    init_val_s03 = eval_sft_val(model, ex_x, ex_y, 64, device, qat_enabled=True) if ex_x is not None else -1.0
    init_ret = eval_base_retention(model, args.val_chat_bin, 128, 256, device)
    print("=" * 84, flush=True)
    print(f"SIMPO RUN: {args.run_name} | init={args.sft_ckpt} | device={device} | bf16={use_bf16}", flush=True)
    print(f"[BEFORE] val_tsun_FP4={init_val_tsun:.4f} | val_s03_FP4={init_val_s03:.4f} | base_ret={init_ret:.4f}", flush=True)
    print("=" * 84, flush=True)

    # Step 1: On-policy rollout sampling & automatic scoring
    prompts = read_jsonl_any(args.prompts_data)[: args.max_prompts]
    pairs = []
    stats = {"on_policy_pairs": 0, "gold_rescue_pairs": 0, "skipped_already_clean": 0, "oov_rejected": 0}
    sample_pairs_preview = []

    print(f"[ROLLOUT] Sampling {args.k_samples} replies x {len(prompts)} prompts in native W4A8 MXFP4...", flush=True)
    t_roll = time.perf_counter()
    for idx, rec in enumerate(prompts):
        p_ids = tok.encode(rec["prompt"]).ids
        bucket = rec.get("bucket", "")
        cands = []
        for k in range(args.k_samples):
            temp = 0.55 if k < 2 else 0.78
            rep_ids = generate_reply(model, tok, p_ids, device, max_new_tokens=40, temperature=temp, top_p=0.88, rep_penalty=1.12)
            ended = bool(rep_ids and rep_ids[-1] in (e_id, u_id))
            clean_ids = rep_ids[:-1] if ended else rep_ids
            txt = tok.decode(clean_ids, skip_special_tokens=True).strip()
            sc, info = score_reply(txt, ended, bucket, valid_vocab)
            cands.append((sc, rep_ids, txt, info))

        cands.sort(key=lambda z: z[0], reverse=True)
        best_sc, best_ids, best_txt, best_info = cands[0]
        worst_sc, worst_ids, worst_txt, worst_info = cands[-1]

        chosen_ids = None
        chosen_txt = None
        if best_sc >= 4.0 and (best_sc - worst_sc) >= args.min_margin and best_txt != worst_txt:
            chosen_ids = best_ids
            chosen_txt = best_txt
            stats["on_policy_pairs"] += 1
        elif worst_sc < 3.5 and rec.get("gold"):
            # All on-policy samples were weak -> use gold short reply as chosen against worst on-policy!
            gold_ids = tok.encode(rec["gold"]).ids + [e_id]
            chosen_ids = gold_ids
            chosen_txt = rec["gold"]
            stats["gold_rescue_pairs"] += 1
        else:
            stats["skipped_already_clean"] += 1
            continue

        if worst_info.get("oov"):
            stats["oov_rejected"] += 1

        w_x, w_y, w_m = pack_pair_sequence(p_ids, chosen_ids, args.seq_len, pad_id)
        l_x, l_y, l_m = pack_pair_sequence(p_ids, worst_ids, args.seq_len, pad_id)
        if w_m.sum() > 0 and l_m.sum() > 0:
            pairs.append((w_x, w_y, w_m, l_x, l_y, l_m))
            if len(sample_pairs_preview) < 8:
                sample_pairs_preview.append({
                    "bucket": bucket,
                    "prompt": rec["prompt"],
                    "chosen": chosen_txt,
                    "rejected": worst_txt,
                    "rejected_oov": worst_info.get("oov", []),
                    "scores": [round(best_sc, 2), round(worst_sc, 2)],
                })

        if (idx + 1) % 100 == 0:
            print(f"  rollout {idx+1}/{len(prompts)} | pairs={len(pairs)} | {time.perf_counter()-t_roll:.1f}s", flush=True)

    print(f"[ROLLOUT DONE] {len(pairs)} preference pairs in {time.perf_counter()-t_roll:.1f}s | {stats}", flush=True)
    if len(pairs) < 16:
        print("[WARN] Too few pairs to run SimPO cleanly; keeping SFT checkpoint unchanged.", flush=True)
        return

    wx = np.stack([p[0] for p in pairs])
    wy = np.stack([p[1] for p in pairs])
    wm = np.stack([p[2] for p in pairs])
    lx = np.stack([p[3] for p in pairs])
    ly = np.stack([p[4] for p in pairs])
    lm = np.stack([p[5] for p in pairs])

    opt = HybridMuonAdamW(model, adam_lr=args.adam_lr, muon_lr=args.muon_lr, weight_decay=0.01, use_muon=True)
    steps_per_ep = max(1, len(pairs) // args.batch_size)
    total_steps = steps_per_ep * args.epochs
    rng = np.random.default_rng(args.seed)
    step = 0
    history = []

    for ep in range(1, args.epochs + 1):
        model.train()
        set_qat_enabled(model, True)
        perm = rng.permutation(len(pairs))
        loss_sum, acc_sum, margin_sum, n_st = 0.0, 0.0, 0.0, 0
        for bi in range(steps_per_ep):
            idx = perm[bi * args.batch_size : (bi + 1) * args.batch_size]
            b_wx = torch.from_numpy(wx[idx]).to(device)
            b_wy = torch.from_numpy(wy[idx]).to(device)
            b_wm = torch.from_numpy(wm[idx]).to(device)
            b_lx = torch.from_numpy(lx[idx]).to(device)
            b_ly = torch.from_numpy(ly[idx]).to(device)
            b_lm = torch.from_numpy(lm[idx]).to(device)

            prog = step / max(1, total_steps - 1)
            lr_m = 0.10 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            opt.set_lr_mult(lr_m)

            opt.zero_grad()
            logp_w = seq_avg_logp(model, b_wx, b_wy, b_wm, use_bf16)
            logp_l = seq_avg_logp(model, b_lx, b_ly, b_lm, use_bf16)
            margins = args.beta * (logp_w - logp_l) - args.gamma
            simpo_loss = -F.logsigmoid(margins).mean()
            sft_anchor = (-logp_w).mean()
            loss = simpo_loss + args.sft_weight * sft_anchor
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_sum += float(loss.item())
            acc_sum += float((logp_w > logp_l).float().mean().item())
            margin_sum += float((logp_w - logp_l).mean().item())
            n_st += 1
            step += 1

        val_tsun = eval_sft_val(model, va_x, va_y, 64, device, qat_enabled=True)
        val_s03 = eval_sft_val(model, ex_x, ex_y, 64, device, qat_enabled=True) if ex_x is not None else -1.0
        ret_fp4 = eval_base_retention(model, args.val_chat_bin, 128, 256, device)
        rec = {
            "epoch": ep,
            "simpo_loss": round(loss_sum / max(n_st, 1), 4),
            "pref_acc": round(acc_sum / max(n_st, 1), 4),
            "avg_logp_margin": round(margin_sum / max(n_st, 1), 4),
            "val_tsun_fp4": round(val_tsun, 4),
            "val_s03_fp4": round(val_s03, 4),
            "base_chat_fp4": round(ret_fp4, 4),
        }
        history.append(rec)
        print(
            f"[SIMPO EP {ep}/{args.epochs}] loss={rec['simpo_loss']:.4f} | pref_acc={rec['pref_acc']*100:.1f}% | "
            f"val_tsun={val_tsun:.4f} | val_s03={val_s03:.4f} | base_ret={ret_fp4:.4f}",
            flush=True,
        )
        torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "metrics": rec}, run_dir / f"epoch_{ep}.pt")

    torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "metrics": history[-1]}, run_dir / "best.pt")
    stress = run_stress_test(model, tok, device)
    print("\n--- W4A8 MXFP4 STRESS TEST (AFTER SIMPO) ---", flush=True)
    for tag, txt in stress["single"].items():
        print(f"  [{tag:17s}] {txt}", flush=True)
    print("\n--- MULTI-TURN ROLLOUTS (AFTER SIMPO) ---", flush=True)
    for tag, txt in stress["multi"].items():
        print(f"  [{tag:17s}] {txt}", flush=True)

    summary = {
        "run_name": args.run_name,
        "init_ckpt": str(args.sft_ckpt),
        "pairs_count": len(pairs),
        "rollout_stats": stats,
        "sample_pairs": sample_pairs_preview,
        "before": {
            "val_tsun_fp4": round(init_val_tsun, 4),
            "val_s03_fp4": round(init_val_s03, 4),
            "base_chat_fp4": round(init_ret, 4),
        },
        "history": history,
        "stress_test": stress,
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] {args.run_name} in {summary['total_time_s']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
