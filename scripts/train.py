#!/usr/bin/env python3
"""
Phase 2/3 unified training, evaluation, checkpointing, and chat-sampling script
for CalcSeek-K3-150k (supports true shuffled multi-epoch iteration, resume, WSD,
Muon+AdamW, and native MXFP4 W4A8 QAT).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model import CalcSeekConfig, CalcSeekModel, make_preset
from src.optim import HybridMuonAdamW, wsd_lr_multiplier
from src.quant import estimate_packed_bytes, set_qat_enabled


EVAL_PROMPTS = [
    "<|u|>Hi!<|a|>",
    "<|u|>How are you doing today?<|a|>",
    "<|u|>What did you do this weekend?<|a|>",
    "<|u|>I am feeling a little sad today.<|a|>",
    "<|u|>What is your favorite food?<|a|>",
    "<|u|>Can you tell me a short joke?<|a|>",
]


class EpochShardDataset:
    """
    Zero-copy memory-mapped uint16 dataset across multiple shards.
    When sequential_epochs=True, iterates cleanly over a freshly shuffled
    permutation of non-overlapping seq_len blocks each epoch (exact multi-epoch coverage).
    """

    def __init__(self, shard_paths: list[Path], seq_len: int, seed: int = 42, sequential_epochs: bool = True):
        self.arrays = [np.memmap(p, dtype=np.uint16, mode="r") for p in shard_paths]
        self.seq_len = seq_len
        self.seed = seed
        self.sequential_epochs = sequential_epochs
        self.rng = np.random.default_rng(seed)

        # Build flat index of all valid (shard_id, block_start) non-overlapping blocks
        self.shard_blocks = []
        for sid, arr in enumerate(self.arrays):
            n_blk = (len(arr) - 1) // seq_len
            self.shard_blocks.append((sid, n_blk))
        self.cum_blocks = np.cumsum([0] + [nb for _, nb in self.shard_blocks])
        self.total_blocks = int(self.cum_blocks[-1])
        self.total_tokens = self.total_blocks * seq_len

        self.epoch = 0
        self.cursor = 0
        self.perm: np.ndarray | None = None
        if self.sequential_epochs:
            self._start_epoch(0)

    def _start_epoch(self, epoch_idx: int):
        self.epoch = epoch_idx
        ep_rng = np.random.default_rng(self.seed + 10007 * epoch_idx)
        self.perm = ep_rng.permutation(self.total_blocks)
        self.cursor = 0

    def fast_forward(self, n_batches: int, batch_size: int):
        """Advance cursor cleanly when resuming from a saved step."""
        if not self.sequential_epochs:
            return
        total_seq = n_batches * batch_size
        ep = total_seq // self.total_blocks
        rem = total_seq % self.total_blocks
        self._start_epoch(ep)
        self.cursor = rem

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((batch_size, self.seq_len), dtype=np.int64)

        if self.sequential_epochs:
            # Grab batch_size block indices from current epoch permutation
            if self.cursor + batch_size <= self.total_blocks:
                blk_ids = self.perm[self.cursor : self.cursor + batch_size]
                self.cursor += batch_size
            else:
                part1 = self.perm[self.cursor :]
                need = batch_size - len(part1)
                self._start_epoch(self.epoch + 1)
                part2 = self.perm[:need]
                self.cursor = need
                blk_ids = np.concatenate([part1, part2])

            sids = np.searchsorted(self.cum_blocks[1:], blk_ids, side="right")
            # Small random sub-block jitter (0..seq_len-1) per epoch avoids memorizing fixed boundaries
            ep_offset = (self.epoch * 37) % max(1, self.seq_len // 2)
            for i in range(batch_size):
                sid = int(sids[i])
                local_blk = int(blk_ids[i] - self.cum_blocks[sid])
                arr = self.arrays[sid]
                pos = local_blk * self.seq_len + ep_offset
                if pos + self.seq_len + 1 > len(arr):
                    pos = local_blk * self.seq_len
                chunk = arr[pos : pos + self.seq_len + 1]
                xs[i] = chunk[:-1]
                ys[i] = chunk[1:]
        else:
            probs = np.array([len(a) for a in self.arrays], dtype=np.float64)
            probs /= probs.sum()
            shard_ids = self.rng.choice(len(self.arrays), size=batch_size, p=probs)
            for i, sid in enumerate(shard_ids):
                arr = self.arrays[sid]
                pos = int(self.rng.integers(0, len(arr) - self.seq_len - 1))
                chunk = arr[pos : pos + self.seq_len + 1]
                xs[i] = chunk[:-1]
                ys[i] = chunk[1:]

        return (
            torch.from_numpy(xs).to(device, non_blocking=True),
            torch.from_numpy(ys).to(device, non_blocking=True),
        )


@torch.no_grad()
def evaluate_val(
    model: torch.nn.Module,
    val_bin: Path,
    seq_len: int,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    qat_enabled: bool,
) -> float:
    was_training = model.training
    model.eval()
    set_qat_enabled(model, qat_enabled)
    arr = np.memmap(val_bin, dtype=np.uint16, mode="r")
    stride = batch_size * seq_len
    n_batches = min(max_batches, (len(arr) - 1) // stride)
    losses = []
    for bi in range(n_batches):
        base = bi * stride
        chunk = arr[base : base + stride + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1].reshape(batch_size, seq_len)).to(device)
        y = torch.from_numpy(chunk[1:].reshape(batch_size, seq_len)).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda" and torch.cuda.is_bf16_supported())):
            _, loss = model(x, y)
        losses.append(float(loss.item()))
    if was_training:
        model.train()
    return sum(losses) / max(len(losses), 1)


@torch.no_grad()
def sample_chats(
    model: CalcSeekModel,
    tok: Tokenizer,
    device: torch.device,
    max_new_tokens: int = 48,
    temperature: float = 0.7,
    top_k: int = 20,
) -> list[str]:
    model.eval()
    set_qat_enabled(model, True)
    e_id = tok.token_to_id("<|e|>")
    u_id = tok.token_to_id("<|u|>")
    pad_id = tok.token_to_id("<|pad|>")
    needs_mult = (model.cfg.attn_pattern == "kda_hybrid")
    chunk_sz = model.cfg.kda_chunk_size
    outputs = []

    for prompt in EVAL_PROMPTS:
        ids = tok.encode(prompt).ids
        gen = list(ids)
        for _ in range(max_new_tokens):
            ctx = gen[-model.cfg.max_seq_len :]
            orig_len = len(ctx)
            if needs_mult and (orig_len % chunk_sz != 0):
                rem = chunk_sz - (orig_len % chunk_sz)
                ctx_in = ctx + [pad_id] * rem
            else:
                ctx_in = ctx
            x = torch.tensor([ctx_in], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda" and torch.cuda.is_bf16_supported())):
                logits, _ = model(x)
            next_logits = logits[0, orig_len - 1].float() / max(temperature, 1e-4)
            if top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[-1]] = -float("inf")
            probs = F.softmax(next_logits, dim=-1)
            nxt = int(torch.multinomial(probs, num_samples=1).item())
            gen.append(nxt)
            if nxt in (e_id, u_id):
                break
        outputs.append(tok.decode(gen, skip_special_tokens=False))
    model.train()
    return outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", type=str, default="A4_kimi_kda_hybrid")
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--data-dir", type=Path, default=Path.home() / "calc_llm/data/shards_768")
    ap.add_argument("--tokenizer", type=Path, default=Path.home() / "calc_llm/tokenizers/bpe_768.json")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "calc_llm/runs")
    ap.add_argument("--tokens", type=int, default=900_000_000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--muon-lr", type=float, default=2e-2)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.02)
    ap.add_argument("--decay-frac", type=float, default=0.20)
    ap.add_argument("--min-lr-mult", type=float, default=0.02)
    ap.add_argument("--no-muon", action="store_true")
    ap.add_argument("--qat-start-frac", type=float, default=0.05)
    ap.add_argument("--no-mhc", action="store_true")
    ap.add_argument("--no-attn-res", action="store_true")
    ap.add_argument("--use-hadamard", action="store_true")
    ap.add_argument("--use-qk-conv", action="store_true")
    ap.add_argument("--no-emb-mxfp4", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--random-sample", action="store_true", help="Use random replacement sampling instead of exact sequential epochs")
    ap.add_argument("--eval-every", type=int, default=1525)
    ap.add_argument("--sample-every", type=int, default=3050)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = make_preset(args.preset)
    if args.no_mhc:
        cfg.use_mhc = False
    if args.no_attn_res:
        cfg.use_attn_res = False
    if args.use_hadamard:
        cfg.use_hadamard = True
    if args.use_qk_conv:
        cfg.use_qk_conv = True
    if args.no_emb_mxfp4:
        cfg.emb_mxfp4 = False
    cfg.name = args.run_name

    run_dir = args.out_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    raw_model = CalcSeekModel(cfg).to(device)
    size_info = estimate_packed_bytes(raw_model)

    toks_per_step = args.batch_size * args.seq_len
    total_steps = max(1, args.tokens // toks_per_step)
    qat_start_step = int(total_steps * args.qat_start_frac)

    opt = HybridMuonAdamW(
        raw_model,
        adam_lr=args.adam_lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        use_muon=(not args.no_muon),
    )

    start_step = 0
    best_val_chat_fp4 = float("inf")
    latest_ckpt = run_dir / "latest.pt"
    if args.resume and latest_ckpt.exists():
        ck = torch.load(latest_ckpt, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
        best_val_chat_fp4 = float(ck.get("best_val_chat_fp4", float("inf")))
        print(f"[RESUME] Loaded {latest_ckpt} at step {start_step:,}/{total_steps:,} (best={best_val_chat_fp4:.4f})", flush=True)

    qat_active = (start_step >= qat_start_step)
    set_qat_enabled(raw_model, qat_active)

    def maybe_compile(m):
        if args.no_compile or device.type != "cuda":
            return m
        return torch.compile(m, mode="default")

    train_model = maybe_compile(raw_model)

    shard_paths = sorted(args.data_dir.glob("train_*.bin"))
    assert shard_paths, f"No train_*.bin found in {args.data_dir}"
    ds = EpochShardDataset(
        shard_paths, seq_len=args.seq_len, seed=args.seed, sequential_epochs=(not args.random_sample)
    )
    if start_step > 0:
        ds.fast_forward(start_step, args.batch_size)

    val_chat_bin = args.data_dir / "val_chat.bin"
    val_prose_bin = args.data_dir / "val_prose.bin"
    tok = Tokenizer.from_file(str(args.tokenizer))

    print("=" * 82, flush=True)
    print(f"RUN: {args.run_name} | preset={args.preset} | device={device}", flush=True)
    print(
        f"Params: {size_info['total_params']:,} (FP4={size_info['fp4_params']:,} [{size_info['fp4_kb']} KB] + "
        f"FP16={size_info['fp16_params']:,} [{size_info['fp16_kb']} KB] => {size_info['total_kb']} KB)",
        flush=True,
    )
    print(
        f"Opt: {'Muon+AdamW' if not args.no_muon else 'AdamW-only'} (muon={opt.n_muon_params:,}, adam={opt.n_adam_params:,}) | "
        f"Steps: {total_steps:,} ({args.tokens/1e6:.1f}M toks, {args.tokens/max(ds.total_tokens,1):.2f} epochs)",
        flush=True,
    )
    print(
        f"WSD: warmup={args.warmup_frac*100:.0f}% decay={args.decay_frac*100:.0f}% min={args.min_lr_mult} | "
        f"MXFP4 W4A8 QAT from step {qat_start_step:,} ({qat_start_step*toks_per_step/1e6:.1f}M toks)",
        flush=True,
    )
    print("=" * 82, flush=True)

    log_path = run_dir / "metrics.jsonl"
    samples_path = run_dir / "samples.jsonl"
    t_start = time.perf_counter()
    t_interval = t_start
    toks_interval = 0
    last_rec = None
    epoch_milestones_saved = set()
    steps_per_epoch = max(1, ds.total_tokens // toks_per_step)

    for step in range(start_step, total_steps):
        if (not qat_active) and step >= qat_start_step:
            print(f"\n>>> [Step {step:,} / {step*toks_per_step/1e6:.1f}M] Enabling native MXFP4 W4A8 QAT! <<<", flush=True)
            set_qat_enabled(raw_model, True)
            qat_active = True
            torch._dynamo.reset()
            train_model = maybe_compile(raw_model)
            t_interval = time.perf_counter()
            toks_interval = 0

        lr_mult = wsd_lr_multiplier(
            step, total_steps,
            warmup_frac=args.warmup_frac,
            decay_frac=args.decay_frac,
            min_mult=args.min_lr_mult,
        )
        opt.set_lr_mult(lr_mult)

        x, y = ds.sample_batch(args.batch_size, device)
        opt.zero_grad()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda" and torch.cuda.is_bf16_supported())):
            _, loss = train_model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()

        toks_interval += toks_per_step

        if (step + 1) % args.log_every == 0 or step == start_step or (step + 1) == total_steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = max(time.perf_counter() - t_interval, 1e-6)
            tps = toks_interval / dt
            seen_m = ((step + 1) * toks_per_step) / 1e6
            eta_min = ((total_steps - step - 1) * toks_per_step / max(tps, 1.0)) / 60.0
            print(
                f"step {step+1:5d}/{total_steps} ({seen_m:6.1f}M ep={ds.epoch+1}) | loss={loss.item():.4f} | "
                f"lr_m={lr_mult:.3f} | qat={int(qat_active)} | {tps:8,.0f} tok/s | ETA {eta_min:5.1f}m",
                flush=True,
            )
            t_interval = time.perf_counter()
            toks_interval = 0

        is_eval = ((step + 1) % args.eval_every == 0 or (step + 1) == total_steps)
        if is_eval:
            vc_fp4 = evaluate_val(raw_model, val_chat_bin, args.seq_len, args.batch_size, 40, device, qat_enabled=True)
            vp_fp4 = evaluate_val(raw_model, val_prose_bin, args.seq_len, args.batch_size, 28, device, qat_enabled=True)
            vc_bf16 = evaluate_val(raw_model, val_chat_bin, args.seq_len, args.batch_size, 40, device, qat_enabled=False)
            set_qat_enabled(raw_model, qat_active)
            last_rec = {
                "step": step + 1,
                "epoch": round((step + 1) / steps_per_epoch, 3),
                "tokens": (step + 1) * toks_per_step,
                "train_loss": round(float(loss.item()), 4),
                "val_chat_fp4": round(vc_fp4, 4),
                "val_prose_fp4": round(vp_fp4, 4),
                "val_chat_bf16": round(vc_bf16, 4),
                "qat_gap": round(vc_fp4 - vc_bf16, 4),
                "ppl_chat_fp4": round(math.exp(min(vc_fp4, 20.0)), 2),
                "ppl_prose_fp4": round(math.exp(min(vp_fp4, 20.0)), 2),
                "elapsed_s": round(time.perf_counter() - t_start, 1),
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(last_rec) + "\n")
            print(
                f"  [EVAL @{last_rec['tokens']/1e6:6.1f}M ep={last_rec['epoch']:.2f}] "
                f"val_chat_FP4={vc_fp4:.4f} (ppl {last_rec['ppl_chat_fp4']:.2f}) | "
                f"val_prose_FP4={vp_fp4:.4f} (ppl {last_rec['ppl_prose_fp4']:.2f}) | "
                f"BF16={vc_bf16:.4f} (gap={last_rec['qat_gap']:+.4f})",
                flush=True,
            )
            if vc_fp4 < best_val_chat_fp4:
                best_val_chat_fp4 = vc_fp4
                torch.save(
                    {"config": cfg.to_dict(), "model": raw_model.state_dict(), "metrics": last_rec},
                    run_dir / "best.pt",
                )
            # Always save resumable latest checkpoint on eval
            torch.save(
                {
                    "config": cfg.to_dict(),
                    "model": raw_model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "step": step + 1,
                    "best_val_chat_fp4": best_val_chat_fp4,
                    "metrics": last_rec,
                },
                latest_ckpt,
            )
            # Save epoch milestone snapshots (Epoch 1 @ 300M, Epoch 2 @ 600M, Epoch 3 @ 900M)
            ep_done = (step + 1) // steps_per_epoch
            if ep_done >= 1 and ep_done not in epoch_milestones_saved:
                epoch_milestones_saved.add(ep_done)
                torch.save(
                    {"config": cfg.to_dict(), "model": raw_model.state_dict(), "metrics": last_rec},
                    run_dir / f"epoch_{ep_done}.pt",
                )
                print(f"  [CKPT] Saved epoch_{ep_done}.pt", flush=True)

            # Reset interval timer after eval so tok/s stays accurate
            t_interval = time.perf_counter()
            toks_interval = 0

        if (step + 1) % args.sample_every == 0 or (step + 1) == total_steps:
            samples = sample_chats(raw_model, tok, device)
            set_qat_enabled(raw_model, qat_active)
            print(f"\n--- W4A8 MXFP4 CHATS @ {(step+1)*toks_per_step/1e6:.1f}M toks ---", flush=True)
            for s in samples:
                print(f"  {s}", flush=True)
            print(flush=True)
            with samples_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step + 1, "tokens": (step + 1) * toks_per_step, "samples": samples}) + "\n")
            t_interval = time.perf_counter()
            toks_interval = 0

    total_time = time.perf_counter() - t_start
    torch.save(
        {"config": cfg.to_dict(), "model": raw_model.state_dict(), "metrics": last_rec},
        run_dir / "final.pt",
    )
    summary = {
        "run_name": args.run_name,
        "preset": args.preset,
        "config": cfg.to_dict(),
        "size": size_info,
        "optimizer": "muon+adamw" if not args.no_muon else "adamw",
        "qat_start_frac": args.qat_start_frac,
        "total_tokens": total_steps * toks_per_step,
        "total_time_s": round(total_time, 1),
        "avg_tok_per_sec": round(((total_steps - start_step) * toks_per_step) / max(total_time, 1e-6), 1),
        "final": last_rec,
        "best_val_chat_fp4": round(best_val_chat_fp4, 4),
        "samples": samples,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] {args.run_name} in {total_time/60:.1f} min | best val_chat_FP4={best_val_chat_fp4:.4f}", flush=True)


if __name__ == "__main__":
    main()
