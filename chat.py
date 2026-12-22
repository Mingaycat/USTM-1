#!/usr/bin/env python3
"""
Interactive terminal chat with USTM-1 (Ultra Small Tsundere Model v1) in native MXFP4 W4A8 QAT mode.

Usage:
  python chat.py                       # interactive multi-turn chat
  python chat.py --greedy              # deterministic greedy decoding
  python chat.py --prompt "Hey!"       # single-turn test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from src.model import CalcSeekConfig, CalcSeekModel
from src.quant import set_qat_enabled

ROOT = Path(__file__).resolve().parent


def load_ustm1(device: torch.device) -> tuple[CalcSeekModel, Tokenizer]:
    tok = Tokenizer.from_file(str(ROOT / "tokenizer" / "tokenizer.json"))
    cfg_raw = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    valid_fields = set(CalcSeekConfig.__dataclass_fields__.keys())
    cfg = CalcSeekConfig(**{k: v for k, v in cfg_raw.items() if k in valid_fields})
    model = CalcSeekModel(cfg).to(device)

    st_path = ROOT / "pytorch_reference" / "model.safetensors"
    pt_path = ROOT / "pytorch_reference" / "best.pt"
    if st_path.exists():
        from safetensors.torch import load_file
        state = load_file(str(st_path), device=str(device))
    elif pt_path.exists():
        ck = torch.load(pt_path, map_location=device, weights_only=False)
        state = ck["model"]
    else:
        raise FileNotFoundError("Missing model weights in pytorch_reference/")

    model.load_state_dict(state)
    model.eval()
    set_qat_enabled(model, True)  # Native W4A8 MXFP4 inference!
    return model, tok


@torch.no_grad()
def generate_reply(
    model: CalcSeekModel,
    tok: Tokenizer,
    history_ids: list[int],
    max_new: int = 48,
    temp: float = 0.65,
    top_p: float = 0.90,
    greedy: bool = False,
    device: torch.device = torch.device("cpu"),
) -> tuple[str, list[int]]:
    u_id = tok.token_to_id("<|u|>")
    e_id = tok.token_to_id("<|e|>")
    pad_id = tok.token_to_id("<|pad|>")

    cur = list(history_ids[-200:])  # keep well within 256-token window
    gen_ids: list[int] = []
    for _ in range(max_new):
        pad_len = ((len(cur) + 31) // 32) * 32
        if pad_len > 256:
            break
        inp = cur + [pad_id] * (pad_len - len(cur))
        x = torch.tensor([inp], dtype=torch.long, device=device)
        logits, _ = model(x)
        next_logits = logits[0, len(cur) - 1].float()
        if greedy or temp <= 0.0:
            nxt = int(next_logits.argmax().item())
        else:
            probs = torch.softmax(next_logits / temp, dim=-1)
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_p, dim=-1)
            mask = cum - sorted_p > top_p
            sorted_p[mask] = 0.0
            sorted_p /= sorted_p.sum()
            nxt = int(sorted_idx[torch.multinomial(sorted_p, 1)].item())
        if nxt in (e_id, u_id, pad_id):
            break
        cur.append(nxt)
        gen_ids.append(nxt)
    return tok.decode(gen_ids).strip(), cur


def main():
    ap = argparse.ArgumentParser(description="Chat with USTM-1 (155k-param native MXFP4 tsundere LLM)")
    ap.add_argument("--prompt", type=str, default="", help="Single-turn prompt and exit")
    ap.add_argument("--greedy", action="store_true", help="Deterministic greedy decoding")
    ap.add_argument("--temp", type=float, default=0.65)
    ap.add_argument("--top-p", type=float, default=0.90)
    ap.add_argument("--max-new", type=int, default=48)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_ustm1(device)

    if args.prompt:
        ids = tok.encode(f"<|u|>{args.prompt}<|a|>").ids
        reply, _ = generate_reply(model, tok, ids, args.max_new, args.temp, args.top_p, args.greedy, device)
        print(f"USTM-1: {reply}")
        return

    print("USTM-1 (155,472 params | Native MXFP4 W4A8) — type /reset to clear history, /quit to exit.\n")
    history: list[int] = []
    while True:
        try:
            user_msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_msg:
            continue
        if user_msg.lower() in ("/quit", "/exit"):
            break
        if user_msg.lower() == "/reset":
            history = []
            print("[conversation cleared]\n")
            continue
        history.extend(tok.encode(f"<|u|>{user_msg}<|a|>").ids)
        reply, history = generate_reply(model, tok, history, args.max_new, args.temp, args.top_p, args.greedy, device)
        print(f"USTM-1: {reply}\n")


if __name__ == "__main__":
    main()
