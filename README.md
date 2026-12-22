# USTM-1 — Ultra Small Tsundere Model v1

**USTM-1** (*Ultra Small Tsundere Model v1*) is a **155,472-parameter** conversational English tsundere chatbot trained from scratch in **native 4-bit (MXFP4)** precision. The entire model and tokenizer fit in **98.25 KiB of Flash**, run in **~67.8 KiB of RAM**, and stream live at **`~1 tok/s`** directly on a stock **Casio fx-9750GIII** graphing calculator.

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Mingay%2FUSTM--1-yellow)](https://huggingface.co/Mingay/USTM-1)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

- **Native MXFP4 Weights (`91.86 KiB`):** [ustm-1-mxfp4.bin on Hugging Face](https://huggingface.co/Mingay/USTM-1/resolve/main/native/ustm-1-mxfp4.bin)
- **Prebuilt Casio Add-In (`146.11 KiB`):** [TSUNCHAT.g1a on Hugging Face](https://huggingface.co/Mingay/USTM-1/resolve/main/calculator/TSUNCHAT.g1a)
- **Model Card & Safetensors:** [huggingface.co/Mingay/USTM-1](https://huggingface.co/Mingay/USTM-1)

> **Supported Runtime & Naming Note:**
> The **Casio fx-9750GIII add-in** (`calculator/TSUNCHAT.g1a`) is the **only officially supported native MXFP4 runtime**; for other embedded or desktop platforms, users can build a custom runtime against `native/ustm-1-mxfp4.bin` using `c_engine/calcseek_engine.c` as a reference. Internal C/Python symbols (`calcseek_*` / `cs_*`) and the calculator menu title (`TSUNCHAT`) retain the project's original development codename (`CalcSeek-K3-155k`).

---

## Highlights

- **Tiny & Natively 4-Bit:** `155,472` total parameters (`149,504` MXFP4 `E2M1+E8M0` block-32 + `5,968` FP16) trained end-to-end with native `W4A8` QAT. Packed weights take **89.22 KiB** (`98.25 KiB` including the custom 768-token ASCII BPE table).
- **Modern Frontier Architecture, Shrunk 10,000×:** Combines **DeepSeek-V4** (`mHC` 2-stream hyper-connections, clamped SwiGLU, QK-Norm, WSD schedule) and **Kimi K3** (`3:1` Kimi Delta Attention linear recurrence + Gated GQA hybrid, `AttnRes` depth residuals, Moonshot `Muon` + `AdamW`, native MXFP4), looped `4 unique blocks × 2 loops = 8 effective layers`.
- **Real Calculator Deployment:** Runs live at **`~1 tok/s`** on a 29 MHz Renesas SH7305 (no hardware FPU!) inside `calculator/TSUNCHAT.g1a` (**146.11 KiB**). Uses **`0 bytes` of Casio user heap** by unlocking **160 KiB of hidden SH7305 SPU `PRAM0` (`0xFE200000`)** via `gint 2.11` (`63.53 KiB` runtime state + `4.28 KiB` static `.data/.bss` = **~67.8 KiB total RAM**).
- **Bit-Exact C Parity:** Zero-dependency pure-C inference engine (`c_engine/`) matches PyTorch on **4/4 exact BPE tokenizations and 4/4 exact greedy rollouts**.

---

## Sample Outputs (Native MXFP4 `W4A8`, Greedy)

```text
You: How are you doing today?
USTM-1: I am fine, but why are you asking me?

You: You're actually really cute when you act grumpy.
USTM-1: Shut up! I'm just bored, you know.

You: Thanks for always talking with me!
USTM-1: Don't get used to it, you dummy.

You: asdfghjkl;
USTM-1: What is wrong with you? Speak properly.

You: What is 47 times 83?
USTM-1: Why are you asking me?
```

*(USTM-1 is a tiny 155k conversational experiment focused purely on English banter — it is not a factual, math, or coding assistant.)*

---

## Quickstart

### 1. Chat on PC (PyTorch Native MXFP4 QAT Reference)
```bash
git clone https://github.com/Mingaycat/USTM-1.git
cd USTM-1
pip install -r requirements.txt
python chat.py
```
Use `python chat.py --greedy` for deterministic output or `python chat.py --prompt "Hey!"` for one-shot testing.

### 2. Run on a Casio fx-9750GIII Calculator (Officially Supported)
- **Instant install:** Connect your Casio fx-9750GIII in USB Flash mode, copy `calculator/TSUNCHAT.g1a` (`146.11 KiB`) to the drive root, eject, and open **`TSUNCHAT`** from the Main Menu.
- **Build from source** (requires `fxsdk` + `gint 2.11+` + `sh-elf-gcc`):
  ```bash
  cd calculator
  fxsdk build-fx
  ```

### 3. Compile & Verify the Pure-C MXFP4 Engine
```bash
gcc -O2 -I c_engine -I native c_engine/test_parity.c c_engine/calcseek_engine.c native/calcseek_weights.c -lm -o test_parity
./test_parity
```

### 4. Verify Release Integrity
```bash
python scripts/verify_v1_release.py       # stdlib only: verifies ustm-1-mxfp4.bin, C arrays & TSUNCHAT.g1a
python scripts/verify_v1_checkpoint.py    # requires PyTorch: verifies checkpoint -> MXFP4 export bit-exactness
```

---

## Training Summary

| Phase | Milestone | Key Result |
| :---: | :--- | :--- |
| **Phase 0–1** | Corpus & Tokenizer | `1.02 GB` unique ASCII corpus → custom `bpe_768` (`2.83–2.94 chars/tok`) → **300M unique train tokens** (`67%` dialogue / `33%` prose) |
| **Phase 2** | 9 × 50M Architecture Ablations | Winner: `4×2` looped `3:1` KDA + Gated GQA hybrid, clamped SwiGLU, `mHC` + `AttnRes`, `Muon + AdamW` (`-0.061` nats over AdamW) |
| **Phase 3** | 900M Base Pretraining (3 ep) | `val_chat_FP4 = 3.1598` (PPL `23.57`), `val_prose_FP4 = 2.7085` (PPL `15.01`), QAT gap `+0.0294` |
| **Phase 4** | Tsundere Post-Training | `17.15M` multi-turn dialogues → Stage 4C crisp-warm polish → **`val_s03_FP4 = 1.3828` (PPL `3.99`)**, QAT gap **`-0.1087`** |
| **Phase 5** | Casio fx-9750GIII Port | **`TSUNCHAT.g1a` (`146.11 KiB` Flash, `~67.8 KiB` RAM, `0 B` user heap)**, 4/4 PyTorch parity, **`~1 tok/s`** live on SH7305 |

---

## Repository Structure

- [`chat.py`](chat.py) — Interactive terminal chat in native MXFP4 `W4A8` QAT mode
- [`src/`](src/) — PyTorch implementation (`quant.py`, `model.py`, `optim.py`)
- [`scripts/`](scripts/) — Full training, data prep, MXFP4 C/binary export (`export_mxfp4_c.py`), and release verification scripts
- [`native/`](native/) — Exported native MXFP4 binary (`ustm-1-mxfp4.bin`, `91.86 KiB`) & C weight arrays (`calcseek_weights.{c,h}`)
- [`c_engine/`](c_engine/) — Standalone pure-C MXFP4 `W4A8` inference engine & PyTorch parity test suite
- [`calculator/`](calculator/) — Complete Casio fx-9750GIII `fxsdk`/`gint` chat add-in source + prebuilt `TSUNCHAT.g1a`
- [`pytorch_reference/`](pytorch_reference/) — FP32 QAT master checkpoints (`model.safetensors`, `best.pt`, pretrain `base_model.safetensors`, `base_best.pt`) & logs
- [`tokenizer/`](tokenizer/) — Custom ASCII BPE-768 tokenizer (`tokenizer.json`)
- [`docs/`](docs/) — Full engineering documentation:
  - [Architecture, Ablations & Pretraining (Phases 0–3)](docs/ARCHITECTURE_AND_PRETRAINING.md)
  - [Tsundere Post-Training & Data Pipeline (Phase 4)](docs/POSTTRAINING_TSUNDERE_PLAN.md)
  - [Casio fx-9750GIII Port & Pure-C MXFP4 Engine (Phase 5)](docs/CALCULATOR_PORT_AND_INFERENCE.md)

---

## License & Data Provenance

- **Code & Weights:** [Apache-2.0](LICENSE)
- **Pretraining Data:** Public English conversational and simple-story datasets (`allenai/soda`, `EmpatheticDialogues`, `Synthetic-Persona-Chat`, `TinyDialogues`, `TinyStories`).
- **Post-Training Data:** Synthetic multi-turn English tsundere dialogues generated with **Gemma 4** (subject to the Gemma Terms of Use) and scrubbed banter seeds.
