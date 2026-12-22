# CalcSeek-K3-155k: Architecture, Pretraining & Design Decisions

*Last updated: 2026-12-19 — Complete record of Phases 0–3 (`P3_calcseek_kda_155k_900m` base model, `155,472` params, native MXFP4 `W4A8`).*

---

## 1. Objective & Design Constraints
Build an experimental **~150k-parameter (~85–90 KB)** natively **MXFP4 (`W4A8` QAT)** conversational English LLM inspired by **DeepSeek-V4** and **Kimi K3**, co-designed from day one to execute locally on a **Casio fx-9750GIII** graphing calculator (29 MHz Renesas SH7305, no hardware FPU, 3 MB Flash ROM, tightly constrained RAM).

- **Capability target:** Everyday conversational English grammar, coherent multi-turn dialogue flow, and in-character persona adherence—intentionally *not* world trivia or factual recall (which wastes tiny parameter capacity).
- **Numerical target:** Native **MXFP4** weights (`E2M1` 4-bit floats + `E8M0` power-of-2 shared exponent per 32-weight block = `4.25 bits/param`) + per-token symmetric **INT8 activations (`W4A8`)**.
  - On an integer-only calculator CPU, `2 * E2M1` maps through a 16-entry `int8_t` LUT (`±{0, 1, 2, 3, 4, 6, 8, 12}`), so every linear matvec inner loop is pure `int8 × int8 -> int32` integer MACs followed by a single bit-shift `2^(exp - 1)` scale per 32 weights.
- **Zero meta/hardware awareness constraint:** Neither pretraining nor post-training includes calculator/hardware/AI self-reference.

---

## 2. Phase 0: Compute & Kernel Engineering Findings

### 2.1 Primary Pretraining Host (`kiwi-lan` / `kiwi-cf`, ROCm)
- **Hardware:** AMD Ryzen 5 7640HS (6C/12T Zen 4), AMD Radeon 760M (`gfx1103`, 4 WGPs / 8 CUs), **28.0 GiB** unified GPU RAM.
- **Software (`~/engram-env`):** `torch 2.13.0+rocm7.14.0`, `triton 3.8.0+rocm7.14.0`, native `rocm-sdk-device-gfx1103`.
- **Critical ROCm `gfx1103` discoveries:**
  1. **`torch.compile(mode="default")` is mandatory:** Doubled throughput (`57.8k → 119.3k tok/s` on `4×2` GQA) and fused all MXFP4 + INT8 fake-quant STE ops so **`W4A8` QAT overhead dropped to `<0.7%`** (`119.3k` vs `120.1k tok/s`). GPU ran **46× faster** than CPU (`2.57k tok/s`).
  2. **Never set `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` with `torch.compile` + GQA:** Triggers a fake-kernel stride assertion in `_scaled_dot_product_flash_attention_backward`. Default math SDPA + `enable_gqa=True` compiles cleanly.
  3. **Avoid `nn.Conv1d(..., groups=d_model)` on `gfx1103`:** MIOpen lacks `libMIOpenCKGroupedConv_gfx1103.so`, falling back slowly (`2,385 ms/step`). Replacing the 4-tap causal depthwise conv with 4 explicit shift-multiplies eliminated the fallback, ran **5× faster**, and fused cleanly in Triton.
  4. **Exact Chunked WY-Form KDA (`C=32`, `fp32`):** Using the exact nilpotent matrix identity `(I + M)^{-1} = (I - M)(I + M^2)(I + M^4)(I + M^8)(I + M^{16})` for strictly lower-triangular `32×32` `M` matched naive sequential DeltaNet to **`2.69e-08`** while boosting `A4_kimi_kda_hybrid` from `23.3k` → **`33.8k tok/s`** (+45%, matching `bf16` speed without `bf16` drift).

### 2.2 Secondary Training Host (Google Colab CUDA T4 `sm_75` / L4 / A100)
- **T4 BF16 Portability Fix:** Tesla T4 (`sm_75`) lacks native hardware BF16 tensor cores. Patching `src/optim.py`, `scripts/train.py`, and `scripts/train_sft.py` to gate BF16 autocast and Muon Newton-Schulz on `torch.cuda.is_bf16_supported()` allows seamless exact `fp32` execution on T4 and automatic `bf16` acceleration on L4/A100/ROCm.

---

## 3. Phase 1: Corpus & Custom ASCII BPE Tokenizer

### 3.1 Pretraining Corpus (`300,000,000` Unique Tokens)
- **Cleaned unique text:** `1,017.67 MB` across `1,375,014` `xxhash64`-deduplicated printable-ASCII documents (zero web dumps, zero Wikipedia trivia, zero train/val leakage).
- **Explicit mode tokens (no surrounding spaces, saving ~15M wasted tokens):**
  - Dialogues: `<|u|>...<|a|>...<|e|>`
  - Simple prose: `<|s|>...<|e|>` (prevents chat prompts from drifting into narrative prose).
- **Packed Shards (`data/shards_768/`, `600 MB uint16`, `train_000.bin`..`train_005.bin`):**
  - **67.0% Conversation (`201.0M` toks, `897,967` dialogues):** `allenai/soda`, `Estwld/empathetic_dialogues_llm`, `google/Synthetic-Persona-Chat`, `styfeng/TinyDialogues` (`3.65M` `<|u|>` + `3.33M` `<|a|>` turns).
  - **33.0% Simple English Prose (`99.0M` toks, `319,568` stories):** `roneneldan/TinyStories`.
  - **Held-out Validation:** `val_chat.bin` (`2,019,255` toks, `11,503` dialogues) & `val_prose.bin` (`1,360,772` toks, `4,882` stories).

### 3.2 Custom ASCII-Only BPE Tokenizer (`tokenizers/bpe_768.json`)
- **Design decision:** Restricting the base alphabet to the **95 printable ASCII characters** avoids wasting 160+ vocab slots on unused UTF-8/control bytes—critical when the entire vocabulary is only 768 tokens.
- **Special IDs:** `0:<|pad|>`, `1:<|bos|>`, `2:<|e|>`, `3:<|u|>`, `4:<|a|>`, `5:<|s|>`.
- **Vocab size tradeoff (`512` vs `768`):**
  - `bpe_512.json`: `2.55 chars/tok` (`val_chat`), `2.58 chars/tok` (`val_prose`).
  - **`bpe_768.json` (selected):** **`2.83 chars/tok`** (`val_chat`, `2.01 tok/word`), **`2.94 chars/tok`** (`val_prose`, `1.75 tok/word`), `3.65 chars/tok` on casual chat, 100% round-trip exact, zero `<unk>`. With factorized embeddings (`d_emb=32`), 256 extra vocab entries cost only `8,192` MXFP4 params (`4.35 KB`) while boosting effective context length by +11%.

---

## 4. Phase 2: 9-Run Architecture, Optimizer & QAT Ablations
All 9 runs trained on **50M tokens** (`B=256, T=128`, WSD schedule) and evaluated in **bit-exact `W4A8` MXFP4**:

| # | Run | Params | Est. Size | `val_chat_FP4` | PPL | `val_prose_FP4` | QAT Gap | Steady `tok/s` |
| :-: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **`W1_A4_kimi_kda_hybrid`** (6 KDA + 2 GQA, 4×2, NoPE) | 155,472 | 84.5 KB | **`3.4080`** *(best 3.4063)* | **30.20** | **`2.8606`** | `-0.0259` | 23.3k *(33.8k w/ C=32)* |
| 2 | **`W1_A3_loop4x2_swiglu`** (8 GQA, 4×2, RoPE) | 152,952 | 82.8 KB | **`3.4099`** | **30.26** | `2.9006` | `-0.0363` | 111.6k |
| 3 | `W1_A1_dense5_swiglu` (5 dense, SwiGLU) | 152,013 | 80.6 KB | `3.4207` | 30.59 | `2.8905` | `-0.0325` | 180.5k |
| 4 | `W2_R2_qat_step0` (`A3`, MXFP4 from step 0) | 152,952 | 82.8 KB | `3.4216` | 30.62 | `2.8987` | `-0.0418` | 112.4k |
| 5 | `W2_R4_qk_conv` (`A3` + 4-tap causal Q/K conv) | 154,232 | 83.9 KB | `3.4304` | 30.89 | `2.8913` | `-0.0233` | 104.0k |
| 6 | `W2_R3_hadamard` (`A3` + FWHT rotation) | 152,952 | 82.8 KB | `3.4305` | 30.89 | `2.8938` | `-0.0362` | 73.0k |
| 7 | `W1_A2_dense5_relu2` (5 dense, ReLU²) | 152,013 | 80.6 KB | `3.4323` | 30.95 | `2.9077` | `-0.0354` | 189.8k |
| 8 | `W2_R5_loop4x3_swiglu` (4 unique × 3 loops = 12 eff) | 154,124 | 85.1 KB | `3.4359` | 31.06 | `2.9037` | `-0.0216` | 72.7k |
| 9 | `W2_R1_adamw_only` (`A3`, pure AdamW, no Muon) | 152,952 | 82.8 KB | `3.4711` | 32.17 | `2.9530` | `-0.0208` | 114.3k |

### 4.1 Architecture & Training Design Decision Matrix

| Decision | Choice Made | Why (Empirical Evidence) |
| :--- | :--- | :--- |
| **Optimizer** | **Moonshot Muon (`2e-2`) + AdamW (`3e-3`)** | Single largest win in Phase 2: **`-0.0612` loss (~1.9 PPL)** over pure AdamW (`3.4099` vs `3.4711`). Muon acts on 2D hidden matrices; AdamW handles embeddings, norms, biases, and gates. |
| **Depth / Weight Sharing** | **4 unique layers × 2 loops (8 effective)** | Beat 5-layer dense (`3.4099` vs `3.4207`) at the same byte budget by doubling compute depth with tiny per-pass adapters (`PassAdapter`). 4×3 looping (`3.4359`) over-compressed shared weights. |
| **Attention Pattern** | **Kimi K3 3:1 KDA + Gated GQA Hybrid (NoPE)** | `#1` on both `val_chat` (`3.4063`) and `val_prose` (`2.8606`, `-0.040` over pure GQA). `W2_R4_qk_conv` proved the win came from the delta-rule recurrent state, not just the conv. **Calculator bonus:** 6/8 layers use fixed `4×16×16` state (`4 KB/layer`) instead of a growing KV cache, cutting KV RAM by **4×**! |
| **FFN Nonlinearity** | **Clamped SwiGLU (`[-6, 6]`, `d_ff=96`)** | Beat ReLU² (`3.4207` vs `3.4323`) at identical `152,013` param count; clamping prevents FP4 activation/weight outlier spikes. |
| **MoE vs Dense/Looped** | **Rejected MoE** | At 150k total parameters, sparse experts fragment capacity per byte worse than weight-shared looping (4×2). |
| **QAT Schedule** | **5% BF16 warmup → 95% MXFP4 `W4A8`** | Beat step-0 QAT (`3.4099` vs `3.4216`), letting representations stabilize before snapping to the E2M1 grid. |
| **Outlier Rotation (FWHT)** | **Rejected** | QK-Norm + SwiGLU clamping already kept QAT gap near zero (`+0.029`); FWHT hurt loss (`3.4305`) and slowed training by 35%. |
| **Residual Topology** | **DeepSeek-V4 mHC + Kimi K3 AttnRes** | Exact 2-stream doubly-stochastic Birkhoff mixing (`M = [[p, 1-p], [1-p, p]]`) + depth-attention residuals improve gradient flow across 8 looped passes at negligible parameter cost (~2.3 KB FP16). |
| **Embeddings** | **Tied Factorized (`768×32 → 64`)** | Saves 50% of embedding bytes vs untied `768×64` (`26.6k` vs `98.3k` params), freeing >70k params for layers. |

---

## 5. Exact Deployed Parameter & Byte Accounting (`A4_kimi_kda_hybrid`)
During Phase 5 bit-exact export (`scripts/export_mxfp4_c.py`), only tensors that actually pass through `MXFP4Linear` / `mxfp4_quantize_ste` in PyTorch are quantized to MXFP4; all non-MXFP4 tensors (including 2D `conv_w`, `w_abg.weight`, `w_gate.weight`) are stored in exact IEEE-754 FP16 so C matches PyTorch bit-for-bit:

| Component | Precision | Params | Exact Bytes |
| :--- | :--- | ---: | ---: |
| `emb.weight` (`768×32`) + `emb_proj.weight` (`64×32`) | MXFP4 (`4.25 b/p`) | 26,624 | 14,144 B (13.81 KB) |
| 4 Unique Layers (`wq/wk/wv/wo/wg/wu/wd`, `30,720 × 4`) | MXFP4 (`4.25 b/p`) | 122,880 | 65,280 B (63.75 KB) |
| **Subtotal MXFP4** (`4,672` blocks × 17 B) | **E2M1 + E8M0** | **149,504** | **79,424 B (77.56 KB)** |
| 3 KDA layers (`conv_w`, `conv_b`, `w_abg`) + 1 GQA (`w_gate`) | FP16 (`16 b/p`) | 3,560 | 7,120 B (6.95 KB) |
| 8 `PassAdapter`s (norms, QK-norm, loop_bias, AttnRes, mHC) + `final_norm` | FP16 (`16 b/p`) | 2,408 | 4,816 B (4.70 KB) |
| **Subtotal Non-MXFP4** | **FP16** | **5,968** | **11,936 B (11.66 KB)** |
| **Total Model Weights** | **MXFP4 + FP16** | **155,472** | **91,360 B (89.22 KB)** |
| `bpe_768` vocab strings + offsets + 667 merge triples | Flash `.rodata` | — | 9,243 B (9.03 KB) |
| **Total Embedded Model + Tokenizer in Flash ROM** | **0 KB RAM** | **155,472** | **100,603 B (98.25 KB)** |

*(Note: Early training logs used `estimate_packed_bytes()`, which estimated `84.45 KB` by counting 2D non-MXFP4 tensors like `conv_w`/`w_abg`/`w_gate` at 4.25 bits/param; keeping those `3,328` non-QAT weights in true FP16 adds `4.77 KB` for exact numerical parity.)*

---

## 6. Phase 3: Full 900M-Token Base Pretraining (`P3_calcseek_kda_155k_900m`)
- **Schedule:** Exact 3 shuffled epochs × 300M unique tokens = **900.0M tokens** (`27,465` steps @ `B=256, T=128`), WSD (`2%` warmup → `78%` stable → `20%` cosine decay to `0.02×`), 5% BF16 warmup (`45M` toks) → **95% native MXFP4 `W4A8` QAT (`855M` toks)**.
- **Wall Time:** `7.33 h` on Radeon 760M (`32,222 tok/s` avg).
- **Checkpoints archived locally:** `runs/P3_calcseek_kda_155k_900m/` (`epoch_1.pt`, `epoch_2.pt`, `best.pt`, `final.pt`).

| Tokens | Epoch | `val_chat_FP4` (PPL) | `val_prose_FP4` (PPL) | `val_chat_BF16` | QAT Gap |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50.0M | 0.17 | `3.5161` (33.65) | `3.1273` (22.81) | `3.4823` | `+0.0338` |
| 100.0M | 0.33 | `3.3457` (28.38) | `2.9133` (18.42) | `3.2780` | `+0.0678` |
| 200.0M | 0.67 | `3.2721` (26.37) | `2.8265` (16.89) | `3.1860` | `+0.0861` |
| 300.0M | 1.00 | `3.2306` (25.29) | `2.7888` (16.26) | `3.1591` | `+0.0715` |
| 600.0M | 2.00 | `3.2245` (25.14) | `2.7678` (15.92) | `3.1350` | `+0.0896` |
| 750.0M | 2.50 | `3.2043` (24.64) | `2.7492` (15.63) | `3.1334` | `+0.0708` |
| **900.0M** | **3.00** | **`3.1598` (23.57)** | **`2.7085` (15.01)** | **`3.1305`** | **`+0.0294`** |

---

## 7. Pretraining v2 Iteration Ideas (For Future Scaling)
1. **Shorter plateau, longer decay + dialogue curriculum:** Epoch 2's flat stable LR barely moved `val_chat_FP4` (`3.231 → 3.225`), while WSD cosine decay dropped it steeply (`3.225 → 3.160`). Future runs should use 1.5–2 epochs with a 30–40% cosine decay shifting to 100% dialogue.
2. **Sequence length annealing to `T=256` during decay:** Pretraining ran at `T=128`; running the final 100M decay tokens at `T=256` adapts KDA's decay gates (`alpha`) to longer multi-turn horizons before SFT.
3. **Scale up inside calculator headroom:** Now that Phase 5 verified **2.8 MB free Flash ROM** and **160 KiB SPU `PRAM0`** (only 64 KiB used at 155k!), a v2 model could scale to **~300k–500k MXFP4 parameters** (~170–280 KB Flash) if desired, trading decode speed (~0.5 tok/s, or ~2–3 tok/s with fixed-point Q15 KDA/norms) for richer world/conversation fluency.
4. **Filter rare proper nouns from SODA:** Stripping rare synthetic character names during pretraining avoids spending tiny vocab/model capacity on random names.
