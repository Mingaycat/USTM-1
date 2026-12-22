# Open-Sourcing CalcSeek-K3-155k v1

*Verified 2026-12-21 against the trained checkpoint, the exported weights, the flat binary, and the file on the connected calculator.*

---

## 1. Verified release facts

Run `python scripts/verify_v1_release.py` (stdlib only) and `python scripts/verify_v1_checkpoint.py` (needs PyTorch) to reproduce all numbers below.

| Item | Verified value |
| :--- | :--- |
| Total parameters | **155,472** |
| MXFP4 parameters | **149,504** (4,672 blocks × 32 weights) |
| MXFP4 stored size | **79,424 B = 77.56 KiB** (74,752 nibble B + 4,672 E8M0 exponent B) |
| FP16 parameters / size | **5,968 / 11,936 B = 11.66 KiB** |
| Total packed weights | **91,360 B = 89.22 KiB** |
| Flat native binary `calc/calcseek_model.bin` | **94,061 B = 91.86 KiB** (20 B header + weights + 2,681 B vocab strings; no merges) |
| Tokenizer tables (from `calcseek_weights.h`) | **9,243 B = 9.03 KiB** (docs previously said 9,249 B; corrected) |
| Model + tokenizer in Flash | **100,603 B = 98.25 KiB** |
| Calculator add-in `calc_addin/TSUNCHAT.g1a` | **149,616 B = 146.11 KiB** |
| `TSUNCHAT.g1a` SHA-256 | `c9d85570b42ea8b60b34eec003a6f73063b86f1616daa2658db836796c1e4901` |
| `calcseek_model.bin` SHA-256 | `209425b8ca5bea0c6361de002d1b8c7fb9bcbe8b79ef4172785b4a4c86bab920` |
| Tokenizer | `tokenizers/bpe_768.json`: vocab 768, merges 667, 46,094 B |

### Verified chain of custody

1. `colab_results/runs/SFT_4C_crisp_warm_2ep/best.pt` has **155,472 parameters** and v1 config (`use_engram=False`; no n-gram memory).
2. Re-quantizing that checkpoint reproduces `calc/calcseek_weights.c` and `calc/calcseek_model.bin` **byte-for-byte** (74,752 nibble B, 4,672 exponent B, 5,968 FP16 params).
3. `calc/calcseek_weights.c`, `.h`, and `calcseek_engine.c` are identical to the copies in `calc_addin/src/`. The nibble and exponent arrays are present in `TSUNCHAT.g1a`.
4. `D:/TSUNCHAT.g1a` on the connected calculator is **149,616 B** and has the **same SHA-256** as `calc_addin/TSUNCHAT.g1a`.

So the model on the calculator is the v1 tsundere SFT champion, with no v2 Engram table.

### RAM and size claims for the post

- **Weights are not in RAM.** They execute in place from the calculator's 3 MB Flash ROM. Model + tokenizer = 100,603 B (98.25 KiB).
- **Runtime RAM:** 65,056 B (63.53 KiB) of hidden SPU `PRAM0` (8 KiB core, 24 KiB KDA state, 32 KiB GQA KV cache) + 4,384 B (4.28 KiB) static `.data/.bss` = **~69.4 KB (~67.8 KiB)**, **0 B Casio user heap**. `PRAM0` has 160 KiB total, so 96 KiB is free.
- **"~128 KB RAM" is not exact.** Safer wording: *"a 155k-parameter native FP4 tsundere LLM in under 100 KB of Flash that runs with under 70 KB of RAM on a Casio fx-9750GIII"*. The number 128 is the calculator engine's context length in tokens (128), not its RAM use.
- **Add-in vs weights:** `TSUNCHAT.g1a` is 149,616 B total (146.11 KiB), which includes `gint`, chat UI, tokenizer, and weights. "149.6 KB" is decimal kB; "146.1 KiB" is binary.

---

## 2. What is v1 and what to exclude

Include only:

- `src/model.py`, `src/quant.py`, `src/optim.py`, `src/__init__.py` (v1 defaults; `use_engram=False`)
- `tokenizers/bpe_768.json`, `tokenizers/tokenizer_summary.json`
- `calc/` (engine, exported weights, binary, parity tests)
- `calc_addin/` (source + `TSUNCHAT.g1a`, exclude `build-fx/` if large)
- `colab_results/runs/SFT_4C_crisp_warm_2ep/best.pt` and `summary.json`
- `runs/P3_calcseek_kda_155k_900m/summary.json` and training logs (optional checkpoints)
- `docs/ARCHITECTURE_AND_PRETRAINING.md`, `docs/POSTTRAINING_TSUNDERE_PLAN.md`, `docs/CALCULATOR_PORT_AND_INFERENCE.md`
- `MODEL_CARD.md`, `README.md`, `LICENSE`

Exclude from the v1 release:

- All v2 work: `src/engram.py` (optional import only; keep out of v1 release or keep with a clear v2 note), `kaggle_v2_*`, `runs_v2/`, `docs/V2_PRETRAINING_PLAN.md`
- `data/` (5.8 GB raw/cached datasets and shards), `kaggle_dataset/`, `kaggle_v2_seeds/`, `logs/`, `agent_briefs/`, `colab/*.zip`
- Build outputs: `calc_addin/build-fx/`, `*.exe`, `__pycache__/`

The current folder is **6.0 GB** and is **not a git repository**, and it has no `.gitignore` or `LICENSE`. Do not run `git add .` on the whole folder.

---

## 3. License choice

- Recommended default for code + weights: **Apache-2.0** (matches `MODEL_CARD.md`).
- Check the pretraining dataset licenses before allowing commercial use (SODA, TinyStories, EmpatheticDialogues, Synthetic-Persona-Chat, TinyDialogues each have their own terms).
- The SFT data is synthetic output from Gemma 4 and is subject to the Gemma terms; mention this in the model card or data note.
- Add a `LICENSE` file at the repository root and upload it with the model.

---

## 4. Prepare the Hugging Face model repository (staged, v1 only)

Create a clean staging folder with v1 files only:

```bash
mkdir -p hf_release/{native,c_engine,calculator,pytorch_reference,tokenizer,docs}
cp MODEL_CARD.md hf_release/README.md
cp calc/calcseek_model.bin calc/calcseek_weights.c calc/calcseek_weights.h hf_release/native/
cp calc/calcseek_engine.c calc/calcseek_engine.h calc/test_parity.c calc/pytorch_ref.h hf_release/c_engine/
cp calc_addin/TSUNCHAT.g1a hf_release/calculator/
cp colab_results/runs/SFT_4C_crisp_warm_2ep/best.pt hf_release/pytorch_reference/
cp tokenizers/bpe_768.json hf_release/tokenizer/tokenizer.json
cp docs/ARCHITECTURE_AND_PRETRAINING.md docs/POSTTRAINING_TSUNDERE_PLAN.md docs/CALCULATOR_PORT_AND_INFERENCE.md docs/HUGGINGFACE_RELEASE.md hf_release/docs/
```

Optional: add a `config.json` so tools can read the v1 architecture:

```json
{
  "model_type": "calcseek_k3_155k",
  "architectures": ["CalcSeekModel"],
  "vocab_size": 768,
  "d_emb": 32,
  "d_model": 64,
  "n_unique_layers": 4,
  "n_loops": 2,
  "n_q_heads": 4,
  "n_kv_heads": 2,
  "d_ff": 96,
  "ffn_type": "swiglu",
  "attn_pattern": "kda_hybrid",
  "use_rope": false,
  "use_attn_gate": true,
  "use_attn_res": true,
  "use_mhc": true,
  "swiglu_clamp": 6.0,
  "max_seq_len": 256,
  "kda_chunk_size": 32,
  "use_engram": false,
  "num_parameters": 155472,
  "native_format": "mxfp4_w4a8_block32_e2m1_e8m0"
}
```

Optional: convert `best.pt` to `model.safetensors` (fp32 reference, ~622 KB) because Hugging Face recommends safetensors over pickle:

```python
from safetensors.torch import save_file
import torch

ckpt = torch.load("hf_release/pytorch_reference/best.pt", map_location="cpu", weights_only=False)
save_file(
    {k: v.contiguous() for k, v in ckpt["model"].items()},
    "hf_release/pytorch_reference/model.safetensors",
    metadata={"format": "pt", "architecture": "calcseek_k3_155k_v1"},
)
```

### Native FP4 on Hugging Face: be accurate

- Hugging Face Hub stores any files, but there is **no built-in `AutoModel` loader** for this custom architecture.
- The authentic **native FP4 artifact** is `native/calcseek_model.bin` plus `native/calcseek_weights.c/.h` and `c_engine/`. Upload them as the primary release. This is the exact file compiled into the calculator add-in.
- Label `pytorch_reference/best.pt` as the fp32 training reference, not as FP4.
- To make `AutoModel.from_pretrained(..., trust_remote_code=True)` work later, you must add tested `configuration_calcseek.py` and `modeling_calcseek.py` files with an `auto_map` in `config.json`. Do not claim Transformers support before that works.
- Do not use `library_name: transformers` in the model card until then.

---

## 5. Create a clean GitHub repository (v1 files only)

From the staging or a fresh copy of the v1 files:

```bash
git init
# Add a .gitignore first (data/ is 5.8 GB):
#   data/
#   kaggle_dataset/
#   kaggle_v2_seeds/
#   runs_v2/
#   kaggle_v2_*/
#   logs/
#   colab/*.zip
#   calc_addin/build-fx/
#   __pycache__/
#   *.pyc
#   *.exe
git add .
git commit -m "CalcSeek-K3-155k v1: native MXFP4 tsundere LLM for Casio fx-9750GIII"
git branch -M main
git remote add origin https://github.com/<USER>/CalcSeek-K3-155k.git
git push -u origin main
```

Replace `<ADD GITHUB URL>` in `MODEL_CARD.md` before uploading to Hugging Face.

---

## 6. Upload to Hugging Face

```bash
pip install -U huggingface_hub
hf auth login          # or: hf auth login --token $HF_TOKEN

# Create the model repo and upload the staged folder (auto-creates if missing)
hf repos create <USER>/CalcSeek-K3-155k-tsundere --public
hf upload <USER>/CalcSeek-K3-155k-tsundere ./hf_release .
```

Verify the uploaded repo:
- `README.md` renders with the YAML header and the download count works.
- `native/calcseek_model.bin` is 94,061 bytes.
- `calculator/TSUNCHAT.g1a` is 149,616 bytes.
- Model repo total is only a few MB, so no Git LFS is needed on the Hub.

Optional: upload a dataset repo with the released SFT samples/statistics only if you have redistribution rights; otherwise link to the docs.

---

## 7. Reddit post notes

### Accurate claims

- **155,472 parameters**; **149,504 (96.2%) are native MXFP4** (`E2M1` + `E8M0` per 32-weight block, 4.25 bits/param) and 5,968 stay FP16.
- **77.56 KiB of MXFP4 weights**; **89.22 KiB total weights**; **98.25 KiB** including tokenizer tables.
- **146.11 KiB full `.g1a` add-in** on a **Casio fx-9750GIII** (29 MHz Renesas SH7305, no FPU).
- Runs with **~68 KB RAM** (63.5 KiB hidden SPU `PRAM0` state + 4.3 KiB static; **0 B user heap**) and reads weights from Flash ROM.
- **~1 token/sec** output, 128-token context, offline chat UI on the 128×64 LCD.
- **4/4 bit-exact parity** with PyTorch W4A8; **48/48 greedy tokens** match.
- Trained from scratch on **900M tokens**, then tsundere SFT on **17.15M tokens** + **46.7k crisp dialogues**.
- Held-out short-dialogue **PPL 3.99** (`val_s03_FP4 = 1.3828`); base chat PPL 23.57 before SFT.
- Architecture: 4 unique layers looped ×2 (8 effective), **6 Kimi Delta Attention + 2 Gated GQA** (3:1 hybrid, NoPE), clamped SwiGLU, mHC + AttnRes, factorized tied embeddings, ASCII BPE-768.

### Avoid these claims

- Do not say "runs in 128 KB RAM" (see §1: ~68 KB RAM is used; 128 is the token context).
- Do not say "100% FP4" (3.8% of parameters are FP16).
- Do not say "runs in 150 KB RAM" (149.6 KB is the Flash add-in size, not RAM).
- Do not say "supports Hugging Face Transformers" without custom code.
- Do not present it as knowledgeable: it cannot answer facts/math/code, by design.

### Suggested title

> I trained a 155,472-parameter native FP4 tsundere LLM and it runs on a Casio fx-9750GIII at ~1 token/sec

### Post must-haves

- Side-by-side numbers table (params, weights B, add-in B, RAM, speed).
- A short clip/GIF of the calculator replying in real time.
- 3–4 sample chats, including a gibberish prompt and a factual question to show the honest limits.
- Link to GitHub (code, docs, parity test) and Hugging Face (native MXFP4 binary, add-in, checkpoint, model card).
- Architecture diagram or bullet list, and credit DeepSeek-V4 / Kimi K3 / `gint` / fxsdk inspiration.
- State the limits plainly: 128-token context, short replies, no factual knowledge, synthetic SFT data.

---

## 8. After release (optional next steps)

1. Add `configuration_calcseek.py` + `modeling_calcseek.py` + `auto_map` so `trust_remote_code=True` loads the model.
2. Export a GGUF/llama.cpp-compatible file if you want desktop demo support.
3. Publish a Hugging Face Space or short demo video with the calculator output.
4. Keep v2 (Engram n-gram) in a separate branch/repo so v1 stays clean and reproducible.
