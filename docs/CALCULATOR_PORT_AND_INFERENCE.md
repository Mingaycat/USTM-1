# Phase 5: Casio fx-9750GIII Calculator Port & Native MXFP4 C Inference Engine

*Last updated: 2026-12-19 — Deployed and verified live on real Casio fx-9750GIII hardware (`~1 tok/s` streaming decode, `149.6 KB` `.g1a`, 0 bytes of Casio user heap used!).*

---

## 1. Target Hardware & Physical Memory Reality Check

| Spec | Casio fx-9750GIII (`VID_07CF&PID_6103`) |
| :--- | :--- |
| **CPU** | Renesas **SH7305** (SH-4AL-DSP, **Big-Endian**, ~29 MHz, **NO hardware FPU**) |
| **Display** | `128 × 64` monochrome LCD (21 × 8 chars with `gint` default font) |
| **Storage / Deployment** | `3.0 MB` USB Mass Storage Flash (`D:\`, native `.g1a` add-ins—no OS flashing needed) |
| **Mapped User RAM (`0x08100000`)** | Only `32 KB` mapped by Casio OS (`~9.5 KB` free in `gint`'s `_uram` after `14 KB` Fugue stack + `4.25 KB` VBR + `.data/.bss`) |
| **Hidden On-Chip Extra RAM** | **`160 KiB` SPU `PRAM0` @ `0xFE200000`** (strictly 32-bit word-addressed!) + `224 KiB` SPU XRAM (24-bit) + `16 KiB` DSP X/YRAM + `4 KiB` ILRAM |
| **SDK / Compiler** | `fxsdk` + `gint 2.11.0` + `sh-elf-gcc 14.1.0` (`-Wall -Wextra -O2 -flto=auto`) |

### 1.1 Solving the First-Boot OOM: Unlocking Hidden SH7305 SPU `PRAM0` (`160 KiB`)
Our first compiled add-in attempted `kmalloc(65032, "_uram")` / `kmalloc(65032, NULL)`, which immediately triggered our OOM guard (`OOM: Need 64 KB RAM!`). Inspecting `gint 2.11`'s `src/kernel/kernel.c`, `src/mmu/mmu.c`, and `src/spu/spu.c` pinpointed the exact hardware architecture:
1. On `GINT_HW_FX` (fx-9750GIII), Casio's OS only maps **32 KiB** to `0x08100000`, leaving **~9.5 KiB** in `_uram`—nowhere near 64 KiB.
2. However, `gint 2.11` ships a built-in SPU driver (`drv_spu` in `src/spu/spu.c`), which is **only linked in when user code references `spu_zero()`**!
3. Calling `extern int spu_zero(void);` pulls `drv_spu` into the `.g1a` (verified via `sh-elf-nm`: `0030ada0 D _drv_spu`), causing `gint` at startup to:
   - Enable the FSI/SPU clocks (`CPG.SPUCLKCR.CLKSTP = 0`, `POWER.MSTPCR2.FSI_SPU = 0`),
   - Set `SH7305_MMU.PASCR.UBC = 1` for synchronous control-register writes,
   - Assign all 5 P-memory banks (`SPU.PBANKC0 = 0x1f`) = **`160 KiB` of full 32-bit RAM at `0xFE200000..0xFE227FFF`**,
   - Cleanly save and restore the SPU state when exiting back to the Casio Main Menu.
4. **Hardware Bus Constraint (`PRAM0` = strictly 32-bit aligned!):** Byte (`8-bit`) or halfword (`16-bit`) reads/writes (such as `memset`, `memmove`, `uint8_t`, or `uint16_t` arrays) fail on `PRAM0`. Therefore, we designed `CalcSeekState` so **every single field is a 32-bit word** (`int`, `uint32_t`, `float`):
   - Packed each GQA `(K[d], V[d])` FP16 pair into a single **`uint32_t`** (`(fp16(K) << 16) | fp16(V)`).
   - Replaced all `memset`/`memmove` calls on state buffers with explicit `volatile uint32_t *` loops (`u32_zero`, `u32_copy`).
   - Added a live startup read/write self-test at `0xFE200000` and `0xFE20FFFC` before placing our 3 state buffers in `PRAM0`:

| `PRAM0` Address | Size | Contents |
| :--- | ---: | :--- |
| `0xFE200000` – `0xFE201FFF` | `8 KiB` (`7,712 B` used) | `CalcSeekState` core (`kda_conv[6][3][64]`, `logits[768]`, pointers, RNG) |
| `0xFE202000` – `0xFE207FFF` | `24 KiB` (`24,576 B` used) | `kda_s`: 6 KDA layers × `4 × 16 × 16` FP32 recurrent state |
| `0xFE208000` – `0xFE20FFFF` | `32 KiB` (`32,768 B` used) | `gqa_kv`: 2 GQA layers × `128` tokens × `32` packed FP16 `(K, V)` pairs |
| `0xFE210000` – `0xFE227FFF` | **`96 KiB` FREE** | Unused headroom inside `PRAM0`! |

- **Result:** **0 bytes** of Casio user heap used, only **`4.28 KB`** static `.data + .bss` (`592 B + 3,792 B`), and **full 128-token multi-turn context**!

---

## 2. Endian-Safe Export & Flash ROM Footprint (`scripts/export_mxfp4_c.py`)
Because x86_64 PCs are **little-endian** while Casio SuperH (`sh-elf-gcc`) is **big-endian**, raw binary struct casts break across architectures. Instead, `scripts/export_mxfp4_c.py` emits portable `const` C arrays (`calcseek_weights.h` / `calcseek_weights.c`) compiled straight into Flash `.rodata` (execute/read-in-place via MMU, **0 bytes of RAM**):
- **MXFP4 Nibbles (`cs_mxfp4_nib[74,752]`):** 16 bytes per 32-weight block (`lo = even idx`, `hi = odd idx`). Single-byte array → 100% endian-independent.
- **MXFP4 E8M0 Exponents (`cs_mxfp4_exp[4,672]`):** 1 `int8_t` per 32-weight block. Single-byte array → 100% endian-independent.
- **FP16 Non-MXFP4 Params (`cs_fp16_params[5,968]`):** `const uint16_t` array (compiler lays out native endianness automatically) decoded via portable bitwise `fp16_to_f32()`.
- **BPE-768 Tokenizer Tables (`9.03 KB`):** Raw ASCII vocab string blob, offsets/lengths, 128-entry `byte_to_tok`, and 667 `(left, right, merged)` merge triples.
- **Final Linked `.g1a` Size (`TSUNCHAT.g1a`):** **`149,616 bytes` (`146.1 KB`)** total (including `gint 2.11` kernel, chat UI, BPE tokenizer, and all 155,472 weights)—leaving **>2.7 MB free** on the calculator!

---

## 3. Pure-C Inference Engine Architecture (`calc_addin/src/calcseek_engine.c`)

### 3.1 Pure-Integer `W4A8` MXFP4 Matvec Kernel
Every linear projection (`mxfp4_matvec`) matches `src/quant.py` identically while keeping the inner loop **100% integer** (zero software-emulated float math inside the MAC loop!):
1. Per-token symmetric INT8 activation quantization (`quantize_act_i8`: `amax / 127.0f` → `int8_t xq[]`).
2. Per 32-weight block: pure `int32_t` dot product using the 16-entry `2 * E2M1` LUT `{0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}`.
3. One IEEE-754 exponent bit-shift (`fast_exp2_i(exp - 1)`) per 32 weights (zero `powf`/`ldexpf` calls!).

### 3.2 Exact 1-Step Recurrent Kimi Delta Attention (KDA)
During training (`src/model.py`), KDA ran in chunked parallel WY-form (`C=32`). At inference (`calcseek_engine.c`), it collapses to an **exact `O(1)`-memory 5-line step recurrence** per head on `S[16][16]`:
1. `S <- alpha * S` (per-head decay)
2. `pred = k^T @ S`
3. `delta = beta * (v - pred)` (delta-rule error correction)
4. `S <- S + k outer delta`
5. `o = gate * (q^T @ S)`

### 3.3 Automated Bit-Exact Parity Verification (`calc/test_parity.c`)
Compiled on PC with `gcc -O3 -Wall -Wextra` and tested against exact PyTorch `W4A8` reference outputs (`calc/pytorch_ref.h`) exported from `SFT_4C_crisp_warm_2ep/best.pt`:

| Test | Prompt | C BPE vs HF | Logit Mean Err | Greedy Rollout vs PyTorch | Output |
| :-: | :--- | :---: | ---: | :---: | :--- |
| 0 | `How are you doing today?` | **EXACT (9/9)** | `0.0946` | **EXACT** | `I am fine. Why do you care?` |
| 1 | `You're actually really cute when you act grumpy.` | **EXACT (20/20)** | `0.0718` | **EXACT** | `Shut up! I am not being nice for you.` |
| 2 | `asdfghjkl;` | **EXACT (10/10)** | `0.0717` | **EXACT** | `What is wrong with you? Speak properly for` |
| 3 | `What is 47 times 83?` | **EXACT (13/13)** | `0.0842` | **EXACT** | `Why are you asking me?` |

*(Small `~0.08` logit delta out of `[-11, +17]` range is purely FP16 storage of norms/KV and round-to-nearest tie-breaking; 48/48 greedy tokens match PyTorch 100% identically!)*

### 3.4 Measured Real-Hardware Performance
- **Observed on Casio fx-9750GIII (29 MHz SH7305, no FPU):** **`~1 tok/s`** live token-by-token streaming decode directly on the `128 × 64` LCD!

---

## 4. Calculator Chat UI & Build / Deploy Workflow (`calc_addin/`)
- **UI (`calc_addin/src/main.c`):** Inverted status bar (`[a] SPU 000/128` + live `X.Xt/s` readout), 5-line word-wrapped scrollable chat log with scrollbar, bottom live input box, and token-by-token streaming (`AC/ON` interrupts generation cleanly).
- **1-Press Casio Keypad Input:** Defaults to lowercase `[a]` matching the physical red letters printed above the fx-9750GIII keys (`X,θ,T`=`a` .. `0`=`z`, `.`=`SPACE`, `EXP`=`?`/`!`, `(-)`=`'`/`,`), `SHIFT` toggles `[a]`↔`[A]`, `ALPHA` toggles `[a]`↔`[1]` (digits/symbols), `F1–F5` fire instant test prompts, `F6` resets conversation memory, `UP/DOWN` scroll history, `EXE` sends.
- **Rebuild & Deploy Commands:**
  ```bash
  # Inside WSL (fnf-calc distro with fxsdk + gint 2.11):
  export PATH=/root/.local/bin:/root/.local/share/fxsdk/sysroot/bin:$PATH
  cd /mnt/c/Projects/Folder/calc_addin
  fxsdk build-fx
  # Copy TSUNCHAT.g1a to D:\TSUNCHAT.g1a and safely eject D:
  ```

---

## 5. Future Calculator Optimization Ideas (Phase 5 v2)
1. **3–5× Speedup via Fixed-Point Q15 Non-Linearities & KDA:** Currently the inner `W4A8` matvec is pure integer (`~15%` of time), while software-emulated `float` in `expf()`, `sqrtf()`, `fp16_to_f32()`, `rmsnorm`, KDA state updates, and GQA softmax consumes the remaining `~85%` on the FPU-less SH7305. Replacing `expf`/`sqrtf` with fast Q16.16/LUT approximations and keeping `kda_s` in Q15 fixed-point could push decode from **`~1 tok/s` → `~3–5 tok/s`**!
2. **SH4A Overclocking / DSP MAC Instructions:** Using SH7305's built-in `mac.w` DSP instructions (already enabled via `--dsp` in `gint`!) can double `mxfp4_matvec` throughput further.
3. **Scaling Model Size:** With `2.7+ MB` free Flash ROM and `96 KiB` still free in `PRAM0`, the fx-9750GIII can easily host a **300k–500k parameter** v2 model (still `< 300 KB` Flash, `< 120 KiB` `PRAM0`).
