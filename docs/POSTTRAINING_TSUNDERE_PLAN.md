# Phase 4 Record: Tsundere Post-Training, Data Pipeline & Empirical Lessons

*Last updated: 2026-12-19 — Complete record of all Phase 4 synthetic distillation runs, multi-agent curation, 11 SFT/SimPO experiments, and final champion selection (`SFT_4C_crisp_warm_2ep/best.pt`).*

---

## 1. Post-Training Goals & Strict Constraints
Transform the 900M-token English/dialogue base model (`P3_calcseek_kda_155k_900m/final.pt`) into a coherent, expressive **stereotypical tsundere conversational partner** obeying four strict constraints:
1. **Zero meta / hardware / AI awareness:** Never mention calculators, hardware, chips, screens, apps, buttons, code, prompts, or AI. She speaks strictly as an ordinary person.
2. **Pure printable ASCII spoken dialogue only:** No `*stage directions*`, no `(actions)`, no emojis, no markdown.
3. **Natural multi-turn conversational flow & robustness:** Reacts directly to greetings/smalltalk, shows shy warmth when the user is sad/tired/lonely, deflects factual/trivia/math/code questions in character *without inventing facts*, scolds gibberish/keysmash (`asdfghjkl;`, `123456789`, `????`), teases weird/troll/prompt-injection inputs (`banana`, `ignore previous instructions`), and nudges dry replies (`ok`, `idk`).
4. **No single-phrase spam:** Classic tropes (`"it's not like..."`, `"baka"`, `"hmph"`, stammering) are welcome, but live phrase-frequency caps prevent any single catchphrase from dominating.

---

## 2. Data Generation & Curation Evolution (`17.35M` Stage 4B + `22.2M` Stage 4A)

### 2.1 Pilot Iterations (Step 4.1 — Local Gemma 4 26B A4B Vulkan)
- **Pilot v1 (200 dialogues)** revealed Gemma 4 overused certain phrases (`"are you serious"`, `"high standards"`, `"for once"`) and repetitive openers.
- **Pilot v2 Fixes (`scripts/gen_tsundere_data.py`):** Added live `PhraseTracker` frequency caps (`PHRASE_CAPS` at `0.5%–3.5%`), dynamic `AVOID` prompt injection, duplicate-opener rejection within a dialogue, and strict ASCII + zero-meta validation.

### 2.2 All Post-Training Data Sources Collected & Audited

| Source | Generator / Method | Clean Docs | BPE-768 Tokens | Avg `A:` Words | Status in Final Pipeline |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `tsundere_3m.jsonl` | Local Gemma 4 26B A4B (`Q4_0`, Vulkan `-np 8`, `kiwi`) | 16,498 | 3.00M | ~16.5 | **Used** (first 500 = fixed `val_tsundere_500`) |
| `kaggle_s01` | Kaggle 2× T4 Gemma 4 (`Q4_0`, `-sm layer -np 24`, `93.6 tok/s`, 65% real-human-seeded + 35% edge cases) | 21,625 | 3.74M | ~16.2 | **Used** (Stage 4B-v2 + short filter for 4C) |
| `kaggle_s02` | Kaggle 2× T4 Gemma 4 (`UD-IQ4_XS` 13.6 GB, `-np 24`, `112.0 tok/s`, `seed_offset 16000..35268`) | 27,119 | 4.47M | ~15.8 | **Used** (Stage 4B-v2 + short filter for 4C) |
| **`kaggle_s03`** | Kaggle 2× T4 Gemma 4 (`UD-IQ4_XS`, `114.2 tok/s`, **surgical 4–16 word crisp warm/greetings**, `"so weird"` capped) | **35,341** | **4.56M** | **8.61** *(max 15)* | **Core driver of Stage 4C Champion!** (500 held out as `val_s03_500`) |
| `agent3_12k` | Freebuff DeepSeek-V4.1-Flash procedural edge cases (stratified subsample of 50.3k) | 12,000 | 1.58M | ~12.4 | **Used** in Stage 4B-v2 |
| `stage4a_banter` | Freebuff DeepSeek-V4.1-Flash curated neutral banter (scrubbed from 25.4M via `agent3_score_coherence.py >= 0.80`) | 190,119 | 22.2M | ~10.9 | Tested in Stage 4A warmup (see §4.1) |
| `agent_2` | Freebuff RP/VN tsundere mining | 1,151 | 0.17M | — | **Rejected** (noisy RP/lore/3rd-person leaks) |

- **Total pure Gemma 4 tsundere dialogues:** **`100,583` dialogues (`15.77M` unique tokens)**; total deduplicated Stage 4B-v2 pool: **`111,573` dialogues (`17.15M` train tokens)** with zero overlap against `val_tsundere_500` or `val_s03_500`.
- **Kaggle 2× T4 Distillation Notes (`kaggle/gemma4_2xt4_distill.py`):**
  - Prebuilt CUDA `sm_75` binaries attached via dataset `davidbolando/llama-sm75` (copying non-empty files to `/tmp/llama_bin` and reconstructing `.so` symlinks).
  - Switching from `Q4_0` (14.62 GB) to `unsloth/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf` (13.60 GB) with `-sm layer -ts 1,1 -np 24` boosted throughput from `93.6` → **`114.2 bpe_tok/s`** (~`4.56M` tokens per 11.1h free Kaggle run, `97.6%` validator acceptance rate!).

---

## 3. Complete SFT & SimPO Experimental Trajectory
All checkpoints were trained with **assistant-only cross-entropy loss masking** (`-100` on `<|pad|>` and user turns; active on assistant tokens + terminating `<|u|>`/`<|e|>` stop token), **1 dialogue per `seq_len=256` window** (zero KDA state bleed between unrelated chats), **native MXFP4 `W4A8` QAT from step 0**, and **Muon + AdamW**. All numbers are **bit-exact `W4A8` MXFP4**:

| # | Run | Init | Train Data | Epochs | `val_tsun_FP4` (PPL) | `val_s03_FP4` (PPL) | `base_chat_FP4` | QAT Gap | Notes |
| :-: | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| 0 | `P3_base` (zero-shot) | — | 900M pretrain | — | `3.3339` (28.05) | `3.1621` (23.62) | `3.1597` | `+0.0294` | General English base |
| 1 | `SFT_0p5m` | `P3` | 0.5M local | 6 | `2.0746` (7.96) | — | — | neg | Undertrained |
| 2 | `SFT_1p5m` | `P3` | 1.5M local | 5 | `1.9779` (7.23) | — | — | neg | Clear log-linear scaling |
| 3 | `SFT_3p0m_5ep` | `P3` | 3.0M local | 5 | `1.9136` (6.78) | — | — | neg | Still improving |
| 4 | `SFT_3p0m_10ep` | `P3` | 3.0M local | 10 | `1.7921` (6.00) | — | `4.0233` | neg | Slight overfitting (`base_ret` drift) |
| 5 | `SFT_6p7m_5ep` | `P3` | 3M + S01 (`6.62M`) | 5 | `1.7997` (6.05) | — | `3.7954` | neg | Better base retention than 10ep |
| 6 | `SFT_4A_banter_2ep` | `P3` | 21.9M banter | 2 | `2.0837` *(banter)* | — | `3.2852` | neg | 100% grammatical ~10.9-word replies! |
| 7 | `SFT_4A_to_4B_12p8m` | `4A` | 3M+S01+S02+ag3 | 4 | `1.8262` (6.21) | — | `3.9627` | neg | Slightly behind direct `P3 -> 4B` |
| 8 | `SFT_direct_4B_12p8m` | `P3` | 3M+S01+S02+ag3 | 4 | **`1.8201`** (6.17) | `1.8775` (6.54) | `3.9045` | `-0.1491` | Old baseline (`"weirdo"` 7/18 + glitches) |
| 9 | `SFT_4B_v2_17m_4ep` | `P3` | Full `17.15M` (+S03) | 4 | `1.8212` (6.18) | `1.5181` (4.56) | `3.9000` | `-0.1405` | Big crispness jump (`-0.36` on `val_s03`) |
| 10 | **`SFT_4C_crisp_warm_2ep`** | **`4B-v2`** | **46.7k short crisp** | **2** | `1.8771` (6.53) | **`1.3828` (3.99)** | `4.0089` | **`-0.1087`** | **DEPLOYED CHAMPION! 0/18 weirdo, 0/18 non-words** |
| 11 | `SFT_4D_simpo_polish` | `4C` | 220 on-policy pairs | 2 | `2.1263` (8.38) | `1.6117` (5.01) | `4.2129` | — | **Discarded** (mode collapse, 97.4% pref_acc) |

---

## 4. Key Post-Training Design Decisions & Empirical Discoveries

### 4.1 Why Stage 4C Surgical Short-Turn Polish Won (Length = Fluency at 155k!)
Comparing `SFT_4A_banter_2ep` (100% grammatical ~10.9-word replies) against `SFT_direct_4B_12p8m` (subword glitches like `"grabber"`, `"finushingful"`, `"Speakeing"`, `"embarrasser"`) revealed a crucial tiny-LLM law:
- **90% of subword hallucinations occurred in the 2nd sentence of 18–28 word replies**, where a `d_model=64` model starts losing coherence.
- Designing **Kaggle Session 3** specifically for **4–16 word crisp turns (`avg 8.61 words`)** + capping `"so weird"`/`"weirdo"` (`0.13%`/`0.10%`), then running a 2-epoch gentle-LR Stage 4C polish (`muon=1.2e-3, adam=1.5e-4`) on `34,840` train S03 docs + `11,849` short (`<=16`-word) spam-free docs from 3M/S01/S02:
  - Dropped `val_s03_FP4` from `1.8775` → **`1.3828` (PPL `3.99`)**!
  - Eliminated `"so weird"` / `"weirdo"` spam (**7/18 → 0/18**)!
  - Eliminated single-turn subword non-words (**0/18**)!

### 4.2 Direct `P3 -> 4B` vs Two-Stage `4A Banter -> 4B`
- `SFT_direct_4B_12p8m` (`1.8201`, `base_ret 3.9045`) slightly outperformed `SFT_4A_to_4B_12p8m` (`1.8262`, `base_ret 3.9627`). Because Phase 3 already pretrained on 600M tokens of clean dialogue, an intermediate neutral-banter SFT stage was unnecessary—going directly from `P3` → broad `Stage 4B-v2` (`17.15M`) → surgical `Stage 4C` polish was cleaner and stronger.

### 4.3 Consistently Negative MXFP4 QAT Gap During SFT
- Every single SFT run achieved a **negative QAT gap (`-0.11` to `-0.23` on `val_tsundere`)**, meaning native 4-bit MXFP4 weights + INT8 activations achieved *lower* validation perplexity than unquantized BF16 evaluation of the same checkpoint. The model's weights actively adapted to the discrete E2M1 grid as an implicit regularizer.

### 4.4 Inference Sampling Matters Enormously at 155k Scale
- Switching decoding from `top_k=25, temp=0.65` to **nucleus sampling (`top_p=0.85, temp=0.50, rep_penalty=1.12`)** immediately eliminated low-probability tail subword merges while keeping natural conversational variety. This exact sampler is implemented in `calc_addin/src/calcseek_engine.c`.

### 4.5 Why Heuristic On-Policy SimPO (Stage 4D) Failed & Was Discarded
- `Stage 4D` sampled `4 × 600` on-policy replies from Stage 4C and scored them with an automated vocabulary + length + punctuation heuristic (`scripts/train_simpo.py`).
- Because Stage 4C was already clean (`380/600` prompts skipped), only **220 pairs** remained, and the heuristic awarded max score (`8.0`) to short generic catch-alls like `"Don't just say things like that!"`. Training 2 epochs (`muon=8e-4`) overfit to `97.4%` preference accuracy and collapsed 7/18 stress prompts onto that one phrase (`val_s03` regressed `1.3828 → 1.6117`).
- **Lesson:** At 155k params, small-N heuristic preference optimization causes severe mode collapse; high-precision SFT data filtering is far safer and more effective. If preference tuning is revisited in v2, use `>=5,000` LLM-judged pairs (scored for prompt relevance, not just surface cleanliness) with KL/NLL weight `>= 0.5` and 10× smaller LR.

---

## 5. Representative Champion Outputs (`SFT_4C_crisp_warm_2ep/best.pt`, Native `W4A8` MXFP4)
- `How are you doing today?` → `"I am fine, but why are you asking me?"`
- `Hey, what are you up to right now?` → `"Just sitting here. Why are you bothering me?"`
- `You're actually really cute when you act grumpy.` → `"Shut up! I'm just bored, you know."`
- `Thanks for always talking with me!` → `"Don't get used to it, you dummy."`
- `What is 47 times 83?` → `"Why are you asking me?"`
- `asdfghjkl;` → `"What is wrong with you? Speak properly."`
- `banana` → `"What is that supposed to mean?"`

### Known Remaining Quirks (v2 Post-Training Targets)
1. **Turn-1 emotional warmth:** Even in S3's `1_dere_emotional` bucket, Turn 1 started prickly and softened on Turns 2–3, so single-turn `"I'm exhausted"` / `"sad and lonely"` still open with `"You are such a dummy..."`. Adding ~2,000 explicit Turn-1-warm emotional dialogues will fix single-turn empathy.
2. **Mild `"so dramatic"` uptick:** Appeared in 5/21 stress replies after Stage 4C; adding `"so dramatic"` to Stage 4C's filter list will eliminate it cleanly.
3. **Very short `"Hi!"` greeting:** Occasionally replies `"Oh, you finally decided to talk about it?"` (`about it` leaking from multi-turn emotional threads). Adding ~1,000 crisp `"Hi!" / "Hey!"` openers will lock in natural greetings.
