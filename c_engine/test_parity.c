#include <math.h>
#include <stdio.h>
#include <string.h>
#include "calcseek_engine.h"
#include "pytorch_ref.h"

static CalcSeekState g_st;
static float g_kda_s[6 * CS_N_Q_HEADS * CS_D_HEAD * CS_D_HEAD];
static uint32_t g_gqa_kv[2 * CS_MAX_SEQ * CS_N_KV_HEADS * CS_D_HEAD];

static void check_ref(int idx, const char *prompt, const int *ref_ids, int ref_len,
                      const int *ref_greedy, int ref_glen, const float *ref_logits) {
    /* 1. Verify C BPE encoder matches HuggingFace tokenizers 100% */
    int c_ids[128];
    int c_len = cs_bpe_encode(prompt, c_ids, 128);
    int tok_ok = (c_len == ref_len);
    if (tok_ok) {
        for (int i = 0; i < ref_len; i++) if (c_ids[i] != ref_ids[i]) tok_ok = 0;
    }

    /* 2. Run C step-by-step forward pass on ref_ids and compare logits */
    cs_reset(&g_st, 42);
    for (int i = 0; i < ref_len; i++) cs_step(&g_st, ref_ids[i]);

    float max_diff = 0.0f;
    float sum_diff = 0.0f;
    for (int i = 0; i < CS_VOCAB_SIZE; i++) {
        float d = fabsf(g_st.logits[i] - ref_logits[i]);
        if (d > max_diff) max_diff = d;
        sum_diff += d;
    }
    float mean_diff = sum_diff / (float)CS_VOCAB_SIZE;

    /* 3. Verify greedy rollout token-for-token */
    int greedy_match = 1;
    char out_text[512];
    int opos = 0;
    out_text[0] = '\0';

    for (int step = 0; step < ref_glen; step++) {
        int nxt = cs_argmax(&g_st);
        if (nxt != ref_greedy[step]) greedy_match = 0;
        char tb[32];
        int tl = cs_tok_str(nxt, tb, sizeof(tb));
        if (opos + tl < (int)sizeof(out_text) - 1) {
            memcpy(out_text + opos, tb, (size_t)tl);
            opos += tl;
            out_text[opos] = '\0';
        }
        if (nxt == CS_TOK_EOS || nxt == CS_TOK_USER) break;
        cs_step(&g_st, nxt);
    }

    printf("[TEST %d] BPE=%s (%d/%d) | logit max_err=%.5f mean_err=%.5f | greedy=%s | reply: %s\n",
           idx, tok_ok ? "EXACT" : "MISMATCH", c_len, ref_len,
           max_diff, mean_diff, greedy_match ? "EXACT" : "DIFF", out_text);
}

int main(void) {
    printf("CalcSeekState core=%zu B, kda_s=%zu B, kv128=%zu B (total %.2f KB)\n",
           sizeof(g_st), sizeof(g_kda_s), sizeof(g_gqa_kv),
           (double)(sizeof(g_st) + sizeof(g_kda_s) + sizeof(g_gqa_kv)) / 1024.0);
    cs_init(&g_st, g_kda_s, g_gqa_kv, CS_MAX_SEQ, 42);
    check_ref(0, REF_PROMPT_0, REF_IDS_0, REF_LEN_0, REF_GREEDY_0, REF_GREEDY_LEN_0, REF_LOGITS_0);
    check_ref(1, REF_PROMPT_1, REF_IDS_1, REF_LEN_1, REF_GREEDY_1, REF_GREEDY_LEN_1, REF_LOGITS_1);
    check_ref(2, REF_PROMPT_2, REF_IDS_2, REF_LEN_2, REF_GREEDY_2, REF_GREEDY_LEN_2, REF_LOGITS_2);
    check_ref(3, REF_PROMPT_3, REF_IDS_3, REF_LEN_3, REF_GREEDY_3, REF_GREEDY_LEN_3, REF_LOGITS_3);
    return 0;
}
