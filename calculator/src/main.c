/*
 * TSUNCHAT - CalcSeek-K3-155k (89 KB Native MXFP4 W4A8 LLM) for Casio fx-9750GIII
 *
 * - Weights (77.6 KB MXFP4 + 11.7 KB FP16) & BPE-768 vocab (9.0 KB) live 100% in Flash ROM!
 * - Runtime state (~63.5 KB: 6 KDA recurrent states + 2 GQA 128-tok FP16 KV caches)
 *   is allocated via gint kmalloc() using the calculator's extra board SRAM (_uram / heap).
 *
 * Controls:
 *   Default mode [a]: 1-press lowercase A-Z matching the red labels on the Casio keypad!
 *     DOT (.)  = SPACE          EXP = '?' (or '!' in [A])     NEG (-) = '\'' (or ',' in [A])
 *   SHIFT      = toggle [a] lowercase <-> [A] uppercase
 *   ALPHA      = toggle [a] letters   <-> [1] numbers & symbols
 *   DEL        = backspace      AC/ON = clear input draft (or stop generation)
 *   UP / DOWN  = scroll chat history
 *   EXE        = send message & stream live MXFP4 reply!
 *   F1..F5     = quick test prompts   F6 = reset conversation memory
 *   EXIT       = return to Casio Main Menu
 */
#include <gint/display.h>
#include <gint/hardware.h>
#include <gint/keyboard.h>
#include <gint/keycodes.h>
#include <gint/kmalloc.h>
#include <gint/timer.h>
#include <gint/defs/call.h>
#include <stdio.h>
#include <string.h>

#include "calcseek_engine.h"

/* Links gint's drv_spu driver, which powers on the SH7305 SPU clock and maps
   all 5 PRAM0 banks (160 KiB of 32-bit extra on-chip RAM at 0xFE200000)! */
extern int spu_zero(void);

#define SH7305_PRAM0_BASE 0xFE200000u

/* ---------- Timing (1 kHz timer for tok/s readout & RNG seeding) ---------- */
static volatile uint32_t g_ticks_ms = 0;

static int tick_cb(void) {
    g_ticks_ms++;
    return TIMER_CONTINUE;
}

/* ---------- Chat Scrollback Buffer (word-wrapped for 128x64, 21 chars/line) ---------- */
#define LINE_COLS    21
#define MAX_LINES    80
#define VIEW_LINES    5
#define DRAFT_MAX    96

static char g_lines[MAX_LINES][LINE_COLS + 1];
static int  g_nlines = 0;
static int  g_scroll = 0; /* top visible line index */

static char g_draft[DRAFT_MAX + 1];
static int  g_draft_len = 0;

/* Input mode: 0 = [a] lowercase, 1 = [A] uppercase, 2 = [1] digits/punct */
static int  g_mode = 0;
static int  g_last_tps_x10 = 0; /* tok/s * 10 */
static int  g_generating = 0;
static const char *g_arena_tag = "RAM";

static CalcSeekState *g_st = NULL;
static float *g_kda_s = NULL;
static uint32_t *g_gqa_kv = NULL;
static int g_using_spu_pram = 0;

static void *alloc_best(size_t sz, const char **out_tag) {
    static const char *arenas[] = { "_uram", "_os", NULL };
    static const char *tags[]   = { "URAM",  "OS",  "HEAP" };
    for (int i = 0; i < 3; i++) {
        void *p = kmalloc(sz, arenas[i]);
        if (p) {
            if (out_tag) *out_tag = tags[i];
            return p;
        }
    }
    return NULL;
}

/* Verify SH7305 SPU PRAM0 (160 KiB @ 0xFE200000, strictly 32-bit aligned) is live */
static int probe_spu_pram0(void) {
    if (!isSH4()) return 0;
    if (spu_zero() != 0) return 0;
    volatile uint32_t *p0 = (volatile uint32_t *)(SH7305_PRAM0_BASE);
    volatile uint32_t *p1 = (volatile uint32_t *)(SH7305_PRAM0_BASE + 0xFFFCu);
    p0[0] = 0xA55A1234u;
    p1[0] = 0x5AA5FEDCu;
    return (p0[0] == 0xA55A1234u && p1[0] == 0x5AA5FEDCu);
}

static void chat_clear(void) {
    g_nlines = 0;
    g_scroll = 0;
    memset(g_lines, 0, sizeof(g_lines));
}

static void chat_scroll_bottom(void) {
    if (g_nlines > VIEW_LINES) g_scroll = g_nlines - VIEW_LINES;
    else g_scroll = 0;
}

static void chat_push_empty_line(void) {
    if (g_nlines >= MAX_LINES) {
        memmove(g_lines[0], g_lines[1], (MAX_LINES - 1) * sizeof(g_lines[0]));
        g_nlines = MAX_LINES - 1;
    }
    g_lines[g_nlines][0] = '\0';
    g_nlines++;
}

/* Append text to the current bottom chat line with clean word-wrapping */
static void chat_append_text(const char *s, int start_new_line) {
    if (start_new_line || g_nlines == 0) {
        chat_push_empty_line();
    }
    while (*s) {
        char c = *s++;
        if (c == '\r') continue;
        if (c == '\n') {
            chat_push_empty_line();
            continue;
        }
        if ((unsigned char)c < 32 || (unsigned char)c > 126) continue;

        char *cur = g_lines[g_nlines - 1];
        int len = (int)strlen(cur);
        if (len >= LINE_COLS) {
            /* Soft word-wrap: pull last partial word onto next line if short */
            int sp = len - 1;
            while (sp > 0 && cur[sp] != ' ') sp--;
            if (c != ' ' && sp > 4 && (len - sp - 1) < 12) {
                char carry[LINE_COLS + 1];
                strcpy(carry, cur + sp + 1);
                cur[sp] = '\0';
                chat_push_empty_line();
                strcpy(g_lines[g_nlines - 1], carry);
                cur = g_lines[g_nlines - 1];
                len = (int)strlen(cur);
            } else {
                chat_push_empty_line();
                cur = g_lines[g_nlines - 1];
                len = 0;
                if (c == ' ') continue; /* skip leading space on wrapped line */
            }
        }
        cur[len] = c;
        cur[len + 1] = '\0';
    }
    chat_scroll_bottom();
}

/* ---------- Screen Renderer (128x64 Monochrome) ---------- */
static void ui_draw(void) {
    dclear(C_WHITE);

    /* Top inverted status bar (y = 0..8) */
    drect(0, 0, 127, 8, C_BLACK);
    char hdr[32];
    const char *mstr = (g_mode == 0) ? "a" : (g_mode == 1 ? "A" : "1");
    int pos = g_st ? g_st->pos : 0;
    int mseq = g_st ? g_st->max_seq : CS_MAX_SEQ;
    if (g_generating) {
        snprintf(hdr, sizeof(hdr), "THINKING.. %3d/%d", pos, mseq);
    } else if (g_last_tps_x10 > 0) {
        snprintf(hdr, sizeof(hdr), "[%s] %d.%dt/s %3d/%d",
                 mstr, g_last_tps_x10 / 10, g_last_tps_x10 % 10, pos, mseq);
    } else {
        snprintf(hdr, sizeof(hdr), "[%s] %s %3d/%d", mstr, g_arena_tag, pos, mseq);
    }
    dtext_opt(2, 1, C_WHITE, C_NONE, DTEXT_LEFT, DTEXT_TOP, hdr);

    /* Chat log area (y = 10..50, 5 lines x 8 px) */
    for (int r = 0; r < VIEW_LINES; r++) {
        int idx = g_scroll + r;
        if (idx >= 0 && idx < g_nlines) {
            dtext_opt(1, 10 + r * 8, C_BLACK, C_NONE, DTEXT_LEFT, DTEXT_TOP, g_lines[idx]);
        }
    }

    /* Scrollbar indicator on far right if > VIEW_LINES */
    if (g_nlines > VIEW_LINES) {
        int bar_h = 40 * VIEW_LINES / g_nlines;
        if (bar_h < 4) bar_h = 4;
        int max_sc = g_nlines - VIEW_LINES;
        int bar_y = 10 + (40 - bar_h) * g_scroll / max_sc;
        dline(127, bar_y, 127, bar_y + bar_h, C_BLACK);
    }

    /* Bottom input box (y = 51..63) */
    dline(0, 51, 127, 51, C_BLACK);
    char view[24];
    int start = (g_draft_len > 18) ? (g_draft_len - 18) : 0;
    snprintf(view, sizeof(view), ">%s_", g_draft + start);
    dtext_opt(1, 54, C_BLACK, C_NONE, DTEXT_LEFT, DTEXT_TOP, view);

    dupdate();
}

/* ---------- Casio fx-9750GIII Physical Key -> ASCII Mapper ---------- */
static char map_key_to_char(int key, int mode) {
    if (mode == 2) {
        /* [1] Numbers & symbols */
        switch (key) {
        case KEY_0:      return '0';
        case KEY_1:      return '1';
        case KEY_2:      return '2';
        case KEY_3:      return '3';
        case KEY_4:      return '4';
        case KEY_5:      return '5';
        case KEY_6:      return '6';
        case KEY_7:      return '7';
        case KEY_8:      return '8';
        case KEY_9:      return '9';
        case KEY_DOT:    return '.';
        case KEY_EXP:    return '?';
        case KEY_NEG:    return '-';
        case KEY_ADD:    return '+';
        case KEY_SUB:    return '-';
        case KEY_MUL:    return '*';
        case KEY_DIV:    return '/';
        case KEY_LEFTP:  return '(';
        case KEY_RIGHTP: return ')';
        case KEY_COMMA:  return ',';
        case KEY_FRAC:   return '!';
        case KEY_FD:     return '\'';
        case KEY_ARROW:  return ' ';
        default:         return 0;
        }
    }

    /* [a] or [A]: exact physical Casio fx-9750GIII red ALPHA letters */
    char c = 0;
    switch (key) {
    case KEY_XOT:    c = 'a'; break;
    case KEY_LOG:    c = 'b'; break;
    case KEY_LN:     c = 'c'; break;
    case KEY_SIN:    c = 'd'; break;
    case KEY_COS:    c = 'e'; break;
    case KEY_TAN:    c = 'f'; break;
    case KEY_FRAC:   c = 'g'; break;
    case KEY_FD:     c = 'h'; break;
    case KEY_LEFTP:  c = 'i'; break;
    case KEY_RIGHTP: c = 'j'; break;
    case KEY_COMMA:  c = 'k'; break;
    case KEY_ARROW:  c = 'l'; break;
    case KEY_7:      c = 'm'; break;
    case KEY_8:      c = 'n'; break;
    case KEY_9:      c = 'o'; break;
    case KEY_4:      c = 'p'; break;
    case KEY_5:      c = 'q'; break;
    case KEY_6:      c = 'r'; break;
    case KEY_MUL:    c = 's'; break;
    case KEY_DIV:    c = 't'; break;
    case KEY_1:      c = 'u'; break;
    case KEY_2:      c = 'v'; break;
    case KEY_3:      c = 'w'; break;
    case KEY_ADD:    c = 'x'; break;
    case KEY_SUB:    c = 'y'; break;
    case KEY_0:      c = 'z'; break;
    case KEY_DOT:    return ' ';
    case KEY_EXP:    return (mode == 1) ? '!' : '?';
    case KEY_NEG:    return (mode == 1) ? ',' : '\'';
    default:         return 0;
    }
    if (mode == 1 && c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
    return c;
}

/* ---------- LLM Turn Execution (Live Token Streaming!) ---------- */
static void send_user_message(const char *msg) {
    if (!msg || !msg[0] || !g_st) return;

    /* Auto-reset KV/KDA cleanly if context is nearly full */
    if (g_st->pos >= g_st->max_seq - 24) {
        cs_reset(g_st, g_ticks_ms ^ 0xA5A55A5Au);
        chat_append_text("-- context reset --", 1);
    }

    /* Show user message in chat log */
    chat_append_text("> ", 1);
    chat_append_text(msg, 0);

    /* Encode prompt: <|u|> + user_msg + <|a|> */
    int ids[96];
    int n_ids = 0;
    ids[n_ids++] = CS_TOK_USER;
    n_ids += cs_bpe_encode(msg, ids + 1, 90);
    ids[n_ids++] = CS_TOK_ASST;

    g_generating = 1;
    ui_draw();

    /* Prefill prompt tokens */
    uint32_t t0 = g_ticks_ms;
    for (int i = 0; i < n_ids; i++) {
        cs_step(g_st, ids[i]);
    }

    /* Start assistant reply line & stream tokens live! */
    chat_append_text("", 1);
    int reply_ids[48];
    int n_rep = 0;

    /* Reseed RNG slightly with timer jitter so repeated prompts vary naturally */
    g_st->rng_state ^= (g_ticks_ms * 2654435761u) + 1u;
    if (g_st->rng_state == 0) g_st->rng_state = 0x13579BDFu;

    for (int step = 0; step < 36; step++) {
        int nxt = cs_sample(g_st, reply_ids, n_rep, 0.50f, 0.85f, 1.12f);
        if (nxt == CS_TOK_EOS || nxt == CS_TOK_USER) break;

        reply_ids[n_rep++] = nxt;
        char tok_buf[32];
        cs_tok_str(nxt, tok_buf, sizeof(tok_buf));
        chat_append_text(tok_buf, 0);
        ui_draw();

        /* Allow AC/ON or EXIT to interrupt generation cleanly */
        key_event_t ev;
        int abort_gen = 0;
        while ((ev = pollevent()).type != KEYEV_NONE) {
            if (ev.type == KEYEV_DOWN && (ev.key == KEY_ACON || ev.key == KEY_EXIT)) {
                abort_gen = 1;
            }
        }
        if (abort_gen) break;

        cs_step(g_st, nxt);
    }

    uint32_t dt_ms = g_ticks_ms - t0;
    int total_steps = n_ids + n_rep;
    if (dt_ms > 0 && total_steps > 0) {
        g_last_tps_x10 = (int)((uint32_t)total_steps * 10000u / dt_ms);
    }
    g_generating = 0;
    ui_draw();
}

static void reset_conversation(void) {
    cs_reset(g_st, g_ticks_ms ^ 0xCAFEBABEu);
    chat_clear();
    g_last_tps_x10 = 0;
    chat_append_text("Ready! Type + EXE.", 1);
    chat_append_text("F1-F5:Quick F6:Reset", 1);
    chat_append_text("SHIFT:a/A ALPHA:a/1", 1);
    ui_draw();
}

int main(void) {
    int timer = timer_configure(TIMER_ANY, 1000, GINT_CALL(tick_cb));
    if (timer >= 0) timer_start(timer);

    /* 1. Prefer SH7305 hidden 160 KiB SPU PRAM0 (0xFE200000, strictly 32-bit aligned):
          - 0xFE200000 ( 8 KiB): CalcSeekState core (7,712 B)
          - 0xFE202000 (24 KiB): KDA recurrent state (24,576 B)
          - 0xFE208000 (32 KiB): GQA 128-tok packed FP16 KV cache (32,768 B)
          Uses 64 KiB / 160 KiB of hidden SPU RAM -> 0 bytes of Casio user RAM! */
    int chosen_seq = 0;
    if (probe_spu_pram0()) {
        g_st     = (CalcSeekState *)(SH7305_PRAM0_BASE + 0x0000u);
        g_kda_s  = (float *)        (SH7305_PRAM0_BASE + 0x2000u);
        g_gqa_kv = (uint32_t *)     (SH7305_PRAM0_BASE + 0x8000u);
        chosen_seq = CS_MAX_SEQ; /* Full 128-token context! */
        g_using_spu_pram = 1;
        g_arena_tag = "SPU";
    } else {
        /* Fallback for non-SH7305 units: split across _uram / _os heap */
        const char *t_core = "?", *t_kda = "?", *t_kv = "?";
        g_st    = (CalcSeekState *)alloc_best(sizeof(CalcSeekState), &t_core);
        g_kda_s = (float *)alloc_best(CS_KDA_S_BYTES, &t_kda);
        static const int seq_tiers[] = { 128, 96, 64, 48, 32, 16 };
        for (int i = 0; i < 6 && !g_gqa_kv; i++) {
            g_gqa_kv = (uint32_t *)alloc_best(CS_KV_BYTES(seq_tiers[i]), &t_kv);
            if (g_gqa_kv) chosen_seq = seq_tiers[i];
        }
        g_arena_tag = t_kda;
    }

    if (!g_st || !g_kda_s || !g_gqa_kv) {
        if (!g_using_spu_pram) {
            if (g_gqa_kv) kfree(g_gqa_kv);
            if (g_kda_s)  kfree(g_kda_s);
            if (g_st)     kfree(g_st);
        }
        char msg1[32], msg2[32];
        snprintf(msg1, sizeof(msg1), "SH4:%d C:%d K:%d V:%d",
                 isSH4() ? 1 : 0, g_st != NULL, g_kda_s != NULL, g_gqa_kv != NULL);
        snprintf(msg2, sizeof(msg2), "URAM:%d OS:%d",
                 kmalloc_get_arena("_uram") != NULL,
                 kmalloc_get_arena("_os") != NULL);
        dclear(C_WHITE);
        dtext(2, 6,  C_BLACK, "OOM: RAM alloc fail");
        dtext(2, 20, C_BLACK, msg1);
        dtext(2, 32, C_BLACK, msg2);
        dtext(2, 48, C_BLACK, "Press EXIT to leave.");
        dupdate();
        while (getkey().key != KEY_EXIT) {}
        return 1;
    }

    cs_init(g_st, g_kda_s, g_gqa_kv, chosen_seq, g_ticks_ms ^ 0xCAFEBABEu);
    reset_conversation();

    while (1) {
        key_event_t ev = getkey_opt(GETKEY_REP_ARROWS | GETKEY_MENU, NULL);
        if (ev.type != KEYEV_DOWN && ev.type != KEYEV_HOLD) continue;

        int k = ev.key;
        if (k == KEY_EXIT) {
            break;
        } else if (k == KEY_SHIFT) {
            g_mode = (g_mode == 1) ? 0 : 1;
            ui_draw();
        } else if (k == KEY_ALPHA) {
            g_mode = (g_mode == 2) ? 0 : 2;
            ui_draw();
        } else if (k == KEY_UP) {
            if (g_scroll > 0) g_scroll--;
            ui_draw();
        } else if (k == KEY_DOWN) {
            if (g_nlines > VIEW_LINES && g_scroll < g_nlines - VIEW_LINES) g_scroll++;
            ui_draw();
        } else if (k == KEY_DEL) {
            if (g_draft_len > 0) {
                g_draft[--g_draft_len] = '\0';
                ui_draw();
            }
        } else if (k == KEY_ACON) {
            g_draft_len = 0;
            g_draft[0] = '\0';
            ui_draw();
        } else if (k == KEY_F6) {
            g_draft_len = 0;
            g_draft[0] = '\0';
            reset_conversation();
        } else if (k == KEY_F1) {
            send_user_message("Hi!");
        } else if (k == KEY_F2) {
            send_user_message("How are you doing today?");
        } else if (k == KEY_F3) {
            send_user_message("You're cute when grumpy.");
        } else if (k == KEY_F4) {
            send_user_message("What is 47 times 83?");
        } else if (k == KEY_F5) {
            send_user_message("asdfghjkl;");
        } else if (k == KEY_EXE) {
            if (g_draft_len > 0) {
                char msg[DRAFT_MAX + 1];
                strcpy(msg, g_draft);
                g_draft_len = 0;
                g_draft[0] = '\0';
                send_user_message(msg);
            }
        } else {
            char ch = map_key_to_char(k, g_mode);
            if (ch && g_draft_len < DRAFT_MAX) {
                g_draft[g_draft_len++] = ch;
                g_draft[g_draft_len] = '\0';
                /* Auto-drop from uppercase [A] to [a] after 1 capital letter if desired? Keep sticky so user controls SHIFT! */
                ui_draw();
            }
        }
    }

    if (!g_using_spu_pram) {
        kfree(g_gqa_kv);
        kfree(g_kda_s);
        kfree(g_st);
    }
    return 0;
}
