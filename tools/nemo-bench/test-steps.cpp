// checks the decode engine on steps of several tokens and on rollbacks against single-token steps
// usage: test-steps <model.gguf> <M> <n_rs_seq> [n_ctx]
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static llama_context * make_ctx(llama_model * model, uint32_t n_rs_seq, uint32_t n_ctx) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.type_k = GGML_TYPE_Q8_0;
    cp.type_v = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_rs_seq = n_rs_seq;
    return llama_init_from_model(model, cp);
}

// decode tokens [p0, p1) as one batch at positions p0.., all outputs; returns logits rows
static std::vector<float> run(llama_context * ctx, const std::vector<llama_token> & toks, int p0, int p1, int n_vocab, bool all_out) {
    llama_batch b = llama_batch_init(p1 - p0, 0, 1);
    for (int i = p0; i < p1; ++i) {
        b.token[b.n_tokens] = toks[i];
        b.pos[b.n_tokens] = i;
        b.n_seq_id[b.n_tokens] = 1;
        b.seq_id[b.n_tokens][0] = 0;
        b.logits[b.n_tokens] = all_out || i == p1 - 1;
        b.n_tokens++;
    }
    if (b.n_tokens > 512) {
        // prompt in chunks of n_batch
        llama_batch_free(b);
        std::vector<float> out;
        for (int q = p0; q < p1; q += 512) {
            out = run(ctx, toks, q, std::min(p1, q + 512), n_vocab, all_out);
        }
        return out;
    }
    if (llama_decode(ctx, b) != 0) {
        fprintf(stderr, "decode failed\n");
        exit(1);
    }
    std::vector<float> out;
    for (int i = 0; i < b.n_tokens; ++i) {
        if (!b.logits[i]) continue;
        const float * l = llama_get_logits_ith(ctx, i);
        out.insert(out.end(), l, l + n_vocab);
    }
    llama_batch_free(b);
    return out;
}

static void cmp(const char * what, int pos, const float * a, const float * b, int n) {
    double md = 0, mx = 0; int aa = 0, ab = 0;
    for (int i = 0; i < n; ++i) {
        md = std::max(md, (double) fabsf(a[i] - b[i]));
        mx = std::max(mx, (double) fabsf(a[i]));
        if (a[i] > a[aa]) aa = i;
        if (b[i] > b[ab]) ab = i;
    }
    printf("%-10s pos %3d  max diff %.4f (max %.1f)  argmax %d/%d%s\n", what, pos, md, mx, aa, ab, aa == ab ? "" : "  MISMATCH");
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model M n_rs_seq [n_ctx]\n", argv[0]); return 1; }
    const int M = atoi(argv[2]);
    const uint32_t n_rs_seq = atoi(argv[3]);
    const uint32_t n_ctx = argc > 4 ? atoi(argv[4]) : 4096;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const std::string text = "The lighthouse keeper climbed the spiral stairs every evening at dusk. He trimmed the wick, polished the great lens, "
                             "and watched the ships pass far out on the grey water. One night a storm rolled in from the north, and";
    std::vector<llama_token> toks(512);
    toks.resize(llama_tokenize(vocab, text.c_str(), text.size(), toks.data(), toks.size(), true, false));
    // PREFILL=n: a long prompt (the text repeated) so that the indexer is active
    const int n_pre = getenv("PREFILL") ? atoi(getenv("PREFILL")) : 0;
    if (n_pre > 0) {
        std::vector<llama_token> big;
        while ((int) big.size() < n_pre) big.insert(big.end(), toks.begin() + 1, toks.end());
        big.resize(n_pre);
        big.insert(big.begin(), toks[0]);
        big.insert(big.end(), toks.begin() + 1, toks.end());
        toks = big;
    }
    const int N = (int) toks.size();
    const int N0 = n_pre > 0 ? n_pre + 1 : 12;
    printf("%d tokens, prompt %d, steps of %d, n_rs_seq %u\n", N, N0, M, n_rs_seq);

    llama_context * ctx = make_ctx(model, n_rs_seq, n_ctx);

    // timing: steps of 1..4 tokens after a 512 token prompt
    if (getenv("TIME_STEPS")) {
        std::vector<llama_token> big(1024);
        for (size_t i = 0; i < big.size(); ++i) big[i] = toks[i % N];
        const int m_only = getenv("TIME_M") ? atoi(getenv("TIME_M")) : 0;
        std::vector<int> ms_list = {1, 2, 3, 4};
        if (const char * tl = getenv("TIME_LIST")) {
            ms_list.clear();
            for (const char * q = tl; *q; ) { ms_list.push_back(atoi(q)); while (*q && *q != ',') ++q; if (*q) ++q; }
        }
        for (int mm : ms_list) {
            if (m_only && mm != m_only) continue;
            llama_memory_clear(llama_get_memory(ctx), true);
            run(ctx, big, 0, 512, n_vocab, false);
            int p = 512;
            for (; p < 512 + 32; p += mm) run(ctx, big, p, p + mm, n_vocab, true); // warm up
            const int64_t t0 = llama_time_us();
            int ns = 0;
            for (const int pe = p + std::max(252, 4*mm); p + mm <= pe; p += mm, ++ns) run(ctx, big, p, p + mm, n_vocab, true);
            const double ms = (llama_time_us() - t0)/1e3/ns;
            printf("M=%d: %.3f ms per step, %.3f ms per token\n", mm, ms, ms/mm);
        }
        llama_free(ctx);
        llama_model_free(model);
        return 0;
    }

    // reference: single-token steps
    std::vector<std::vector<float>> ref(N);
    run(ctx, toks, 0, N0, n_vocab, false);
    for (int p = N0; p < N; ++p) {
        ref[p] = run(ctx, toks, p, p + 1, n_vocab, true);
    }

    // steps of M tokens
    llama_memory_clear(llama_get_memory(ctx), true);
    run(ctx, toks, 0, N0, n_vocab, false);
    for (int p = N0; p < N; p += M) {
        const int p1 = std::min(N, p + M);
        std::vector<float> l = run(ctx, toks, p, p1, n_vocab, true);
        for (int i = p; i < p1; ++i) {
            cmp("steps", i, ref[i].data(), l.data() + (size_t)(i - p)*n_vocab, n_vocab);
        }
    }

    // rollback: decode M tokens of which the last r are wrong, remove them, continue with the right ones
    if (n_rs_seq > 0) {
        llama_memory_clear(llama_get_memory(ctx), true);
        run(ctx, toks, 0, N0, n_vocab, false);
        int p = N0;
        int r = 1;
        while (p + M <= N) {
            std::vector<llama_token> draft(toks.begin(), toks.end());
            const int keep = std::max(1, M - r);
            for (int i = p + keep; i < p + M; ++i) draft[i] = (draft[i] + 7) % n_vocab;
            std::vector<float> l = run(ctx, draft, p, p + M, n_vocab, true);
            for (int i = p; i < p + keep; ++i) {
                cmp("rollback", i, ref[i].data(), l.data() + (size_t)(i - p)*n_vocab, n_vocab);
            }
            if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, p + keep, -1)) {
                printf("seq_rm(%d) refused\n", p + keep);
                break;
            }
            p += keep;
            r = r % (M - 1) + 1;
        }
    }
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
