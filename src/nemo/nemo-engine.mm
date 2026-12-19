// NemoChonk (Mistral 5 Nano) Metal decode engine: host code. See nemo-engine.h.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "nemo-engine.h"
#include "nemo-shared.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-cparams.h"
#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cache.h"
#include "llama-memory-recurrent.h"
#include "llama-memory-hybrid-idx.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-metal.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

// nemo_src_shared, nemo_src_metal (generated from nemo-shared.h and nemo.metal)
#include "nemo-src.inc"

namespace {

// scratch layout, in floats
enum : size_t {
    S_STREAMS = 0,
    S_EMBD    = S_STREAMS + NEMO_MAX_M*NEMO_TS_STREAMS,
    S_XA      = S_EMBD    + NEMO_MAX_M*NEMO_TS_X,
    S_XR      = S_XA      + NEMO_MAX_M*NEMO_TS_X,
    S_XF      = S_XR      + NEMO_MAX_M*NEMO_TS_X,
    S_XO      = S_XF      + NEMO_MAX_M*NEMO_TS_X,
    S_H       = S_XO      + NEMO_MAX_M*NEMO_TS_X,     // normalized head input (MTP draft)
    S_PROJ    = S_H       + NEMO_MAX_M*NEMO_TS_X,
    S_LOGR    = S_PROJ    + NEMO_MAX_M*NEMO_TS_PROJ,
    S_LAT     = S_LOGR    + NEMO_MAX_M*NEMO_TS_LOGR,
    S_Y       = S_LAT     + NEMO_MAX_M*NEMO_TS_LAT,
    S_IDS     = S_Y       + NEMO_MAX_M*NEMO_TS_Y,
    S_W       = S_IDS     + NEMO_MAX_M*NEMO_TS_ROUTE,
    S_HEXP    = S_W       + NEMO_MAX_M*NEMO_TS_ROUTE,
    S_HSH     = S_HEXP    + NEMO_MAX_M*NEMO_TS_HEXP,
    S_OEXP    = S_HSH     + NEMO_MAX_M*NEMO_TS_HSH,
    S_ATTO    = S_OEXP    + NEMO_MAX_M*NEMO_TS_LAT,
    S_PART    = S_ATTO    + NEMO_MAX_M*NEMO_TS_Y,
    S_PA      = S_PART    + NEMO_MAX_M*NEMO_TS_PART, // per-threadgroup sums of v^2 of the reads
    S_PR      = S_PA      + NEMO_MAX_M*NEMO_TS_P,
    S_PF      = S_PR      + NEMO_MAX_M*NEMO_TS_P,
    S_PO      = S_PF      + NEMO_MAX_M*NEMO_TS_P,
    S_PL      = S_PO      + NEMO_MAX_M*NEMO_TS_P,
    S_FIN     = S_PL      + NEMO_MAX_M*NEMO_TS_P,    // totals of the head read, per token
    S_HIN     = S_FIN     + 64,                       // MTP: head input rows given by the host
    S_LOGITS  = S_HIN     + NEMO_MAX_M*NEMO_TS_X,
};

struct layer {
    int  il   = 0;     // layer index in the model
    bool recr = false;
    int  ffn  = 0; // 0 none, 1 dense, 2 MoE

    float hc_attn_read[3], hc_attn_write[3], hc_attn_mix[9];
    float hc_ffn_read[3],  hc_ffn_write[3],  hc_ffn_mix[9];
    float hc_moe_read[3];

    uint64_t attn_norm = 0, ffn_norm = 0, pre_exp_norm = 0;

    // weights: address and row stride
    struct w { uint64_t a = 0; uint64_t nb1 = 0; uint64_t nb2 = 0; uint32_t rows = 0, cols = 0; int type = 0; };
    w wq, wk, wv, wg, wo, alpha, beta;
    w idx_k, idx_q, idx_proj;
    w up, down;
    w gate_inp, lat_down, lat_up, up_exps, down_exps, up_sh, down_sh;

    uint64_t conv = 0, ssm_a = 0, dt_b = 0, ssm_norm = 0;
    uint64_t idx_k_norm = 0, idx_k_norm_b = 0, idx_q_norm = 0, idx_q_norm_b = 0;
    uint32_t idx_slot = 0; // index of the attention layer, for its indexer histogram and counters
    uint64_t exp_b = 0, routed_norm = 0;

    // memory (resolved at the first decode)
    ggml_tensor * t_r = nullptr, * t_s = nullptr;
    ggml_tensor * t_k = nullptr, * t_v = nullptr, * t_ik = nullptr;
    uint64_t r_a = 0, s_a = 0, k_a = 0, v_a = 0, ik_a = 0;
};

} // namespace

struct nemo_engine {
    const llama_model & model;
    bool check = false;
    bool prof  = false;

    id<MTLDevice>       dev   = nil;
    id<MTLCommandQueue> queue = nil;

    id<MTLComputePipelineState> p_hc = nil, p_route = nil, p_mv = nil, p_gdp = nil, p_attn = nil, p_attn_comb = nil,
                                p_moe_out = nil, p_prefetch = nil, p_mv_hc = nil, p_sum = nil,
                                p_mv_ln = nil, p_idx_score = nil, p_topk_collect = nil, p_topk_refine = nil, p_kvw = nil, p_vec = nil;

    id<MTLBuffer> scratch = nil;
    id<MTLBuffer> maskbuf = nil;
    id<MTLBuffer> dbgbuf  = nil;
    uint64_t sa = 0; // scratch gpu address
    float * sh = nullptr;

    NSMutableArray<id<MTLBuffer>> * res = nil; // every buffer the kernels touch

    std::vector<layer> layers;
    int n_layer = 0;

    ggml_tensor * tok_embd = nullptr;
    layer::w output;
    // MTP draft context
    bool mtp = false;
    // reduced draft head (LLAMA_NEMO_DRAFT_VOCAB): frequent tokens, then the tokens seen by the context
    id<MTLBuffer> dv_buf = nil;
    uint32_t dv_n = 0;               // rows in the list
    std::vector<uint8_t> dv_in;      // per token: in the list
    layer::w eh_proj;
    uint64_t enorm = 0, hnorm = 0, head_norm = 0;
    uint64_t output_norm = 0;
    float hc_head_read[3];

    float eps_rms = 1e-5f, eps_norm = 1e-6f, decay_min = 0.0f;
    float w_scale = 1.0f, w_norm_eps = 0.0f;
    uint32_t n_expert = 0, n_used = 0, top_k = 0, n_vocab = 0;

    bool resolved = false;
    ggml_context * vctx = nullptr; // for the cache views
    ggml_backend_buffer_t mask_host = nullptr;
    ggml_backend_buffer_t idx_host  = nullptr;
    alignas(64) int64_t idx_val[2*NEMO_MAX_M];

    // per-step state
    uint32_t n_kv = 0;
    int64_t  cell = 0;
    uint32_t m = 1;                     // tokens of the step
    uint32_t cells[NEMO_MAX_M] = {};
    uint32_t rs_head = 0, rs_src = 0;   // recurrent state rows (plane 0 cell, source row)
    int32_t  rs_zero = -1;              // row to clear first (new sequence)
    uint32_t n_snap = 0, snap_size = 0; // rollback snapshots to write, rows per plane
    uint32_t n_rs_seq = 0;

    // check mode
    std::vector<float> snap;
    std::vector<std::vector<float>> ref_l_out;
    std::vector<float> ref_logits;
    const float * last_logits = nullptr; // where the last step wrote its logits (check mode)

    int n_decline = 0;

    // indexer (cache longer than top_k): scores, candidates, selection, per attention layer histogram + counters
    uint32_t n_idx = 0;
    bool use_idx = false;
    id<MTLBuffer> ibuf = nil;
    uint64_t i_scores = 0, i_cand = 0, i_sel = 0, i_hist = 0; // byte offsets in ibuf
    size_t   i_kv = 0;    // cache cells (per token stride of the scores and candidates)
    bool     want_h = false; // write the normalized head input of each token (MTP)
    uint64_t h_rows[NEMO_MAX_M] = {}; // and into these device rows
    uint64_t h_src[NEMO_MAX_M] = {};  // MTP: target head input rows read by the step
    uint32_t out_tok[NEMO_MAX_M] = {}; // token of each output of the last step
    uint32_t n_out = 0;
    uint32_t n_out_req = 0;            // outputs requested by the step
    bool     res_has_h = false;
    size_t   i_hist_bytes = 0;
    double pf_mb = 0.0; // experiment: MB prefetched per weight range
    int    exp_mask = 0; // timing experiments (wrong results): 1 skip small kernels, 2 no barriers
    int    pf_where = 1; // prefetch points (bits): 1 GDP/attention stage, 2 next layer during the last stage, 4 shared up during S3


    std::vector<id<MTLResource>> res_c; // res as a C array for useResources

    id<MTLEvent> ev = nil;
    uint64_t ev_val = 0;

    // LLAMA_NEMO_PROF=2
    bool prof2 = false;
    id<MTLCounterSampleBuffer> samples = nil;
    struct prof_acc { double ms = 0.0, bytes = 0.0; int n = 0; };
    std::vector<std::pair<std::string, prof_acc>> prof_tab;
    double prof_tot = 0.0;

    // profiling
    double t_gpu = 0.0, t_wall = 0.0, t_enc = 0.0, t_prep = 0.0;
    int    n_tok = 0;
    int    n_step = 0;
    int64_t ov_sum = 0, ov_n = 0;

    nemo_engine(const llama_model & m) : model(m) {}
};

static uint64_t nemo_addr(nemo_engine * e, const ggml_tensor * t) {
    size_t offs = 0;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>) ggml_backend_metal_tensor_mtl_buffer(t, &offs);
    if (b == nil) {
        return 0;
    }
    if (![e->res containsObject:b]) {
        [e->res addObject:b];
    }
    return b.gpuAddress + offs;
}

static bool nemo_w(nemo_engine * e, layer::w & w, const ggml_tensor * t) {
    if (t == nullptr) {
        return false;
    }
    w.a    = nemo_addr(e, t);
    w.nb1  = t->nb[1];
    w.nb2  = t->nb[2];
    w.cols = (uint32_t) t->ne[0];
    w.rows = (uint32_t) t->ne[1];
    w.type = t->type == GGML_TYPE_Q8_0 ? NEMO_W_Q8_0 : t->type == GGML_TYPE_F32 ? NEMO_W_F32 : t->type == GGML_TYPE_MXFP4 ? NEMO_W_MXFP4 :
             t->type == GGML_TYPE_Q6_K ? NEMO_W_Q6_K : -1;
    if (w.type == NEMO_W_Q6_K && (w.cols % 1024 != 0 || w.cols > 4096 || w.rows % 8 != 0)) {
        w.type = -1;
    }
    if (w.a == 0 || w.type < 0) {
        LLAMA_LOG_WARN("%s: unsupported tensor %s (type %s or not in a Metal buffer)\n", __func__, t->name, ggml_type_name(t->type));
        return false;
    }
    return true;
}

// weights read by the multi-matvec can be Q8_0, F32 or Q6_K; the other kernels read Q8_0
static bool nemo_mv_type(const layer::w & w) {
    return w.type == NEMO_W_Q8_0 || w.type == NEMO_W_F32 || w.type == NEMO_W_Q6_K;
}

static bool nemo_f32(nemo_engine * e, uint64_t & a, const ggml_tensor * t) {
    if (t == nullptr || t->type != GGML_TYPE_F32) {
        return false;
    }
    a = nemo_addr(e, t);
    return a != 0;
}

static bool nemo_small(const ggml_tensor * t, float * dst, int n) {
    if (t == nullptr || t->type != GGML_TYPE_F32 || ggml_nelements(t) != n) {
        return false;
    }
    ggml_backend_tensor_get(t, dst, 0, n*sizeof(float));
    return true;
}

static id<MTLComputePipelineState> nemo_pso(nemo_engine * e, id<MTLLibrary> lib, const char * name) {
    NSError * err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (f == nil) {
        LLAMA_LOG_ERROR("%s: missing kernel %s\n", __func__, name);
        return nil;
    }
    id<MTLComputePipelineState> p = [e->dev newComputePipelineStateWithFunction:f error:&err];
    if (p == nil) {
        LLAMA_LOG_ERROR("%s: %s: %s\n", __func__, name, err.localizedDescription.UTF8String);
    }
    return p;
}

nemo_engine * nemo_engine_init(const llama_model & model, const llama_cparams & cparams) {
    const char * env = getenv("LLAMA_NEMO");
    if (env == nullptr || env[0] == '\0' || strcmp(env, "0") == 0) {
        return nullptr;
    }
    if (model.arch != LLM_ARCH_NEMOCHONK) {
        return nullptr;
    }
    const auto & hp = model.hparams;
    if (hp.n_embd != NEMO_N_EMBD || hp.ssm_n_group != NEMO_GDP_H || hp.ssm_d_state != NEMO_GDP_D ||
        hp.ssm_d_inner != NEMO_GDP_H*NEMO_GDP_V || hp.ssm_householder_count != NEMO_GDP_R || hp.ssm_d_conv != 4 ||
        hp.dsv4_hc_mult != NEMO_N_STREAM || hp.n_head() != NEMO_ATT_H || hp.n_embd_head_k() != NEMO_ATT_D ||
        hp.indexer_head_size != NEMO_IDX_D || hp.moe_latent_size != 768 || hp.n_expert > 512 ||
        hp.router_bias_on_logits || !hp.expert_weights_norm) {
        LLAMA_LOG_WARN("%s: NemoChonk configuration not supported by the decode engine\n", __func__);
        return nullptr;
    }
    // the MTP draft context runs the MTP block (layer n_layer) of the draft model
    const bool mtp = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
    if (!cparams.flash_attn || (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT && !mtp) || cparams.embeddings) {
        LLAMA_LOG_WARN("%s: the decode engine needs flash attention and a default or MTP context without embeddings\n", __func__);
        return nullptr;
    }
    if (mtp && (hp.n_layer_nextn != 1 || !model.layers[hp.n_layer()].nextn.eh_proj)) {
        return nullptr;
    }

    auto * e = new nemo_engine(model);
    e->check = strcmp(env, "check") == 0;
    e->prof  = getenv("LLAMA_NEMO_PROF") != nullptr;
    e->prof2 = e->prof && atoi(getenv("LLAMA_NEMO_PROF")) >= 2;
    e->res   = [NSMutableArray new];

    e->n_layer   = (int) hp.n_layer();
    e->eps_rms   = hp.f_norm_rms_eps;
    e->eps_norm  = hp.f_norm_eps;
    e->decay_min = hp.ssm_decay_min;
    e->w_scale   = hp.expert_weights_scale;
    e->w_norm_eps = hp.expert_weights_norm_eps;
    e->n_expert  = hp.n_expert;
    e->top_k     = hp.indexer_top_k;
    e->n_vocab   = (uint32_t) model.vocab.n_tokens();
    e->n_rs_seq  = cparams.n_rs_seq;

    bool ok = true;
    e->mtp = mtp;
    e->tok_embd = model.tok_embd;
    ok = ok && e->tok_embd->type == GGML_TYPE_Q8_0 && ggml_backend_buffer_is_host(e->tok_embd->buffer);
    ok = ok && nemo_w(e, e->output, model.output) && (e->output.type == NEMO_W_Q8_0 || (!mtp && e->output.type == NEMO_W_Q6_K));
    if (mtp) {
        const auto & n = model.layers[hp.n_layer()].nextn;
        ok = ok && nemo_w(e, e->eh_proj, n.eh_proj) && e->eh_proj.type == NEMO_W_Q8_0 && e->eh_proj.cols == 2*NEMO_N_EMBD;
        ok = ok && nemo_f32(e, e->enorm, n.enorm) && nemo_f32(e, e->hnorm, n.hnorm) && nemo_f32(e, e->head_norm, n.shared_head_norm);
        e->n_layer = 1;
    } else {
        ok = ok && nemo_f32(e, e->output_norm, model.output_norm);
        ok = ok && nemo_small(model.hc_head_read, e->hc_head_read, 3);
    }
    if (!ok) {
        LLAMA_LOG_WARN("%s: token embeddings must be Q8_0 in host memory, the output layer in a Metal buffer\n", __func__);
    }

    e->layers.resize(e->n_layer);
    for (int i = 0; i < e->n_layer && ok; ++i) {
        const int il = mtp ? (int) hp.n_layer() : i;
        const auto & l = model.layers[il];
        auto & L = e->layers[i];
        L.il   = il;
        L.recr = hp.is_recr(il);
        L.ffn  = hp.n_ff_exp(il) ? 2 : hp.n_ff(il) ? 1 : 0;
        ok = ok && (!mtp || (!L.recr && L.ffn == 2));

        ok = ok && nemo_f32(e, L.attn_norm, l.attn_norm);
        ok = ok && (mtp || (nemo_small(l.hc_attn_read, L.hc_attn_read, 3) && nemo_small(l.hc_attn_write, L.hc_attn_write, 3) &&
                   nemo_small(l.hc_attn_mix, L.hc_attn_mix, 9)));
        ok = ok && nemo_w(e, L.wq, l.wq) && nemo_w(e, L.wk, l.wk) && nemo_w(e, L.wv, l.wv) && nemo_w(e, L.wo, l.wo);
        ok = ok && nemo_mv_type(L.wq) && nemo_mv_type(L.wk) && nemo_mv_type(L.wv) && L.wo.type == NEMO_W_Q8_0;
        if (L.recr) {
            ok = ok && nemo_w(e, L.wg, l.wg) && nemo_w(e, L.alpha, l.ssm_alpha) && nemo_w(e, L.beta, l.ssm_beta);
            ok = ok && nemo_mv_type(L.wg) && nemo_mv_type(L.alpha) && nemo_mv_type(L.beta);
            ok = ok && nemo_f32(e, L.conv, l.ssm_conv1d) && nemo_f32(e, L.ssm_a, l.ssm_a) && nemo_f32(e, L.dt_b, l.ssm_dt_b) &&
                       nemo_f32(e, L.ssm_norm, l.ssm_norm);
            ok = ok && L.wq.rows == NEMO_GDP_OFF_K && L.wk.rows == NEMO_GDP_OFF_V - NEMO_GDP_OFF_K &&
                       L.wv.rows == NEMO_GDP_OFF_G - NEMO_GDP_OFF_V && L.wg.rows == NEMO_GDP_H*NEMO_GDP_V &&
                       L.alpha.rows == NEMO_GDP_H && L.beta.rows == NEMO_GDP_H*NEMO_GDP_R;
        } else {
            ok = ok && nemo_w(e, L.idx_k, l.indexer_attn_k) && nemo_f32(e, L.idx_k_norm, l.indexer_k_norm) &&
                       nemo_f32(e, L.idx_k_norm_b, l.indexer_k_norm_b);
            ok = ok && nemo_w(e, L.idx_q, l.indexer_attn_q_b) && nemo_w(e, L.idx_proj, l.indexer_proj) &&
                       nemo_f32(e, L.idx_q_norm, l.indexer_q_norm) && nemo_f32(e, L.idx_q_norm_b, l.indexer_q_norm_b);
            ok = ok && L.idx_q.type == NEMO_W_Q8_0 && nemo_mv_type(L.idx_k) && L.idx_q.rows == 4*NEMO_IDX_D && L.idx_proj.type == NEMO_W_F32 &&
                       L.idx_proj.rows == 4 && hp.indexer_n_head == 4;
            L.idx_slot = e->n_idx++;
            ok = ok && L.wq.rows == NEMO_ATT_H*NEMO_ATT_D && L.wk.rows == NEMO_ATT_D && L.wv.rows == NEMO_ATT_D &&
                       L.idx_k.rows == NEMO_IDX_D;
        }
        if (L.ffn) {
            ok = ok && nemo_f32(e, L.ffn_norm, l.ffn_norm);
            ok = ok && (mtp || (nemo_small(l.hc_ffn_read, L.hc_ffn_read, 3) && nemo_small(l.hc_ffn_write, L.hc_ffn_write, 3) &&
                       nemo_small(l.hc_ffn_mix, L.hc_ffn_mix, 9)));
        }
        if (L.ffn == 1) {
            ok = ok && nemo_w(e, L.up, l.ffn_up) && nemo_w(e, L.down, l.ffn_down) && L.up.rows <= 12288;
            ok = ok && nemo_mv_type(L.up) && L.down.type == NEMO_W_Q8_0;
        }
        if (L.ffn == 2) {
            ok = ok && (mtp || nemo_small(l.hc_moe_read, L.hc_moe_read, 3));
            ok = ok && ((mtp && !l.ffn_pre_exp_norm) || nemo_f32(e, L.pre_exp_norm, l.ffn_pre_exp_norm));
            ok = ok && nemo_w(e, L.gate_inp, l.ffn_gate_inp) && nemo_f32(e, L.exp_b, l.ffn_exp_probs_b) &&
                       nemo_w(e, L.lat_down, l.ffn_latent_down) && nemo_w(e, L.lat_up, l.ffn_latent_up) &&
                       nemo_f32(e, L.routed_norm, l.ffn_routed_norm) &&
                       nemo_w(e, L.up_exps, l.ffn_up_exps) && nemo_w(e, L.down_exps, l.ffn_down_exps) &&
                       nemo_w(e, L.up_sh, l.ffn_up_shexp) && nemo_w(e, L.down_sh, l.ffn_down_shexp);
            ok = ok && nemo_mv_type(L.gate_inp) && nemo_mv_type(L.lat_down) && nemo_mv_type(L.up_sh) &&
                       L.lat_up.type == NEMO_W_Q8_0 && L.down_sh.type == NEMO_W_Q8_0;
            ok = ok && L.up_exps.type == NEMO_W_MXFP4 && L.down_exps.type == NEMO_W_MXFP4 &&
                       L.up_exps.rows % 8 == 0 && L.down_exps.rows % 8 == 0 && L.up_exps.rows <= 4096 &&
                       L.down_exps.rows == 768 && L.up_sh.rows <= 12288 && L.up_sh.rows % 32 == 0 &&
                       L.lat_up.rows == NEMO_N_EMBD && L.lat_up.cols == 768 && L.down_sh.rows == NEMO_N_EMBD &&
                       L.down_sh.cols == L.up_sh.rows && L.up_exps.cols == 768;
            const uint32_t nu = hp.n_expert_used(il);
            ok = ok && nu > 0 && nu <= 16 && (e->n_used == 0 || e->n_used == nu);
            e->n_used = nu;
        }
        if (!ok) {
            LLAMA_LOG_WARN("%s: layer %d is not supported by the decode engine\n", __func__, il);
        }
    }
    if (!ok) {
        nemo_engine_free(e);
        return nullptr;
    }

    // device and kernels
    e->dev = ((id<MTLBuffer>) e->res[0]).device;
    e->queue = [e->dev newCommandQueue];
    e->ev    = [e->dev newEvent];

    NSString * src = nil;
    if (const char * dir = getenv("LLAMA_NEMO_SRC")) {
        // development: read the kernels from the source tree
        NSString * d = [NSString stringWithUTF8String:dir];
        NSString * a = [NSString stringWithContentsOfFile:[d stringByAppendingPathComponent:@"nemo-shared.h"] encoding:NSUTF8StringEncoding error:nil];
        NSString * b = [NSString stringWithContentsOfFile:[d stringByAppendingPathComponent:@"nemo.metal"] encoding:NSUTF8StringEncoding error:nil];
        if (a && b) {
            src = [a stringByAppendingString:b];
        }
    }
    if (src == nil) {
        src = [[NSString stringWithUTF8String:nemo_src_shared] stringByAppendingString:[NSString stringWithUTF8String:nemo_src_metal]];
    }
    NSError * err = nil;
    MTLCompileOptions * opts = [MTLCompileOptions new];
    id<MTLLibrary> lib = [e->dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        LLAMA_LOG_ERROR("%s: kernel compilation failed: %s\n", __func__, err.localizedDescription.UTF8String);
        nemo_engine_free(e);
        return nullptr;
    }
    e->p_hc        = nemo_pso(e, lib, "nemo_hc");
    e->p_route     = nemo_pso(e, lib, "nemo_route");
    e->p_mv        = nemo_pso(e, lib, "nemo_mv");
    e->p_gdp       = nemo_pso(e, lib, "nemo_gdp");
    e->p_attn      = nemo_pso(e, lib, "nemo_attn");
    e->p_attn_comb = nemo_pso(e, lib, "nemo_attn_comb");
    e->p_moe_out   = nemo_pso(e, lib, "nemo_moe_out");
    e->p_prefetch  = nemo_pso(e, lib, "nemo_prefetch");
    e->p_mv_hc     = nemo_pso(e, lib, "nemo_mv_hc");
    e->p_sum       = nemo_pso(e, lib, "nemo_sum");
    e->p_mv_ln     = nemo_pso(e, lib, "nemo_mv_ln");
    e->p_idx_score = nemo_pso(e, lib, "nemo_idx_score");
    e->p_topk_collect = nemo_pso(e, lib, "nemo_topk_collect");
    e->p_topk_refine  = nemo_pso(e, lib, "nemo_topk_refine");
    e->p_kvw          = nemo_pso(e, lib, "nemo_kvw");
    e->p_vec          = nemo_pso(e, lib, "nemo_vec");
    e->pf_mb = getenv("LLAMA_NEMO_PF") ? atof(getenv("LLAMA_NEMO_PF")) : 6.0;
    e->exp_mask = getenv("LLAMA_NEMO_EXP") ? atoi(getenv("LLAMA_NEMO_EXP")) : 0;
    e->pf_where = getenv("LLAMA_NEMO_PFW") ? atoi(getenv("LLAMA_NEMO_PFW")) : 1;
    if (!e->p_hc || !e->p_route || !e->p_mv || !e->p_gdp || !e->p_attn || !e->p_attn_comb || !e->p_moe_out || !e->p_mv_hc || !e->p_sum || !e->p_mv_ln || !e->p_kvw || !e->p_vec || !e->p_idx_score || !e->p_topk_collect || !e->p_topk_refine ||
        e->p_topk_refine.maxTotalThreadsPerThreadgroup < 1024 ||
        e->p_hc.maxTotalThreadsPerThreadgroup < 1024) {
        LLAMA_LOG_ERROR("%s: kernel setup failed\n", __func__);
        nemo_engine_free(e);
        return nullptr;
    }

    // scratch
    const size_t n_scratch = S_LOGITS + (size_t) NEMO_MAX_M*e->n_vocab;
    e->scratch = [e->dev newBufferWithLength:n_scratch*sizeof(float) options:MTLResourceStorageModeShared];
    e->sa = e->scratch.gpuAddress;
    e->sh = (float *) e->scratch.contents;
    memset(e->sh, 0, n_scratch*sizeof(float));
    [e->res addObject:e->scratch];

    const size_t n_ctx = cparams.n_ctx;
    e->maskbuf = [e->dev newBufferWithLength:std::max<size_t>(n_ctx, 256)*NEMO_MAX_M*sizeof(ggml_fp16_t) options:MTLResourceStorageModeShared];
    [e->res addObject:e->maskbuf];
    e->mask_host = ggml_backend_cpu_buffer_from_ptr(e->maskbuf.contents, e->maskbuf.length);
    e->idx_host  = ggml_backend_cpu_buffer_from_ptr(e->idx_val, sizeof(e->idx_val));

    if (e->check) {
        e->dbgbuf = [e->dev newBufferWithLength:(size_t) e->n_layer*NEMO_MAX_M*NEMO_TS_STREAMS*sizeof(float) options:MTLResourceStorageModeShared];
        [e->res addObject:e->dbgbuf];
        e->ref_l_out.resize(e->n_layer);
    }

    if (e->prof2) {
        id<MTLCounterSet> tset = nil;
        for (id<MTLCounterSet> cs in e->dev.counterSets) {
            if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                tset = cs;
            }
        }
        MTLCounterSampleBufferDescriptor * sd = [MTLCounterSampleBufferDescriptor new];
        sd.counterSet  = tset;
        sd.storageMode = MTLStorageModeShared;
        sd.sampleCount = 4096;
        NSError * serr = nil;
        e->samples = tset ? [e->dev newCounterSampleBufferWithDescriptor:sd error:&serr] : nil;
        if (e->samples == nil) {
            LLAMA_LOG_WARN("%s: no GPU timestamps, LLAMA_NEMO_PROF=2 disabled\n", __func__);
            e->prof2 = false;
        }
    }

    if (e->mtp && getenv("LLAMA_NEMO_DRAFT_VOCAB")) {
        FILE * f = fopen(getenv("LLAMA_NEMO_DRAFT_VOCAB"), "rb");
        std::vector<uint32_t> ids;
        if (f) {
            uint32_t v;
            while (fread(&v, 4, 1, f) == 1) {
                if (v < e->n_vocab) ids.push_back(v);
            }
            fclose(f);
        }
        const size_t n_max = getenv("LLAMA_NEMO_DRAFT_N") ? (size_t) atoi(getenv("LLAMA_NEMO_DRAFT_N")) : ids.size();
        ids.resize(std::min(ids.size(), n_max));
        if (!ids.empty()) {
            e->dv_buf = [e->dev newBufferWithLength:(size_t) (e->n_vocab + 1)*sizeof(uint32_t) options:MTLResourceStorageModeShared];
            [e->res addObject:e->dv_buf];
            e->dv_in.assign(e->n_vocab, 0);
            uint32_t * rows = (uint32_t *) e->dv_buf.contents;
            for (uint32_t id : ids) {
                if (!e->dv_in[id]) {
                    e->dv_in[id] = 1;
                    rows[e->dv_n++] = id;
                }
            }
            LLAMA_LOG_INFO("%s: reduced MTP draft head: %u frequent tokens\n", __func__, e->dv_n);
        }
    }

    ggml_init_params ip = { 256*ggml_tensor_overhead(), nullptr, true };
    e->vctx = ggml_init(ip);

    LLAMA_LOG_INFO("%s: NemoChonk Metal decode engine enabled%s%s (%zu buffers)\n", __func__, e->mtp ? " for the MTP draft" : "",
            e->check ? " in check mode" : "", (size_t) e->res.count);
    if (e->prof) {
        fprintf(stderr, "nemo: engine enabled%s\n", e->mtp ? " for the MTP draft" : "");
    }
    return e;
}

void nemo_engine_free(nemo_engine * e) {
    if (e == nullptr) {
        return;
    }
    if (e->prof && e->n_tok > 0) {
        fprintf(stderr, "nemo: %d steps, %d tokens, GPU %.3f ms/step, engine wall %.3f ms/step\n", e->n_step, e->n_tok,
                e->t_gpu/std::max(1, e->n_step), e->t_wall/std::max(1, e->n_step));
    }
    if (e->prof2 && e->n_tok > 0) {
        fprintf(stderr, "nemo: per-dispatch GPU time per step (sum %.3f ms):\n", e->prof_tot/std::max(1, e->n_step));
        for (const auto & [name, a] : e->prof_tab) {
            fprintf(stderr, "  %-22s %4d x %8.1f us = %7.3f ms  %6.1f GB/s\n", name.c_str(), a.n/std::max(1, e->n_step), a.ms*1e3/a.n,
                    a.ms/std::max(1, e->n_step), a.bytes > 0 ? a.bytes/(a.ms*1e-3)/1e9 : 0.0);
        }
    }
    if (e->mask_host) ggml_backend_buffer_free(e->mask_host);
    if (e->idx_host)  ggml_backend_buffer_free(e->idx_host);
    if (e->vctx)      ggml_free(e->vctx);
    delete e;
}

const float * nemo_engine_logits_row(const nemo_engine * e, int j) {
    if (j < 0 || j >= (int) e->n_out) {
        return nullptr;
    }
    return e->sh + S_LOGITS + (size_t) e->out_tok[j]*e->n_vocab;
}

void nemo_engine_observe(nemo_engine * e, const int32_t * tokens, int n) {
    if (e == nullptr || !e->mtp || e->dv_n == 0 || tokens == nullptr) {
        return;
    }
    uint32_t * rows = (uint32_t *) e->dv_buf.contents;
    for (int i = 0; i < n; ++i) {
        const int32_t t = tokens[i];
        if (t >= 0 && (uint32_t) t < e->n_vocab && !e->dv_in[t]) {
            e->dv_in[t] = 1;
            rows[e->dv_n++] = (uint32_t) t;
        }
    }
}

bool nemo_engine_is_mtp(const nemo_engine * e) {
    return e && e->mtp;
}

bool nemo_engine_check_mode(const nemo_engine * e) {
    return e && e->check;
}

// the memory tensors are known once a batch context exists
static bool nemo_resolve(nemo_engine * e, const llama_memory_hybrid_idx_context * hm) {
    const auto * attn = hm->get_attn();
    const auto * recr = hm->get_recr();
    const auto * idx  = hm->get_idx();
    if (!attn || (!recr && !e->mtp) || !idx) {
        return false;
    }
    if (attn->type_k() != GGML_TYPE_Q8_0 || attn->type_v() != GGML_TYPE_Q8_0 || idx->type_k() != GGML_TYPE_Q8_0) {
        LLAMA_LOG_WARN("%s: the decode engine needs q8_0 K, V and indexer caches\n", __func__);
        return false;
    }
    const auto k_rot = attn->get_k_rot();
    const auto v_rot = attn->get_v_rot();
    const auto i_rot = idx->get_k_rot();
    for (int i = 0; i < e->n_layer; ++i) {
        auto & L = e->layers[i];
        const int il = L.il;
        if (L.recr) {
            L.t_r = recr->get_r_l(il);
            L.t_s = recr->get_s_l(il);
            if (!L.t_r || !L.t_s || L.t_r->type != GGML_TYPE_F32 || L.t_s->type != GGML_TYPE_F32 ||
                L.t_r->ne[0] != 3*NEMO_GDP_CH || L.t_s->ne[0] != NEMO_GDP_H*NEMO_GDP_D*NEMO_GDP_D) {
                LLAMA_LOG_WARN("%s: unexpected recurrent state tensors in layer %d\n", __func__, il);
                return false;
            }
            L.r_a = nemo_addr(e, L.t_r);
            L.s_a = nemo_addr(e, L.t_s);
            if (!L.r_a || !L.s_a) {
                return false;
            }
        } else {
            ggml_tensor * k  = attn->get_k(e->vctx, il);
            ggml_tensor * v  = attn->get_v(e->vctx, il);
            ggml_tensor * ik = idx->get_k(e->vctx, il);
            L.t_k  = k->view_src  ? k->view_src  : k;
            L.t_v  = v->view_src  ? v->view_src  : v;
            L.t_ik = ik->view_src ? ik->view_src : ik;
            // K rotated by a 256 Hadamard, V by 64 blocks, indexer keys not rotated
            if (L.t_k->ne[0] != NEMO_ATT_D || L.t_v->ne[0] != NEMO_ATT_D || L.t_ik->ne[0] != NEMO_IDX_D ||
                L.t_k->nb[1] != 272 || L.t_v->nb[1] != 272 || L.t_ik->nb[1] != 136 ||
                (size_t) il >= k_rot.size() || !k_rot[il] || k_rot[il]->ne[0] != 256 || !v_rot[il] || v_rot[il]->ne[0] != 64) {
                LLAMA_LOG_WARN("%s: unexpected KV cache layout in layer %d (needs K/V rotation, no V transpose)\n", __func__, il);
                return false;
            }
            GGML_UNUSED(i_rot);
            L.k_a  = nemo_addr(e, L.t_k);
            L.v_a  = nemo_addr(e, L.t_v);
            L.ik_a = nemo_addr(e, L.t_ik);
            if (!L.k_a || !L.v_a || !L.ik_a) {
                return false;
            }
        }
    }
    // indexer work buffers, sized for the whole cache
    {
        size_t kv_size = 0;
        for (const auto & L : e->layers) {
            if (!L.recr) {
                kv_size = std::max<size_t>(kv_size, L.t_ik->ne[1]);
            }
        }
        e->i_kv     = kv_size;
        e->i_scores = 0;
        e->i_cand   = e->i_scores + NEMO_MAX_M*kv_size*4;
        e->i_sel    = e->i_cand + NEMO_MAX_M*kv_size*4;
        e->i_hist   = e->i_sel + NEMO_MAX_M*2048*4;
        e->i_hist_bytes = (size_t) e->n_idx*NEMO_MAX_M*(4096 + 4)*4;
        e->ibuf = [e->dev newBufferWithLength:e->i_hist + e->i_hist_bytes options:MTLResourceStorageModeShared];
        memset((char *) e->ibuf.contents + e->i_hist, 0, e->i_hist_bytes);
        [e->res addObject:e->ibuf];
    }

    e->res_c.clear();
    for (id<MTLBuffer> b in e->res) {
        e->res_c.push_back(b);
    }
    e->resolved = true;
    return true;
}

// logs the first few reasons a step goes to the graph
static bool nemo_decline(nemo_engine * e, const char * why) {
    if (e->n_decline++ < 8) {
        LLAMA_LOG_INFO("nemo_engine%s: step left to the graph: %s\n", e->mtp ? " (MTP)" : "", why);
        if (e->prof) {
            fprintf(stderr, "nemo%s: step left to the graph: %s\n", e->mtp ? " (MTP)" : "", why);
        }
    }
    return false;
}

// checks the step and computes its cells, mask and state rows; false: not supported (nothing changed)
static bool nemo_prepare(nemo_engine * e, const llama_ubatch & ub, llama_memory_context_i * mctx) {
    const uint32_t m = ub.n_tokens;
    if (m < 1 || m > NEMO_MAX_M || (ub.token == nullptr && ub.embd == nullptr) || ub.n_seqs != 1) {
        return nemo_decline(e, "not a step of 1 to 4 tokens of one sequence");
    }
    for (uint32_t i = 0; i < m; ++i) {
        if (ub.n_seq_id[i] != 1 || ub.seq_id[i][0] != ub.seq_id[0][0]) {
            return nemo_decline(e, "tokens of several sequences");
        }
    }
    auto * hm = dynamic_cast<const llama_memory_hybrid_idx_context *>(mctx);
    if (hm == nullptr) {
        return nemo_decline(e, "memory context type");
    }
    if (!e->resolved && !nemo_resolve(e, hm)) {
        return nemo_decline(e, "memory layout");
    }
    const auto * attn = hm->get_attn();
    const auto * recr = hm->get_recr();
    const auto * idx  = hm->get_idx();

    if (e->mtp) {
        if (!ub.token || !ub.data || (ub.data->embd_state_row.size() != m && ub.embd_state == nullptr)) {
            return nemo_decline(e, "MTP step without tokens and head input");
        }
    } else if (recr->get_n_rs() != 1 || recr->get_rs_replay()) {
        return nemo_decline(e, "recurrent state layout");
    }

    e->n_kv = attn->get_n_kv();
    if (idx->get_n_kv() != e->n_kv || (size_t) e->n_kv*m > e->maskbuf.length/sizeof(ggml_fp16_t)) {
        return nemo_decline(e, "indexer cache size differs");
    }
    // above top_k cells, attention reads the top_k cells chosen by the indexer
    e->use_idx = e->n_kv > e->top_k;
    if (e->use_idx ? e->top_k != 64*NEMO_ATT_CHUNK : e->n_kv > 64*NEMO_ATT_CHUNK) {
        return nemo_decline(e, "indexer top-k not supported");
    }

    // the cells of the new tokens (same for the indexer cache)
    ggml_tensor ti = {};
    ti.type = GGML_TYPE_I64;
    ti.ne[0] = m; ti.ne[1] = ti.ne[2] = ti.ne[3] = 1;
    ti.nb[0] = 8; ti.nb[1] = ti.nb[2] = ti.nb[3] = 8*m;
    ti.buffer = e->idx_host;
    ti.data = &e->idx_val[0];
    attn->set_input_k_idxs(&ti, &ub);
    ti.data = &e->idx_val[NEMO_MAX_M];
    idx->set_input_k_idxs(&ti, &ub);
    for (uint32_t i = 0; i < m; ++i) {
        if (e->idx_val[NEMO_MAX_M + i] != e->idx_val[i]) {
            return nemo_decline(e, "indexer cell differs");
        }
        e->cells[i] = (uint32_t) e->idx_val[i];
    }
    e->m = m;

    // causal mask over the cells, one row per token
    ggml_tensor tm = {};
    tm.type = GGML_TYPE_F16;
    tm.ne[0] = e->n_kv; tm.ne[1] = m; tm.ne[2] = tm.ne[3] = 1;
    tm.nb[0] = sizeof(ggml_fp16_t);
    tm.nb[1] = tm.nb[0]*e->n_kv;
    tm.nb[2] = tm.nb[3] = tm.nb[1]*m;
    tm.buffer = e->mask_host;
    tm.data = e->maskbuf.contents;
    llm_attn_mask am;
    am.raw  = &tm;
    am.n_kv = e->n_kv;
    attn->set_input_attn_mask(am, &ub, true);

    if (e->mtp) {
        return true;
    }

    // recurrent state rows: read the source (a rollback can point into a snapshot plane), write the cell, and with
    // rollback snapshots keep the states k tokens before the end in plane k (see llama_memory_recurrent)
    const uint32_t size = recr->get_size();
    e->rs_head = recr->get_head();
    e->rs_zero = recr->get_rs_z();
    e->n_snap  = 0;
    if (recr->get_rs_snapshots()) {
        const uint32_t n_rs_seq = e->n_rs_seq;
        e->n_snap = m <= n_rs_seq + 1 ? m - 1 : 0;
    }
    e->snap_size = size;
    // s_copy resets a pending rollback index, call it last: from here the step must be run
    e->rs_src = (uint32_t) recr->s_copy(0);
    return true;
}

namespace {

struct enc_ctx {
    nemo_engine * e;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;

    // LLAMA_NEMO_PROF=2: one encoder per dispatch, with GPU timestamps
    struct rec { const char * label; uint64_t bytes; };
    std::vector<rec> recs;
    const char * label = "";
    uint64_t bytes = 0;

    uint64_t s(size_t off) const { return e->sa + off*sizeof(float); }

    void barrier() {
        if (enc && !(e->exp_mask & 2)) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }

    // commit what is encoded so far, the GPU starts while the rest is encoded; an event orders the command buffers
    uint64_t nsplit = 0;
    void split() {
        if (!enc || e->prof2) {
            return;
        }
        [enc endEncoding];
        [cb encodeSignalEvent:e->ev value:++e->ev_val];
        [cb commit];
        cb = [e->queue commandBufferWithUnretainedReferences];
        [cb encodeWaitForEvent:e->ev value:e->ev_val];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        use(enc);
        nsplit++;
    }

    void use(id<MTLComputeCommandEncoder> en) {
        [en useResources:e->res_c.data() count:e->res_c.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    }

    template<typename T>
    void run(id<MTLComputePipelineState> p, const T & args, uint32_t ntg, uint32_t nthr) {
        if ((e->exp_mask & 1) && p != e->p_mv && p != e->p_moe_out && p != e->p_mv_hc) {
            return;
        }
        id<MTLComputeCommandEncoder> en = enc;
        if (e->prof2) {
            const NSUInteger i = recs.size();
            MTLComputePassDescriptor * pd = [MTLComputePassDescriptor computePassDescriptor];
            pd.sampleBufferAttachments[0].sampleBuffer = e->samples;
            pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2*i;
            pd.sampleBufferAttachments[0].endOfEncoderSampleIndex   = 2*i + 1;
            en = [cb computeCommandEncoderWithDescriptor:pd];
            use(en);
            recs.push_back({ label, bytes });
        }
        [en setComputePipelineState:p];
        [en setBytes:&args length:sizeof(T) atIndex:0];
        [en dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(nthr, 1, 1)];
        if (e->prof2) {
            [en endEncoding];
        }
        bytes = 0;
    }

    // touch the first bytes of up to 4 weight ranges (runs concurrently with the current stage)
    void prefetch(std::initializer_list<std::pair<const layer::w *, double>> ws) {
        if (e->pf_mb <= 0.0) {
            return;
        }
        nemo_prefetch_args a = {};
        for (const auto & [w, frac] : ws) {
            if (a.nr == 4) break;
            const uint64_t total = w->type == NEMO_W_MXFP4 ? 0 : (uint64_t) w->rows*w->nb1;
            const uint64_t n = std::min<uint64_t>(total, (uint64_t)(e->pf_mb*frac*1e6));
            if (n < 16) continue;
            a.p[a.nr] = w->a;
            a.n4[a.nr] = (uint32_t)(n/16);
            a.nr++;
        }
        if (a.nr == 0) return;
        a.sink = s(S_LOGITS);
        const char * l = label;
        label = "prefetch";
        run(e->p_prefetch, a, 64, 256);
        label = l;
    }

    // multi-matvec
    // m: tokens of a Q8_0 / F32 segment (strides xm, ym, pm); an expert segment covers one token
    struct seg { const layer::w * w; uint64_t x, y; int act; uint64_t ids; uint32_t x_stride; uint32_t nexp; uint64_t part; uint32_t npart;
                 uint64_t ew = 0; uint64_t pout = 0; uint32_t m = 1; uint32_t xm = 0; uint32_t ym = 0; uint32_t pm = NEMO_TS_P;
                 uint64_t rowmap = 0; uint32_t nrows = 0; };

    // normalized inputs, given as v*norm with the sums of v^2 of their producer
    struct vec { size_t x; size_t part; uint32_t npart; };
    vec A = { S_XA, S_PA, 0 }, R = { S_XR, S_PR, 0 }, F = { S_XF, S_PF, 0 }, O = { S_XO, S_PO, 0 };

    // a segment of the m tokens of the step reading a normalized input, output stride ym
    seg in(const layer::w * w, const vec & v, uint64_t y, uint32_t ym, int act = 0) const {
        seg r = { w, s(v.x), y, act, 0, 0, 0, s(v.part), v.npart };
        r.m  = e->m;
        r.xm = NEMO_TS_X;
        r.ym = ym;
        return r;
    }

    // hyper-connection write with the reads (norm, which input) of the next sublayer
    nemo_hcw hcw(const float * mix, const float * wr, uint64_t dbg, std::initializer_list<std::tuple<const float *, uint64_t, vec *>> reads) {
        nemo_hcw h = {};
        h.streams = s(S_STREAMS);
        h.dbg = dbg;
        h.m = e->m;
        memcpy(h.mix, mix, sizeof(h.mix));
        memcpy(h.wr, wr, sizeof(h.wr));
        for (const auto & r : reads) {
            const uint32_t i = h.nread++;
            memcpy(h.rd + 3*i, std::get<0>(r), 3*sizeof(float));
            h.norm[i] = std::get<1>(r);
            h.xv[i]   = s(std::get<2>(r)->x);
            h.part[i] = s(std::get<2>(r)->part);
            pending[i] = std::get<2>(r);
        }
        npending = h.nread;
        return h;
    }
    vec * pending[2] = {};
    uint32_t npending = 0;

    // after the producer: its threadgroup count is the number of sums
    void produced(uint32_t ntg) {
        for (uint32_t i = 0; i < npending; ++i) {
            pending[i]->npart = ntg;
        }
        npending = 0;
    }

    void mv_hc(const layer::w * w, uint64_t x, uint32_t xm, const nemo_hcw & h) {
        nemo_mvhc_args a = {};
        a.w = w->a;
        a.x = x;
        a.xm = xm;
        a.row_bytes = w->nb1;
        a.ncols = w->cols;
        a.h = h;
        bytes += (uint64_t) w->rows*w->nb1;
        run(e->p_mv_hc, a, w->rows/4, 128);
        produced(w->rows/4);
    }

    void mv(std::initializer_list<seg> segs) {
        mv_v(std::vector<seg>(segs));
    }

    void mv_out(const seg & sg) {
        mv_v({ sg });
    }

    void mv_v(const std::vector<seg> & segs) {
        nemo_mv_args a = {};
        uint32_t tg = 0;
        for (const seg & sg : segs) {
            GGML_ASSERT(a.nseg < NEMO_MAX_SEG);
            nemo_mv_seg & s = a.seg[a.nseg++];
            s.w = sg.w->a;
            s.x = sg.x;
            s.y = sg.y;
            s.ids = sg.ids;
            s.row_bytes = sg.w->nb1;
            s.expert_bytes = sg.w->nb2;
            s.nrows = sg.nrows ? sg.nrows : sg.w->rows;
            s.rowmap = sg.rowmap;
            s.ncols = sg.w->cols;
            s.type = sg.w->type;
            s.act = sg.act;
            s.x_stride = sg.x_stride;
            s.nexp = sg.nexp;
            s.part = sg.part;
            s.npart = sg.npart;
            s.ew = sg.ew;
            s.pout = sg.pout;
            s.m = sg.m;
            s.xm = sg.xm;
            s.ym = sg.ym;
            s.pm = sg.pm;
            if (sg.ew) {
                s.type = NEMO_W_MXFP4_SUM;
            }
            s.eps = e->eps_rms;
            const bool dense = s.type == NEMO_W_Q8_0 || s.type == NEMO_W_F32 || s.type == NEMO_W_Q6_K;
            GGML_ASSERT(!s.part || dense);
            GGML_ASSERT(s.m == 1 || dense);
            GGML_ASSERT(s.type != NEMO_W_Q6_K || s.nrows % 8 == 0);
            s.tg0 = tg;
            s.ntg = s.type == NEMO_W_MXFP4 ? s.nexp*s.nrows/8 : s.type == NEMO_W_MXFP4_SUM ? s.nrows : s.type == NEMO_W_Q6_K ? s.nrows/8 : s.nrows/2;
            tg += s.ntg;
            bytes += (uint64_t)(dense ? 1 : s.nexp)*s.nrows*s.row_bytes;
        }
        run(e->p_mv, a, tg, 128);
    }

    template<typename T>
    void run2(id<MTLComputePipelineState> p, const T & args, uint32_t ngx, uint32_t ngy, uint32_t nthr) {
        id<MTLComputeCommandEncoder> en = enc;
        if (e->prof2) {
            const NSUInteger i = recs.size();
            MTLComputePassDescriptor * pd = [MTLComputePassDescriptor computePassDescriptor];
            pd.sampleBufferAttachments[0].sampleBuffer = e->samples;
            pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2*i;
            pd.sampleBufferAttachments[0].endOfEncoderSampleIndex   = 2*i + 1;
            en = [cb computeCommandEncoderWithDescriptor:pd];
            use(en);
            recs.push_back({ label, bytes });
        }
        [en setComputePipelineState:p];
        [en setBytes:&args length:sizeof(T) atIndex:0];
        [en dispatchThreadgroups:MTLSizeMake(ngx, ngy, 1) threadsPerThreadgroup:MTLSizeMake(nthr, 1, 1)];
        if (e->prof2) {
            [en endEncoding];
        }
        bytes = 0;
    }
};

} // namespace

// hyper-connection write that ends layer il, with the reads of the next layer (or of the output head)
static nemo_hcw nemo_hcw_next(nemo_engine * e, enc_ctx & c, int il, const float * mix, const float * wr) {
    const uint64_t dbg = e->check ? e->dbgbuf.gpuAddress + (uint64_t) il*NEMO_MAX_M*NEMO_TS_STREAMS*sizeof(float) : 0;
    if (il + 1 < e->n_layer) {
        const layer & N = e->layers[il + 1];
        if (N.ffn == 2) {
            return c.hcw(mix, wr, dbg, { { N.hc_attn_read, N.attn_norm, &c.A }, { N.hc_moe_read, N.pre_exp_norm, &c.R } });
        }
        return c.hcw(mix, wr, dbg, { { N.hc_attn_read, N.attn_norm, &c.A } });
    }
    return c.hcw(mix, wr, dbg, { { e->hc_head_read, e->output_norm, &c.O } });
}

// K/V store, indexer selection, attention and combine of an attention layer for the m tokens of the step
static void nemo_attention(nemo_engine * e, enc_ctx & c, const layer & L) {
    const uint32_t m = e->m;
    const uint64_t p = c.s(S_PROJ);
    const uint32_t nchunk = (e->n_kv + NEMO_ATT_CHUNK - 1)/NEMO_ATT_CHUNK;
    const uint64_t ib = e->ibuf.gpuAddress;
    const uint32_t h_m = 4096 + 4;
    const uint64_t hist = ib + e->i_hist + (uint64_t) L.idx_slot*NEMO_MAX_M*h_m*4;
    const uint64_t cnt  = hist + 4096*4;
    const bool single = m == 1;
    if (!single) {
        // the K/V of every new token before any attention reads them
        nemo_kvw_args kw = {};
        kw.proj = p;
        kw.ik_w = L.idx_k_norm;
        kw.ik_b = L.idx_k_norm_b;
        kw.kc   = L.k_a;
        kw.vc   = L.v_a;
        kw.ic   = L.ik_a;
        for (uint32_t t = 0; t < m; ++t) {
            kw.cell[t] = e->cells[t];
        }
        kw.ln_eps = e->eps_norm;
        c.label = "kvw";
        c.run2(e->p_kvw, kw, m, 1, 256);
        c.barrier();
    }
    if (e->use_idx) {
        nemo_idx_args ix = {};
        ix.q      = p + 4*4744;
        ix.wh     = p + 4*4736;
        ix.keys   = L.ik_a;
        ix.mask   = e->maskbuf.gpuAddress;
        ix.scores = ib + e->i_scores;
        ix.hist   = hist;
        ix.k      = p + 4*4096;
        ix.v      = p + 4*4352;
        ix.ik     = p + 4*4608;
        ix.ik_w   = L.idx_k_norm;
        ix.ik_b   = L.idx_k_norm_b;
        ix.kc     = L.k_a;
        ix.vc     = L.v_a;
        ix.n_kv   = e->n_kv;
        ix.cell   = single ? e->cells[0] : 0xFFFFFFFFu;
        ix.wscale = 1.0f/sqrtf((float) (4*NEMO_IDX_D));
        ix.ln_eps = e->eps_norm;
        ix.s_m    = (uint32_t) e->i_kv;
        ix.h_m    = h_m;
        c.label = "idx_score";
        c.run2(e->p_idx_score, ix, (e->n_kv + 255)/256, m, 256);
        c.barrier();

        nemo_topk_args tk = {};
        tk.scores = ib + e->i_scores;
        tk.hist   = hist;
        tk.sel    = ib + e->i_sel;
        tk.cand   = ib + e->i_cand;
        tk.cnt    = cnt;
        tk.n_kv   = e->n_kv;
        tk.k      = e->top_k;
        tk.s_m    = (uint32_t) e->i_kv;
        tk.h_m    = h_m;
        c.label = "topk_collect";
        c.run2(e->p_topk_collect, tk, (e->n_kv + 1023)/1024, m, 256);
        c.barrier();
        c.label = "topk_refine";
        c.run2(e->p_topk_refine, tk, m, 1, 1024);
        c.barrier();
    }

    nemo_attn_args at = {};
    if (e->use_idx) {
        at.sel    = ib + e->i_sel;
        at.nsel   = cnt + 2*4;
        at.sel_m  = e->top_k;
        at.nsel_m = h_m;
    }
    at.q      = p;
    at.k      = p + 4*4096;
    at.v      = p + 4*4352;
    at.ik     = p + 4*4608;
    at.ik_w   = L.idx_k_norm;
    at.ik_b   = L.idx_k_norm_b;
    at.kc     = L.k_a;
    at.vc     = L.v_a;
    at.ic     = L.ik_a + (uint64_t) e->cells[0]*L.t_ik->nb[1];
    at.mask   = e->maskbuf.gpuAddress;
    at.part   = c.s(S_PART);
    at.n_kv   = e->n_kv;
    at.cell   = (single && !e->use_idx) ? e->cells[0] : 0xFFFFFFFFu;
    at.scale  = 1.0f/sqrtf((float) NEMO_ATT_D);
    at.ln_eps = e->eps_norm;
    c.label = "attn";
    c.run2(e->p_attn, at, e->use_idx ? 64 : nchunk, m, 256);
    c.barrier();

    nemo_attn_comb_args ac = {};
    ac.part   = c.s(S_PART);
    ac.out    = c.s(S_ATTO);
    ac.nchunk = e->use_idx ? 64 : nchunk;
    c.label = "attn_comb";
    c.run2(e->p_attn_comb, ac, NEMO_ATT_H, m, 256);
}

static void nemo_encode(nemo_engine * e, enc_ctx & c) {
    if (c.enc) {
        c.use(c.enc);
    }
    const uint32_t m = e->m;

    // embeddings into the 3 streams, reads of layer 0
    {
        const layer & N = e->layers[0];
        nemo_hc_args a = {};
        a.streams = c.s(S_STREAMS);
        a.embd = c.s(S_EMBD);
        a.nread = N.ffn == 2 ? 2 : 1;
        memcpy(a.rd, N.hc_attn_read, 3*sizeof(float));
        a.norm[0] = N.attn_norm;
        a.out[0]  = c.s(S_XA);
        a.part[0] = c.s(S_PA);
        if (N.ffn == 2) {
            memcpy(a.rd + 3, N.hc_moe_read, 3*sizeof(float));
            a.norm[1] = N.pre_exp_norm;
            a.out[1]  = c.s(S_XR);
            a.part[1] = c.s(S_PR);
        }
        c.label = "hc";
        c.run2(e->p_hc, a, m, 1, 1024);
        c.A.npart = c.R.npart = 1;
        c.barrier();
    }

    const uint32_t nchunk = (e->n_kv + NEMO_ATT_CHUNK - 1)/NEMO_ATT_CHUNK;

    for (int il = 0; il < e->n_layer; ++il) {
        const layer & L = e->layers[il];
        const bool moe = L.ffn == 2;
        const uint64_t p = c.s(S_PROJ);
        if (il == 3 || il == 12 || il == 24) {
            c.split();
        }

        // S1: input projections (+ router logits and latent from the routed input)
        if (L.recr) {
            c.label = moe ? "mv gdp_in+router" : "mv gdp_in";
            const uint32_t P = NEMO_TS_PROJ;
            if (moe) {
                c.mv({ c.in(&L.wq, c.A, p, P), c.in(&L.wk, c.A, p + 4*NEMO_GDP_OFF_K, P), c.in(&L.wv, c.A, p + 4*NEMO_GDP_OFF_V, P),
                       c.in(&L.wg, c.A, p + 4*NEMO_GDP_OFF_G, P), c.in(&L.alpha, c.A, p + 4*NEMO_GDP_OFF_A, P), c.in(&L.beta, c.A, p + 4*NEMO_GDP_OFF_B, P),
                       c.in(&L.gate_inp, c.R, c.s(S_LOGR), NEMO_TS_LOGR), c.in(&L.lat_down, c.R, c.s(S_LAT), NEMO_TS_LAT) });
            } else {
                c.mv({ c.in(&L.wq, c.A, p, P), c.in(&L.wk, c.A, p + 4*NEMO_GDP_OFF_K, P), c.in(&L.wv, c.A, p + 4*NEMO_GDP_OFF_V, P),
                       c.in(&L.wg, c.A, p + 4*NEMO_GDP_OFF_G, P), c.in(&L.alpha, c.A, p + 4*NEMO_GDP_OFF_A, P), c.in(&L.beta, c.A, p + 4*NEMO_GDP_OFF_B, P) });
            }
        } else {
            c.label = "mv qkv+router";
            const uint32_t P = NEMO_TS_PROJ;
            if (moe && e->use_idx) {
                c.mv({ c.in(&L.wq, c.A, p, P), c.in(&L.wk, c.A, p + 4*4096, P), c.in(&L.wv, c.A, p + 4*4352, P), c.in(&L.idx_k, c.A, p + 4*4608, P),
                       c.in(&L.idx_proj, c.A, p + 4*4736, P), c.in(&L.gate_inp, c.R, c.s(S_LOGR), NEMO_TS_LOGR), c.in(&L.lat_down, c.R, c.s(S_LAT), NEMO_TS_LAT) });
            } else if (moe) {
                c.mv({ c.in(&L.wq, c.A, p, P), c.in(&L.wk, c.A, p + 4*4096, P), c.in(&L.wv, c.A, p + 4*4352, P), c.in(&L.idx_k, c.A, p + 4*4608, P),
                       c.in(&L.gate_inp, c.R, c.s(S_LOGR), NEMO_TS_LOGR), c.in(&L.lat_down, c.R, c.s(S_LAT), NEMO_TS_LAT) });
            } else if (e->use_idx) {
                c.mv({ c.in(&L.wq, c.A, p, P), c.in(&L.wk, c.A, p + 4*4096, P), c.in(&L.wv, c.A, p + 4*4352, P), c.in(&L.idx_k, c.A, p + 4*4608, P),
                       c.in(&L.idx_proj, c.A, p + 4*4736, P) });
            } else {
                c.mv({ c.in(&L.wq, c.A, p, P), c.in(&L.wk, c.A, p + 4*4096, P), c.in(&L.wv, c.A, p + 4*4352, P), c.in(&L.idx_k, c.A, p + 4*4608, P) });
            }
            if (e->use_idx) {
                // indexer query: projection of the LayerNorm of the attention input
                nemo_mvln_args ln = {};
                ln.w      = L.idx_q.a;
                ln.x      = c.s(c.A.x);
                ln.part   = c.s(c.A.part);
                ln.npart  = c.A.npart;
                ln.ln_w   = L.idx_q_norm;
                ln.ln_b   = L.idx_q_norm_b;
                ln.y      = p + 4*4744;
                ln.row_bytes = L.idx_q.nb1;
                ln.ncols  = L.idx_q.cols;
                ln.eps    = e->eps_rms;
                ln.ln_eps = e->eps_norm;
                c.label = "mv idx_q";
                c.bytes = (uint64_t) L.idx_q.rows*L.idx_q.nb1;
                c.run2(e->p_mv_ln, ln, L.idx_q.rows/2, m, 128);
            }
        }
        c.barrier();

        // S2: GDP, or K/V store and attention; MoE routing alongside
        if (L.recr) {
            const uint64_t rrow = L.t_r->nb[1], srow = L.t_s->nb[1];
            nemo_gdp_args g = {};
            g.proj     = p;
            g.conv_src = L.r_a + (uint64_t) e->rs_src*rrow;
            g.ssm_src  = L.s_a + (uint64_t) e->rs_src*srow;
            g.conv_dst = L.r_a + (uint64_t) e->rs_head*rrow;
            g.ssm_dst  = L.s_a + (uint64_t) e->rs_head*srow;
            for (uint32_t k = 1; k <= e->n_snap; ++k) {
                g.conv_snap[k] = L.r_a + ((uint64_t) k*e->snap_size + e->rs_head)*rrow;
                g.ssm_snap[k]  = L.s_a + ((uint64_t) k*e->snap_size + e->rs_head)*srow;
            }
            g.conv_w  = L.conv;
            g.a       = L.ssm_a;
            g.dt_b    = L.dt_b;
            g.norm    = L.ssm_norm;
            g.y       = c.s(S_Y);
            g.eps     = e->eps_rms;
            g.decay_min = e->decay_min;
            g.m       = m;
            c.label = "gdp";
            c.run(e->p_gdp, g, NEMO_GDP_H, 256);
        } else {
            nemo_attention(e, c, L);
        }
        if (e->pf_where & 1) {
            c.prefetch({ { &L.wo, 1.0 }, { moe ? &L.up_sh : &L.wo, moe ? 1.0 : 0.0 } });
        }
        if (moe) {
            nemo_route_args r = {};
            r.logits   = c.s(S_LOGR);
            r.bias     = L.exp_b;
            r.ids      = c.s(S_IDS);
            r.w        = c.s(S_W);
            r.n_expert = e->n_expert;
            r.n_used   = e->n_used;
            r.scale    = e->w_scale;
            r.norm_eps = e->w_norm_eps;
            c.label = "route";
            c.run2(e->p_route, r, m, 1, 512);
        }
        c.barrier();

        // S3: output projection with the hyper-connection write; the routed experts do not depend on it
        c.label = L.recr ? "mv gdp_out" : "mv attn_out";
        const uint64_t xo = c.s(L.recr ? S_Y : S_ATTO);
        if (L.ffn == 0) {
            c.mv_hc(&L.wo, xo, NEMO_TS_Y, nemo_hcw_next(e, c, il, L.hc_attn_mix, L.hc_attn_write));
            c.barrier();
            continue;
        }
        c.mv_hc(&L.wo, xo, NEMO_TS_Y, c.hcw(L.hc_attn_mix, L.hc_attn_write, 0, { { L.hc_ffn_read, L.ffn_norm, &c.F } }));
        if (moe) {
            c.label = "mv exp_up";
            if (m == 1) {
                c.mv({ { &L.up_exps, c.s(S_LAT), c.s(S_HEXP), NEMO_ACT_RELU2, c.s(S_IDS), 0, e->n_used } });
            } else {
                // one segment per token (its own experts)
                std::vector<enc_ctx::seg> sv;
                for (uint32_t t = 0; t < m; ++t) {
                    sv.push_back({ &L.up_exps, c.s(S_LAT + t*NEMO_TS_LAT), c.s(S_HEXP + t*NEMO_TS_HEXP), NEMO_ACT_RELU2,
                                   c.s(S_IDS + t*NEMO_TS_ROUTE), 0, e->n_used });
                }
                c.mv_v(sv);
            }
        }
        c.barrier();

        if (L.ffn == 1) {
            c.label = "mv ffn_up";
            c.mv({ c.in(&L.up, c.F, c.s(S_HSH), NEMO_TS_HSH, NEMO_ACT_RELU2) });
            c.barrier();
            c.label = "mv ffn_down";
            c.mv_hc(&L.down, c.s(S_HSH), NEMO_TS_HSH, nemo_hcw_next(e, c, il, L.hc_ffn_mix, L.hc_ffn_write));
            c.barrier();
            continue;
        }

        // S4: shared expert up and routed experts down (weighted sum per token)
        {
            c.label = "mv sh_up+exp_down";
            std::vector<enc_ctx::seg> sv;
            sv.push_back(c.in(&L.up_sh, c.F, c.s(S_HSH), NEMO_TS_HSH, NEMO_ACT_RELU2));
            for (uint32_t t = 0; t < m; ++t) {
                enc_ctx::seg sg = { &L.down_exps, c.s(S_HEXP + t*NEMO_TS_HEXP), c.s(S_OEXP + t*NEMO_TS_LAT), 0, c.s(S_IDS + t*NEMO_TS_ROUTE),
                                    L.up_exps.rows, e->n_used, 0, 0 };
                sg.ew   = c.s(S_W + t*NEMO_TS_ROUTE);
                sg.pout = c.s(S_PL + t*NEMO_TS_P);
                sv.push_back(sg);
            }
            c.mv_v(sv);
        }
        c.barrier();

        // S5: shared down + latent up, with the hyper-connection write
        nemo_moe_out_args mo = {};
        mo.lat    = c.s(S_OEXP);
        mo.lpart  = c.s(S_PL);
        mo.nlpart = L.down_exps.rows;
        mo.norm   = L.routed_norm;
        mo.w_lat  = L.lat_up.a;
        mo.w_sh   = L.down_sh.a;
        mo.h_sh   = c.s(S_HSH);
        mo.lat_row_bytes = L.lat_up.nb1;
        mo.sh_row_bytes  = L.down_sh.nb1;
        mo.n_sh   = L.down_sh.cols;
        mo.eps    = e->eps_rms;
        mo.hc     = 1;
        mo.h      = nemo_hcw_next(e, c, il, L.hc_ffn_mix, L.hc_ffn_write);
        c.label = "moe_out";
        c.bytes = (uint64_t) L.lat_up.rows*L.lat_up.nb1 + (uint64_t) L.down_sh.rows*L.down_sh.nb1;
        c.run(e->p_moe_out, mo, NEMO_N_EMBD/4, 128);
        c.produced(NEMO_N_EMBD/4);
        c.barrier();
    }

    // logits: the total of the head read first (and the normalized head input for the MTP draft)
    nemo_sum_args sa = {};
    sa.p   = c.s(c.O.part);
    sa.out = c.s(S_FIN);
    sa.x   = c.s(S_XO);
    sa.h   = e->want_h ? c.s(S_H) : 0;
    for (uint32_t t = 0; t < NEMO_MAX_M; ++t) {
        sa.hrow[t] = e->h_rows[t];
    }
    sa.n   = c.O.npart;
    sa.eps = e->eps_rms;
    c.label = "sum";
    c.run2(e->p_sum, sa, m, 1, 256);
    c.barrier();
    c.label = "mv output";
    enc_ctx::seg so = { &e->output, c.s(S_XO), c.s(S_LOGITS), 0, 0, 0, 0, c.s(S_FIN), 1 };
    so.m  = m;
    so.xm = NEMO_TS_X;
    so.ym = e->n_vocab;
    so.pm = 1;
    c.mv_out(so);
}

// MTP block for m tokens: e = embedding, h = target head input (state rows), x = eh_proj([norm(e), norm(h)]),
// r = x + attn(norm(x)), out = r + moe(norm(r), norm(x)), h_out = norm(out), logits
static void nemo_encode_mtp(nemo_engine * e, enc_ctx & c) {
    c.use(c.enc);
    const uint32_t m = e->m;
    const layer & L = e->layers[0];
    const uint64_t p = c.s(S_PROJ);
    const size_t X = S_STREAMS; // x, stride NEMO_TS_STREAMS
    c.A.npart = c.R.npart = c.F.npart = 0;
    const enc_ctx::vec A0 = { S_XA, 0, 0 }, R0 = { S_XR, 0, 0 }, F0 = { S_XF, 0, 0 };
    auto in0 = [&](const layer::w * w, const enc_ctx::vec & v, uint64_t y, uint32_t ym, int act = 0) {
        enc_ctx::seg r = c.in(w, v, y, ym, act);
        r.part = 0;
        return r;
    };

    nemo_vec_args va = {};
    va.mode = 0; va.x = c.s(S_EMBD); va.xm = NEMO_TS_X; va.w1 = e->enorm; va.w2 = e->hnorm;
    va.o1 = c.s(S_HSH); va.om = NEMO_TS_HSH; va.eps = e->eps_rms;
    for (uint32_t t = 0; t < m; ++t) {
        va.hrow[t] = e->h_src[t];
    }
    c.label = "mtp vec";
    c.run2(e->p_vec, va, m, 1, 1024);
    c.barrier();

    enc_ctx::seg se = { &e->eh_proj, c.s(S_HSH), c.s(X), 0, 0, 0, 0, 0, 0 };
    se.m = m; se.xm = NEMO_TS_HSH; se.ym = NEMO_TS_STREAMS;
    c.label = "mv eh_proj";
    c.mv_out(se);
    c.barrier();

    va = {};
    va.mode = 1; va.x = c.s(X); va.xm = NEMO_TS_STREAMS; va.w1 = L.attn_norm; va.o1 = c.s(S_XA); va.om = NEMO_TS_X; va.eps = e->eps_rms;
    c.run2(e->p_vec, va, m, 1, 1024);
    c.barrier();

    const uint32_t P = NEMO_TS_PROJ;

    // no output: only the K/V and indexer keys of the tokens are needed (the draft catches up with accepted tokens)
    if (e->n_out_req == 0 && !e->want_h) {
        c.label = "mv kv";
        c.mv({ in0(&L.wk, A0, p + 4*4096, P), in0(&L.wv, A0, p + 4*4352, P), in0(&L.idx_k, A0, p + 4*4608, P) });
        c.barrier();
        nemo_kvw_args kw = {};
        kw.proj = p; kw.ik_w = L.idx_k_norm; kw.ik_b = L.idx_k_norm_b; kw.kc = L.k_a; kw.vc = L.v_a; kw.ic = L.ik_a;
        for (uint32_t t = 0; t < m; ++t) {
            kw.cell[t] = e->cells[t];
        }
        kw.ln_eps = e->eps_norm;
        c.label = "kvw";
        c.run2(e->p_kvw, kw, m, 1, 256);
        return;
    }

    // attention (S1, then K/V store, indexer, attention, combine), output projection
    c.label = "mv qkv+router";
    if (e->use_idx) {
        c.mv({ in0(&L.wq, A0, p, P), in0(&L.wk, A0, p + 4*4096, P), in0(&L.wv, A0, p + 4*4352, P), in0(&L.idx_k, A0, p + 4*4608, P),
               in0(&L.idx_proj, A0, p + 4*4736, P) });
        nemo_mvln_args ln = {};
        ln.w = L.idx_q.a; ln.x = c.s(S_XA); ln.part = 0; ln.npart = 0; ln.ln_w = L.idx_q_norm; ln.ln_b = L.idx_q_norm_b;
        ln.y = p + 4*4744; ln.row_bytes = L.idx_q.nb1; ln.ncols = L.idx_q.cols; ln.eps = e->eps_rms; ln.ln_eps = e->eps_norm;
        c.label = "mv idx_q";
        c.run2(e->p_mv_ln, ln, L.idx_q.rows/2, m, 128);
    } else {
        c.mv({ in0(&L.wq, A0, p, P), in0(&L.wk, A0, p + 4*4096, P), in0(&L.wv, A0, p + 4*4352, P), in0(&L.idx_k, A0, p + 4*4608, P) });
    }
    c.barrier();
    nemo_attention(e, c, L);
    c.barrier();
    enc_ctx::seg so = { &L.wo, c.s(S_ATTO), c.s(S_EMBD), 0, 0, 0, 0, 0, 0 };
    so.m = m; so.xm = NEMO_TS_Y; so.ym = NEMO_TS_X;
    c.label = "mv attn_out";
    c.mv_out(so);
    c.barrier();

    // r = x + attn (into S_XO), norm(r) for the shared expert, norm(x) for the router
    va = {};
    va.mode = 2; va.x = c.s(X); va.xm = NEMO_TS_STREAMS; va.y = c.s(S_EMBD); va.ym = NEMO_TS_X;
    va.w1 = L.ffn_norm; va.w2 = L.pre_exp_norm; va.o1 = c.s(S_XF); va.o2 = c.s(S_XO); va.o3 = c.s(S_XR); va.om = NEMO_TS_X;
    va.eps = e->eps_rms;
    c.run2(e->p_vec, va, m, 1, 1024);
    c.barrier();

    // MoE
    c.label = "mv router";
    c.mv({ in0(&L.gate_inp, R0, c.s(S_LOGR), NEMO_TS_LOGR), in0(&L.lat_down, R0, c.s(S_LAT), NEMO_TS_LAT) });
    c.barrier();
    nemo_route_args r = {};
    r.logits = c.s(S_LOGR); r.bias = L.exp_b; r.ids = c.s(S_IDS); r.w = c.s(S_W);
    r.n_expert = e->n_expert; r.n_used = e->n_used; r.scale = e->w_scale; r.norm_eps = e->w_norm_eps;
    c.label = "route";
    c.run2(e->p_route, r, m, 1, 512);
    c.barrier();
    {
        std::vector<enc_ctx::seg> sv;
        for (uint32_t t = 0; t < m; ++t) {
            sv.push_back({ &L.up_exps, c.s(S_LAT + t*NEMO_TS_LAT), c.s(S_HEXP + t*NEMO_TS_HEXP), NEMO_ACT_RELU2, c.s(S_IDS + t*NEMO_TS_ROUTE), 0, e->n_used });
        }
        c.label = "mv exp_up";
        c.mv_v(sv);
    }
    c.barrier();
    {
        std::vector<enc_ctx::seg> sv;
        sv.push_back(in0(&L.up_sh, F0, c.s(S_HSH), NEMO_TS_HSH, NEMO_ACT_RELU2));
        for (uint32_t t = 0; t < m; ++t) {
            enc_ctx::seg sg = { &L.down_exps, c.s(S_HEXP + t*NEMO_TS_HEXP), c.s(S_OEXP + t*NEMO_TS_LAT), 0, c.s(S_IDS + t*NEMO_TS_ROUTE),
                                L.up_exps.rows, e->n_used, 0, 0 };
            sg.ew = c.s(S_W + t*NEMO_TS_ROUTE);
            sg.pout = c.s(S_PL + t*NEMO_TS_P);
            sv.push_back(sg);
        }
        c.label = "mv sh_up+exp_down";
        c.mv_v(sv);
    }
    c.barrier();
    nemo_moe_out_args mo = {};
    mo.lat = c.s(S_OEXP); mo.lpart = c.s(S_PL); mo.nlpart = L.down_exps.rows; mo.norm = L.routed_norm;
    mo.w_lat = L.lat_up.a; mo.w_sh = L.down_sh.a; mo.h_sh = c.s(S_HSH); mo.y = c.s(S_XR);
    mo.lat_row_bytes = L.lat_up.nb1; mo.sh_row_bytes = L.down_sh.nb1; mo.n_sh = L.down_sh.cols; mo.eps = e->eps_rms;
    mo.hc = 0;
    mo.h.m = m;
    c.label = "moe_out";
    c.run(e->p_moe_out, mo, NEMO_N_EMBD/4, 128);
    c.barrier();

    // head: norm(r + moe) is the draft h; logits
    va = {};
    va.mode = 3; va.x = c.s(S_XO); va.xm = NEMO_TS_X; va.y = c.s(S_XR); va.ym = NEMO_TS_X; va.w1 = e->head_norm;
    va.o1 = c.s(S_H); va.om = NEMO_TS_X; va.eps = e->eps_rms;
    c.run2(e->p_vec, va, m, 1, 1024);
    c.barrier();
    enc_ctx::seg sl = { &e->output, c.s(S_H), c.s(S_LOGITS), 0, 0, 0, 0, 0, 0 };
    sl.m = m; sl.xm = NEMO_TS_X; sl.ym = e->n_vocab;
    if (e->dv_n) {
        // even row count: an odd list repeats its last row
        uint32_t * rows = (uint32_t *) e->dv_buf.contents;
        if (e->dv_n & 1) {
            rows[e->dv_n] = rows[e->dv_n - 1];
        }
        sl.rowmap = e->dv_buf.gpuAddress;
        sl.nrows  = (e->dv_n + 1) & ~1u;
    }
    c.label = "mv output";
    c.mv_out(sl);
}

static void nemo_prof_collect(nemo_engine * e, const enc_ctx & c) {
    const NSUInteger n = 2*c.recs.size();
    NSData * d = [e->samples resolveCounterRange:NSMakeRange(0, n)];
    if (d == nil) {
        return;
    }
    const MTLCounterResultTimestamp * ts = (const MTLCounterResultTimestamp *) d.bytes;
    for (size_t i = 0; i < c.recs.size(); ++i) {
        const double ms = (double)(ts[2*i + 1].timestamp - ts[2*i].timestamp)*1e-6;
        auto it = e->prof_tab.begin();
        for (; it != e->prof_tab.end() && it->first != c.recs[i].label; ++it) {}
        if (it == e->prof_tab.end()) {
            e->prof_tab.push_back({ c.recs[i].label, {} });
            it = e->prof_tab.end() - 1;
        }
        it->second.ms += ms;
        it->second.bytes += c.recs[i].bytes;
        it->second.n++;
        e->prof_tot += ms;
    }
}

bool nemo_engine_decode(nemo_engine * e, const llama_ubatch & ub, llama_memory_context_i * mctx, float * logits, float * h_nextn,
        const ggml_tensor * h_dev, const int32_t * h_dev_rows, const ggml_tensor * h_in) {
    const int64_t tp = ggml_time_us();
    if (!nemo_prepare(e, ub, mctx)) {
        return false;
    }
    const int64_t t0 = ggml_time_us();
    e->t_prep += (t0 - tp)*1e-3;
    const uint32_t m = e->m;

    // embeddings (Q8_0 rows in host memory, or given)
    for (uint32_t t = 0; t < m; ++t) {
        float * dst = e->sh + S_EMBD + t*NEMO_TS_X;
        if (ub.token) {
            const auto * tt = ggml_get_type_traits(GGML_TYPE_Q8_0);
            tt->to_float((const char *) e->tok_embd->data + (size_t) ub.token[t]*e->tok_embd->nb[1], dst, NEMO_N_EMBD);
        } else {
            memcpy(dst, ub.embd + (size_t) t*NEMO_N_EMBD, NEMO_N_EMBD*sizeof(float));
        }
    }

    // a new sequence starts from cleared states (the GPU is idle here)
    if (e->rs_zero >= 0) {
        for (const auto & L : e->layers) {
            if (L.recr) {
                memset((char *) L.t_r->data + (size_t) e->rs_zero*L.t_r->nb[1], 0, L.t_r->nb[1]);
                memset((char *) L.t_s->data + (size_t) e->rs_zero*L.t_s->nb[1], 0, L.t_s->nb[1]);
            }
        }
    }

    if (e->use_idx) {
        memset((char *) e->ibuf.contents + e->i_hist, 0, e->i_hist_bytes);
    }
    // a reduced draft head leaves the other logits at -inf
    if (e->mtp && e->dv_n) {
        for (uint32_t t = 0; t < m; ++t) {
            if (ub.output == nullptr || ub.output[t]) {
                std::fill(e->sh + S_LOGITS + (size_t) t*e->n_vocab, e->sh + S_LOGITS + (size_t) (t + 1)*e->n_vocab, -INFINITY);
            }
        }
    }
    e->want_h = h_nextn != nullptr || h_dev != nullptr;
    e->n_out_req = 0;
    for (uint32_t t = 0; t < m; ++t) {
        e->n_out_req += ub.output == nullptr || ub.output[t] ? 1 : 0;
    }
    if (e->mtp) {
        if (ub.data->embd_state_row.size() == m) {
            // the rows of the target h_nextn device buffer named by the batch
            const uint64_t a = h_in ? nemo_addr(e, h_in) : 0;
            if (a == 0) {
                GGML_ABORT("MTP step without the target h_nextn device buffer");
            }
            for (uint32_t t = 0; t < m; ++t) {
                e->h_src[t] = a + (uint64_t) ub.data->embd_state_row[t]*h_in->nb[1];
            }
        } else {
            // rows given by the host
            for (uint32_t t = 0; t < m; ++t) {
                memcpy(e->sh + S_HIN + t*NEMO_TS_X, ub.embd_state + (size_t) t*NEMO_N_EMBD, NEMO_N_EMBD*sizeof(float));
                e->h_src[t] = e->sa + (S_HIN + t*NEMO_TS_X)*sizeof(float);
            }
        }
    }
    for (uint32_t t = 0; t < NEMO_MAX_M; ++t) {
        e->h_rows[t] = 0;
    }
    if (h_dev) {
        const uint64_t a = nemo_addr(e, h_dev);
        if (a == 0) {
            GGML_ABORT("h_nextn device buffer is not a Metal buffer");
        }
        for (uint32_t t = 0; t < m; ++t) {
            e->h_rows[t] = a + (uint64_t) h_dev_rows[t]*h_dev->nb[1];
        }
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
        enc_ctx c = { e, cb, e->prof2 ? nil : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] };
        // the buffers named per step (h_nextn rows) are known now
        if (e->res_c.size() != (size_t) e->res.count) {
            e->res_c.clear();
            for (id<MTLBuffer> b in e->res) {
                e->res_c.push_back(b);
            }
        }
        if (e->mtp) {
            nemo_encode_mtp(e, c);
        } else {
            nemo_encode(e, c);
        }
        if (c.enc) {
            [c.enc endEncoding];
        }
        [c.cb commit];
        if (e->prof) {
            e->t_enc += (ggml_time_us() - t0)*1e-3;
        }
        [c.cb waitUntilCompleted];
        if (c.cb.status != MTLCommandBufferStatusCompleted || cb.status != MTLCommandBufferStatusCompleted) {
            LLAMA_LOG_ERROR("%s: command buffer failed: %s\n", __func__, (c.cb.error ? c.cb.error : cb.error).localizedDescription.UTF8String);
            GGML_ABORT("NemoChonk decode engine failed after the memory was updated");
        }
        if (e->prof) {
            e->t_gpu += (c.cb.GPUEndTime - cb.GPUStartTime)*1e3;
        }
        if (e->prof2) {
            nemo_prof_collect(e, c);
        }
    }

    // logits of the output tokens, in order; normalized head input of every token
    e->n_out = 0;
    e->last_logits = logits;
    uint32_t j = 0;
    for (uint32_t t = 0; t < m; ++t) {
        if (ub.output == nullptr || ub.output[t]) {
            if (logits) {
                memcpy(logits + (size_t) j*e->n_vocab, e->sh + S_LOGITS + (size_t) t*e->n_vocab, e->n_vocab*sizeof(float));
            }
            e->out_tok[j] = t;
            j++;
            e->n_out = j;
        }
        if (h_nextn) {
            memcpy(h_nextn + (size_t) t*NEMO_N_EMBD, e->sh + S_H + t*NEMO_TS_X, NEMO_N_EMBD*sizeof(float));
        }
    }

    if (e->prof && m == 2 && !e->mtp) {
        // experts shared by the 2 tokens (last MoE layer)
        const int32_t * i0 = (const int32_t *) (e->sh + S_IDS);
        const int32_t * i1 = (const int32_t *) (e->sh + S_IDS + NEMO_TS_ROUTE);
        int sh = 0;
        for (uint32_t a = 0; a < e->n_used; ++a) for (uint32_t b = 0; b < e->n_used; ++b) sh += i0[a] == i1[b];
        e->ov_sum += sh;
        e->ov_n++;
        if (e->ov_n % 256 == 0) {
            fprintf(stderr, "nemo: experts shared by the 2 tokens of a step: %.2f of %u\n", (double) e->ov_sum/e->ov_n, e->n_used);
        }
    }
    if (e->prof) {
        e->t_wall += (ggml_time_us() - t0)*1e-3;
        e->n_step++;
        e->n_tok += m;
        if (e->n_step % 128 == 0) {
            fprintf(stderr, "nemo%s: %d steps, %d tokens, GPU %.3f ms/step, engine wall %.3f ms/step, encode %.3f, prepare %.3f\n",
                    e->mtp ? " (MTP)" : "", e->n_step, e->n_tok, e->t_gpu/e->n_step, e->t_wall/e->n_step, e->t_enc/e->n_step, e->t_prep/e->n_step);
        }
    }
    return true;
}

//
// check mode
//

bool nemo_engine_snapshot(nemo_engine * e, const llama_ubatch & ub, llama_memory_context_i * mctx) {
    if (!nemo_prepare(e, ub, mctx)) {
        return false;
    }
    e->snap.clear();
    for (const auto & L : e->layers) {
        if (!L.recr) continue;
        const float * r = (const float *)((const char *) L.t_r->data + (size_t) e->rs_head*L.t_r->nb[1]);
        const float * s = (const float *)((const char *) L.t_s->data + (size_t) e->rs_head*L.t_s->nb[1]);
        e->snap.insert(e->snap.end(), r, r + L.t_r->ne[0]);
        e->snap.insert(e->snap.end(), s, s + L.t_s->ne[0]);
    }
    for (auto & v : e->ref_l_out) v.clear();
    return true;
}

void nemo_engine_restore(nemo_engine * e) {
    size_t off = 0;
    for (const auto & L : e->layers) {
        if (!L.recr) continue;
        float * r = (float *)((char *) L.t_r->data + (size_t) e->rs_head*L.t_r->nb[1]);
        float * s = (float *)((char *) L.t_s->data + (size_t) e->rs_head*L.t_s->nb[1]);
        memcpy(r, e->snap.data() + off, L.t_r->ne[0]*sizeof(float)); off += L.t_r->ne[0];
        memcpy(s, e->snap.data() + off, L.t_s->ne[0]*sizeof(float)); off += L.t_s->ne[0];
    }
}

bool nemo_engine_eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * e = (nemo_engine *) user_data;
    int il = -1;
    if (strncmp(t->name, "l_out-", 6) == 0) {
        il = atoi(t->name + 6);
    }
    if (il < 0 || il >= e->n_layer || ggml_nelements(t) % (3*NEMO_N_EMBD) != 0 || ggml_nelements(t) > NEMO_MAX_M*3*NEMO_N_EMBD ||
        t->type != GGML_TYPE_F32) {
        return ask ? false : true;
    }
    if (ask) {
        return true;
    }
    auto & v = e->ref_l_out[il];
    v.resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size()*sizeof(float));
    return true;
}

void nemo_engine_compare(nemo_engine * e, const float * ref, int n_out) {
    const float * dbg = (const float *) e->dbgbuf.contents;
    std::string line;
    for (int il = 0; il < e->n_layer; ++il) {
        const auto & r = e->ref_l_out[il];
        if (r.empty()) {
            line += " -";
            continue;
        }
        double mx = 0.0, md = 0.0;
        for (size_t i = 0; i < r.size(); ++i) {
            mx = std::max(mx, (double) fabsf(r[i]));
            md = std::max(md, (double) fabsf(r[i] - dbg[(size_t) il*NEMO_MAX_M*NEMO_TS_STREAMS + i]));
        }
        char buf[32];
        snprintf(buf, sizeof(buf), " %.0e", md/(mx + 1e-12));
        line += buf;
    }
    LLAMA_LOG_INFO("%s: m %u, n_kv %u, layers (rel max diff):%s\n", __func__, e->m, e->n_kv, line.c_str());
    // logits of each output: max diff, argmax
    for (int o = 0; o < n_out; ++o) {
        const float * lg = e->last_logits + (size_t) o*e->n_vocab;
        const float * rf = ref + (size_t) o*e->n_vocab;
        double md = 0.0, mx = 0.0;
        int am_r = 0, am_e = 0;
        for (uint32_t i = 0; i < e->n_vocab; ++i) {
            md = std::max(md, (double) fabsf(lg[i] - rf[i]));
            mx = std::max(mx, (double) fabsf(rf[i]));
            if (rf[i] > rf[am_r]) am_r = i;
            if (lg[i] > lg[am_e]) am_e = i;
        }
        LLAMA_LOG_INFO("%s: output %d: logits max diff %.4f (max %.2f), argmax ref %d engine %d%s\n", __func__, o, md, mx, am_r, am_e,
                am_r == am_e ? "" : "  <-- MISMATCH");
    }
}
