// NemoChonk (Mistral 5 Nano) Metal decode engine: argument structures shared by the host code and the kernels.
// The kernels are compiled at run time from this header followed by nemo.metal.
// Pointers are GPU addresses (MTLBuffer.gpuAddress + offset) on the host side.
#pragma once

#ifdef __METAL_VERSION__
#define NEMO_PTR(T)  device T *
#define NEMO_CPTR(T) device const T *
typedef ulong nemo_u64;
#else
#include <stdint.h>
#define NEMO_PTR(T)  uint64_t
#define NEMO_CPTR(T) uint64_t
typedef uint64_t nemo_u64;
typedef uint32_t nemo_uint;
#define uint nemo_uint
#endif

// fixed NemoChonk Nano dimensions (checked against the model at init)
#define NEMO_N_EMBD    3072
#define NEMO_N_STREAM  3
#define NEMO_GDP_H     24      // ssm groups (heads)
#define NEMO_GDP_D     128     // key / state size
#define NEMO_GDP_V     64      // value size per head
#define NEMO_GDP_R     3       // Householder reflections
#define NEMO_GDP_CH    16896   // conv channels: h*(d + r*(d + v))
#define NEMO_GDP_OFF_K 3072    // offsets in the projection buffer
#define NEMO_GDP_OFF_V 12288
#define NEMO_GDP_OFF_G 16896
#define NEMO_GDP_OFF_A 18432
#define NEMO_GDP_OFF_B 18456
#define NEMO_GDP_NPROJ 18528
#define NEMO_ATT_H     16
#define NEMO_ATT_D     256
#define NEMO_IDX_D     128
#define NEMO_ATT_CHUNK 32      // cells per attention threadgroup
#define NEMO_MAX_SEG   8

// tokens of one step (1 for decode, up to NEMO_MAX_M to verify drafted tokens); per token strides in floats
#define NEMO_MAX_M      4
#define NEMO_TS_STREAMS (3*NEMO_N_EMBD)
#define NEMO_TS_X       NEMO_N_EMBD
#define NEMO_TS_PROJ    24576
#define NEMO_TS_LOGR    512
#define NEMO_TS_LAT     768
#define NEMO_TS_Y       4096
#define NEMO_TS_ROUTE   16
#define NEMO_TS_HEXP    (16*4096)
#define NEMO_TS_HSH     12288
#define NEMO_TS_PART    (64*NEMO_ATT_H*(2 + NEMO_ATT_D))
#define NEMO_TS_P       2048

// NEMO_W_MXFP4_SUM: one row of all the experts per threadgroup, y = sum_e ew[e] (W_e x_e) in expert order, pout[tg] = y^2
// NEMO_W_Q6_K: 8 rows per threadgroup, ncols a multiple of 1024 and at most 4096, rows a multiple of 8
enum { NEMO_W_Q8_0 = 0, NEMO_W_F32 = 1, NEMO_W_MXFP4 = 2, NEMO_W_MXFP4_SUM = 3, NEMO_W_Q6_K = 4 };
enum { NEMO_ACT_NONE = 0, NEMO_ACT_RELU2 = 1 };

// one matvec of a multi-matvec dispatch: y = act(W x) for nrows rows (per expert for MXFP4)
struct nemo_mv_seg {
    NEMO_CPTR(char)  w;
    NEMO_CPTR(float) x;
    NEMO_PTR(float)  y;
    NEMO_CPTR(int)   ids;          // MXFP4: expert ids
    NEMO_CPTR(float) part;         // x is v*norm: per-threadgroup sums of v^2 of the producer (0: x is final)
    NEMO_CPTR(uint)  rowmap;       // Q8_0: row r is row rowmap[r] of w, written to y[rowmap[r]] (0: identity)
    NEMO_CPTR(float) ew;           // MXFP4_SUM: expert weights
    NEMO_PTR(float)  pout;         // MXFP4_SUM: per-threadgroup sums of y^2
    nemo_u64 row_bytes;
    nemo_u64 expert_bytes;
    uint npart;
    float eps;
    uint nrows;
    uint ncols;
    uint type;
    uint act;
    uint tg0;                      // first threadgroup of the segment
    uint ntg;
    uint x_stride;                 // MXFP4: input stride per expert, 0 for a shared input
    uint nexp;                     // MXFP4: number of experts
    uint m;                        // Q8_0, F32: tokens (inputs x + t*xm, outputs y + t*ym, sums part + t*pm)
    uint xm;
    uint ym;
    uint pm;
};

struct nemo_mv_args {
    uint nseg;
    uint pad;
    struct nemo_mv_seg seg[NEMO_MAX_SEG];
};

// hyper-connections: optional embedding init or write (streams = mix streams + wr u), then up to 3 normalized reads
struct nemo_hc_args {
    NEMO_PTR(float)  streams;      // [n_embd][3], stream index fastest (same layout as llama.cpp)
    NEMO_CPTR(float) u;            // write update (0: no write)
    NEMO_CPTR(float) u2;           // added to u (0: none)
    NEMO_CPTR(float) embd;         // init the 3 streams with this vector (0: none)
    NEMO_PTR(float)  dbg;          // copy of the streams after the write (0: none)
    NEMO_CPTR(float) norm[3];      // read norm weights
    NEMO_CPTR(float) bias[3];      // LayerNorm bias (0: RMS norm)
    NEMO_PTR(float)  out[3];
    NEMO_PTR(float)  part[3];      // set: out = v*norm and part[0] = sum of v^2, the consumer normalizes
                                   // (one threadgroup per token: + t*NEMO_TS_STREAMS, NEMO_TS_X, NEMO_TS_P)
    float mix[9];                  // mix[s + 3*j]: weight of stream s in the new stream j
    float wr[3];
    float rd[9];                   // rd[3*r + s]
    float eps[3];
    uint  nread;
    uint  pad;
};

struct nemo_route_args {
    NEMO_CPTR(float) logits;       // [n_expert]
    NEMO_CPTR(float) bias;         // exp_probs_b [n_expert], score space
    NEMO_PTR(int)    ids;          // [n_used]
    NEMO_PTR(float)  w;            // [n_used]
    uint  n_expert;
    uint  n_used;
    float scale;
    float norm_eps;                // > 0: w/(sum + eps), else the sum is clamped at 2^-14
};                                 // one threadgroup per token: + t*NEMO_TS_LOGR, NEMO_TS_ROUTE

// m tokens in order; the states are read from the src rows and the final ones written to the dst rows; with
// rollback snapshots, snap[k] (k >= 1) gets the states k tokens before the end
struct nemo_gdp_args {
    NEMO_CPTR(float) proj;         // q|k|v|gate|alpha|beta (NEMO_GDP_NPROJ), + t*NEMO_TS_PROJ
    NEMO_CPTR(float) conv_src;     // r_l row: [channels][3]
    NEMO_CPTR(float) ssm_src;      // s_l row: [h][128 (v, padded)][128 (k)]
    NEMO_PTR(float)  conv_dst;
    NEMO_PTR(float)  ssm_dst;
    NEMO_PTR(float)  conv_snap[NEMO_MAX_M];
    NEMO_PTR(float)  ssm_snap[NEMO_MAX_M];
    NEMO_CPTR(float) conv_w;       // [channels][4]
    NEMO_CPTR(float) a;            // [h]
    NEMO_CPTR(float) dt_b;         // [h]
    NEMO_CPTR(float) norm;         // [h*v]
    NEMO_PTR(float)  y;            // [h*v], + t*NEMO_TS_Y
    float eps;
    float decay_min;
    uint  m;
    uint  pad;
};

// K, V and indexer key store of m new tokens, one threadgroup of 256 threads per token
struct nemo_kvw_args {
    NEMO_CPTR(float) proj;         // k at +4096, v at +4352, indexer key at +4608; + t*NEMO_TS_PROJ
    NEMO_CPTR(float) ik_w;
    NEMO_CPTR(float) ik_b;
    NEMO_PTR(char)   kc;           // cache bases
    NEMO_PTR(char)   vc;
    NEMO_PTR(char)   ic;
    uint  cell[NEMO_MAX_M];
    float ln_eps;
    uint  pad;
};

// attention, with the K/V store of the new token by the threadgroup whose chunk holds its cell:
// q and k rotated by a 256 Hadamard, v by 64 blocks, quantized to q8_0; indexer key LayerNorm + q8_0
struct nemo_attn_args {
    NEMO_CPTR(float) q;            // [16][256], not rotated
    NEMO_CPTR(float) k;            // [256]
    NEMO_CPTR(float) v;            // [256]
    NEMO_CPTR(float) ik;           // indexer key before the LayerNorm [128]
    NEMO_CPTR(float) ik_w;
    NEMO_CPTR(float) ik_b;
    NEMO_PTR(char)   kc;           // K cache base
    NEMO_PTR(char)   vc;           // V cache base
    NEMO_PTR(char)   ic;           // indexer cache row of the cell
    NEMO_CPTR(half)  mask;         // [n_kv]
    NEMO_PTR(float)  part;         // [nchunk][16][2 + 256]
    NEMO_CPTR(uint)  sel;          // indexer: sorted list of the selected cells (0: all cells up to n_kv)
    NEMO_CPTR(uint)  nsel;         // indexer: number of selected cells
    uint  n_kv;
    uint  cell;                    // cell of the new token, stored here when sel is 0 (single token)
    float scale;
    float ln_eps;
    uint  sel_m;                   // token t (grid y): q + t*NEMO_TS_PROJ, mask + t*n_kv, part + t*NEMO_TS_PART,
    uint  nsel_m;                  // sel + t*sel_m, nsel + t*nsel_m
};

// Q8_0 matvec of a LayerNorm of the input (given as v*norm with the producer sums of v^2), 2 rows per threadgroup
struct nemo_mvln_args {
    NEMO_CPTR(char)  w;
    NEMO_CPTR(float) x;
    NEMO_CPTR(float) part;
    NEMO_CPTR(float) ln_w;
    NEMO_CPTR(float) ln_b;
    NEMO_PTR(float)  y;
    nemo_u64 row_bytes;
    uint  npart;
    uint  ncols;
    float eps;
    float ln_eps;
};                                 // token t (grid y): x + t*NEMO_TS_X, part + t*NEMO_TS_P, y + t*NEMO_TS_PROJ

// lightning indexer scores of 256 cells per threadgroup: sum_h relu(q_h k) w_h + mask, with a histogram of the
// high 12 bits of the ordered scores; the threadgroup of the new cell first stores its K, V and indexer key
struct nemo_idx_args {
    NEMO_CPTR(float) q;            // [4][128]
    NEMO_CPTR(float) wh;           // [4] head weights, before wscale
    NEMO_PTR(char)   keys;         // indexer cache base (136 byte rows)
    NEMO_CPTR(half)  mask;         // [n_kv]
    NEMO_PTR(float)  scores;       // [n_kv]
    NEMO_PTR(uint)   hist;         // [4096], zero before
    NEMO_CPTR(float) k;
    NEMO_CPTR(float) v;
    NEMO_CPTR(float) ik;
    NEMO_CPTR(float) ik_w;
    NEMO_CPTR(float) ik_b;
    NEMO_PTR(char)   kc;
    NEMO_PTR(char)   vc;
    uint  n_kv;
    uint  cell;                    // the new token stored here (single token only, else 0xFFFFFFFF)
    float wscale;
    float ln_eps;
    uint  s_m;                     // token t (grid y): q, wh + t*NEMO_TS_PROJ, mask + t*n_kv, scores + t*s_m, hist + t*h_m
    uint  h_m;
};

// top-k of the indexer scores: collect (threshold bin from the histogram, cells above it and candidates in it),
// then refine (candidates by the next 12 bits, sort of the selection)
struct nemo_topk_args {
    NEMO_CPTR(float) scores;
    NEMO_CPTR(uint)  hist;
    NEMO_PTR(uint)   sel;          // [k]
    NEMO_PTR(uint)   cand;         // [n_kv]
    NEMO_PTR(uint)   cnt;          // [0] selected, [1] candidates, [2] final count; zero before
    uint n_kv;
    uint k;
    uint s_m;                      // token t (grid y): scores, cand + t*s_m, hist and cnt + t*h_m, sel + t*k
    uint h_m;
};

struct nemo_attn_comb_args {
    NEMO_CPTR(float) part;         // + t*NEMO_TS_PART (grid y)
    NEMO_PTR(float)  out;          // [16][256], + t*NEMO_TS_Y
    uint nchunk;
    uint pad;
};

struct nemo_hcw {
    NEMO_PTR(float)  streams;
    NEMO_PTR(float)  dbg;          // copy of the new streams (0: none)
    NEMO_CPTR(float) norm[2];
    NEMO_PTR(float)  xv[2];
    NEMO_PTR(float)  part[2];
    float mix[9];
    float wr[3];
    float rd[6];
    uint  nread;
    uint  m;                       // tokens: streams and dbg + t*NEMO_TS_STREAMS, xv + t*NEMO_TS_X, part + t*NEMO_TS_P
};

// Q8_0 matvec with the hyper-connection write: 4 rows per threadgroup of 128 threads
struct nemo_mvhc_args {
    NEMO_CPTR(char)  w;
    NEMO_CPTR(float) x;            // + t*xm
    nemo_u64 row_bytes;
    uint ncols;
    uint xm;
    struct nemo_hcw h;
};

// MoE output: u = W_sh h_sh + W_lat rmsnorm(lat)*norm, 4 rows per threadgroup of 128 threads
struct nemo_moe_out_args {
    NEMO_CPTR(float) lat;          // weighted sum of the expert outputs [768]; tokens (h.m): + t*NEMO_TS_LAT, lpart + t*NEMO_TS_P,
                                   // h_sh + t*NEMO_TS_HSH
    NEMO_CPTR(float) lpart;        // its per-threadgroup sums of squares
    NEMO_CPTR(float) norm;         // routed_norm [768]
    NEMO_CPTR(char)  w_lat;        // latent_up, Q8_0 [3072][768]
    NEMO_CPTR(char)  w_sh;         // shared expert down, Q8_0 [3072][n_sh]
    NEMO_CPTR(float) h_sh;         // shared expert hidden [n_sh]
    NEMO_PTR(float)  y;            // [3072] (unused with the hyper-connection write)
    nemo_u64 lat_row_bytes;
    nemo_u64 sh_row_bytes;
    uint  nlpart;
    uint  n_sh;
    float eps;
    uint  hc;                      // 1: hyper-connection write
    struct nemo_hcw h;
};

// one threadgroup per token: total of the per-threadgroup sums of the output head read, and the normalized
// head input (for the MTP draft), h = x*rsqrt(total/n + eps)
struct nemo_sum_args {
    NEMO_CPTR(float) p;            // + t*NEMO_TS_P
    NEMO_PTR(float)  out;          // + t
    NEMO_CPTR(float) x;            // + t*NEMO_TS_X
    NEMO_PTR(float)  h;            // + t*NEMO_TS_X (0: none)
    NEMO_PTR(float)  hrow[NEMO_MAX_M]; // also written to these rows (0: none), the h_nextn device buffer
    uint  n;
    float eps;
};

// MTP layer vector steps, one threadgroup of 1024 threads per token (strides in floats per token: xm, ym, om)
//   0 input:  o1 = [rmsnorm(x)*w1, rmsnorm(hrow[t])*w2]      (o1 is 2*n wide)
//   1 norm:   o1 = rmsnorm(x)*w1
//   2 middle: o2 = x + y, o1 = rmsnorm(o2)*w1, o3 = rmsnorm(x)*w2 (o3 = o1 when w2 is 0)
//   3 output: o1 = rmsnorm(x + y)*w1
struct nemo_vec_args {
    NEMO_CPTR(float) x;
    NEMO_CPTR(float) y;
    NEMO_CPTR(float) w1;
    NEMO_CPTR(float) w2;
    NEMO_PTR(float)  o1;
    NEMO_PTR(float)  o2;
    NEMO_PTR(float)  o3;
    NEMO_CPTR(float) hrow[NEMO_MAX_M];
    uint  mode;
    uint  xm;
    uint  ym;
    uint  om;
    float eps;
    uint  pad;
};

// touch weight ranges so that the next stage finds them in the system cache
struct nemo_prefetch_args {
    NEMO_CPTR(float4) p[4];
    uint n4[4];                    // float4 count per range
    uint nr;
    uint pad;
    NEMO_PTR(float)  sink;
};

#ifndef __METAL_VERSION__
#undef uint
#endif
