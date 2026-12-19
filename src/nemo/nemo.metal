// NemoChonk (Mistral 5 Nano) Metal decode engine: kernels for one token.
// Compiled at run time after nemo-shared.h. Semantics follow src/models/nemochonk.cpp and the ggml ops it uses.

#include <metal_stdlib>
using namespace metal;

struct block_q8_0  { half d; int8_t qs[32]; };
struct block_mxfp4 { uint8_t e; uint8_t qs[16]; };

static inline float relu2_clamp(float v) {
    // build_relu_clamp(limit 16) then square
    v = 16.0f*precise::tanh(v*(1.0f/16.0f));
    v = max(v, 0.0f);
    return v*v;
}

// sum over the threadgroup; red must hold 33 floats, every thread must call it
static inline float tg_sum(float v, threadgroup float * red, ushort tiisg, ushort sgitg, ushort nsg) {
    v = simd_sum(v);
    if (tiisg == 0) {
        red[sgitg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float t = tiisg < nsg ? red[tiisg] : 0.0f;
        t = simd_sum(t);
        if (tiisg == 0) {
            red[32] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = red[32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

//
// hyper-connections: 1 threadgroup of 1024 threads, 3 elements per thread
//
kernel void nemo_hc(
        constant nemo_hc_args & a0 [[buffer(0)]],
        uint   tok   [[threadgroup_position_in_grid]],
        ushort tid   [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[33];
    // the arguments of token tok
    nemo_hc_args a = a0;
    a.streams += tok*NEMO_TS_STREAMS;
    if (a.embd) a.embd += tok*NEMO_TS_X;
    if (a.u)    a.u    += tok*NEMO_TS_X;
    if (a.dbg)  a.dbg  += tok*NEMO_TS_STREAMS;
    for (short r = 0; r < 3; ++r) {
        if (a.out[r])  a.out[r]  += tok*NEMO_TS_X;
        if (a.part[r]) a.part[r] += tok*NEMO_TS_P;
    }

    float s[3][3];
    for (short k = 0; k < 3; ++k) {
        const uint i = tid + k*1024;
        float s0, s1, s2;
        if (a.embd) {
            s0 = s1 = s2 = a.embd[i];
        } else {
            s0 = a.streams[3*i + 0];
            s1 = a.streams[3*i + 1];
            s2 = a.streams[3*i + 2];
        }
        if (a.u) {
            const float uu = a.u2 ? a.u[i] + a.u2[i] : a.u[i];
            const float n0 = (a.mix[0]*s0 + a.mix[1]*s1 + a.mix[2]*s2) + a.wr[0]*uu;
            const float n1 = (a.mix[3]*s0 + a.mix[4]*s1 + a.mix[5]*s2) + a.wr[1]*uu;
            const float n2 = (a.mix[6]*s0 + a.mix[7]*s1 + a.mix[8]*s2) + a.wr[2]*uu;
            s0 = n0; s1 = n1; s2 = n2;
        }
        if (a.embd || a.u) {
            a.streams[3*i + 0] = s0;
            a.streams[3*i + 1] = s1;
            a.streams[3*i + 2] = s2;
        }
        if (a.dbg) {
            a.dbg[3*i + 0] = s0;
            a.dbg[3*i + 1] = s1;
            a.dbg[3*i + 2] = s2;
        }
        s[k][0] = s0; s[k][1] = s1; s[k][2] = s2;
    }

    for (uint r = 0; r < a.nread; ++r) {
        float v[3];
        for (short k = 0; k < 3; ++k) {
            v[k] = a.rd[3*r + 0]*s[k][0] + a.rd[3*r + 1]*s[k][1] + a.rd[3*r + 2]*s[k][2];
        }
        if (a.bias[r]) {
            // LayerNorm
            const float mean = tg_sum(v[0] + v[1] + v[2], red, tiisg, sgitg, 32)/NEMO_N_EMBD;
            float ss = 0.0f;
            for (short k = 0; k < 3; ++k) {
                v[k] -= mean;
                ss += v[k]*v[k];
            }
            const float var = tg_sum(ss, red, tiisg, sgitg, 32)/NEMO_N_EMBD;
            const float sc = 1.0f/sqrt(var + a.eps[r]);
            for (short k = 0; k < 3; ++k) {
                const uint i = tid + k*1024;
                a.out[r][i] = v[k]*sc*a.norm[r][i] + a.bias[r][i];
            }
        } else if (a.part[r]) {
            // the consumer normalizes
            const float ss = tg_sum(v[0]*v[0] + v[1]*v[1] + v[2]*v[2], red, tiisg, sgitg, 32);
            for (short k = 0; k < 3; ++k) {
                const uint i = tid + k*1024;
                a.out[r][i] = v[k]*a.norm[r][i];
            }
            if (tid == 0) {
                a.part[r][0] = ss;
            }
        } else {
            const float ss = tg_sum(v[0]*v[0] + v[1]*v[1] + v[2]*v[2], red, tiisg, sgitg, 32);
            const float sc = 1.0f/sqrt(ss/NEMO_N_EMBD + a.eps[r]);
            for (short k = 0; k < 3; ++k) {
                const uint i = tid + k*1024;
                a.out[r][i] = (v[k]*sc)*a.norm[r][i];
            }
        }
    }
}

//
// MoE routing: sigmoid probabilities, top-k on probs + bias, weights normalized then scaled.
// 1 threadgroup of 512 threads (one per expert): top-k of each simdgroup, then top-k of the candidates
//
kernel void nemo_route(
        constant nemo_route_args & a0 [[buffer(0)]],
        uint   tok   [[threadgroup_position_in_grid]],
        ushort tid   [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float cv[16*16];
    threadgroup uint  ci[16*16];
    threadgroup float cp[16*16];
    threadgroup float wsel[16];

    nemo_route_args a = a0;
    a.logits += tok*NEMO_TS_LOGR;
    a.ids    += tok*NEMO_TS_ROUTE;
    a.w      += tok*NEMO_TS_ROUTE;

    float p = 0.0f, sel = -INFINITY;
    if (tid < a.n_expert) {
        p   = 1.0f/(1.0f + precise::exp(-a.logits[tid]));
        sel = p + a.bias[tid];
    }
    const uint k = a.n_used;
    for (uint n = 0; n < k; ++n) {
        const float m = simd_max(sel);
        const uint w = simd_min(sel == m ? (uint) tiisg : 32u);
        if (tiisg == w) {
            cv[sgitg*16 + n] = sel;
            ci[sgitg*16 + n] = tid;
            cp[sgitg*16 + n] = p;
            sel = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        // 16 simdgroups x k candidates, lane l holds the candidates of simdgroups l/2... spread 8 per lane
        float v[8]; uint id[8]; float pp[8];
        for (short j = 0; j < 8; ++j) {
            const uint c = tiisg*8 + j;
            const bool ok = c < 256 && (c % 16) < k;
            v[j]  = ok ? cv[c] : -INFINITY;
            id[j] = ok ? ci[c] : 0xFFFFFFFFu;
            pp[j] = ok ? cp[c] : 0.0f;
        }
        float sum = 0.0f;
        for (uint n = 0; n < k; ++n) {
            float bv = -INFINITY; uint bi = 0xFFFFFFFFu; float bp = 0.0f; short bj = 0;
            for (short j = 0; j < 8; ++j) {
                if (v[j] > bv || (v[j] == bv && id[j] < bi)) {
                    bv = v[j]; bi = id[j]; bp = pp[j]; bj = j;
                }
            }
            const float m = simd_max(bv);
            const uint win = simd_min(bv == m ? bi : 0xFFFFFFFFu);
            if (bi == win && bv == m) {
                for (short j = 0; j < 8; ++j) {
                    if (j == bj) {
                        v[j] = -INFINITY;
                    }
                }
                a.ids[n] = (int) win;
                wsel[n] = bp;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tiisg == 0) {
            for (uint n = 0; n < k; ++n) {
                sum += wsel[n];
            }
            sum = a.norm_eps > 0.0f ? sum + a.norm_eps : max(sum, 6.103515625e-5f);
            for (uint n = 0; n < k; ++n) {
                a.w[n] = (wsel[n]/sum)*a.scale;
            }
        }
    }
}

//
// multi-matvec: 128 threads (4 simdgroups) per threadgroup, the segment is found from the threadgroup index
//

// RMS scale of an input given as v*norm with the producer's per-threadgroup sums of v^2 (128 threads)
static inline float seg_scale(constant nemo_mv_seg & s, uint t, threadgroup float * sh, ushort tid, ushort tiisg, ushort sgitg) {
    if (!s.part) {
        return 1.0f;
    }
    device const float * part = s.part + t*s.pm;
    float v = 0.0f;
    for (uint i = tid; i < s.npart; i += 128) {
        v += part[i];
    }
    v = simd_sum(v);
    if (tiisg == 0) {
        sh[sgitg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = (sh[0] + sh[1]) + (sh[2] + sh[3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return 1.0f/sqrt(v/NEMO_N_EMBD + s.eps);
}

// Q8_0: 2 rows per threadgroup for the M tokens, the 4 simdgroups split the blocks of the rows
template<short M>
static void mv_q8(constant nemo_mv_seg & s, uint t, threadgroup float * sh, ushort tid, ushort tiisg, ushort sgitg) {
    constexpr short m = M;
    float scale[M];
    for (short k = 0; k < M; ++k) {
        scale[k] = seg_scale(s, k, sh, tid, tiisg, sgitg);
    }
    const int nb = s.ncols/32;
    const uint r0 = 2*t;
    // a row map selects the rows (and the output slots) of a reduced matvec
    const uint q0 = s.rowmap ? s.rowmap[r0] : r0;
    const uint q1 = s.rowmap ? s.rowmap[r0 + 1] : r0 + 1;
    device const char * ax0 = s.w + (ulong) q0*s.row_bytes;
    device const char * ax1 = s.w + (ulong) q1*s.row_bytes;
    float sum0[M] = { 0.0f }, sum1[M] = { 0.0f };
    const short ix = tiisg/4, il = tiisg%4;
    const int ib0 = sgitg*8 + ix;
    for (int ib = ib0; ib < nb; ib += 32) {
        device const ushort * p0 = (device const ushort *)(ax0 + ib*34);
        device const ushort * p1 = (device const ushort *)(ax1 + ib*34);
        const float d0 = as_type<half>(p0[0]), d1 = as_type<half>(p1[0]);
        const char2 a0 = as_type<char2>(p0[1 + il*4]), a1 = as_type<char2>(p0[2 + il*4]);
        const char2 a2 = as_type<char2>(p0[3 + il*4]), a3 = as_type<char2>(p0[4 + il*4]);
        const char2 b0 = as_type<char2>(p1[1 + il*4]), b1 = as_type<char2>(p1[2 + il*4]);
        const char2 b2 = as_type<char2>(p1[3 + il*4]), b3 = as_type<char2>(p1[4 + il*4]);
        const float4 qa0 = float4(a0.x, a0.y, a1.x, a1.y), qa1 = float4(a2.x, a2.y, a3.x, a3.y);
        const float4 qb0 = float4(b0.x, b0.y, b1.x, b1.y), qb1 = float4(b2.x, b2.y, b3.x, b3.y);
        for (short k = 0; k < M; ++k) {
            device const float4 * yb = (device const float4 *)(s.x + k*s.xm + ib*32 + il*8);
            const float4 y0 = yb[0], y1 = yb[1];
            sum0[k] += d0*(dot(qa0, y0) + dot(qa1, y1));
            sum1[k] += d1*(dot(qb0, y0) + dot(qb1, y1));
        }
    }
    for (short k = 0; k < M; ++k) {
        const float v0 = simd_sum(sum0[k]);
        const float v1 = simd_sum(sum1[k]);
        if (tiisg == 0) {
            sh[8*k + 2*sgitg + 0] = v0;
            sh[8*k + 2*sgitg + 1] = v1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2*M) {
        const uint k = tid/2, r = tid%2;
        float v = (sh[8*k + r] + sh[8*k + 2 + r] + sh[8*k + 4 + r] + sh[8*k + 6 + r])*scale[k];
        if (s.act == NEMO_ACT_RELU2) {
            v = relu2_clamp(v);
        }
        s.y[k*s.ym + (r ? q1 : q0)] = v;
    }
}

// Q6_K: 8 rows per threadgroup for the M tokens. A unit is 32 weights of a row: 8 positions l of one 128 half of
// a super-block in its 4 quarters (8 bytes of ql, 8 of ql + 32, 8 of qh). Item v = tid + 128*i is unit v%U of the
// row pair v/U (U units per row, a multiple of 32: a simdgroup stays in one row pair)
static inline void q6k_unit(device const uchar * sb, uint h, uint l0, thread uint (&w)[4][2], thread float (&ds)[4]) {
    device const ushort * pa = (device const ushort *)(sb + h*64 + l0);
    device const ushort * pb = pa + 16;
    device const ushort * pc = (device const ushort *)(sb + 128 + h*32 + l0);
    device const char * sc = (device const char *)(sb + 192 + h*8 + (l0 >> 4));
    const float d = as_type<half>(*(device const ushort *)(sb + 208));
    ds[0] = d*sc[0]; ds[1] = d*sc[2]; ds[2] = d*sc[4]; ds[3] = d*sc[6];
    // 4 weights per word: quarter g of positions l0..l0+3 (w[g][0]) and l0+4..l0+7 (w[g][1]), values 0..63
    for (short j = 0; j < 2; ++j) {
        const uint a = (uint) pa[2*j] | ((uint) pa[2*j + 1] << 16);
        const uint b = (uint) pb[2*j] | ((uint) pb[2*j + 1] << 16);
        const uint c = (uint) pc[2*j] | ((uint) pc[2*j + 1] << 16);
        w[0][j] = (a & 0x0F0F0F0Fu) | ((c & 0x03030303u) << 4);
        w[1][j] = (b & 0x0F0F0F0Fu) | ((c & 0x0C0C0C0Cu) << 2);
        w[2][j] = ((a >> 4) & 0x0F0F0F0Fu) | (c & 0x30303030u);
        w[3][j] = ((b >> 4) & 0x0F0F0F0Fu) | ((c & 0xC0C0C0C0u) >> 2);
    }
}

template<short M>
static void mv_q6k(constant nemo_mv_seg & s, uint t, threadgroup float * sh, ushort tid, ushort tiisg, ushort sgitg) {
    float scale[M];
    for (short k = 0; k < M; ++k) {
        scale[k] = seg_scale(s, k, sh, tid, tiisg, sgitg);
    }
    const uint U = s.ncols/32;
    const uint nit = U/32;
    float sum[4][2][M];
    for (short i = 0; i < 4; ++i) {
        for (short k = 0; k < M; ++k) {
            sum[i][0][k] = 0.0f;
            sum[i][1][k] = 0.0f;
        }
        if (i >= (short) nit) {
            continue;
        }
        const uint v = tid + 128*i;
        const uint p = v/U, u = v%U;
        const uint sbi = u/8, h = (u%8)/4, l0 = (u%4)*8;
        const uint r0 = 8*t + 2*p;
        const uint q0 = s.rowmap ? s.rowmap[r0] : r0;
        const uint q1 = s.rowmap ? s.rowmap[r0 + 1] : r0 + 1;
        uint w0[4][2], w1[4][2];
        float d0[4], d1[4];
        q6k_unit((device const uchar *)(s.w + (ulong) q0*s.row_bytes) + sbi*210, h, l0, w0, d0);
        q6k_unit((device const uchar *)(s.w + (ulong) q1*s.row_bytes) + sbi*210, h, l0, w1, d1);
        for (short k = 0; k < M; ++k) {
            device const float4 * y = (device const float4 *)(s.x + k*s.xm + sbi*256 + h*128 + l0);
            float a0[4], a1[4];
            for (short g = 0; g < 4; ++g) {
                const float4 y0 = y[8*g], y1 = y[8*g + 1];
                a0[g] = dot(float4(as_type<uchar4>(w0[g][0])) - 32.0f, y0) + dot(float4(as_type<uchar4>(w0[g][1])) - 32.0f, y1);
                a1[g] = dot(float4(as_type<uchar4>(w1[g][0])) - 32.0f, y0) + dot(float4(as_type<uchar4>(w1[g][1])) - 32.0f, y1);
            }
            sum[i][0][k] = (d0[0]*a0[0] + d0[1]*a0[1]) + (d0[2]*a0[2] + d0[3]*a0[3]);
            sum[i][1][k] = (d1[0]*a1[0] + d1[1]*a1[1]) + (d1[2]*a1[2] + d1[3]*a1[3]);
        }
    }
    // sh[((k*8 + row)*nit + slot]: 8 rows, nit slots (at most 4*8*4 = 128)
    for (short i = 0; i < 4; ++i) {
        if (i >= (short) nit) {
            continue;
        }
        const uint v0 = 32*sgitg + 128*i;
        const uint p = v0/U, slot = (v0 - p*U)/32;
        for (short k = 0; k < M; ++k) {
            const float v0s = simd_sum(sum[i][0][k]);
            const float v1s = simd_sum(sum[i][1][k]);
            if (tiisg == 0) {
                sh[(k*8 + 2*p + 0)*nit + slot] = v0s;
                sh[(k*8 + 2*p + 1)*nit + slot] = v1s;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8*M) {
        const uint k = tid/8, r = tid%8;
        float v = 0.0f;
        for (uint j = 0; j < nit; ++j) {
            v += sh[(k*8 + r)*nit + j];
        }
        v *= scale[k];
        if (s.act == NEMO_ACT_RELU2) {
            v = relu2_clamp(v);
        }
        const uint q = s.rowmap ? s.rowmap[8*t + r] : 8*t + r;
        s.y[k*s.ym + q] = v;
    }
}

// F32: 2 rows per threadgroup for the M tokens
template<short M>
static void mv_f32(constant nemo_mv_seg & s, uint t, threadgroup float * sh, ushort tid, ushort tiisg, ushort sgitg) {
    constexpr short m = M;
    float scale[M];
    for (short k = 0; k < M; ++k) {
        scale[k] = seg_scale(s, k, sh, tid, tiisg, sgitg);
    }
    const uint r0 = 2*t;
    device const float4 * w0 = (device const float4 *)(s.w + (ulong) r0*s.row_bytes);
    device const float4 * w1 = (device const float4 *)(s.w + (ulong)(r0 + 1)*s.row_bytes);
    float sum0[M] = { 0.0f }, sum1[M] = { 0.0f };
    for (uint c = tid; c < s.ncols/4; c += 128) {
        const float4 wa = w0[c], wb = w1[c];
        for (short k = 0; k < M; ++k) {
            const float4 xv = ((device const float4 *)(s.x + k*s.xm))[c];
            sum0[k] += dot(wa, xv);
            sum1[k] += dot(wb, xv);
        }
    }
    for (short k = 0; k < M; ++k) {
        const float v0 = simd_sum(sum0[k]);
        const float v1 = simd_sum(sum1[k]);
        if (tiisg == 0) {
            sh[8*k + 2*sgitg + 0] = v0;
            sh[8*k + 2*sgitg + 1] = v1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2*M) {
        const uint k = tid/2, r = tid%2;
        float v = (sh[8*k + r] + sh[8*k + 2 + r] + sh[8*k + 4 + r] + sh[8*k + 6 + r])*scale[k];
        if (s.act == NEMO_ACT_RELU2) {
            v = relu2_clamp(v);
        }
        s.y[k*s.ym + r0 + r] = v;
    }
}

static inline float e8m0_to_fp32(uint8_t x) {
    const uint32_t bits = x == 0 ? 0x00400000u : (uint32_t) x << 23;
    return as_type<float>(bits);
}

// 4 E2M1 values (one nibble per 16-bit half of m, bits 0-3) as half2 scaled by 2^-14, sign in bit 15
static inline float2 e2m1_pair(uint32_t m) {
    return float2(as_type<half2>(((m & 0x00070007u) << 9) | ((m & 0x00080008u) << 12)));
}

// MXFP4 experts: 8 rows per threadgroup (2 per simdgroup). The blocks of the 2 rows of a simdgroup form one
// list that the 16 lane pairs share evenly (a 768 wide row has 24 blocks)
static void mv_mx(constant nemo_mv_seg & s, uint t, ushort tiisg, ushort sgitg) {
    const uint tpe = s.nrows/8;
    const uint e  = t/tpe;
    const uint first_row = ((t % tpe)*4 + sgitg)*2;
    device const char * base = s.w + (ulong) s.ids[e]*s.expert_bytes + (ulong) first_row*s.row_bytes;
    device const float * x = s.x + e*s.x_stride;
    const int nb = s.ncols/32;
    const short ix = tiisg/2, it = tiisg%2;
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int q = ix; q < 2*nb; q += 16) {
        const short row = q >= nb ? 1 : 0;
        const int ib = q - row*nb;
        device const float4 * y4 = (device const float4 *)(x + ib*32 + it*8);
        const float4 yl0 = y4[0], yl1 = y4[1], yh0 = y4[4], yh1 = y4[5];

        device const block_mxfp4 & xb = *((device const block_mxfp4 *)(base + row*s.row_bytes) + ib);
        device const uint8_t  * q2 = (device const uint8_t *)(xb.qs + 8*it);
        device const uint32_t * pw = (device const uint32_t *)((ulong) q2 & ~3ul);
        const uint sh = ((uint)(ulong) q2 & 3u)*8;
        const uint32_t A = pw[0], B = pw[1], C = pw[sh ? 2 : 1];
        const uint32_t w0 = (A >> sh) | ((B << 1) << (31 - sh));
        const uint32_t w1 = (B >> sh) | ((C << 1) << (31 - sh));

        // bytes 0..3 of w0 hold elements 0..3 (low nibbles) and 16..19 (high nibbles), w1 the next 4
        const float2 l0e = e2m1_pair(w0),      l0o = e2m1_pair(w0 >> 8);
        const float2 h0e = e2m1_pair(w0 >> 4), h0o = e2m1_pair(w0 >> 12);
        const float2 l1e = e2m1_pair(w1),      l1o = e2m1_pair(w1 >> 8);
        const float2 h1e = e2m1_pair(w1 >> 4), h1o = e2m1_pair(w1 >> 12);

        const float acc = (dot(float4(l0e.x, l0o.x, l0e.y, l0o.y), yl0) + dot(float4(l1e.x, l1o.x, l1e.y, l1o.y), yl1)) +
                          (dot(float4(h0e.x, h0o.x, h0e.y, h0o.y), yh0) + dot(float4(h1e.x, h1o.x, h1e.y, h1o.y), yh1));
        const float v = (e8m0_to_fp32(xb.e)*16384.0f)*acc;
        sum0 += row == 0 ? v : 0.0f;
        sum1 += row == 1 ? v : 0.0f;
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (tiisg == 0) {
        float v0 = sum0, v1 = sum1;
        if (s.act == NEMO_ACT_RELU2) {
            v0 = relu2_clamp(v0);
            v1 = relu2_clamp(v1);
        }
        s.y[e*s.nrows + first_row + 0] = v0;
        s.y[e*s.nrows + first_row + 1] = v1;
    }
}

// MXFP4 dot of one row with x, whole row in one simdgroup (16 lane pairs, half a block each)
static inline float row_mx(device const char * row, device const float * x, int nb, ushort tiisg) {
    const short ix = tiisg/2, it = tiisg%2;
    float sum = 0.0f;
    for (int ib = ix; ib < nb; ib += 16) {
        device const float4 * y4 = (device const float4 *)(x + ib*32 + it*8);
        const float4 yl0 = y4[0], yl1 = y4[1], yh0 = y4[4], yh1 = y4[5];
        device const block_mxfp4 & xb = *((device const block_mxfp4 *) row + ib);
        device const uint8_t  * q2 = (device const uint8_t *)(xb.qs + 8*it);
        device const uint32_t * pw = (device const uint32_t *)((ulong) q2 & ~3ul);
        const uint sh = ((uint)(ulong) q2 & 3u)*8;
        const uint32_t A = pw[0], B = pw[1], C = pw[sh ? 2 : 1];
        const uint32_t w0 = (A >> sh) | ((B << 1) << (31 - sh));
        const uint32_t w1 = (B >> sh) | ((C << 1) << (31 - sh));
        const float2 l0e = e2m1_pair(w0),      l0o = e2m1_pair(w0 >> 8);
        const float2 h0e = e2m1_pair(w0 >> 4), h0o = e2m1_pair(w0 >> 12);
        const float2 l1e = e2m1_pair(w1),      l1o = e2m1_pair(w1 >> 8);
        const float2 h1e = e2m1_pair(w1 >> 4), h1o = e2m1_pair(w1 >> 12);
        const float acc = (dot(float4(l0e.x, l0o.x, l0e.y, l0o.y), yl0) + dot(float4(l1e.x, l1o.x, l1e.y, l1o.y), yl1)) +
                          (dot(float4(h0e.x, h0o.x, h0e.y, h0o.y), yh0) + dot(float4(h1e.x, h1o.x, h1e.y, h1o.y), yh1));
        sum += (e8m0_to_fp32(xb.e)*16384.0f)*acc;
    }
    return simd_sum(sum);
}

// MXFP4_SUM: one row of all the experts per threadgroup, the 4 simdgroups split the blocks
static void mv_mx_sum(constant nemo_mv_seg & s, uint t, threadgroup float * pr, ushort tid, ushort tiisg, ushort sgitg) {
    const int nb = s.ncols/32;
    const short ix = tiisg/2, it = tiisg%2;
    for (uint e = 0; e < s.nexp; ++e) {
        device const char * row = s.w + (ulong) s.ids[e]*s.expert_bytes + (ulong) t*s.row_bytes;
        device const float * x = s.x + e*s.x_stride;
        float acc = 0.0f;
        for (int ib = sgitg*16 + ix; ib < nb; ib += 64) {
            device const float4 * y4 = (device const float4 *)(x + ib*32 + it*8);
            const float4 yl0 = y4[0], yl1 = y4[1], yh0 = y4[4], yh1 = y4[5];
            device const block_mxfp4 & xb = *((device const block_mxfp4 *) row + ib);
            device const uint8_t  * q2 = (device const uint8_t *)(xb.qs + 8*it);
            device const uint32_t * pw = (device const uint32_t *)((ulong) q2 & ~3ul);
            const uint sh = ((uint)(ulong) q2 & 3u)*8;
            const uint32_t A = pw[0], B = pw[1], C = pw[sh ? 2 : 1];
            const uint32_t w0 = (A >> sh) | ((B << 1) << (31 - sh));
            const uint32_t w1 = (B >> sh) | ((C << 1) << (31 - sh));
            const float2 l0e = e2m1_pair(w0),      l0o = e2m1_pair(w0 >> 8);
            const float2 h0e = e2m1_pair(w0 >> 4), h0o = e2m1_pair(w0 >> 12);
            const float2 l1e = e2m1_pair(w1),      l1o = e2m1_pair(w1 >> 8);
            const float2 h1e = e2m1_pair(w1 >> 4), h1o = e2m1_pair(w1 >> 12);
            const float v = (dot(float4(l0e.x, l0o.x, l0e.y, l0o.y), yl0) + dot(float4(l1e.x, l1o.x, l1e.y, l1o.y), yl1)) +
                            (dot(float4(h0e.x, h0o.x, h0e.y, h0o.y), yh0) + dot(float4(h1e.x, h1o.x, h1e.y, h1o.y), yh1));
            acc += (e8m0_to_fp32(xb.e)*16384.0f)*v;
        }
        acc = simd_sum(acc);
        if (tiisg == 0) {
            pr[sgitg*16 + e] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float y = ((pr[0] + pr[16]) + (pr[32] + pr[48]))*s.ew[0];
        for (uint e = 1; e < s.nexp; ++e) {
            y += ((pr[e] + pr[16 + e]) + (pr[32 + e] + pr[48 + e]))*s.ew[e];
        }
        s.y[t] = y;
        s.pout[t] = y*y;
    }
}

kernel void nemo_mv(
        constant nemo_mv_args & a [[buffer(0)]],
        uint   tg    [[threadgroup_position_in_grid]],
        ushort tid   [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[128];
    uint si = 0;
    while (si + 1 < a.nseg && tg >= a.seg[si + 1].tg0) {
        ++si;
    }
    constant nemo_mv_seg & s = a.seg[si];
    const uint t = tg - s.tg0;
    switch (s.type) {
        case NEMO_W_Q8_0:
            switch (s.m) {
                case 1: mv_q8<1>(s, t, sh, tid, tiisg, sgitg); break;
                case 2: mv_q8<2>(s, t, sh, tid, tiisg, sgitg); break;
                case 3: mv_q8<3>(s, t, sh, tid, tiisg, sgitg); break;
                default: mv_q8<4>(s, t, sh, tid, tiisg, sgitg); break;
            }
            break;
        case NEMO_W_F32:
            switch (s.m) {
                case 1: mv_f32<1>(s, t, sh, tid, tiisg, sgitg); break;
                case 2: mv_f32<2>(s, t, sh, tid, tiisg, sgitg); break;
                case 3: mv_f32<3>(s, t, sh, tid, tiisg, sgitg); break;
                default: mv_f32<4>(s, t, sh, tid, tiisg, sgitg); break;
            }
            break;
        case NEMO_W_Q6_K:
            switch (s.m) {
                case 1: mv_q6k<1>(s, t, sh, tid, tiisg, sgitg); break;
                case 2: mv_q6k<2>(s, t, sh, tid, tiisg, sgitg); break;
                case 3: mv_q6k<3>(s, t, sh, tid, tiisg, sgitg); break;
                default: mv_q6k<4>(s, t, sh, tid, tiisg, sgitg); break;
            }
            break;
        case NEMO_W_MXFP4: mv_mx (s, t, tiisg, sgitg);          break;
        case NEMO_W_MXFP4_SUM: mv_mx_sum(s, t, sh, tid, tiisg, sgitg); break;
    }
}

//
// gated delta product (GDP) for m tokens in order: 1 threadgroup of 256 threads per head
// conv + silu, l2 norm of q and the 3 keys, 3 delta-rule updates (decay on the first, read on the last),
// output gate silu(g), RMS norm per head, ssm_norm. States stay in registers across the tokens
//
kernel void nemo_gdp(
        constant nemo_gdp_args & a [[buffer(0)]],
        uint   h     [[threadgroup_position_in_grid]],
        ushort tid   [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float q[NEMO_GDP_D];
    threadgroup float k[NEMO_GDP_R][NEMO_GDP_D];
    threadgroup float v[NEMO_GDP_R][NEMO_GDP_V];
    threadgroup float red[8];

    // conv channels of this thread (704 per head, up to 3 per thread) and their windows
    uint  ch[3];
    short nch = 0;
    float win[3][3];
    for (uint c = tid; c < 704; c += 256) {
        uint g;
        if (c < 128) {
            g = h*NEMO_GDP_D + c;
        } else if (c < 512) {
            const uint r = (c - 128)/128, i = (c - 128)%128;
            g = NEMO_GDP_OFF_K + r*NEMO_GDP_H*NEMO_GDP_D + h*NEMO_GDP_D + i;
        } else {
            const uint r = (c - 512)/64, j = (c - 512)%64;
            g = NEMO_GDP_OFF_V + r*NEMO_GDP_H*NEMO_GDP_V + h*NEMO_GDP_V + j;
        }
        ch[nch] = g;
        win[nch][0] = a.conv_src[3*g + 0];
        win[nch][1] = a.conv_src[3*g + 1];
        win[nch][2] = a.conv_src[3*g + 2];
        nch++;
    }

    // thread: value column j, 32 keys from part*32
    const uint j    = tid/4;
    const uint part = tid%4;
    const ulong soff = (ulong) h*NEMO_GDP_D*NEMO_GDP_D + j*NEMO_GDP_D + part*32;
    float4 S[8];
    for (short mm = 0; mm < 8; ++mm) {
        S[mm] = ((device const float4 *)(a.ssm_src + soff))[mm];
    }

    for (uint t = 0; t < a.m; ++t) {
        device const float * proj = a.proj + t*NEMO_TS_PROJ;

        for (short n = 0; n < nch; ++n) {
            const uint c = tid + 256*n;
            const float x = proj[ch[n]];
            device const float * w = a.conv_w + 4*ch[n];
            const float o = win[n][0]*w[0] + win[n][1]*w[1] + win[n][2]*w[2] + x*w[3];
            win[n][0] = win[n][1];
            win[n][1] = win[n][2];
            win[n][2] = x;
            const float so = o/(1.0f + exp(-o));
            if (c < 128) {
                q[c] = so;
            } else if (c < 512) {
                k[(c - 128)/128][(c - 128)%128] = so;
            } else {
                v[(c - 512)/64][(c - 512)%64] = so;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // l2 norm: build_gdn_l2_norm = rms_norm(x, eps/n)/sqrt(n)
        if (sgitg < 4) {
            threadgroup float * vec = sgitg == 0 ? q : k[sgitg - 1];
            float x4[4];
            float ss = 0.0f;
            for (short mm = 0; mm < 4; ++mm) {
                x4[mm] = vec[tiisg + 32*mm];
                ss += x4[mm]*x4[mm];
            }
            ss = simd_sum(ss);
            const float sc = 1.0f/sqrt(ss/NEMO_GDP_D + 1e-6f/NEMO_GDP_D);
            const float sn = 1.0f/sqrt((float) NEMO_GDP_D);
            for (short mm = 0; mm < 4; ++mm) {
                vec[tiisg + 32*mm] = (x4[mm]*sc)*sn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float beta[NEMO_GDP_R];
        for (short r = 0; r < NEMO_GDP_R; ++r) {
            beta[r] = 1.0f/(1.0f + exp(-proj[NEMO_GDP_OFF_B + r*NEMO_GDP_H + h]));
        }
        const float ga = proj[NEMO_GDP_OFF_A + h] + a.dt_b[h];
        float g = select(log(1.0f + precise::exp(ga)), ga, ga > 20.0f)*a.a[h];
        if (a.decay_min < 0.0f) {
            g = clamp(g, a.decay_min, 0.0f);
        }
        const float decay = precise::exp(g);

        threadgroup const float4 * q4 = (threadgroup const float4 *)(q + part*32);
        for (short mm = 0; mm < 8; ++mm) {
            S[mm] *= decay;
        }
        for (short r = 0; r < NEMO_GDP_R; ++r) {
            threadgroup const float4 * k4 = (threadgroup const float4 *)(k[r] + part*32);
            float kd = 0.0f;
            for (short mm = 0; mm < 8; ++mm) {
                kd += dot(S[mm], k4[mm]);
            }
            kd += simd_shuffle_xor(kd, 1);
            kd += simd_shuffle_xor(kd, 2);
            const float delta = (v[r][j] - kd)*beta[r];
            for (short mm = 0; mm < 8; ++mm) {
                S[mm] += k4[mm]*delta;
            }
        }
        float o = 0.0f;
        for (short mm = 0; mm < 8; ++mm) {
            o += dot(S[mm], q4[mm]);
        }
        o += simd_shuffle_xor(o, 1);
        o += simd_shuffle_xor(o, 2);
        o *= 1.0f/sqrt((float) NEMO_GDP_D);

        // gate and RMS norm over the 64 values of the head
        const float gz = proj[NEMO_GDP_OFF_G + h*NEMO_GDP_V + j];
        const float og = o*(gz/(1.0f + exp(-gz)));
        float ss = part == 0 ? og*og : 0.0f;
        ss = simd_sum(ss);
        if (tiisg == 0) {
            red[sgitg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (short mm = 0; mm < 8; ++mm) {
            tot += red[mm];
        }
        if (part == 0) {
            const float sc = 1.0f/sqrt(tot/NEMO_GDP_V + a.eps);
            a.y[t*NEMO_TS_Y + h*NEMO_GDP_V + j] = (og*sc)*a.norm[h*NEMO_GDP_V + j];
        }

        // rollback snapshot: the states k tokens before the end
        const uint ks = a.m - 1 - t;
        if (ks >= 1 && ks < NEMO_MAX_M && a.ssm_snap[ks]) {
            for (short mm = 0; mm < 8; ++mm) {
                ((device float4 *)(a.ssm_snap[ks] + soff))[mm] = S[mm];
            }
            for (short n = 0; n < nch; ++n) {
                device float * cs = a.conv_snap[ks] + 3*ch[n];
                cs[0] = win[n][0];
                cs[1] = win[n][1];
                cs[2] = win[n][2];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (short mm = 0; mm < 8; ++mm) {
        ((device float4 *)(a.ssm_dst + soff))[mm] = S[mm];
    }
    for (short n = 0; n < nch; ++n) {
        device float * cs = a.conv_dst + 3*ch[n];
        cs[0] = win[n][0];
        cs[1] = win[n][1];
        cs[2] = win[n][2];
    }
}

// count Walsh-Hadamard transforms of size n in place (not normalized)
static void fwht_tg(threadgroup float * x, uint n, uint count, ushort tid, ushort nthr) {
    for (uint len = 1; len < n; len <<= 1) {
        for (uint b = tid; b < count*n/2; b += nthr) {
            const uint t  = b/(n/2);
            const uint bb = b%(n/2);
            const uint i0 = t*n + (bb/len)*2*len + (bb%len);
            const float u = x[i0], w = x[i0 + len];
            x[i0] = u + w;
            x[i0 + len] = u - w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// quantize 32 values with one simdgroup lane per value (ggml quantize_q8_0 semantics)
static void quant_q8_lane(float x, device char * blk, ushort lane) {
    const float amax = simd_max(fabs(x));
    const float d  = amax/127.0f;
    const float id = d != 0.0f ? 1.0f/d : 0.0f;
    if (lane == 0) {
        *((device half *) blk) = (half) d;
    }
    blk[2 + lane] = (char) round(x*id);
}

//
// attention over the cache: 1 threadgroup (256 threads) per chunk of NEMO_ATT_CHUNK cells, all 16 heads.
// The K and V rows of the chunk are loaded into threadgroup memory before use
//
kernel void nemo_attn(
        constant nemo_attn_args & a0 [[buffer(0)]],
        uint2  tg2   [[threadgroup_position_in_grid]],
        ushort2 tid2 [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const ushort tid = tid2.x;
    constexpr uint C = NEMO_ATT_CHUNK;
    const uint chunk = tg2.x, tok = tg2.y;
    nemo_attn_args a = a0;
    a.q    += tok*NEMO_TS_PROJ;
    a.mask += tok*a0.n_kv;
    a.part += tok*NEMO_TS_PART;
    if (a.sel) {
        a.sel  += tok*a0.sel_m;
        a.nsel += tok*a0.nsel_m;
    }
    threadgroup float sq[NEMO_ATT_H*NEMO_ATT_D];
    threadgroup uint  kv[C*68];            // C rows of 272 bytes
    threadgroup float sp[NEMO_ATT_H][C];
    threadgroup float xk[NEMO_ATT_D];
    threadgroup float xv[NEMO_ATT_D];

    for (uint i = tid; i < NEMO_ATT_H*NEMO_ATT_D; i += 256) {
        sq[i] = a.q[i];
    }
    const uint c0 = chunk*C;
    const uint n_cells = a.sel ? *a.nsel : a.n_kv;
    if (c0 >= n_cells) {
        // empty chunk of the selection
        if (tid < NEMO_ATT_H) {
            device float * pp = a.part + ((ulong) chunk*NEMO_ATT_H + tid)*(2 + NEMO_ATT_D);
            pp[0] = -INFINITY;
            pp[1] = 0.0f;
        }
        return;
    }
    const bool own = !a.sel && a.cell >= c0 && a.cell < c0 + C;
    if (own) {
        xk[tid] = a.k[tid];
        xv[tid] = a.v[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fwht_tg(sq, 256, NEMO_ATT_H, tid, 256);

    if (own) {
        fwht_tg(xk, 256, 1, tid, 256);
        fwht_tg(xv, 64, 4, tid, 256);
        quant_q8_lane(xk[tid]*(1.0f/16.0f), a.kc + (ulong) a.cell*272 + sgitg*34, tiisg);
        quant_q8_lane(xv[tid]*(1.0f/8.0f),  a.vc + (ulong) a.cell*272 + sgitg*34, tiisg);
        if (sgitg < 4) {
            float x[4];
            float s = 0.0f;
            for (short m = 0; m < 4; ++m) {
                x[m] = a.ik[tiisg + 32*m];
                s += x[m];
            }
            const float mean = simd_sum(s)/NEMO_IDX_D;
            float ss = 0.0f;
            for (short m = 0; m < 4; ++m) {
                x[m] -= mean;
                ss += x[m]*x[m];
            }
            const float var = simd_sum(ss)/NEMO_IDX_D;
            const float sc = 1.0f/sqrt(var + a.ln_eps);
            const uint i = tiisg + 32*sgitg;
            quant_q8_lane((a.ik[i] - mean)*sc*a.ik_w[i] + a.ik_b[i], a.ic + sgitg*34, tiisg);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    const uint nc = min(C, n_cells - c0);
    for (uint i = tid; i < nc*68; i += 256) {
        const uint jj = i/68;
        const uint cj = a.sel ? a.sel[c0 + jj] : c0 + jj;
        kv[i] = ((device const uint *)(a.kc + (ulong) cj*272))[i - jj*68];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // scores: one simdgroup per cell, lane = 8 dims; q is scaled by 1/16 here (rotation)
    const float scale = a.scale*(1.0f/16.0f);
    for (uint jj = sgitg; jj < C; jj += 8) {
        float sc[NEMO_ATT_H];
        const float mk = jj < nc ? (float) a.mask[a.sel ? a.sel[c0 + jj] : c0 + jj] : -INFINITY;
        if (mk != -INFINITY) {
            threadgroup const ushort * p = (threadgroup const ushort *)((threadgroup const char *) kv + jj*272 + (tiisg/4)*34);
            const float d = as_type<half>(p[0]);
            const short il = tiisg%4;
            const char2 c0_ = as_type<char2>(p[1 + il*4]), c1 = as_type<char2>(p[2 + il*4]);
            const char2 c2 = as_type<char2>(p[3 + il*4]), c3 = as_type<char2>(p[4 + il*4]);
            const float4 k0 = d*float4(c0_.x, c0_.y, c1.x, c1.y);
            const float4 k1 = d*float4(c2.x, c2.y, c3.x, c3.y);
            for (short hh = 0; hh < NEMO_ATT_H; ++hh) {
                threadgroup const float4 * q4 = (threadgroup const float4 *)(sq + hh*NEMO_ATT_D + tiisg*8);
                sc[hh] = simd_sum(dot(q4[0], k0) + dot(q4[1], k1))*scale + mk;
            }
        } else {
            for (short hh = 0; hh < NEMO_ATT_H; ++hh) {
                sc[hh] = -INFINITY;
            }
        }
        for (short hh = 0; hh < NEMO_ATT_H; ++hh) {
            if (hh == (short) tiisg) {
                sp[hh][jj] = sc[hh];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // V rows replace the K rows
    for (uint i = tid; i < nc*68; i += 256) {
        const uint jj = i/68;
        const uint cj = a.sel ? a.sel[c0 + jj] : c0 + jj;
        kv[i] = ((device const uint *)(a.vc + (ulong) cj*272))[i - jj*68];
    }

    // softmax statistics: simdgroup s handles heads 2s and 2s+1, lane = cell
    for (short hh = 2*sgitg; hh < 2*sgitg + 2; ++hh) {
        const float x = sp[hh][tiisg];
        const float m = simd_max(x);
        const float pv = m != -INFINITY ? exp(x - m) : 0.0f;
        sp[hh][tiisg] = pv;
        const float l = simd_sum(pv);
        if (tiisg == 0) {
            device float * pp = a.part + ((ulong) chunk*NEMO_ATT_H + hh)*(2 + NEMO_ATT_D);
            pp[0] = m;
            pp[1] = l;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // V accumulation: thread = dim
    float acc[NEMO_ATT_H];
    for (short hh = 0; hh < NEMO_ATT_H; ++hh) {
        acc[hh] = 0.0f;
    }
    const uint dd = tid;
    threadgroup const char * kvb = (threadgroup const char *) kv;
    for (uint jj = 0; jj < nc; ++jj) {
        threadgroup const char * row = kvb + jj*272 + (dd/32)*34;
        const float val = (float) *((threadgroup const half *) row)*(float) row[2 + dd%32];
        for (short hh = 0; hh < NEMO_ATT_H; ++hh) {
            acc[hh] += sp[hh][jj]*val;
        }
    }
    for (short hh = 0; hh < NEMO_ATT_H; ++hh) {
        a.part[((ulong) chunk*NEMO_ATT_H + hh)*(2 + NEMO_ATT_D) + 2 + dd] = acc[hh];
    }
}

// combine the chunks and undo the V rotation: 1 threadgroup of 256 threads per head (at most 256 chunks)
kernel void nemo_attn_comb(
        constant nemo_attn_comb_args & a0 [[buffer(0)]],
        uint2  tg2 [[threadgroup_position_in_grid]],
        ushort2 tid2 [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const ushort tid = tid2.x;
    threadgroup float xo[NEMO_ATT_D];
    threadgroup float fc[256];
    threadgroup float red[33];
    const uint hh = tg2.x;
    nemo_attn_comb_args a = a0;
    a.part += tg2.y*NEMO_TS_PART;
    a.out  += tg2.y*NEMO_TS_Y;

    // chunk statistics loaded in parallel, one chunk per thread
    float mc = -INFINITY, lc = 0.0f;
    if (tid < a.nchunk) {
        device const float * pp = a.part + ((ulong) tid*NEMO_ATT_H + hh)*(2 + NEMO_ATT_D);
        mc = pp[0];
        lc = pp[1];
    }
    float M = simd_max(mc);
    if (tiisg == 0) {
        red[sgitg] = M;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    M = red[0];
    for (short g = 1; g < 8; ++g) {
        M = max(M, red[g]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float f = mc != -INFINITY ? exp(mc - M) : 0.0f;
    fc[tid] = f;
    const float L = tg_sum(lc*f, red, tiisg, sgitg, 8);

    float o = 0.0f;
    for (uint c = 0; c < a.nchunk; ++c) {
        const float fcc = fc[c];
        if (fcc != 0.0f) {
            o += a.part[((ulong) c*NEMO_ATT_H + hh)*(2 + NEMO_ATT_D) + 2 + tid]*fcc;
        }
    }
    xo[tid] = L > 0.0f ? o/L : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fwht_tg(xo, 64, 4, tid, 256);
    a.out[hh*NEMO_ATT_D + tid] = xo[tid]*(1.0f/8.0f);
}

// hyper-connection write of row i of token k with update u; vsq gets v^2 of each read
static inline void hcw_row(constant nemo_hcw & h, uint k, uint i, float u, thread float * vsq) {
    device float * st = h.streams + k*NEMO_TS_STREAMS;
    const float s0 = st[3*i + 0], s1 = st[3*i + 1], s2 = st[3*i + 2];
    const float n0 = (h.mix[0]*s0 + h.mix[1]*s1 + h.mix[2]*s2) + h.wr[0]*u;
    const float n1 = (h.mix[3]*s0 + h.mix[4]*s1 + h.mix[5]*s2) + h.wr[1]*u;
    const float n2 = (h.mix[6]*s0 + h.mix[7]*s1 + h.mix[8]*s2) + h.wr[2]*u;
    st[3*i + 0] = n0;
    st[3*i + 1] = n1;
    st[3*i + 2] = n2;
    if (h.dbg) {
        device float * dg = h.dbg + k*NEMO_TS_STREAMS;
        dg[3*i + 0] = n0;
        dg[3*i + 1] = n1;
        dg[3*i + 2] = n2;
    }
    for (uint r = 0; r < h.nread; ++r) {
        const float v = h.rd[3*r + 0]*n0 + h.rd[3*r + 1]*n1 + h.rd[3*r + 2]*n2;
        h.xv[r][k*NEMO_TS_X + i] = v*h.norm[r][i];
        vsq[r] = v*v;
    }
}

// hyper-connection write of the 4 rows of a threadgroup for the m tokens (u in u4[4*k + row], threads 0..4m-1),
// then the per-threadgroup sums of v^2 of each token
static inline void hcw_rows4(constant nemo_hcw & h, uint tg, threadgroup const float * u4, ushort tid, ushort tiisg) {
    float p0 = 0.0f, p1 = 0.0f;
    if (tid < 4*h.m) {
        float vq[2] = { 0.0f, 0.0f };
        hcw_row(h, tid/4, 4*tg + tid%4, u4[tid], vq);
        p0 = vq[0];
        p1 = vq[1];
    }
    // sum the 4 rows of each token: lanes 4k..4k+3
    p0 += simd_shuffle_down(p0, (ushort) 2);
    p1 += simd_shuffle_down(p1, (ushort) 2);
    p0 += simd_shuffle_down(p0, (ushort) 1);
    p1 += simd_shuffle_down(p1, (ushort) 1);
    if (tid < 4*h.m && tid%4 == 0) {
        const uint k = tid/4;
        h.part[0][k*NEMO_TS_P + tg] = p0;
        if (h.nread > 1) {
            h.part[1][k*NEMO_TS_P + tg] = p1;
        }
    }
}

// Q8_0 block dot: lane il covers 8 values of the block
template<typename X4>
static inline float blk_q8(device const char * blk, X4 x4, short il) {
    device const ushort * p = (device const ushort *) blk;
    const float d = as_type<half>(p[0]);
    const char2 c0 = as_type<char2>(p[1 + il*4]), c1 = as_type<char2>(p[2 + il*4]);
    const char2 c2 = as_type<char2>(p[3 + il*4]), c3 = as_type<char2>(p[4 + il*4]);
    return d*(dot(float4(c0.x, c0.y, c1.x, c1.y), float4(x4[0])) + dot(float4(c2.x, c2.y, c3.x, c3.y), float4(x4[1])));
}

// 4 rows per threadgroup for the m tokens, the 4 simdgroups split the blocks
template<short M>
static void mv_hc_t(constant nemo_mvhc_args & a, uint tg, ushort tid, ushort tiisg, ushort sgitg, threadgroup float * sh, threadgroup float * u4) {
    constexpr short m = M;
    const int nb = a.ncols/32;
    device const char * ax = a.w + (ulong)(4*tg)*a.row_bytes;
    const short ix = tiisg/4, il = tiisg%4;
    float sum[M][4] = { { 0.0f } };
    for (int ib = sgitg*8 + ix; ib < nb; ib += 32) {
        for (short r = 0; r < 4; ++r) {
            device const ushort * p = (device const ushort *)(ax + r*a.row_bytes + ib*34);
            const float d = as_type<half>(p[0]);
            const char2 c0 = as_type<char2>(p[1 + il*4]), c1 = as_type<char2>(p[2 + il*4]);
            const char2 c2 = as_type<char2>(p[3 + il*4]), c3 = as_type<char2>(p[4 + il*4]);
            const float4 q0 = float4(c0.x, c0.y, c1.x, c1.y), q1 = float4(c2.x, c2.y, c3.x, c3.y);
            for (short k = 0; k < M; ++k) {
                device const float4 * x4 = (device const float4 *)(a.x + k*a.xm + ib*32 + il*8);
                sum[k][r] += d*(dot(q0, x4[0]) + dot(q1, x4[1]));
            }
        }
    }
    for (short k = 0; k < M; ++k) {
        for (short r = 0; r < 4; ++r) {
            const float v = simd_sum(sum[k][r]);
            if (tiisg == 0) {
                sh[16*k + 4*sgitg + r] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4*m) {
        const uint k = tid/4, r = tid%4;
        u4[tid] = (sh[16*k + r] + sh[16*k + 4 + r]) + (sh[16*k + 8 + r] + sh[16*k + 12 + r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hcw_rows4(a.h, tg, u4, tid, tiisg);
}

kernel void nemo_mv_hc(
        constant nemo_mvhc_args & a [[buffer(0)]],
        uint   tg    [[threadgroup_position_in_grid]],
        ushort tid   [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[4*4*NEMO_MAX_M];
    threadgroup float u4[4*NEMO_MAX_M];
    switch (a.h.m) {
        case 1: mv_hc_t<1>(a, tg, tid, tiisg, sgitg, sh, u4); break;
        case 2: mv_hc_t<2>(a, tg, tid, tiisg, sgitg, sh, u4); break;
        case 3: mv_hc_t<3>(a, tg, tid, tiisg, sgitg, sh, u4); break;
        default: mv_hc_t<4>(a, tg, tid, tiisg, sgitg, sh, u4); break;
    }
}

// 4 rows per threadgroup for the m tokens, the 4 simdgroups split the blocks
template<short M>
static void moe_out_t(constant nemo_moe_out_args & a, uint tg, ushort tid, ushort tiisg, ushort sgitg,
        threadgroup float * xl, threadgroup float * sh, threadgroup float * u4) {
    constexpr short m = M;

    // RMS norm of the routed latent of each token from the sums of squares of its producer, routed_norm
    for (short k = 0; k < M; ++k) {
        device const float * lp = a.lpart + k*NEMO_TS_P;
        float t = 0.0f;
        for (uint i = tid; i < a.nlpart; i += 128) {
            t += lp[i];
        }
        t = simd_sum(t);
        if (tiisg == 0) {
            sh[sgitg] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sc = 1.0f/sqrt(((sh[0] + sh[1]) + (sh[2] + sh[3]))/768 + a.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 768; i += 128) {
            xl[k*768 + i] = (a.lat[k*NEMO_TS_LAT + i]*sc)*a.norm[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const char * s0 = a.w_sh  + (ulong)(4*tg)*a.sh_row_bytes;
    device const char * l0 = a.w_lat + (ulong)(4*tg)*a.lat_row_bytes;
    const short ix = tiisg/4, il = tiisg%4;
    float sa[M][4] = { { 0.0f } };
    float sb[M][4] = { { 0.0f } };
    for (int ib = sgitg*8 + ix; ib < (int)(a.n_sh/32); ib += 32) {
        for (short r = 0; r < 4; ++r) {
            device const ushort * p = (device const ushort *)(s0 + r*a.sh_row_bytes + ib*34);
            const float d = as_type<half>(p[0]);
            const char2 c0 = as_type<char2>(p[1 + il*4]), c1 = as_type<char2>(p[2 + il*4]);
            const char2 c2 = as_type<char2>(p[3 + il*4]), c3 = as_type<char2>(p[4 + il*4]);
            const float4 q0 = float4(c0.x, c0.y, c1.x, c1.y), q1 = float4(c2.x, c2.y, c3.x, c3.y);
            for (short k = 0; k < M; ++k) {
                device const float4 * x4 = (device const float4 *)(a.h_sh + k*NEMO_TS_HSH + ib*32 + il*8);
                sa[k][r] += d*(dot(q0, x4[0]) + dot(q1, x4[1]));
            }
        }
    }
    for (int ib = sgitg*8 + ix; ib < 24; ib += 32) {
        for (short r = 0; r < 4; ++r) {
            device const ushort * p = (device const ushort *)(l0 + r*a.lat_row_bytes + ib*34);
            const float d = as_type<half>(p[0]);
            const char2 c0 = as_type<char2>(p[1 + il*4]), c1 = as_type<char2>(p[2 + il*4]);
            const char2 c2 = as_type<char2>(p[3 + il*4]), c3 = as_type<char2>(p[4 + il*4]);
            const float4 q0 = float4(c0.x, c0.y, c1.x, c1.y), q1 = float4(c2.x, c2.y, c3.x, c3.y);
            for (short k = 0; k < M; ++k) {
                threadgroup const float4 * x4 = (threadgroup const float4 *)(xl + k*768 + ib*32 + il*8);
                sb[k][r] += d*(dot(q0, x4[0]) + dot(q1, x4[1]));
            }
        }
    }
    for (short k = 0; k < M; ++k) {
        for (short r = 0; r < 4; ++r) {
            const float va = simd_sum(sa[k][r]);
            const float vb = simd_sum(sb[k][r]);
            if (tiisg == 0) {
                sh[32*k + 8*sgitg + r]     = va;
                sh[32*k + 8*sgitg + 4 + r] = vb;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4*m) {
        const uint k = tid/4, r = tid%4;
        const float shv = (sh[32*k + r]     + sh[32*k + 8 + r])  + (sh[32*k + 16 + r] + sh[32*k + 24 + r]);
        const float lat = (sh[32*k + 4 + r] + sh[32*k + 12 + r]) + (sh[32*k + 20 + r] + sh[32*k + 28 + r]);
        u4[tid] = shv + lat;
        if (!a.hc) {
            a.y[k*NEMO_TS_X + 4*tg + r] = shv + lat;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a.hc) {
        hcw_rows4(a.h, tg, u4, tid, tiisg);
    }
}

kernel void nemo_moe_out(
        constant nemo_moe_out_args & a [[buffer(0)]],
        uint   tg    [[threadgroup_position_in_grid]],
        ushort tid   [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xl[NEMO_MAX_M*768];
    threadgroup float sh[32*NEMO_MAX_M];
    threadgroup float u4[4*NEMO_MAX_M];
    switch (a.h.m) {
        case 1: moe_out_t<1>(a, tg, tid, tiisg, sgitg, xl, sh, u4); break;
        case 2: moe_out_t<2>(a, tg, tid, tiisg, sgitg, xl, sh, u4); break;
        case 3: moe_out_t<3>(a, tg, tid, tiisg, sgitg, xl, sh, u4); break;
        default: moe_out_t<4>(a, tg, tid, tiisg, sgitg, xl, sh, u4); break;
    }
}

// sum of n per-threadgroup values into out[0] (1 threadgroup of 256 threads)
kernel void nemo_sum(
        constant nemo_sum_args & a [[buffer(0)]],
        uint   tok   [[threadgroup_position_in_grid]],
        ushort tid   [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[33];
    device const float * p = a.p + tok*NEMO_TS_P;
    float t = 0.0f;
    for (uint i = tid; i < a.n; i += 256) {
        t += p[i];
    }
    t = tg_sum(t, red, tiisg, sgitg, 8);
    if (tid == 0) {
        a.out[tok] = t;
    }
    if (a.h) {
        const float sc = 1.0f/sqrt(t/NEMO_N_EMBD + a.eps);
        device float * hr = a.hrow[tok];
        for (uint i = tid; i < NEMO_N_EMBD; i += 256) {
            const float v = a.x[tok*NEMO_TS_X + i]*sc;
            a.h[tok*NEMO_TS_X + i] = v;
            if (hr) {
                hr[i] = v;
            }
        }
    }
}

kernel void nemo_prefetch(
        constant nemo_prefetch_args & a [[buffer(0)]],
        uint gid [[thread_position_in_grid]],
        uint gsz [[threads_per_grid]]) {
    float4 acc = 0.0f;
    for (uint r = 0; r < a.nr; ++r) {
        for (uint i = gid*8; i < a.n4[r]; i += gsz*8) {
            // one load per 128 bytes is enough to bring the cache line
            acc += a.p[r][i];
        }
    }
    if (acc.x == 1.2345e-30f) {
        a.sink[0] = acc.y;
    }
}

//
// indexer
//

kernel void nemo_mv_ln(
        constant nemo_mvln_args & a0 [[buffer(0)]],
        uint2  tg2   [[threadgroup_position_in_grid]],
        ushort2 tid2 [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const ushort tid = tid2.x;
    threadgroup float xs[NEMO_N_EMBD];
    threadgroup float red[33];
    threadgroup float sh[8];
    const uint tg = tg2.x;
    nemo_mvln_args a = a0;
    a.x    += tg2.y*NEMO_TS_X;
    a.part += tg2.y*NEMO_TS_P;
    a.y    += tg2.y*NEMO_TS_PROJ;

    float t = 0.0f;
    for (uint i = tid; i < a.npart; i += 128) {
        t += a.part[i];
    }
    // npart 0: the input is already normalized
    const float ts = tg_sum(t, red, tiisg, sgitg, 4);
    const float rs = a.npart ? 1.0f/sqrt(ts/NEMO_N_EMBD + a.eps) : 1.0f;
    float sum = 0.0f;
    for (uint i = tid; i < NEMO_N_EMBD; i += 128) {
        const float v = a.x[i]*rs;
        xs[i] = v;
        sum += v;
    }
    const float mean = tg_sum(sum, red, tiisg, sgitg, 4)/NEMO_N_EMBD;
    float ss = 0.0f;
    for (uint i = tid; i < NEMO_N_EMBD; i += 128) {
        const float d = xs[i] - mean;
        ss += d*d;
    }
    const float r = 1.0f/sqrt(tg_sum(ss, red, tiisg, sgitg, 4)/NEMO_N_EMBD + a.ln_eps);
    for (uint i = tid; i < NEMO_N_EMBD; i += 128) {
        xs[i] = (xs[i] - mean)*r*a.ln_w[i] + a.ln_b[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nb = a.ncols/32;
    device const char * ax0 = a.w + (ulong)(2*tg)*a.row_bytes;
    device const char * ax1 = ax0 + a.row_bytes;
    const short ix = tiisg/4, il = tiisg%4;
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int ib = sgitg*8 + ix; ib < nb; ib += 32) {
        threadgroup const float4 * x4 = (threadgroup const float4 *)(xs + ib*32 + il*8);
        sum0 += blk_q8(ax0 + ib*34, x4, il);
        sum1 += blk_q8(ax1 + ib*34, x4, il);
    }
    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (tiisg == 0) {
        sh[2*sgitg + 0] = sum0;
        sh[2*sgitg + 1] = sum1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2) {
        a.y[2*tg + tid] = (sh[tid] + sh[2 + tid]) + (sh[4 + tid] + sh[6 + tid]);
    }
}

// order preserving map of a float to a uint
static inline uint f2key(float f) {
    const uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

kernel void nemo_idx_score(
        constant nemo_idx_args & a0 [[buffer(0)]],
        uint2  tg2   [[threadgroup_position_in_grid]],
        ushort2 tid2 [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const ushort tid = tid2.x;
    threadgroup float sq[4*NEMO_IDX_D];
    threadgroup float xk[NEMO_ATT_D];
    threadgroup float xv[NEMO_ATT_D];
    threadgroup atomic_uint lh[4096];
    const uint tg = tg2.x, tok = tg2.y;
    nemo_idx_args a = a0;
    a.q      += tok*NEMO_TS_PROJ;
    a.wh     += tok*NEMO_TS_PROJ;
    a.mask   += tok*a0.n_kv;
    a.scores += tok*a0.s_m;
    a.hist   += tok*a0.h_m;

    for (uint i = tid; i < 4096; i += 256) {
        atomic_store_explicit(&lh[i], 0u, memory_order_relaxed);
    }
    for (uint i = tid; i < 4*NEMO_IDX_D; i += 256) {
        sq[i] = a.q[i];
    }
    const uint c0 = tg*256;
    const bool own = a.cell >= c0 && a.cell < c0 + 256;
    if (own) {
        xk[tid] = a.k[tid];
        xv[tid] = a.v[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (own) {
        // store the new token: K and V rotated and quantized, indexer key LayerNorm + q8_0
        fwht_tg(xk, 256, 1, tid, 256);
        fwht_tg(xv, 64, 4, tid, 256);
        quant_q8_lane(xk[tid]*(1.0f/16.0f), a.kc + (ulong) a.cell*272 + sgitg*34, tiisg);
        quant_q8_lane(xv[tid]*(1.0f/8.0f),  a.vc + (ulong) a.cell*272 + sgitg*34, tiisg);
        if (sgitg < 4) {
            float x[4];
            float s = 0.0f;
            for (short m = 0; m < 4; ++m) {
                x[m] = a.ik[tiisg + 32*m];
                s += x[m];
            }
            const float mean = simd_sum(s)/NEMO_IDX_D;
            float ss = 0.0f;
            for (short m = 0; m < 4; ++m) {
                x[m] -= mean;
                ss += x[m]*x[m];
            }
            const float var = simd_sum(ss)/NEMO_IDX_D;
            const float sc = 1.0f/sqrt(var + a.ln_eps);
            const uint i = tiisg + 32*sgitg;
            quant_q8_lane((a.ik[i] - mean)*sc*a.ik_w[i] + a.ik_b[i], a.keys + (ulong) a.cell*136 + sgitg*34, tiisg);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    const uint j = c0 + tid;
    if (j < a.n_kv) {
        const float mk = (float) a.mask[j];
        float score = -INFINITY;
        if (mk != -INFINITY) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            device const char * row = a.keys + (ulong) j*136;
            for (short b = 0; b < 4; ++b) {
                device const ushort * p = (device const ushort *)(row + b*34);
                const float d = as_type<half>(p[0]);
                float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                for (short i = 0; i < 16; ++i) {
                    const char2 c = as_type<char2>(p[1 + i]);
                    const uint o = b*32 + 2*i;
                    e0 += c.x*sq[0*NEMO_IDX_D + o] + c.y*sq[0*NEMO_IDX_D + o + 1];
                    e1 += c.x*sq[1*NEMO_IDX_D + o] + c.y*sq[1*NEMO_IDX_D + o + 1];
                    e2 += c.x*sq[2*NEMO_IDX_D + o] + c.y*sq[2*NEMO_IDX_D + o + 1];
                    e3 += c.x*sq[3*NEMO_IDX_D + o] + c.y*sq[3*NEMO_IDX_D + o + 1];
                }
                d0 += d*e0; d1 += d*e1; d2 += d*e2; d3 += d*e3;
            }
            score = max(d0, 0.0f)*(a.wh[0]*a.wscale);
            score += max(d1, 0.0f)*(a.wh[1]*a.wscale);
            score += max(d2, 0.0f)*(a.wh[2]*a.wscale);
            score += max(d3, 0.0f)*(a.wh[3]*a.wscale);
            score += mk;
            atomic_fetch_add_explicit(&lh[f2key(score) >> 20], 1u, memory_order_relaxed);
        }
        a.scores[j] = score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 4096; i += 256) {
        const uint c = atomic_load_explicit(&lh[i], memory_order_relaxed);
        if (c) {
            atomic_fetch_add_explicit((device atomic_uint *) &a.hist[i], c, memory_order_relaxed);
        }
    }
}

// bin b such that the bins above b hold fewer than k values and the bins from b hold k or more, scanning down
// from the top; returns 0xFFFFFFFF if all the bins hold fewer than k (everything is selected). nthr threads,
// nb bins (multiple of nthr). above: count in the bins above b
static inline uint thr_bin(device const uint * hist, threadgroup const uint * lhist, uint nb, uint k, ushort tid, ushort nthr,
        ushort tiisg, ushort sgitg, threadgroup uint * scratch, thread uint & above) {
    const uint per = nb/nthr;
    uint s = 0;
    for (uint m = 0; m < per; ++m) {
        const uint b = nb - 1 - (tid*per + m);
        s += hist ? hist[b] : lhist[b];
    }
    // exclusive prefix over the threads, in scan order
    const uint ps = simd_prefix_exclusive_sum(s);
    if (tiisg == 31) {
        scratch[sgitg] = ps + s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0;
    for (ushort g = 0; g < sgitg; ++g) {
        base += scratch[g];
    }
    const uint pre = base + ps;
    if (tid == 0) {
        scratch[32] = 0xFFFFFFFFu;
        scratch[33] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pre < k && pre + s >= k) {
        uint c = pre;
        for (uint m = 0; m < per; ++m) {
            const uint b = nb - 1 - (tid*per + m);
            const uint h = hist ? hist[b] : lhist[b];
            if (c + h >= k) {
                scratch[32] = b;
                scratch[33] = c;
                break;
            }
            c += h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    above = scratch[33];
    const uint r = scratch[32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// 1024 cells per threadgroup of 256 threads
kernel void nemo_topk_collect(
        constant nemo_topk_args & a0 [[buffer(0)]],
        uint2  tg2   [[threadgroup_position_in_grid]],
        ushort2 tid2 [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const ushort tid = tid2.x;
    threadgroup uint scratch[40];
    const uint tg = tg2.x, tok = tg2.y;
    nemo_topk_args a = a0;
    a.scores += tok*a0.s_m;
    a.cand   += tok*a0.s_m;
    a.hist   += tok*a0.h_m;
    a.sel    += tok*a0.k;
    a.cnt    += tok*a0.h_m;
    uint above;
    const uint B = thr_bin(a.hist, nullptr, 4096, a.k, tid, 256, tiisg, sgitg, scratch, above);
    for (uint i = tid; i < 1024; i += 256) {
        const uint j = tg*1024 + i;
        if (j >= a.n_kv) {
            break;
        }
        const float sc = a.scores[j];
        if (sc == -INFINITY) {
            continue;
        }
        const uint bin = f2key(sc) >> 20;
        if (B == 0xFFFFFFFFu || bin > B) {
            a.sel[atomic_fetch_add_explicit((device atomic_uint *) &a.cnt[0], 1u, memory_order_relaxed)] = j;
        } else if (bin == B) {
            a.cand[atomic_fetch_add_explicit((device atomic_uint *) &a.cnt[1], 1u, memory_order_relaxed)] = j;
        }
    }
}

// 1 threadgroup of 1024 threads
kernel void nemo_topk_refine(
        constant nemo_topk_args & a0 [[buffer(0)]],
        uint   tok   [[threadgroup_position_in_grid]],
        ushort tid   [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint h2[4096];
    threadgroup uint sl[2048];
    threadgroup uint scratch[40];
    threadgroup atomic_uint nsl;
    nemo_topk_args a = a0;
    a.scores += tok*a0.s_m;
    a.cand   += tok*a0.s_m;
    a.hist   += tok*a0.h_m;
    a.sel    += tok*a0.k;
    a.cnt    += tok*a0.h_m;

    const uint n_above = a.cnt[0];
    const uint n_cand  = a.cnt[1];
    const uint need    = a.k > n_above ? min(a.k - n_above, n_cand) : 0;

    for (uint i = tid; i < 4096; i += 1024) {
        atomic_store_explicit(&h2[i], 0u, memory_order_relaxed);
    }
    for (uint i = tid; i < 2048; i += 1024) {
        sl[i] = i < n_above ? a.sel[i] : 0xFFFFFFFFu;
    }
    if (tid == 0) {
        atomic_store_explicit(&nsl, n_above, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (need > 0 && need < n_cand) {
        for (uint i = tid; i < n_cand; i += 1024) {
            atomic_fetch_add_explicit(&h2[(f2key(a.scores[a.cand[i]]) >> 8) & 0xFFFu], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint above2;
        const uint B2 = thr_bin(nullptr, (threadgroup const uint *) h2, 4096, need, tid, 1024, tiisg, sgitg, scratch, above2);
        const uint take_eq = need - above2;
        threadgroup atomic_uint * neq = (threadgroup atomic_uint *) &scratch[36];
        if (tid == 0) {
            atomic_store_explicit(neq, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n_cand; i += 1024) {
            const uint j = a.cand[i];
            const uint b2 = (f2key(a.scores[j]) >> 8) & 0xFFFu;
            bool take = b2 > B2;
            if (b2 == B2) {
                take = atomic_fetch_add_explicit(neq, 1u, memory_order_relaxed) < take_eq;
            }
            if (take) {
                sl[atomic_fetch_add_explicit(&nsl, 1u, memory_order_relaxed)] = j;
            }
        }
    } else if (need > 0) {
        for (uint i = tid; i < n_cand; i += 1024) {
            sl[n_above + i] = a.cand[i];
        }
        if (tid == 0) {
            atomic_store_explicit(&nsl, n_above + n_cand, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // bitonic sort of the 2048 slots (unused slots are 0xFFFFFFFF and go last)
    for (uint size = 2; size <= 2048; size <<= 1) {
        for (uint stride = size >> 1; stride > 0; stride >>= 1) {
            for (uint t = tid; t < 1024; t += 1024) {
                const uint i = 2*t - (t & (stride - 1));
                const uint jx = i + stride;
                const bool up = (i & size) == 0;
                const uint x = sl[i], y = sl[jx];
                if ((x > y) == up) {
                    sl[i] = y;
                    sl[jx] = x;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const uint n = min(atomic_load_explicit(&nsl, memory_order_relaxed), a.k);
    for (uint i = tid; i < 2048; i += 1024) {
        if (i < a.k) {
            a.sel[i] = sl[i];
        }
    }
    if (tid == 0) {
        a.cnt[2] = n;
    }
}

kernel void nemo_kvw(
        constant nemo_kvw_args & a [[buffer(0)]],
        uint   tok   [[threadgroup_position_in_grid]],
        ushort tid   [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float xk[NEMO_ATT_D];
    threadgroup float xv[NEMO_ATT_D];
    device const float * p = a.proj + tok*NEMO_TS_PROJ;
    const uint cell = a.cell[tok];
    xk[tid] = p[4096 + tid];
    xv[tid] = p[4352 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fwht_tg(xk, 256, 1, tid, 256);
    fwht_tg(xv, 64, 4, tid, 256);
    quant_q8_lane(xk[tid]*(1.0f/16.0f), a.kc + (ulong) cell*272 + sgitg*34, tiisg);
    quant_q8_lane(xv[tid]*(1.0f/8.0f),  a.vc + (ulong) cell*272 + sgitg*34, tiisg);
    if (sgitg < 4) {
        float x[4];
        float s = 0.0f;
        for (short m = 0; m < 4; ++m) {
            x[m] = p[4608 + tiisg + 32*m];
            s += x[m];
        }
        const float mean = simd_sum(s)/NEMO_IDX_D;
        float ss = 0.0f;
        for (short m = 0; m < 4; ++m) {
            x[m] -= mean;
            ss += x[m]*x[m];
        }
        const float var = simd_sum(ss)/NEMO_IDX_D;
        const float sc = 1.0f/sqrt(var + a.ln_eps);
        const uint i = tiisg + 32*sgitg;
        quant_q8_lane((p[4608 + i] - mean)*sc*a.ik_w[i] + a.ik_b[i], a.ic + (ulong) cell*136 + sgitg*34, tiisg);
    }
}

// rms scale of 3 values per thread over the 3072 elements (1024 threads)
static inline float vec_rs(float v0, float v1, float v2, float eps, threadgroup float * red, ushort tiisg, ushort sgitg) {
    const float ss = tg_sum(v0*v0 + v1*v1 + v2*v2, red, tiisg, sgitg, 32);
    return 1.0f/sqrt(ss/NEMO_N_EMBD + eps);
}

kernel void nemo_vec(
        constant nemo_vec_args & a [[buffer(0)]],
        uint   tok   [[threadgroup_position_in_grid]],
        ushort tid   [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[33];
    device const float * x = a.x + tok*a.xm;
    float v[3], u[3];
    for (short k = 0; k < 3; ++k) {
        v[k] = x[tid + 1024*k];
    }
    if (a.mode == 0) {
        device const float * h = a.hrow[tok];
        device float * o = a.o1 + tok*a.om;
        for (short k = 0; k < 3; ++k) {
            u[k] = h[tid + 1024*k];
        }
        const float r1 = vec_rs(v[0], v[1], v[2], a.eps, red, tiisg, sgitg);
        const float r2 = vec_rs(u[0], u[1], u[2], a.eps, red, tiisg, sgitg);
        for (short k = 0; k < 3; ++k) {
            const uint i = tid + 1024*k;
            o[i] = (v[k]*r1)*a.w1[i];
            o[NEMO_N_EMBD + i] = (u[k]*r2)*a.w2[i];
        }
        return;
    }
    if (a.mode == 1) {
        const float r = vec_rs(v[0], v[1], v[2], a.eps, red, tiisg, sgitg);
        for (short k = 0; k < 3; ++k) {
            const uint i = tid + 1024*k;
            a.o1[tok*a.om + i] = (v[k]*r)*a.w1[i];
        }
        return;
    }
    device const float * y = a.y + tok*a.ym;
    for (short k = 0; k < 3; ++k) {
        u[k] = v[k] + y[tid + 1024*k];
    }
    const float r = vec_rs(u[0], u[1], u[2], a.eps, red, tiisg, sgitg);
    for (short k = 0; k < 3; ++k) {
        const uint i = tid + 1024*k;
        a.o1[tok*a.om + i] = (u[k]*r)*a.w1[i];
        if (a.mode == 2) {
            a.o2[tok*a.om + i] = u[k];
        }
    }
    if (a.mode == 2) {
        const float rx = vec_rs(v[0], v[1], v[2], a.eps, red, tiisg, sgitg);
        for (short k = 0; k < 3; ++k) {
            const uint i = tid + 1024*k;
            a.o3[tok*a.om + i] = a.w2 ? (v[k]*rx)*a.w2[i] : (u[k]*r)*a.w1[i];
        }
    }
}
