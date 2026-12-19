// microbench: matvec Q8_0 / MXFP4 for the NemoChonk decode path
#include <metal_stdlib>
using namespace metal;

struct block_q8_0 { half d; int8_t qs[32]; };
struct block_mxfp4 { uint8_t e; uint8_t qs[16]; };

struct mv_args {
    uint nrows;     // rows of W
    uint ncols;     // elements per row
    ulong row_bytes;
};

kernel void k_read(device const float4 * src [[buffer(0)]], device float * dst [[buffer(1)]],
                   constant uint & n4 [[buffer(2)]],
                   uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    float4 a0 = 0, a1 = 0;
    uint i = gid;
    for (; i + gsz < n4; i += 2*gsz) { a0 += src[i]; a1 += src[i + gsz]; }
    if (i < n4) a0 += src[i];
    const float s = dot(a0 + a1, float4(1));
    if (s == 1234.5f) dst[gid] = s;
}

// --- llama.cpp style: NR0 rows per threadgroup, NSG simdgroups split the blocks of the row
template<short NR0, short NSG>
kernel void k_q8_ll(constant mv_args & a [[buffer(0)]], device const char * w [[buffer(1)]],
                    device const float * x [[buffer(2)]], device float * y [[buffer(3)]],
                    threadgroup float * sh [[threadgroup(0)]],
                    uint tg [[threadgroup_position_in_grid]],
                    ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int nb = a.ncols/32;
    const int r0 = tg*NR0;
    device const block_q8_0 * ax[NR0];
    for (short r = 0; r < NR0; ++r) ax[r] = (device const block_q8_0 *)(w + (ulong)(r0 + r)*a.row_bytes);
    float sumf[NR0] = { 0.f };
    const short ix = tiisg/4, il = tiisg%4;
    const int ib0 = sgitg*8 + ix;
    device const float * yb = x + ib0*32 + il*8;
    for (int ib = ib0; ib < nb; ib += NSG*8) {
        float yl[8];
        for (short i = 0; i < 8; ++i) yl[i] = yb[i];
        for (short r = 0; r < NR0; ++r) {
            device const int8_t * qs = ax[r][ib].qs + il*8;
            float sq = 0.f;
            for (short i = 0; i < 8; ++i) sq += qs[i]*yl[i];
            sumf[r] += sq*ax[r][ib].d;
        }
        yb += NSG*8*32;
    }
    for (short r = 0; r < NR0; ++r) {
        const float s = simd_sum(sumf[r]);
        if (tiisg == 0) sh[sgitg*NR0 + r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg < NR0) {
        float t = 0.f;
        for (short s = 0; s < NSG; ++s) t += sh[s*NR0 + tiisg];
        y[r0 + tiisg] = t;
    }
}

// --- same split, but the 8 quants are read as 4 aligned ushorts
template<short NR0, short NSG>
kernel void k_q8_us(constant mv_args & a [[buffer(0)]], device const char * w [[buffer(1)]],
                    device const float * x [[buffer(2)]], device float * y [[buffer(3)]],
                    threadgroup float * sh [[threadgroup(0)]],
                    uint tg [[threadgroup_position_in_grid]],
                    ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int nb = a.ncols/32;
    const int r0 = tg*NR0;
    device const char * ax[NR0];
    for (short r = 0; r < NR0; ++r) ax[r] = w + (ulong)(r0 + r)*a.row_bytes;
    float sumf[NR0] = { 0.f };
    const short ix = tiisg/4, il = tiisg%4;
    const int ib0 = sgitg*8 + ix;
    device const float4 * yb = (device const float4 *)(x + ib0*32 + il*8);
    for (int ib = ib0; ib < nb; ib += NSG*8) {
        const float4 y0 = yb[0], y1 = yb[1];
        for (short r = 0; r < NR0; ++r) {
            device const ushort * p = (device const ushort *)(ax[r] + ib*34);
            const float d = as_type<half>(p[0]);
            const ushort u0 = p[1 + il*4], u1 = p[2 + il*4], u2 = p[3 + il*4], u3 = p[4 + il*4];
            const char2 c0 = as_type<char2>(u0), c1 = as_type<char2>(u1), c2 = as_type<char2>(u2), c3 = as_type<char2>(u3);
            const float4 q0 = float4(c0.x, c0.y, c1.x, c1.y);
            const float4 q1 = float4(c2.x, c2.y, c3.x, c3.y);
            sumf[r] += d*(dot(q0, y0) + dot(q1, y1));
        }
        yb += NSG*8*8;
    }
    for (short r = 0; r < NR0; ++r) {
        const float s = simd_sum(sumf[r]);
        if (tiisg == 0) sh[sgitg*NR0 + r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg < NR0) {
        float t = 0.f;
        for (short s = 0; s < NSG; ++s) t += sh[s*NR0 + tiisg];
        y[r0 + tiisg] = t;
    }
}

// --- repacked layout (upper bound): qs as a dense int8 matrix, scales apart. a lane reads 16 bytes
// rows of NR per simdgroup, NSG simdgroups per threadgroup, each simdgroup does whole rows
template<short NR, short NSG>
kernel void k_q8_rp(constant mv_args & a [[buffer(0)]], device const char * w [[buffer(1)]],
                    device const float * x [[buffer(2)]], device float * y [[buffer(3)]],
                    device const half * dsc [[buffer(4)]],
                    uint tg [[threadgroup_position_in_grid]],
                    ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int r0 = (tg*NSG + sgitg)*NR;
    const int nc16 = a.ncols/16;
    const int nb = a.ncols/32;
    float sumf[NR] = { 0.f };
    for (int c = tiisg; c < nc16; c += 32) {
        device const float4 * xv = (device const float4 *)(x + c*16);
        const float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
        for (short r = 0; r < NR; ++r) {
            const uint4 q = *((device const uint4 *)(w + (ulong)(r0 + r)*a.ncols) + c);
            const float d = dsc[(r0 + r)*nb + c/2];
            const char4 a0 = as_type<char4>(q.x), a1 = as_type<char4>(q.y), a2 = as_type<char4>(q.z), a3 = as_type<char4>(q.w);
            sumf[r] += d*(dot(float4(a0), x0) + dot(float4(a1), x1) + dot(float4(a2), x2) + dot(float4(a3), x3));
        }
    }
    for (short r = 0; r < NR; ++r) {
        const float s = simd_sum(sumf[r]);
        if (tiisg == 0) y[r0 + r] = s;
    }
}

// --- MXFP4, llama.cpp decode, expert ids: rows of the 10 chosen experts
static inline half e2m1_dq1(uint32_t n) {
    const half c = as_type<half>(ushort((n & 7) << 9));
    return (n & 8) ? -c : c;
}
static inline float4 e2m1_lo4(uint32_t w) { return float4(e2m1_dq1(w), e2m1_dq1(w >> 8), e2m1_dq1(w >> 16), e2m1_dq1(w >> 24)); }
static inline float4 e2m1_hi4(uint32_t w) { return float4(e2m1_dq1(w >> 4), e2m1_dq1(w >> 12), e2m1_dq1(w >> 20), e2m1_dq1(w >> 28)); }
static inline float e8m0_to_fp32(uint8_t x) { uint32_t bits = x == 0 ? 0x00400000 : (uint32_t) x << 23; return as_type<float>(bits); }

struct mx_args {
    uint nrows;          // rows per expert
    uint ncols;
    ulong row_bytes;
    ulong expert_bytes;
    int ids[16];
};

template<short NR0, short NSG>
kernel void k_mx_ll(constant mx_args & a [[buffer(0)]], device const char * w [[buffer(1)]],
                    device const float * x [[buffer(2)]], device float * y [[buffer(3)]],
                    uint2 tg [[threadgroup_position_in_grid]],
                    ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int e = tg.y;
    const int first_row = (tg.x*NSG + sgitg)*NR0;
    device const char * base = w + (ulong)a.ids[e]*a.expert_bytes + (ulong)first_row*a.row_bytes;
    const int nb = a.ncols/32;
    const short ix = tiisg/2, it = tiisg%2;
    float sumf[NR0] = { 0.f };
    device const float * yb = x + ix*32 + it*8;
    for (int ib = ix; ib < nb; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;
        const float4 yl0 = y4[0], yl1 = y4[4], yl2 = y4[1], yl3 = y4[5];
        for (short row = 0; row < NR0; ++row) {
            device const block_mxfp4 & xb = *((device const block_mxfp4 *)(base + row*a.row_bytes) + ib);
            device const uint8_t * q2 = (device const uint8_t *)(xb.qs + 8*it);
            device const uint32_t * pw = (device const uint32_t *)((ulong) q2 & ~3ul);
            const uint sh = ((uint)(ulong) q2 & 3u)*8;
            const uint32_t A = pw[0], B = pw[1], C = pw[sh ? 2 : 1];
            const uint32_t w0 = (A >> sh) | ((B << 1) << (31 - sh));
            const uint32_t w1 = (B >> sh) | ((C << 1) << (31 - sh));
            float4 acc1 = yl0*e2m1_lo4(w0), acc2 = yl1*e2m1_hi4(w0), acc3 = yl2*e2m1_lo4(w1), acc4 = yl3*e2m1_hi4(w1);
            acc1 = (acc1 + acc3) + (acc2 + acc4);
            sumf[row] += (e8m0_to_fp32(xb.e)*16384.0f)*((acc1[0] + acc1[1]) + (acc1[2] + acc1[3]));
        }
        yb += 16*32;
    }
    for (short row = 0; row < NR0; ++row) {
        const float s = simd_sum(sumf[row]);
        if (tiisg == 0) y[e*a.nrows + first_row + row] = s;
    }
}

#define INST_Q8(K, NR, NSG) template [[host_name(#K "_" #NR "_" #NSG)]] kernel void K<NR, NSG>( \
    constant mv_args &, device const char *, device const float *, device float *, threadgroup float *, uint, ushort, ushort);
INST_Q8(k_q8_ll, 2, 4)
INST_Q8(k_q8_ll, 4, 4)
INST_Q8(k_q8_ll, 4, 2)
INST_Q8(k_q8_ll, 8, 2)
INST_Q8(k_q8_us, 2, 4)
INST_Q8(k_q8_us, 4, 4)
INST_Q8(k_q8_us, 4, 2)
INST_Q8(k_q8_us, 8, 2)

#define INST_RP(NR, NSG) template [[host_name("k_q8_rp_" #NR "_" #NSG)]] kernel void k_q8_rp<NR, NSG>( \
    constant mv_args &, device const char *, device const float *, device float *, device const half *, uint, ushort, ushort);
INST_RP(2, 4)
INST_RP(4, 4)
INST_RP(4, 2)

#define INST_MX(NR, NSG) template [[host_name("k_mx_ll_" #NR "_" #NSG)]] kernel void k_mx_ll<NR, NSG>( \
    constant mx_args &, device const char *, device const float *, device float *, uint2, ushort, ushort);
INST_MX(2, 2)
INST_MX(2, 4)
INST_MX(4, 2)
INST_MX(1, 4)
