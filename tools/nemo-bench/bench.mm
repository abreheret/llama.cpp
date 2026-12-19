// microbench for the NemoChonk decode path: matvec Q8_0 / MXFP4 bandwidth on the real shapes
// build: ./build.sh ; run: ./bench
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static inline uint64_t xs() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

static inline uint16_t f2h(float f) { __fp16 h = (__fp16) f; uint16_t u; memcpy(&u, &h, 2); return u; }
static inline float h2f(uint16_t u) { __fp16 h; memcpy(&h, &u, 2); return (float) h; }

struct mv_args { uint32_t nrows, ncols; uint64_t row_bytes; };
struct mx_args { uint32_t nrows, ncols; uint64_t row_bytes, expert_bytes; int32_t ids[16]; };

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;

static id<MTLComputePipelineState> pso(const char * name) {
    NSError * err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!f) { fprintf(stderr, "no function %s\n", name); exit(1); }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
    if (!p) { fprintf(stderr, "pso %s: %s\n", name, err.localizedDescription.UTF8String); exit(1); }
    return p;
}

// fill a Q8_0 pool: random quants, sane scales
static void fill_q8(uint8_t * p, size_t nblocks) {
    for (size_t b = 0; b < nblocks; ++b) {
        uint8_t * blk = p + b*34;
        uint16_t d = f2h(0.001f + (xs() % 1000)*1e-5f);
        memcpy(blk, &d, 2);
        for (int i = 0; i < 32; i += 8) { uint64_t r = xs(); memcpy(blk + 2 + i, &r, 8); }
    }
}

struct timing { double ms_per; double gbs; };

// run n dispatches, each on a different slice of the pool; barrier = dependent chain
template<typename F>
static timing run(id<MTLComputePipelineState> p, int n, bool barrier, size_t bytes_per, F enc_one) {
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setComputePipelineState:p];
        for (int i = 0; i < n; ++i) {
            enc_one(enc, i);
            if (barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const double t = (cb.GPUEndTime - cb.GPUStartTime)*1e3;
        if (t < best) best = t;
    }
    return { best/n, bytes_per/(best/n*1e-3)/1e9 };
}

int main(int argc, char ** argv) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        printf("device: %s, maxBufferLength %.1f GiB\n", dev.name.UTF8String, dev.maxBufferLength/1073741824.0);

        NSString * dir = [[NSString stringWithUTF8String:argv[0]] stringByDeletingLastPathComponent];
        NSString * src = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"bench.metal"] encoding:NSUTF8StringEncoding error:nil];
        NSError * err = nil;
        MTLCompileOptions * opt = [MTLCompileOptions new];
        opt.mathMode = MTLMathModeFast;
        lib = [dev newLibraryWithSource:src options:opt error:&err];
        if (!lib) { fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String); return 1; }

        // 1.25 GB pool of Q8_0 blocks
        const size_t pool_bytes = (size_t) 1250*1000*1000/34*34;
        id<MTLBuffer> pool = [dev newBufferWithLength:pool_bytes options:MTLResourceStorageModeShared];
        fill_q8((uint8_t *) pool.contents, pool_bytes/34);
        id<MTLBuffer> xb = [dev newBufferWithLength:16384*4 options:MTLResourceStorageModeShared];
        float * x = (float *) xb.contents;
        for (int i = 0; i < 16384; ++i) x[i] = ((int)(xs() % 2001) - 1000)*1e-3f;
        id<MTLBuffer> yb = [dev newBufferWithLength:(size_t)262144*4*16 options:MTLResourceStorageModeShared];

        // read ceiling
        {
            id<MTLComputePipelineState> p = pso("k_read");
            const uint32_t n4 = (uint32_t)(pool_bytes/16);
            for (int tgs : {256, 1024}) {
                timing t = run(p, 8, true, pool_bytes, [&](id<MTLComputeCommandEncoder> e, int) {
                    [e setBuffer:pool offset:0 atIndex:0];
                    [e setBuffer:yb offset:0 atIndex:1];
                    [e setBytes:&n4 length:4 atIndex:2];
                    [e dispatchThreads:MTLSizeMake(40*2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
                });
                printf("read ceiling (tg %d): %.1f GB/s\n", tgs, t.gbs);
            }
        }

        struct shape { const char * name; uint32_t rows, cols; };
        const shape shapes[] = {
            { "gdp_in 18528x3072", 18528, 3072 },
            { "output 262144x3072", 262144, 3072 },
            { "shexp_up 4096x3072", 4096, 3072 },
            { "wo 3072x1536", 3072, 1536 },
            { "ffn_down 3072x12288", 3072, 12288 },
        };

        // correctness: CPU reference for the first shape, first slice
        auto ref_row = [&](const uint8_t * w, int r, int cols) {
            const int nb = cols/32; double s = 0;
            const uint8_t * row = w + (size_t) r*nb*34;
            for (int b = 0; b < nb; ++b) {
                uint16_t dh; memcpy(&dh, row + b*34, 2); const float d = h2f(dh);
                double sb = 0; for (int i = 0; i < 32; ++i) sb += (int8_t) row[b*34 + 2 + i]*x[b*32 + i];
                s += sb*d;
            }
            return s;
        };

        const char * q8k[] = { "k_q8_ll_2_4", "k_q8_ll_4_4", "k_q8_ll_4_2", "k_q8_ll_8_2", "k_q8_us_2_4", "k_q8_us_4_4", "k_q8_us_4_2", "k_q8_us_8_2" };
        for (const shape & s : shapes) {
            const size_t row_bytes = (size_t) s.cols/32*34;
            const size_t mat_bytes = row_bytes*s.rows;
            const int nslices = (int) std::max<size_t>(1, pool_bytes/mat_bytes);
            const int n = std::max(8, std::min(200, nslices*4));
            printf("\n== %s (%.1f MB, %d slices)\n", s.name, mat_bytes/1e6, nslices);
            for (const char * kn : q8k) {
                id<MTLComputePipelineState> p = pso(kn);
                int NR0 = kn[8] - '0', NSG = kn[10] - '0';
                mv_args a = { s.rows, s.cols, row_bytes };
                auto enc = [&](id<MTLComputeCommandEncoder> e, int i) {
                    [e setBytes:&a length:sizeof(a) atIndex:0];
                    [e setBuffer:pool offset:(size_t)(i % nslices)*mat_bytes atIndex:1];
                    [e setBuffer:xb offset:0 atIndex:2];
                    [e setBuffer:yb offset:0 atIndex:3];
                    [e setThreadgroupMemoryLength:256 atIndex:0];
                    [e dispatchThreadgroups:MTLSizeMake(s.rows/NR0, 1, 1) threadsPerThreadgroup:MTLSizeMake(32*NSG, 1, 1)];
                };
                timing tc = run(p, n, true, mat_bytes, enc);
                timing tf = run(p, n, false, mat_bytes, enc);
                // check
                run(p, 1, true, mat_bytes, enc);
                double maxerr = 0; const float * y = (const float *) yb.contents;
                for (int r = 0; r < (int) s.rows; r += 997) {
                    const double ref = ref_row((const uint8_t *) pool.contents, r, s.cols);
                    maxerr = std::max(maxerr, fabs(ref - y[r])/(fabs(ref) + 1e-3));
                }
                printf("  %-14s chain %7.1f us %6.1f GB/s | free %6.1f GB/s | relerr %.1e\n", kn, tc.ms_per*1e3, tc.gbs, tf.gbs, maxerr);
            }
            // repacked upper bound (layout only, no correctness check)
            for (const char * kn : { "k_q8_rp_2_4", "k_q8_rp_4_4", "k_q8_rp_4_2" }) {
                id<MTLComputePipelineState> p = pso(kn);
                int NR = kn[8] - '0', NSG = kn[10] - '0';
                const size_t qbytes = (size_t) s.rows*s.cols, dbytes = (size_t) s.rows*(s.cols/32)*2;
                const size_t tot = qbytes + dbytes;
                const int ns = (int) std::max<size_t>(1, pool_bytes/tot);
                mv_args a = { s.rows, s.cols, (uint64_t) s.cols };
                auto enc = [&](id<MTLComputeCommandEncoder> e, int i) {
                    const size_t o = (size_t)(i % ns)*tot;
                    [e setBytes:&a length:sizeof(a) atIndex:0];
                    [e setBuffer:pool offset:o atIndex:1];
                    [e setBuffer:xb offset:0 atIndex:2];
                    [e setBuffer:yb offset:0 atIndex:3];
                    [e setBuffer:pool offset:o + qbytes atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(s.rows/(NR*NSG), 1, 1) threadsPerThreadgroup:MTLSizeMake(32*NSG, 1, 1)];
                };
                timing tc = run(p, n, true, tot, enc);
                timing tf = run(p, n, false, tot, enc);
                printf("  %-14s chain %7.1f us %6.1f GB/s | free %6.1f GB/s (repacked)\n", kn, tc.ms_per*1e3, tc.gbs, tf.gbs);
            }
        }

        // MXFP4 experts: 512 experts per layer tensor, 10 used
        {
            struct mshape { const char * name; uint32_t rows, cols; };
            const mshape ms[] = { { "exp_up 10x(4096x768)", 4096, 768 }, { "exp_down 10x(768x4096)", 768, 4096 } };
            for (const mshape & s : ms) {
                const size_t row_bytes = (size_t) s.cols/32*17;
                const size_t exp_bytes = row_bytes*s.rows;
                const size_t layer_bytes = exp_bytes*512;
                const int nlayers = (int)(pool_bytes/layer_bytes);
                printf("\n== %s (%.1f MB per call, %d layer tensors)\n", s.name, exp_bytes*10/1e6, nlayers);
                for (const char * kn : { "k_mx_ll_2_2", "k_mx_ll_2_4", "k_mx_ll_4_2", "k_mx_ll_1_4" }) {
                    id<MTLComputePipelineState> p = pso(kn);
                    int NR0 = kn[8] - '0', NSG = kn[10] - '0';
                    std::vector<mx_args> args(200);
                    for (auto & a : args) {
                        a = { s.rows, s.cols, row_bytes, exp_bytes, {} };
                        for (int k = 0; k < 10; ++k) a.ids[k] = (int)(xs() % 512);
                    }
                    auto enc = [&](id<MTLComputeCommandEncoder> e, int i) {
                        [e setBytes:&args[i] length:sizeof(mx_args) atIndex:0];
                        [e setBuffer:pool offset:(size_t)(i % nlayers)*layer_bytes atIndex:1];
                        [e setBuffer:xb offset:0 atIndex:2];
                        [e setBuffer:yb offset:0 atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(s.rows/(NR0*NSG), 10, 1) threadsPerThreadgroup:MTLSizeMake(32*NSG, 1, 1)];
                    };
                    timing tc = run(p, 200, true, exp_bytes*10, enc);
                    timing tf = run(p, 200, false, exp_bytes*10, enc);
                    printf("  %-14s chain %7.1f us %6.1f GB/s | free %6.1f GB/s\n", kn, tc.ms_per*1e3, tc.gbs, tf.gbs);
                }
            }
        }
    }
    return 0;
}
