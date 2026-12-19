// system level cache probe: bandwidth of reading X MB right after reading it
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <algorithm>
#include <initializer_list>
int main(int argc, char ** argv) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSString * src = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void rd(device const float4 * s [[buffer(0)]], device float * d [[buffer(1)]], constant uint & n [[buffer(2)]], uint g [[thread_position_in_grid]], uint gs [[threads_per_grid]]) {"
            " float4 a = 0; for (uint i = g; i < n; i += gs) a += s[i]; if (a.x == 1.5e-30f) d[0] = a.y; }";
        NSError * err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rd"] error:&err];
        const size_t big = (size_t) 2 << 30;
        id<MTLBuffer> b = [dev newBufferWithLength:big options:MTLResourceStorageModeShared];
        memset(b.contents, 1, big);
        id<MTLBuffer> o = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        for (double mb : { 4.0, 8.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 256.0 }) {
            const uint32_t n = (uint32_t)(mb*1e6/16);
            double best = 1e9;
            for (int rep = 0; rep < 5; ++rep) {
                // flush with a 1 GB read elsewhere, then read X twice; time the second read
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:p];
                uint32_t nf = (uint32_t)(1e9/16);
                [e setBuffer:b offset:(size_t) 1 << 30 atIndex:0]; [e setBuffer:o offset:0 atIndex:1]; [e setBytes:&nf length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(40*2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e setBuffer:b offset:0 atIndex:0]; [e setBytes:&n length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(40*2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                id<MTLCommandBuffer> cb2 = [q commandBuffer];
                id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
                [e2 setComputePipelineState:p];
                [e2 setBuffer:b offset:0 atIndex:0]; [e2 setBuffer:o offset:0 atIndex:1]; [e2 setBytes:&n length:4 atIndex:2];
                [e2 dispatchThreads:MTLSizeMake(40*2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
                best = std::min(best, cb2.GPUEndTime - cb2.GPUStartTime);
            }
            printf("%6.0f MB re-read: %7.1f GB/s (%.1f us)\n", mb, mb*1e6/best/1e9, best*1e6);
        }
    }
}
