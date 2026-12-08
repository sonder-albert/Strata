// occupancy probe: compile ink_metal_codecs.metal, query maxTotalThreadsPerThreadgroup
// for the production MoE sk23 kernel entry points. No weights, no GPU time.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <string>
int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <metal dir>\n", argv[0]); return 2; }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no metal device\n"); return 2; }
        printf("[occ] device=%s\n", [[dev name] UTF8String]);
        NSString* path = [NSString stringWithFormat:@"%s/ink_metal_codecs.metal", argv[1]];
        NSString* src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
        if (!src) { fprintf(stderr, "cannot read %s\n", [path UTF8String]); return 2; }
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) { fprintf(stderr, "compile fail: %s\n", [[err localizedDescription] UTF8String]); return 2; }
        const char* names[] = {
            "ink_moe_gu_sk23", "ink_moe_gu_sk23_mm", "ink_moe_dn_sk23", "ink_moe_dn_sk23_mm",
            "ink_moe_gu_sk23_tile", "ink_moe_gu_sk23_tile_mm", "ink_moe_dn_sk23_tile", "ink_moe_dn_sk23_tile_mm",
            "ink_moe_gu_sk23_stg", "ink_moe_gu_sk23_lr", "ink_moe_plan",
        };
        printf("%-32s %8s %8s %8s\n", "kernel", "maxTT", "threadExecW", "staticLen");
        for (const char* n : names) {
            NSString* ns = [NSString stringWithUTF8String:n];
            id<MTLFunction> f = [lib newFunctionWithName:ns];
            if (!f) { printf("%-32s (absent)\n", n); continue; }
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:f error:&err];
            if (!ps) { printf("%-32s pipeline-fail: %s\n", n, [[err localizedDescription] UTF8String]); continue; }
            printf("%-32s %8lu %8lu %8lu\n", n,
                   (unsigned long)[ps maxTotalThreadsPerThreadgroup],
                   (unsigned long)[ps threadExecutionWidth],
                   (unsigned long)[ps staticThreadgroupMemoryLength]);
        }
    }
    return 0;
}
