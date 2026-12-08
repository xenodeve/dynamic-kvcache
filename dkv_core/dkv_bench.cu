/* SPDX-License-Identifier: Apache-2.0 */
/* dkv_bench.cu - standalone GPU parity + microbench harness for dkv_core.
 *
 * NOT a unit test: it needs the GPU. Compile-only during Phase 0 bring-up;
 * Worker 3 owns the device, so run it later:
 *
 *   build\dkv_bench.exe                 -> prints usage, exits 0 (no GPU touch)
 *   build\dkv_bench.exe --cuda-info     -> device properties
 *   build\dkv_bench.exe --gpu           -> encode+decode one tile, time K1..K4
 *
 * --gpu also dumps the encoded K tile so the caller can diff it against
 * dkv_cpu.dll (dequant relative <= 1e-6, same selected unit ids).
 */
#include "dkv_core.h"

#include <cuda_runtime.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(void)
{
    printf("dkv_bench: GPU parity/microbench for dkv_core (SFA16).\n");
    printf("  --cuda-info   print device properties\n");
    printf("  --gpu         run the full K1..K4 parity + rollback + 8-layer bench\n");
    printf("  --selftest    alias for --gpu (Phase 4 gate entry point)\n");
    printf("  (no args)     print this help; does not touch the GPU\n");
}

static int cuda_info(void)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) {
        printf("cuda: no devices\n");
        return 1;
    }
    for (int i = 0; i < n; ++i) {
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
        printf("device %d: %s  sm_%d%d  smem/block=%zu  smem/sm=%zu  regs/sm=%d\n",
               i, p.name, p.major, p.minor,
               (size_t)p.sharedMemPerBlock, (size_t)p.sharedMemPerMultiprocessor,
               p.regsPerMultiprocessor);
    }
    return 0;
}

static int run_gpu(void)
{
    /* Full single-shot suite: K1..K4 CPU parity, epoch-stamped rollback and
     * the 8-layer decode microbenchmark. Implemented in dkv_kernels.cu so it
     * can reach the private buffers; see dkv_gpu_selftest(). */
    printf("dkv_bench --gpu: device 0, SFA16 suite\n");
    return dkv_gpu_selftest();
}
int main(int argc, char **argv)
{
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--cuda-info")) return cuda_info();
        if (!strcmp(argv[i], "--gpu") || !strcmp(argv[i], "--selftest")) return run_gpu();
        if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { usage(); return 0; }
        fprintf(stderr, "unknown arg: %s\n", argv[i]);
        usage();
        return 2;
    }
    usage();
    return 0;
}
