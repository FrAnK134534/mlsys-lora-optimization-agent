#include <cuda_runtime.h>

#include <cstdio>

__global__ void no_conflict_kernel(unsigned long long* cycles_out, int iterations) {
    __shared__ int scratch[256];
    unsigned long long start = 0;
    unsigned long long stop = 0;
    if (threadIdx.x == 0) {
        start = clock64();
    }
    for (int i = 0; i < iterations; ++i) {
        scratch[threadIdx.x] = i + threadIdx.x;
    }
    if (threadIdx.x == 0) {
        stop = clock64();
        cycles_out[0] = stop - start;
    }
}

__global__ void high_conflict_kernel(unsigned long long* cycles_out, int iterations) {
    __shared__ int scratch[256];
    unsigned long long start = 0;
    unsigned long long stop = 0;
    if (threadIdx.x == 0) {
        start = clock64();
    }
    for (int i = 0; i < iterations; ++i) {
        scratch[(threadIdx.x * 32) & 255] = i + threadIdx.x;
    }
    if (threadIdx.x == 0) {
        stop = clock64();
        cycles_out[0] = stop - start;
    }
}

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    const int iterations = 1 << 16;
    unsigned long long* device_no_conflict = nullptr;
    unsigned long long* device_conflict = nullptr;
    cudaMalloc(&device_no_conflict, sizeof(unsigned long long));
    cudaMalloc(&device_conflict, sizeof(unsigned long long));

    no_conflict_kernel<<<1, 256>>>(device_no_conflict, iterations);
    high_conflict_kernel<<<1, 256>>>(device_conflict, iterations);
    cudaDeviceSynchronize();

    unsigned long long no_conflict_cycles = 0;
    unsigned long long conflict_cycles = 0;
    cudaMemcpy(&no_conflict_cycles, device_no_conflict, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(&conflict_cycles, device_conflict, sizeof(unsigned long long), cudaMemcpyDeviceToHost);

    double no_conflict_per_iter = static_cast<double>(no_conflict_cycles) / static_cast<double>(iterations);
    double conflict_per_iter = static_cast<double>(conflict_cycles) / static_cast<double>(iterations);
    double penalty_cycles = conflict_per_iter - no_conflict_per_iter;

    std::printf(
        "{\n"
        "  \"benchmark\": \"bank_conflict_probe\",\n"
        "  \"unit\": \"cycles\",\n"
        "  \"measurements\": [\n"
        "    {\n"
        "      \"penalty_cycles\": %.4f,\n"
        "      \"no_conflict_cycles\": %.4f,\n"
        "      \"conflict_cycles\": %.4f\n"
        "    }\n"
        "  ],\n"
        "  \"metadata\": {\n"
        "    \"probe\": \"shared_memory_bank_conflict\"\n"
        "  }\n"
        "}\n",
        penalty_cycles,
        no_conflict_per_iter,
        conflict_per_iter
    );

    cudaFree(device_no_conflict);
    cudaFree(device_conflict);
    return 0;
}
