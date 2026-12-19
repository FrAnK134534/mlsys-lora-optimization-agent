#include <cuda_runtime.h>

#include <cstdio>

__global__ void busy_fma_kernel(float* out, unsigned long long* cycles_out, int iterations) {
    float value = static_cast<float>(threadIdx.x + blockIdx.x * blockDim.x);
    unsigned long long start = 0;
    unsigned long long stop = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        start = clock64();
    }
    for (int i = 0; i < iterations; ++i) {
        value = fmaf(value, 1.000001f, 0.000001f);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        stop = clock64();
        cycles_out[0] = stop - start;
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = value;
}

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    const int threads = 256;
    const int blocks = 128;
    const int iterations = 1 << 20;
    float* device_out = nullptr;
    unsigned long long* device_cycles = nullptr;
    cudaMalloc(&device_out, sizeof(float) * threads * blocks);
    cudaMalloc(&device_cycles, sizeof(unsigned long long));

    cudaEvent_t start_event;
    cudaEvent_t stop_event;
    cudaEventCreate(&start_event);
    cudaEventCreate(&stop_event);

    cudaEventRecord(start_event);
    busy_fma_kernel<<<blocks, threads>>>(device_out, device_cycles, iterations);
    cudaEventRecord(stop_event);
    cudaEventSynchronize(stop_event);

    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start_event, stop_event);

    unsigned long long total_cycles = 0;
    cudaMemcpy(&total_cycles, device_cycles, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    double clock_mhz = static_cast<double>(total_cycles) / (static_cast<double>(elapsed_ms) * 1000.0);

    std::printf(
        "{\n"
        "  \"benchmark\": \"clock_probe\",\n"
        "  \"unit\": \"mhz\",\n"
        "  \"measurements\": [\n"
        "    {\n"
        "      \"clock_mhz\": %.4f,\n"
        "      \"elapsed_ms\": %.6f,\n"
        "      \"cycles\": %llu,\n"
        "      \"iterations\": %d\n"
        "    }\n"
        "  ],\n"
        "  \"metadata\": {\n"
        "    \"probe\": \"sustained_fma\"\n"
        "  }\n"
        "}\n",
        clock_mhz,
        elapsed_ms,
        static_cast<unsigned long long>(total_cycles),
        iterations
    );

    cudaEventDestroy(start_event);
    cudaEventDestroy(stop_event);
    cudaFree(device_out);
    cudaFree(device_cycles);
    return 0;
}
