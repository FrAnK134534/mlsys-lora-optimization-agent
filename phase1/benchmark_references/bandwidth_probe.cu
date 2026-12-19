#include <cuda_runtime.h>

#include <cstdio>

__global__ void copy_kernel(const float* src, float* dst, int element_count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < element_count) {
        dst[index] = src[index] * 1.000001f;
    }
}

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    const int element_count = 1 << 24;
    const int threads = 256;
    const int blocks = (element_count + threads - 1) / threads;
    const size_t bytes = sizeof(float) * static_cast<size_t>(element_count);

    float* device_src = nullptr;
    float* device_dst = nullptr;
    cudaMalloc(&device_src, bytes);
    cudaMalloc(&device_dst, bytes);

    cudaEvent_t start_event;
    cudaEvent_t stop_event;
    cudaEventCreate(&start_event);
    cudaEventCreate(&stop_event);

    cudaEventRecord(start_event);
    for (int repeat = 0; repeat < 20; ++repeat) {
        copy_kernel<<<blocks, threads>>>(device_src, device_dst, element_count);
    }
    cudaEventRecord(stop_event);
    cudaEventSynchronize(stop_event);

    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start_event, stop_event);
    double total_bytes = static_cast<double>(bytes) * 2.0 * 20.0;
    double bandwidth_gbps = total_bytes / (static_cast<double>(elapsed_ms) / 1000.0) / 1.0e9;

    std::printf(
        "{\n"
        "  \"benchmark\": \"bandwidth_probe\",\n"
        "  \"unit\": \"gbps\",\n"
        "  \"measurements\": [\n"
        "    {\n"
        "      \"bandwidth_gbps\": %.4f,\n"
        "      \"elapsed_ms\": %.6f,\n"
        "      \"bytes_moved\": %.0f\n"
        "    }\n"
        "  ],\n"
        "  \"metadata\": {\n"
        "    \"probe\": \"streaming_copy\"\n"
        "  }\n"
        "}\n",
        bandwidth_gbps,
        elapsed_ms,
        total_bytes
    );

    cudaEventDestroy(start_event);
    cudaEventDestroy(stop_event);
    cudaFree(device_src);
    cudaFree(device_dst);
    return 0;
}
