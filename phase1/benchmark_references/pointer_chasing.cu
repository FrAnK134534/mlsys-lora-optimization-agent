#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

__global__ void pointer_chase_kernel(const int* data, int iterations, unsigned long long* cycles_out, int* sink) {
    int index = 0;
    unsigned long long start = clock64();
    #pragma unroll 1
    for (int i = 0; i < iterations; ++i) {
        index = data[index];
    }
    unsigned long long stop = clock64();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        cycles_out[0] = stop - start;
        sink[0] = index;
    }
}

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    const int element_count = 1 << 22;
    const int stride = 32;
    const int iterations = 1 << 20;
    std::vector<int> host_data(element_count);
    for (int index = 0; index < element_count; ++index) {
        host_data[index] = (index + stride) % element_count;
    }

    int* device_data = nullptr;
    int* device_sink = nullptr;
    unsigned long long* device_cycles = nullptr;
    cudaMalloc(&device_data, sizeof(int) * element_count);
    cudaMalloc(&device_sink, sizeof(int));
    cudaMalloc(&device_cycles, sizeof(unsigned long long));
    cudaMemcpy(device_data, host_data.data(), sizeof(int) * element_count, cudaMemcpyHostToDevice);

    pointer_chase_kernel<<<1, 1>>>(device_data, iterations, device_cycles, device_sink);
    cudaDeviceSynchronize();

    unsigned long long total_cycles = 0;
    cudaMemcpy(&total_cycles, device_cycles, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    double latency_cycles = static_cast<double>(total_cycles) / static_cast<double>(iterations);

    std::printf(
        "{\n"
        "  \"benchmark\": \"pointer_chasing_latency\",\n"
        "  \"unit\": \"cycles\",\n"
        "  \"measurements\": [\n"
        "    {\n"
        "      \"latency_cycles\": %.4f,\n"
        "      \"iterations\": %d,\n"
        "      \"working_set_bytes\": %zu,\n"
        "      \"stride_elements\": %d\n"
        "    }\n"
        "  ],\n"
        "  \"metadata\": {\n"
        "    \"probe\": \"global_pointer_chasing\"\n"
        "  }\n"
        "}\n",
        latency_cycles,
        iterations,
        sizeof(int) * host_data.size(),
        stride
    );

    cudaFree(device_data);
    cudaFree(device_sink);
    cudaFree(device_cycles);
    return 0;
}
