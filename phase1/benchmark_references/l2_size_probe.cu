#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

__global__ void pointer_chase_kernel(const int* data, int iterations, unsigned long long* cycles_out) {
    int index = 0;
    unsigned long long start = clock64();
    #pragma unroll 1
    for (int i = 0; i < iterations; ++i) {
        index = data[index];
    }
    unsigned long long stop = clock64();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        cycles_out[0] = stop - start + static_cast<unsigned long long>(index == -1);
    }
}

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    const int iterations = 1 << 18;
    double baseline_latency = 0.0;
    int estimated_kb = 0;
    std::vector<int> sizes_kb;
    std::vector<double> latencies;

    for (int size_kb = 32; size_kb <= 32768; size_kb *= 2) {
        int element_count = (size_kb * 1024) / static_cast<int>(sizeof(int));
        std::vector<int> host_data(element_count);
        for (int index = 0; index < element_count; ++index) {
            host_data[index] = (index + 32) % element_count;
        }

        int* device_data = nullptr;
        unsigned long long* device_cycles = nullptr;
        cudaMalloc(&device_data, sizeof(int) * element_count);
        cudaMalloc(&device_cycles, sizeof(unsigned long long));
        cudaMemcpy(device_data, host_data.data(), sizeof(int) * element_count, cudaMemcpyHostToDevice);

        pointer_chase_kernel<<<1, 1>>>(device_data, iterations, device_cycles);
        cudaDeviceSynchronize();

        unsigned long long cycles = 0;
        cudaMemcpy(&cycles, device_cycles, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        double latency = static_cast<double>(cycles) / static_cast<double>(iterations);
        sizes_kb.push_back(size_kb);
        latencies.push_back(latency);

        if (baseline_latency == 0.0) {
            baseline_latency = latency;
        }
        if (estimated_kb == 0 && latency > baseline_latency * 1.6) {
            estimated_kb = size_kb / 2;
        }

        cudaFree(device_data);
        cudaFree(device_cycles);
    }

    if (estimated_kb == 0) {
        estimated_kb = sizes_kb.back();
    }

    std::printf(
        "{\n"
        "  \"benchmark\": \"l2_size_probe\",\n"
        "  \"unit\": \"kb\",\n"
        "  \"measurements\": [\n"
        "    {\n"
        "      \"estimated_l2_kb\": %d\n"
        "    }\n"
        "  ],\n"
        "  \"metadata\": {\n"
        "    \"sweep_points\": %zu\n"
        "  }\n"
        "}\n",
        estimated_kb,
        sizes_kb.size()
    );
    return 0;
}
