#include <cstdio>
#include <cuda_runtime.h>

struct uint256_t {
    unsigned __int128 lo;
    unsigned __int128 hi;
};

__device__ __forceinline__ uint256_t mul256_uint128(const uint256_t& a, const uint256_t& b) {
    // 分块乘法
    unsigned __int128 AlBl = a.lo * b.lo;
    unsigned __int128 AhBl = a.hi * b.lo;
    unsigned __int128 AlBh = a.lo * b.hi;
    unsigned __int128 AhBh = a.hi * b.hi;

    uint256_t result;
    result.lo = AlBl;
    unsigned __int128 mid = AhBl + AlBh + (AlBl >> 64);
    result.hi = AhBh + (mid >> 64);
    result.lo += (mid << 64); // 低位加上中间部分
    return result;
}

#define LOOP 10

__global__ void xmp_bench_mul256_uint128_kernel_loop(const uint256_t* a, const uint256_t* b, uint256_t* out, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        uint256_t a_local[LOOP], b_local[LOOP], out_local[LOOP];
        #pragma unroll
        for (int i = 0; i < LOOP; ++i) {
            a_local[i] = a[idx + i];
            b_local[i] = b[idx + i];
        }
        #pragma unroll
        for (int i = 0; i < LOOP; ++i) {
            out_local[i] = mul256_uint128(a_local[i], b_local[i]);
        }
        #pragma unroll
        for (int i = 0; i < LOOP; ++i) {
            out[idx + i] = out_local[i];
        }
    }
}

__global__ void xmp_bench_mul256_uint128_kernel(const uint256_t* a, const uint256_t* b, uint256_t* out, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        out[idx] = mul256_uint128(a[idx], b[idx]);
    }
}

// ...existing code...

void print_uint256(const uint256_t& x) {
    // 只打印高低 128 位的十六进制
    printf("hi: 0x%016llx%016llx, lo: 0x%016llx%016llx\n",
        (unsigned long long)(x.hi >> 64), (unsigned long long)x.hi,
        (unsigned long long)(x.lo >> 64), (unsigned long long)x.lo);
}

int main() {
    printf("start over with CUDA\n");
    fflush(stdout);

    const int threads_per_block = 256;
    const int repeat = 2000;
    const int polynomial_length = 8196;
    const int count = repeat * polynomial_length;

    uint256_t* p_a = (uint256_t*)malloc(count * sizeof(uint256_t));
    uint256_t* p_b = (uint256_t*)malloc(count * sizeof(uint256_t));
    uint256_t* p_out = (uint256_t*)malloc(count * sizeof(uint256_t));
    if (!p_a || !p_b || !p_out) {
        printf("Host malloc failed\n");
        return -1;
    }

    printf("init random input data\n");
    fflush(stdout);
    for (int i = 0; i < count; ++i) {
        p_a[i].lo = i + 1;
        p_a[i].hi = i + 2;
        p_b[i].lo = i + 3;
        p_b[i].hi = i + 4;
    }

    uint256_t *d_a, *d_b, *d_out;
    if (cudaMalloc(&d_a, count * sizeof(uint256_t)) != cudaSuccess) {
        printf("cudaMalloc failed for d_a\n");
        return -1;
    } else {
        printf("cudaMalloc succeeded for d_a\n");
        fflush(stdout);
    }
    // cudaMalloc(&d_a, count * sizeof(uint256_t));
    if (cudaMalloc(&d_b, count * sizeof(uint256_t)) != cudaSuccess) {
        printf("cudaMalloc failed for d_b\n");
        return -1;
    } else {
        printf("cudaMalloc succeeded for d_b\n");
        fflush(stdout);
    }
    if (cudaMalloc(&d_out, count * sizeof(uint256_t)) != cudaSuccess) {
        printf("cudaMalloc failed for d_out\n");
        return -1;
    } else {
        printf("cudaMalloc succeeded for d_out\n");
        fflush(stdout);
    }

    cudaMemcpy(d_a, p_a, count * sizeof(uint256_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, p_b, count * sizeof(uint256_t), cudaMemcpyHostToDevice);

    int blocks = (count + threads_per_block - 1) / threads_per_block;
    printf("Launching kernel with %d blocks and %d threads per block\n", blocks, threads_per_block);

    // warm up
    xmp_bench_mul256_uint128_kernel<<<blocks, threads_per_block>>>(d_a, d_b, d_out, count);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    xmp_bench_mul256_uint128_kernel<<<blocks, threads_per_block>>>(d_a, d_b, d_out, count);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Time elapsed: %f ms\n, average %f ns\n", milliseconds, (milliseconds * 1e6) / count);

    cudaDeviceSynchronize();

    cudaMemcpy(p_out, d_out, count * sizeof(uint256_t), cudaMemcpyDeviceToHost);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_out);

    free(p_a);
    free(p_b);
    free(p_out);

    return 0;
}
