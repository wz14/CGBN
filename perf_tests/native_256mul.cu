#include <cstdio>
#include <cuda_runtime.h>

struct __align__(32) uint256_t {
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

// CUDA设备内联函数：256位乘法，仅保留低256位（mod 2^256）
// 这是一个利用64位乘法内在函数__umul128实现的正确版本。
__device__ __forceinline__ uint256_t mul256_mod(const uint256_t &a, const uint256_t &b) {
    uint256_t result;
    
    // 将128位操作数分解为64位段
    unsigned long long a_lo_lo = (unsigned long long)a.lo;
    unsigned long long a_lo_hi = (unsigned long long)(a.lo >> 64);
    unsigned long long a_hi_lo = (unsigned long long)a.hi;

    unsigned long long b_lo_lo = (unsigned long long)b.lo;
    unsigned long long b_lo_hi = (unsigned long long)(b.lo >> 64);
    unsigned long long b_hi_lo = (unsigned long long)b.hi;

    // 核心思想是长乘法（grade school multiplication）
    // P = (a_lo*b_lo) + (a_lo*b_hi)*2^128 + (a_hi*b_lo)*2^128 + (a_hi*b_hi)*2^256
    // 模 2^256 后，我们只关心前三项。
    
    // a.lo * b.lo 乘积，产生一个256位结果。
    unsigned long long p_lo_lo = a_lo_lo * b_lo_lo;
    unsigned long long p_lo_hi = 0;
    unsigned long long carry = 0;

    // 中间项乘法和累加
    unsigned long long temp_lo = a_lo_lo * b_lo_hi;
    unsigned long long temp_hi = a_lo_hi * b_lo_lo;

    p_lo_hi = __umul64hi(a_lo_lo, b_lo_lo); // a_lo_lo * b_lo_lo 的高64位
    p_lo_hi += temp_lo;
    carry = (p_lo_hi < temp_lo); // 检查溢出

    p_lo_hi += temp_hi;
    carry += (p_lo_hi < temp_hi); // 检查溢出

    // p_lo_hi 现在是 a.lo * b.lo 的高64位，再加上两个中间项的低64位
    // carry 是 a.lo * b.lo 完整乘积的进位
    
    // 最终结果的低128位
    result.lo = ((unsigned __int128)p_lo_hi << 64) | p_lo_lo;

    // 最终结果的高128位 (a.hi*b.lo + a.lo*b.hi) + carry from a.lo*b.lo
    unsigned long long sum_hi_lo = a_hi_lo * b_lo_lo;
    unsigned long long sum_hi_hi = __umul64hi(a_hi_lo, b_lo_lo);

    sum_hi_lo += a_lo_lo * b_hi_lo;
    if(sum_hi_lo < a_lo_lo * b_hi_lo) { // check overflow
        sum_hi_hi++;
    }

    sum_hi_hi += carry;

    result.hi = ((unsigned __int128)sum_hi_hi << 64) | sum_hi_lo;

    return result;
}

#define MUL_EACH_READ 8
#define LOOP 4  // 可调：2~16 之间试，权衡寄存器压力与吞吐

__global__ void xmp_bench_mul256_uint128_kernel_loop(const uint256_t* a,
                                                     const uint256_t* b,
                                                     uint256_t* out,
                                                     int count) {
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    // 外层以 step = LOOP*stride 走完整个数组
    for (int base = tid; base < count; base += LOOP * stride) {
        #pragma unroll
        for (int k = 0; k < LOOP; ++k) {
            int idx = base + k * stride;  // 关键：同一 k 上，warp 内线程的 idx 连续
            if (idx < count) {
                uint256_t av = a[idx];
                uint256_t bv = b[idx];
                for (int j = 0; j < MUL_EACH_READ; ++j) {
                    av = mul256_mod(av, bv);
                }
                out[idx] = av;
            }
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
    const int repeat = 200;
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

    int blocks = (count/LOOP + threads_per_block - 1) / threads_per_block;
    printf("Launching kernel with %d blocks and %d threads per block\n", blocks, threads_per_block);

    // warm up
    xmp_bench_mul256_uint128_kernel_loop<<<blocks, threads_per_block>>>(d_a, d_b, d_out, count);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    xmp_bench_mul256_uint128_kernel_loop<<<blocks, threads_per_block>>>(d_a, d_b, d_out, count);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("Time elapsed: %f ms\n, average %f ns\n", milliseconds, (milliseconds * 1e6) / count / MUL_EACH_READ);

    cudaDeviceSynchronize();

    cudaMemcpy(p_out, d_out, count * sizeof(uint256_t), cudaMemcpyDeviceToHost);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_out);

    // random check
    print_uint256(p_out[1245]);
    print_uint256(p_a[1245]);
    print_uint256(p_b[1245]);

    free(p_a);
    free(p_b);
    free(p_out);

    return 0;
}
