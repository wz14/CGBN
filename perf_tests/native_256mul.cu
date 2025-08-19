#include <cstdio>
#include <cuda_runtime.h>

struct __align__(32) uint256_t {
    unsigned __int128 lo;
    unsigned __int128 hi;
};


__device__ __forceinline__ uint256_t mul256_mod(const uint256_t &a, const uint256_t &b) {
    uint256_t result;
    
    unsigned long long a_lo_lo = (unsigned long long)a.lo;
    unsigned long long a_lo_hi = (unsigned long long)(a.lo >> 64);
    unsigned long long a_hi_lo = (unsigned long long)a.hi;

    unsigned long long b_lo_lo = (unsigned long long)b.lo;
    unsigned long long b_lo_hi = (unsigned long long)(b.lo >> 64);
    unsigned long long b_hi_lo = (unsigned long long)b.hi;

    unsigned long long p_lo_lo = a_lo_lo * b_lo_lo;
    unsigned long long p_lo_hi = 0;
    unsigned long long carry = 0;

    unsigned long long temp_lo = a_lo_lo * b_lo_hi;
    unsigned long long temp_hi = a_lo_hi * b_lo_lo;

    p_lo_hi = __umul64hi(a_lo_lo, b_lo_lo); 
    p_lo_hi += temp_lo;
    carry = (p_lo_hi < temp_lo); 

    p_lo_hi += temp_hi;
    carry += (p_lo_hi < temp_hi);

    result.lo = ((unsigned __int128)p_lo_hi << 64) | p_lo_lo;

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
#define LOOP 4  

__global__ void xmp_bench_mul256_uint128_kernel_loop(const uint256_t* a,
                                                     const uint256_t* b,
                                                     uint256_t* out,
                                                     int count) {
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (int base = tid; base < count; base += LOOP * stride) {
        #pragma unroll
        for (int k = 0; k < LOOP; ++k) {
            int idx = base + k * stride;  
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



void print_uint256(const uint256_t& x) {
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

    printf("Initialize random input data\n");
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
