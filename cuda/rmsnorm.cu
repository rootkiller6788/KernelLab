#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void rmsnorm_kernel(
    half* __restrict__ out,
    const half* __restrict__ x,
    const half* __restrict__ weight,
    int B, int T, int D, float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int total_rows = B * T;
    if (row >= total_rows) return;

    int offset = row * D;

    extern __shared__ float sdata[];
    float* s_ss = sdata;
    float* s_out = sdata + blockDim.x;

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float val = __half2float(x[offset + i]);
        ss += val * val;
    }
    s_ss[tid] = ss;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_ss[tid] += s_ss[tid + stride];
        }
        __syncthreads();
    }

    float inv_rms = rsqrtf(s_ss[0] / (float)D + eps);

    for (int i = tid; i < D; i += blockDim.x) {
        float val = __half2float(x[offset + i]);
        float wv = weight ? __half2float(weight[i]) : 1.0f;
        out[offset + i] = __float2half(val * inv_rms * wv);
    }
}

extern "C" int ak_rmsnorm_f16(void* out, const void* x, const void* weight,
                               int B, int T, int D, float eps, void* stream) {
    int rows = B * T;
    int threads = 256;
    size_t smem = threads * sizeof(float) * 2;
    cudaStream_t s = stream ? (cudaStream_t)stream : 0;

    rmsnorm_kernel<<<rows, threads, smem, s>>>(
        (half*)out, (const half*)x, (const half*)weight, B, T, D, eps);
    return 0;
}
