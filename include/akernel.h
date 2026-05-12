#ifndef AKERNEL_H
#define AKERNEL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

int ak_rmsnorm_f16(void* out, const void* x, const void* weight,
                   int B, int T, int D, float eps, void* stream);

int ak_rope_f16(void* out, const void* x, const void* cos, const void* sin,
                int B, int T, int D, void* stream);

int ak_softmax_f16(void* out, const void* x, const void* mask,
                   int B, int H, int T, int D, void* stream);

int ak_silu_f16(void* out, const void* x, int N, void* stream);

int ak_vec_add_f16(void* out, const void* a, const void* b, int N, void* stream);

int ak_kv_copy_f16(void* out, const void* x, int B, int H, int T, int D, void* stream);

int ak_quant_f16_to_i8(void* out, const void* x, int N, float scale, void* stream);

int ak_dequant_i8_to_f16(void* out, const void* x, int N, float scale, void* stream);

int ak_cuda_init(void);

void ak_cuda_cleanup(void);

int cpu_rmsnorm_f16(void* out, const void* x, const void* weight,
                    int B, int T, int D, float eps);

int cpu_rope_f16(void* out, const void* x, const void* cos, const void* sin,
                 int B, int T, int D);

int cpu_softmax_f16(void* out, const void* x, const void* mask,
                    int B, int H, int T, int D);

int cpu_silu_f16(void* out, const void* x, int N);

#ifdef __cplusplus
}
#endif

#endif
