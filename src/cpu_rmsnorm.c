#include <math.h>
#include <string.h>
#include <stdint.h>

static float f16_to_f32(unsigned short h);
static unsigned short f32_to_f16(float f);

int cpu_rmsnorm_f16(void* out, const void* x, const void* weight,
                     int B, int T, int D, float eps) {
    unsigned short* o = (unsigned short*)out;
    const unsigned short* xi = (const unsigned short*)x;
    const unsigned short* w = (const unsigned short*)weight;

    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            int offset = (b * T + t) * D;
            float ss = 0.0f;
            for (int d = 0; d < D; d++) {
                float val = f16_to_f32(xi[offset + d]);
                ss += val * val;
            }
            float inv_rms = 1.0f / sqrtf(ss / (float)D + eps);
            for (int d = 0; d < D; d++) {
                float val = f16_to_f32(xi[offset + d]);
                float wv = w ? f16_to_f32(w[d]) : 1.0f;
                o[offset + d] = f32_to_f16(val * inv_rms * wv);
            }
        }
    }
    return 0;
}
