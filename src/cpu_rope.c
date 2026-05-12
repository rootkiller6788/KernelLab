#include <math.h>
#include <stdint.h>

static float f16_to_f32(unsigned short h);
static unsigned short f32_to_f16(float f);

int cpu_rope_f16(void* out, const void* x, const void* cos, const void* sin,
                  int B, int T, int D) {
    unsigned short* o = (unsigned short*)out;
    const unsigned short* xi = (const unsigned short*)x;
    const float* c = (const float*)cos;
    const float* s = (const float*)sin;

    int half_d = D / 2;
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            int offset = (b * T + t) * D;
            for (int d = 0; d < half_d; d++) {
                float x0 = f16_to_f32(xi[offset + d]);
                float x1 = f16_to_f32(xi[offset + d + half_d]);
                float ct = c[t * half_d + d];
                float st = s[t * half_d + d];
                o[offset + d]              = f32_to_f16(x0 * ct - x1 * st);
                o[offset + d + half_d]     = f32_to_f16(x0 * st + x1 * ct);
            }
        }
    }
    return 0;
}
