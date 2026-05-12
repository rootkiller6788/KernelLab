#include <math.h>
#include <float.h>
#include <stdint.h>

static float f16_to_f32(unsigned short h);
static unsigned short f32_to_f16(float f);

int cpu_softmax_f16(void* out, const void* x, const void* mask,
                     int B, int H, int T, int D) {
    unsigned short* o = (unsigned short*)out;
    const unsigned short* xi = (const unsigned short*)x;
    const float* m = (const float*)mask;

    for (int b = 0; b < B; b++) {
        for (int h = 0; h < H; h++) {
            int offset = ((b * H + h) * T) * D;
            float max_val = -FLT_MAX;
            for (int i = 0; i < T; i++) {
                float val = f16_to_f32(xi[offset + i]);
                if (m) val += m[b * H * T + h * T + i];
                if (val > max_val) max_val = val;
            }
            float sum = 0.0f;
            for (int i = 0; i < T; i++) {
                float val = f16_to_f32(xi[offset + i]);
                if (m) val += m[b * H * T + h * T + i];
                float e = expf(val - max_val);
                o[offset + i] = f32_to_f16(e);
                sum += e;
            }
            float inv_sum = 1.0f / (sum + 1e-30f);
            for (int i = 0; i < T; i++) {
                float e = f16_to_f32(o[offset + i]);
                o[offset + i] = f32_to_f16(e * inv_sum);
            }
        }
    }
    return 0;
}
