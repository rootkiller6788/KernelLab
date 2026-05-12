#include <math.h>
#include <stdint.h>

static float f16_to_f32(unsigned short h);
static unsigned short f32_to_f16(float f);

int cpu_silu_f16(void* out, const void* x, int N) {
    unsigned short* o = (unsigned short*)out;
    const unsigned short* xi = (const unsigned short*)x;

    for (int i = 0; i < N; i++) {
        float val = f16_to_f32(xi[i]);
        float sig = 1.0f / (1.0f + expf(-val));
        o[i] = f32_to_f16(val * sig);
    }
    return 0;
}
