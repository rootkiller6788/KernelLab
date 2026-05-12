#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef enum {
    DType_F16,
    DType_F32,
    DType_I32,
    DType_I8,
} DType;

static size_t dtype_size(DType dtype) {
    switch (dtype) {
        case DType_F16: return 2;
        case DType_F32: return 4;
        case DType_I32: return 4;
        case DType_I8:  return 1;
        default:        return 0;
    }
}

static float f16_to_f32(unsigned short h) {
    unsigned sign = (h >> 15) & 1;
    unsigned exp  = (h >> 10) & 0x1F;
    unsigned mant = h & 0x3FF;
    float v;
    if (exp == 0) {
        if (mant == 0) {
            v = 0.0f;
        } else {
            v = ldexpf((float)mant, -24);
        }
    } else if (exp == 31) {
        v = mant ? NAN : INFINITY;
    } else {
        v = ldexpf((float)(mant + 1024), exp - 25);
    }
    return sign ? -v : v;
}

static unsigned short f32_to_f16(float f) {
    if (f != f) return 0x7E00;
    union { float f; unsigned u; } bits = {f};
    unsigned sign = (bits.u >> 16) & 0x8000;
    unsigned exp  = (bits.u >> 23) & 0xFF;
    unsigned mant = bits.u & 0x7FFFFF;
    if (exp == 0) return (unsigned short)sign;
    if (exp == 0xFF) {
        if (mant) return (unsigned short)(sign | 0x7E00);
        return (unsigned short)(sign | 0x7C00);
    }
    int e = (int)exp - 127 + 15;
    if (e >= 31) return (unsigned short)(sign | 0x7C00);
    if (e <= 0) {
        if (e > -10) {
            mant = (mant | 0x800000) >> (1 - e);
            mant += (mant & 1) && ((mant >> 1) & 1);
            mant >>= 1;
            return (unsigned short)(sign | mant);
        }
        return (unsigned short)sign;
    }
    mant += 0x1000; /* rounding */
    if (mant & 0x80000000) { mant = 0; e++; }
    return (unsigned short)(sign | (e << 10) | ((mant >> 13) & 0x3FF));
}
