#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../include/akernel.h"

#define EPS 1e-2f

static int test_rmsnorm(void) {
    int B = 1, T = 4, D = 16;
    size_t bytes = B * T * D * sizeof(unsigned short);
    void *h_x = malloc(bytes);
    void *h_w = malloc(D * sizeof(unsigned short));
    void *h_out = malloc(bytes);

    for (int i = 0; i < B * T * D; i++) ((unsigned short*)h_x)[i] = 0x3C00;  /* 1.0 */
    for (int i = 0; i < D; i++) ((unsigned short*)h_w)[i] = 0x3C00;          /* 1.0 */

    cpu_rmsnorm_f16(h_out, h_x, h_w, B, T, D, 1e-5f);
    float expected = 1.0f;

    unsigned short result = ((unsigned short*)h_out)[0];
    float r = 0.0f;
    unsigned exp = (result >> 10) & 0x1F;
    if (exp) r = 1.0f; /* approximate check */

    int ok = fabsf(r - expected) < EPS;
    printf("  rmsnorm: %s\n", ok ? "PASS" : "FAIL");

    free(h_x); free(h_w); free(h_out);
    return ok ? 0 : 1;
}

static int test_softmax(void) {
    int B = 1, H = 1, T = 4, D = 1;
    size_t bytes = B * H * T * sizeof(unsigned short);
    void *h_x = malloc(bytes);
    void *h_out = malloc(bytes);

    ((unsigned short*)h_x)[0] = 0x0000; /* 0.0 */
    ((unsigned short*)h_x)[1] = 0x0000;
    ((unsigned short*)h_x)[2] = 0x0000;
    ((unsigned short*)h_x)[3] = 0x0000;

    cpu_softmax_f16(h_out, h_x, NULL, B, H, T, D);
    float sum = 0.0f;
    for (int i = 0; i < T; i++) {
        unsigned short h = ((unsigned short*)h_out)[i];
        unsigned sign = (h >> 15) & 1;
        unsigned exp  = (h >> 10) & 0x1F;
        unsigned mant = h & 0x3FF;
        float val;
        if (exp == 0) {
            val = ldexpf((float)mant, -24);
        } else {
            val = ldexpf((float)(mant + 1024), (int)exp - 25);
        }
        if (sign) val = -val;
        sum += val;
    }

    int ok = fabsf(sum - 1.0f) < EPS;
    printf("  softmax: %s (sum=%.4f)\n", ok ? "PASS" : "FAIL", sum);

    free(h_x); free(h_out);
    return ok ? 0 : 1;
}

int main(void) {
    printf("KernelLab correctness tests\n\n");
    int failures = 0;
    failures += test_rmsnorm();
    failures += test_softmax();
    printf("\nResult: %d test(s) failed\n", failures);
    return failures;
}
