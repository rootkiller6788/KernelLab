#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../include/akernel.h"

#define WARMUP 10
#define ITERS 100
#define B 1
#define T 2048
#define D 4096

int main(void) {
    size_t nbytes = B * T * D * sizeof(unsigned short);
    void *h_x = malloc(nbytes);
    void *h_w = malloc(D * sizeof(unsigned short));
    void *h_out = malloc(nbytes);

    srand(42);
    for (size_t i = 0; i < B * T * D; i++) ((unsigned short*)h_x)[i] = (unsigned short)(rand() & 0xFFFF);
    for (int i = 0; i < D; i++) ((unsigned short*)h_w)[i] = 0x3C00; /* 1.0f in f16 */

    for (int w = 0; w < WARMUP; w++) {
        cpu_rmsnorm_f16(h_out, h_x, h_w, B, T, D, 1e-5f);
    }

    clock_t start = clock();
    for (int i = 0; i < ITERS; i++) {
        cpu_rmsnorm_f16(h_out, h_x, h_w, B, T, D, 1e-5f);
    }
    clock_t end = clock();

    double elapsed = (double)(end - start) / CLOCKS_PER_SEC / ITERS * 1000.0;
    printf("rmsnorm  f16  B=%d T=%d D=%d  latency=%.3f ms  bandwidth=%.2f GB/s\n",
           B, T, D, elapsed,
           (nbytes * 3.0) / (elapsed / 1000.0) / 1e9);

    free(h_x);
    free(h_w);
    free(h_out);
    return 0;
}
