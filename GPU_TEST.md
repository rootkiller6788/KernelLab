# GPU Test Instructions

## Prerequisites

- NVIDIA GPU (Compute Capability >= 7.5)
- CUDA Toolkit 12.x
- CMake >= 3.20
- Ninja

## Quick Test (1 min)

```bash
cd KernelLab
bash quick_gpu_check.sh
```

This builds, runs correctness tests (CPU vs CUDA), and runs cuda-memcheck.

## Full Test Suite (5 min)

```bash
cd KernelLab
bash gpu_test.sh
```

Runs:
1. CMake configure
2. ninja build (all kernels)
3. cuda-memcheck on each test binary
4. rmsnorm benchmark
5. all-op benchmark summary

## Expected Output

```
=== KernelLab Quick GPU Test ===

--- Correctness (CPU vs CUDA) ---
KernelLab correctness tests

  rmsnorm: PASS
  softmax: PASS

Result: 0 test(s) failed

--- cuda-memcheck ---
ERROR SUMMARY: 0 errors

=== PASS ===
```

## Manual Test

```bash
cd KernelLab/build

# Correctness
./test_cuda_vs_cpu

# cuda-memcheck
compute-sanitizer --tool memcheck ./test_cuda_vs_cpu

# Benchmark single op
./bench_rmsnorm

# Benchmark all ops
./bench_all

# Kernel profiling
nvprof --print-gpu-trace ./test_cuda_vs_cpu  # older CUDA
nsys nvprof ./test_cuda_vs_cpu               # CUDA 11+
```

## Acceptance Criteria

- [ ] `cmake .. -G Ninja` succeeds
- [ ] `ninja` compiles with 0 errors
- [ ] `./test_cuda_vs_cpu` returns 0
- [ ] `compute-sanitizer --tool memcheck ./test_cuda_vs_cpu` reports 0 errors
- [ ] `./bench_all` prints benchmark report table
- [ ] CPU vs CUDA max error < 1e-2 for each op
