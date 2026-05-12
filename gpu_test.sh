#!/bin/bash
set -euo pipefail

echo "============================================"
echo " KernelLab GPU Build + Correctness Check"
echo "============================================"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"

# ---- Detect CUDA ----
if ! command -v nvcc &>/dev/null; then
    echo "ERROR: nvcc not found. Install CUDA toolkit."
    exit 1
fi

CUDA_VER=$(nvcc --version | grep "release" | awk '{print $6}' | tr -d ',')
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo "unknown")
echo "CUDA: $CUDA_VER"
echo "GPU:  $GPU_NAME"

# ---- Configure ----
echo ""
echo "[1/4] CMake configure..."
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

cmake .. -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="75;80;86;89;90" \
    -DBUILD_TESTS=ON \
    -DBUILD_BENCHMARKS=ON

# ---- Build ----
echo ""
echo "[2/4] Building..."
ninja -j"$(nproc)"

# ---- cuda-memcheck on each test ----
echo ""
echo "[3/4] Running cuda-memcheck..."

compute-sanitizer --tool memcheck ./test_cuda_vs_cpu 2>&1 | tee test_memcheck.log
if grep -q "ERROR SUMMARY: 0 errors" test_memcheck.log; then
    echo "  cuda-memcheck: PASS (0 errors)"
else
    echo "  cuda-memcheck: FAIL (see test_memcheck.log)"
    exit 1
fi

# ---- Benchmarks ----
echo ""
echo "[4/4] Running benchmarks..."
./bench_rmsnorm | tee bench_rmsnorm.log
./bench_all     | tee bench_all.log

echo ""
echo "============================================"
echo " KernelLab GPU — ALL PASS"
echo "============================================"
