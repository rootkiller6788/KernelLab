#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== KernelLab Quick GPU Test ==="

# Build (incremental)
cd "$SCRIPT_DIR/build" 2>/dev/null || {
    mkdir -p "$SCRIPT_DIR/build"
    cd "$SCRIPT_DIR/build"
    cmake .. -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON
}
ninja -j"$(nproc)"

# Run correctness test
echo ""
echo "--- Correctness (CPU vs CUDA) ---"
./test_cuda_vs_cpu
RC=$?

# memcheck
echo ""
echo "--- cuda-memcheck ---"
compute-sanitizer --tool memcheck ./test_cuda_vs_cpu 2>&1 | tail -5

if [ $RC -eq 0 ]; then
    echo ""
    echo "=== PASS ==="
else
    echo ""
    echo "=== FAIL ($RC) ==="
    exit $RC
fi
