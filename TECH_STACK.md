# KernelLab — 技术栈

## 定位

最底层的算子执行权：CUDA 热路径算子实验室。

## 语言

| 层 | 语言 |
|---|---|
| Public API / tensor metadata / CPU reference | C11 |
| GPU kernels | CUDA C++ |
| Benchmark plotting / report generation (optional) | Python |

## 构建

| 工具 | 说明 |
|---|---|
| CMake | 主构建系统，原生支持 CUDA 作为一等语言 |
| Ninja | 构建加速 |
| nvcc | CUDA 编译器 |

## 测试

| 工具 | 说明 |
|---|---|
| CTest | C / CUDA 单元测试 |
| cuda-memcheck / compute-sanitizer | GPU 内存安全检查 |
| pytest (optional) | 高层次的回归测试 |

## Benchmark

| 工具 | 说明 |
|---|---|
| CUDA events | GPU 计时 |
| Custom C benchmark runner | 轻量自研 |
| Google Benchmark (optional) | 成熟 C++ microbenchmark 框架，需 C++17 |

## C ABI 约定

暴露纯 C ABI 给上层（Rust / Python / C）调用：

```c
int ak_rmsnorm_f16(
    void* out,
    const void* x,
    const void* weight,
    int B, int T, int D,
    float eps,
    void* stream
);
```

## 第一版算子

| 算子 | 文件 |
|---|---|
| rmsnorm | `cuda/rmsnorm.cu` |
| rope | `cuda/rope.cu` |
| softmax | `cuda/softmax.cu` |
| silu | `cuda/silu.cu` |
| vec_add | `cuda/` |
| kv_copy | `cuda/kv_copy.cu` |
| quant_dequant | `cuda/` |

## 公共底座复用

| 层 | 选项 |
|---|---|
| OS | Ubuntu 22.04 / 24.04 |
| GPU | NVIDIA CUDA |
| C 标准 | C11 |
| C++ 标准 | C++17 |
| CUDA | CUDA C++ |

## 关键词

`C ABI` `CUDA kernel` `CPU reference` `correctness check` `benchmark report`
