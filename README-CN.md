# KernelLab (算子实验室)

> 小而硬的 CUDA 算子实验室，聚焦 AI 热路径上的核心 kernel。

KernelLab 提供针对 LLM 推理和训练中最关键算子的手写 CUDA C++ kernel。所有 kernel 通过纯 C ABI 暴露，可被 Rust、Python、C 或任何支持 FFI 的语言调用。

## 底层权力

**算子执行权** — 谁控制 kernel 选择，谁控制显存访问模式，谁控制数值精度。

## 第一版算子

| 算子 | 说明 |
|---|---|
| `rmsnorm` | 均方根归一化（LLM 标配） |
| `rope` | 旋转位置编码 |
| `softmax` | Online safe softmax，支持 mask |
| `silu` | SiLU / SwiGLU 激活函数 |
| `vec_add` | 逐元素向量加法（残差连接） |
| `kv_copy` | KV cache 写入 |
| `quant_dequant` | INT8/FP8 量化工具 |

## C ABI 接口

```c
int ak_rmsnorm_f16(void* out, const void* x, const void* weight,
                   int B, int T, int D, float eps, void* stream);
int ak_rope_f16(void* out, const void* x, const void* cos, const void* sin,
                int B, int T, int D, void* stream);
int ak_softmax_f16(void* out, const void* x, const void* mask,
                   int B, int H, int T, int D, void* stream);
int ak_silu_f16(void* out, const void* x, int N, void* stream);
int ak_kv_copy_f16(void* out, const void* x,
                    int B, int H, int T, int D, void* stream);
```

## 构建

```bash
mkdir build && cd build
cmake .. -G Ninja
ninja
```

## 测试

```bash
cd build && ctest
```

## 技术栈

| 层 | 选型 |
|---|---|
| 语言 | C11 + CUDA C++ |
| 构建 | CMake + Ninja |
| 测试 | CTest + cuda-memcheck |
| Benchmark | CUDA events |

## 项目结构

```
apeinx-kernels/
├── include/akernel.h        # 公共 C ABI 头文件
├── src/                     # CPU reference 实现
├── cuda/                    # CUDA GPU kernel 实现
├── bench/                   # 微 benchmark
├── tests/                   # 正确性测试（CPU vs CUDA）
└── CMakeLists.txt
```

## 与其他项目的关系

```
KernelLab (C ABI / libakernel.so)
    ↑
ApeinxRT-Core (Rust, 通过 FFI 调用)
    ↑
Apeinx-IR (编译 .apxir → plan.json，被 RT-Core 消费)
    ↑
ApexTrain-Core (消费 RT-Core 输出的 trace.jsonl)
```

## License

待定
