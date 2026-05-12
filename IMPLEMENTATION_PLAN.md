# KernelLab — 落地计划

## 定位

> 小而硬的 CUDA 算子实验室。不做框架，只做热路径 kernel。暴露 C ABI 给上层调用。

## 底层权力

**算子执行权** — 谁控制 kernel 选择，谁控制显存访问模式，谁控制数值精度。

## 第一版目标

实现 LLM 推理/训练热路径上的 7 个 CUDA kernel，全部通过 CPU reference 正确性验证，输出 benchmark 报告。

## 第一版算子清单

| 算子 | 优先级 | 说明 |
|---|---|---|
| `rmsnorm` | P0 | LLM 最常用 norm，替代 LayerNorm |
| `rope` | P0 | 旋转位置编码，GQA/MLA 都依赖 |
| `softmax` | P0 | 注意力分数归一化 |
| `silu` | P0 | SwiGLU 激活函数 |
| `vec_add` | P1 | 残差连接 |
| `kv_copy` | P1 | KV cache 写入 |
| `quant_dequant` | P2 | INT8/FP8 量化/反量化 |

## 里程碑

### M1: 基础设施 (Week 1)
- [ ] CMake 构建系统，支持 CUDA 编译
- [ ] C ABI 头文件 `akernel.h` 定义所有接口
- [ ] CPU reference 实现 (`cpu_rmsnorm.c` 等)
- [ ] 基础测试框架：CPU reference 自测通过

### M2: CUDA kernel v1 (Week 2-3)
- [ ] `rmsnorm.cu` — 带权重、带 eps
- [ ] `rope.cu` — 支持旋转 base、head_dim 参数
- [ ] `softmax.cu` — online safe softmax
- [ ] `silu.cu` — element-wise

### M3: 扩展 + Benchmark (Week 4)
- [ ] `vec_add.cu` / `kv_copy.cu` / `quant_dequant.cu`
- [ ] CUDA event 计时 benchmark
- [ ] CPU vs CUDA 正确性对比测试
- [ ] Benchmark 报告自动生成

## 模块说明

```
apeinx-kernels/
├── include/akernel.h        # 公共 C ABI
├── src/
│   ├── tensor.c             # 轻量 tensor metadata
│   ├── cpu_rmsnorm.c        # CPU reference
│   ├── cpu_rope.c
│   ├── cpu_softmax.c
│   └── cpu_silu.c
├── cuda/
│   ├── cuda_runtime.cu      # CUDA 上下文、stream 管理
│   ├── rmsnorm.cu
│   ├── rope.cu
│   ├── softmax.cu
│   ├── silu.cu
│   └── kv_copy.cu
├── bench/
│   ├── bench_rmsnorm.c      # 单算子 benchmark
│   └── bench_all.c          # 全算子汇总
├── tests/
│   └── test_cuda_vs_cpu.c   # CPU vs CUDA 正确性
└── CMakeLists.txt
```

## C ABI 设计原则

- 所有 kernel 通过纯 C 函数暴露
- 参数使用 `void*` + 标量，不依赖特定框架类型
- 返回值 `int`：0 成功，非 0 错误码
- 最后一个参数是 CUDA stream，`NULL` 表示默认流

```c
int ak_rmsnorm_f16(void* out, const void* x, const void* weight,
                    int B, int T, int D, float eps, void* stream);
int ak_rope_f16(void* out, const void* x, const void* cos, const void* sin,
                 int B, int T, int D, void* stream);
int ak_softmax_f16(void* out, const void* x, const void* mask,
                    int B, int H, int T, void* stream);
int ak_silu_f16(void* out, const void* x, int N, void* stream);
int ak_kv_copy_f16(void* out, const void* x,
                    int B, int H, int T, int D, void* stream);
```

## 不做什么

- 不做自动 kernel 调优（那是 Triton 的事）
- 不做框架集成（那是上层的事）
- 不做多 GPU 通信（那是 NCCL 的事）
- 不做 Python binding（让上层自己绑）

## 验收标准

- 所有 kernel: CPU vs CUDA max error < 1e-3
- cuda-memcheck 零错误
- Benchmark 报告包含: kernel name, shape, latency_us, bandwidth_gb_s, occupancy%
