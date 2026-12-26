# SiLU And Mul 算子

## 算子定义

分离输入 SwiGLU（Qwen3 / Qwen3.5 MLP 的 `gate_proj` / `up_proj` 输出）：

```
y = silu(gate) * up
```

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `gate` / `up`：contiguous 张量，shape 相同、dtype 相同、设备相同（任意 shape，含 0-d 标量）
- 输出：新分配的同 shape / dtype / device 张量
- 舍入边界：与 `gated_activation` 一致，`silu(gate)` 先舍入回输入 dtype 再与 `up` 相乘

与 [gated_activation](../gated_activation/README.md) 的区别：`gated_activation` 面向融合的 `[gate, up]` 最后一维布局（pi0.5 的 `gate_up_proj`），`silu_and_mul` 直接接收两个独立张量（Qwen3 / Qwen3.5 的 `gate_proj` / `up_proj`）。

## 接口

- C++/CUDA 实现：[csrc/ops/silu_and_mul.cu](../../csrc/ops/silu_and_mul.cu)
- 共享激活函数头文件：[csrc/include/tinyops/activation.h](../../csrc/include/tinyops/activation.h)（`SiluFloat`）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.silu_and_mul(Tensor gate, Tensor up) -> Tensor`
- Python 封装：[tinyops/ops/silu_and_mul.py](../../tinyops/ops/silu_and_mul.py)，对外暴露 `tinyops.silu_and_mul(gate, up)`

## 设计思路

- **校验**：设备一致（CPU/CUDA）、dtype 为 `float32/float16/bfloat16` 且一致、`gate` / `up` 均 contiguous、shape 一致；`numel == 0` 时直接返回空张量。
- **128-bit 向量化**：复用 [csrc/include/tinyops/row_norm.h](../../csrc/include/tinyops/row_norm.h) 的 `RowVecTraits`：`float32` 一次处理 4 个元素（`float4`），`float16/bfloat16` 一次处理 8 个元素（`uint4` + `__half2` / `__nv_bfloat162`）；三路指针均 16 字节对齐时走向量 kernel，尾部元素在同一 kernel 内标量处理。
- **CUDA 调度**：grid-stride 循环 + `NumBlocks`（上限 65535），`kThreadsPerBlock = 256`；使用 `CUDAGuard` 与当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步，兼容 CUDA Graph。
- **CPU 路径**：逐元素标量循环，保持同样的舍入边界。

## 测试

[tests/test_silu_and_mul.py](../../tests/test_silu_and_mul.py) 覆盖（共 79 个用例）：

- `2 device × 3 dtype × 9 shape`（0-d 标量、`(1,)`、`(7,)`、`(9,)`、`(1023,)`、`(1024, 33)`、`(1<<20,)`、`((1<<20)+3,)` 等向量化与尾部路径），与 `F.silu(gate) * up` 对比，并校验输入未被修改
- 极值（`-100 ~ 100`）、空张量、非连续输入、不支持的 dtype
- 非法输入：shape 不一致、dtype 不一致、device 不一致
- `torch.ops.tinyops.silu_and_mul` 命名空间直调
- CUDA Graph capture / 多次 replay、非默认 CUDA stream

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- dtype：`float32` / `float16` / `bfloat16`
- 扫描：一维张量 `n ∈ {4K, 64K, 256K, 1M, 4M, 16M, 64M}`，与 `F.silu(gate) * up` 对比
- 指标：访存量 `3 * numel * elem_size`（读 gate/up、写 out），算力按 `6 FLOPs/elem` 估算

![SiLU And Mul benchmark](../../benchmark/silu_and_mul/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/silu_and_mul/benchmark_results.md)，关键尺寸（`n=67,108,864`）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 0.9724 | 828.2 | 1.6273 | 494.9 | 1.67x |
| float16 | 0.4888 | 823.7 | 0.8204 | 490.8 | 1.68x |
| bfloat16 | 0.4890 | 823.5 | 0.8205 | 490.8 | 1.68x |

结论：融合后达到 ~824–828 GB/s（约 90% 理论带宽），大尺寸比 PyTorch `F.silu(gate) * up` 组合实现快 1.67–1.68x（省去中间张量的读写与第二次 kernel 启动）。

### 复现

```bash
python benchmark/silu_and_mul/benchmark.py
```
