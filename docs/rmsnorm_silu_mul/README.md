# RMSNorm + SiLU Mul 算子

## 算子定义

门控 RMSNorm（Qwen3.5 GDN 输出 `GatedRMSNorm`）：

```
y = rmsnorm(x, weight, eps) * silu(gate)
  = x * rsqrt(mean(x^2, dim=-1) + eps) * weight * silu(gate)
```

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `x` / `gate`：contiguous 张量，shape 相同 `(..., hidden)`
- 输入 `weight`：contiguous 1-D 张量 `(hidden,)`，与 `x` 同 dtype、同设备
- 输出：新分配张量，shape / dtype / device 与 `x` 相同
- 精度：归约与 SiLU 在 fp32 下计算，最后一次性舍入回输入 dtype

## 接口

- C++/CUDA 实现：[csrc/ops/rmsnorm_silu_mul.cu](../../csrc/ops/rmsnorm_silu_mul.cu)
- 共享头文件：[csrc/include/tinyops/activation.h](../../csrc/include/tinyops/activation.h)（`SiluFloat`）、[csrc/include/tinyops/row_norm.h](../../csrc/include/tinyops/row_norm.h)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.rmsnorm_silu_mul(Tensor x, Tensor gate, Tensor weight, float eps) -> Tensor`
- Python 封装：[tinyops/ops/rmsnorm_silu_mul.py](../../tinyops/ops/rmsnorm_silu_mul.py)，对外暴露 `tinyops.rmsnorm_silu_mul(x, gate, weight, eps=1e-6)`

## 设计思路

- **校验**：`x` / `gate` / `weight` 设备一致、dtype 支持且一致、均 contiguous；`x.dim() >= 1`、`hidden > 0`、`gate.shape == x.shape`、`weight` 为 1-D 且长度等于 `hidden`、`eps >= 0`；`rows == 0` 时直接返回空张量。
- **CUDA Kernel**：一个 block 处理一行（grid-stride 覆盖 `rows`，上限 65535），两趟计算：
  - 第一趟求 `sum(x^2)`（fp32），用 `BlockReduceSum` 做 block 归约后计算 `rsqrt(mean + eps)`；
  - 第二趟同时读取 `x`、`gate`、`weight` 三段 128-bit 向量（`RowVecTraits`：fp32 `float4` / fp16、bf16 8 元素 `uint4`），在 fp32 下计算 `x * inv_rms * weight * silu(gate)` 后一次性 `Pack` 回输入 dtype；`hidden` 不是 4/8 的倍数或指针未对齐时走标量路径。
  - block 大小按每行工作量在 `{32, 64, 128, 256}` 中自适应；使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步，兼容 CUDA Graph。
- **CPU 路径**：`sum_sq` 用 `double` 累加（与 `rmsnorm` 一致），第二趟在 fp32 下计算归一化、权重与 SiLU 门控后转回输入 dtype。

## 测试

[tests/test_rmsnorm_silu_mul.py](../../tests/test_rmsnorm_silu_mul.py) 覆盖（共 76 个用例）：

- `2 device × 3 dtype × 8 shape`（`(1,1)`、`(3,7)`、`(4,64)`、`(5,127)`、`(3,1023)`、`(2,3,1024)`、`(7,4096)`、`(1024,4096)`，覆盖向量化、尾部与标量路径），与 fp32 参考实现对比
- 默认 `eps=1e-6`、`eps ∈ {1e-6, 1e-5, 1e-3}`、零行、非连续 `x` / `gate` / `weight`、形状/dtype/设备不一致、非法输入、不支持的 dtype
- `torch.ops.tinyops.rmsnorm_silu_mul` 命名空间直调
- CUDA Graph capture / 多次 replay、非默认 CUDA stream

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- dtype：`float32` / `float16` / `bfloat16`
- 形状：`hidden=4096`，`rows ∈ {1, 16, 64, 256, 1024, 4096}`，与 PyTorch 组合实现（fp32 RMSNorm + SiLU 乘）对比
- 指标：访存量 `(3 * rows + 1) * hidden * elem_size`（读 x、gate、weight，写 out），算力按 `9 FLOPs/elem` 估算

![RMSNorm + SiLU Mul benchmark](../../benchmark/rmsnorm_silu_mul/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/rmsnorm_silu_mul/benchmark_results.md)，关键尺寸（`rows=4,096, hidden=4096`）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 0.2485 | 810.2 | 1.0196 | 197.5 | 4.10x |
| float16 | 0.1273 | 790.9 | 1.4027 | 71.8 | 11.02x |
| bfloat16 | 0.1275 | 789.3 | 1.4027 | 71.8 | 11.00x |

结论：单次全局读取 `x`（fp32 寄存器缓存）后 fp16/bf16 达到 ~790 GB/s，比 PyTorch 组合实现快 11.0x；fp32 达到 ~810 GB/s，快 4.1x；小 batch 下因省去多次 kernel 启动与中间张量，加速可达 6–16x。

### 复现

```bash
python benchmark/rmsnorm_silu_mul/benchmark.py
```
