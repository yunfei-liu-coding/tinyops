# hc_combine / hc_combine_norm 算子

## 算子定义

Qwen4-35B-A3B 的 mHC（multi-stream HyperConnection）门控残差写回算子：用 `hc` 条流归一化后的状态 `normed_residual` 与门控权重 `inject_weight` 计算每条流的门控值，再把子层输出 `block_output` 按流写回残差：

```
g[..., c]          = 2 * sigmoid(normed_residual @ inject_weight[c]^T / hc)   # fp32 累加
out[..., c*hs + i] = residual[..., c*hs + i] + g[..., c] * block_output[..., i]  # fp32，单次舍入
```

语义对齐 sglang `hyperconnection.py::_combine_compute` 与 `kernels/ops/elementwise/hc_combine.py::hc_combine`。

`hc_combine_norm` 在同一 kernel 内进一步对写回后的每条流做 Gemma RMSNorm（`group_size = hs`，权重 `1 + norm_weight`）：

```
combined   = hc_combine(block_output, residual, normed_residual, inject_weight, hc)
normalized = grouped_gemma_rmsnorm(combined, norm_weight, group_size=hs, eps=eps)
```

其中 RMSNorm 读取的是舍入到输入 dtype 后的 `combined`（与 sglang `hc_combine_norm` / decode `hc_combine_apply_norm` 的“先写回 bf16 再归一化”语义一致；sglang 中 `hc_combine_gate` + `hc_combine_apply(_norm)` 的双流拆分是调度优化，tinyops 由 `hc_combine_norm` 单算子覆盖）。

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `block_output`：contiguous 张量，shape `(..., hs)`
- 输入 `residual`：contiguous 张量，shape `(..., hc * hs)`
- 输入 `normed_residual`：contiguous 张量，shape 同 `residual`（通常是 `grouped_gemma_rmsnorm` 或上一层 `hc_combine_norm` 的输出）
- 输入 `inject_weight`：contiguous 2-D 张量，shape `(hc, hc * hs)`（`block_inject_weight` 的权重）
- 输入 `norm_weight`（仅 `hc_combine_norm`）：contiguous 1-D 张量，shape `(hc * hs,)`，缩放为 `1 + weight`
- `hc`：流数，`>= 1` 且整除 `residual.size(-1)`
- `eps`（仅 `hc_combine_norm`）：加到每流均方上的小常数，默认 `1e-6`
- 输出：`hc_combine` 返回与 `residual` 同 shape / dtype / device 的新张量；`hc_combine_norm` 返回 `(combined, normalized)` 两个同 shape / dtype / device 的新张量；输入不被修改
- 用途：Qwen4-35B-A3B 每层 attn / FFN 的 mHC 写回（`hidden = 2560, hc = 4, K = 10240`），`hc_combine_norm` 融合下一子层的 per-branch GemmaRMSNorm（即下一层 `hc_mix` 的输入归一化）

## 接口

- C++/CUDA 实现：[csrc/ops/hc_combine.cu](../../csrc/ops/hc_combine.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.hc_combine(Tensor block_output, Tensor residual, Tensor normed_residual, Tensor inject_weight, int hc) -> Tensor`
  - `torch.ops.tinyops.hc_combine_norm(Tensor block_output, Tensor residual, Tensor normed_residual, Tensor inject_weight, Tensor norm_weight, int hc, float eps) -> (Tensor, Tensor)`
- Python 封装：[tinyops/ops/hc_combine.py](../../tinyops/ops/hc_combine.py)
  - `tinyops.hc_combine(block_output, residual, normed_residual, inject_weight, hc, *, stream=None) -> combined`
  - `tinyops.hc_combine_norm(block_output, residual, normed_residual, inject_weight, norm_weight, hc, eps=1e-6, *, stream=None) -> (combined, normalized)`
- 相关算子：`hc_mix`（[docs/hc_mix](../hc_mix/README.md)）、`grouped_gemma_rmsnorm`（[docs/grouped_gemma_rmsnorm](../grouped_gemma_rmsnorm/README.md)）

## 设计思路

- **校验**：四个张量均为 CPU/CUDA、dtype f32/f16/bf16、contiguous、同设备同 dtype；`hc >= 1`；`block_output.dim() >= 1` 且与 `residual` 维数、前导维一致；`residual.size(-1)` 为正且被 `hc` 整除；`block_output.size(-1) == hs`；`normed_residual` 与 `residual` 同 shape；`inject_weight` 为 `(hc, hc * hs)`；`hc_combine_norm` 额外校验 `norm_weight` 为 1-D `(hc * hs,)` 同 dtype / device / contiguous 且 `eps >= 0`；`rows == 0` 返回空张量。
- **数值实现**：门控点积与写回都在 `float32` 下计算，`combined` 单次舍入到输入 dtype；`hc_combine_norm` 的 RMSNorm 对舍入后的 `combined` 求平方和（fp32 归约）再乘 `inv_rms * (1 + weight)` 并舍入。CPU 端点积与平方和用 `double` 累加。
- **CUDA Kernel**：一个 block 处理一行（`grid.x` 封顶 65535 并 grid-stride 遍历行），block 大小按 `K = hc * hs` 在 `{32, 64, 128, 256}` 中自适应：
  - Phase 1：对每个流 `c` 计算 `dot(normed, inject[c])`（`BlockReduceSum`），`2 * sigmoid(total / hc)` 存入 shared memory；
  - Phase 2：写回 `residual + gate * block_output`（`hc_combine_norm` 同时累加舍入后值的每流平方和并求 `inv_rms`，并把舍入后的行缓存到动态 shared memory）；
  - Phase 3（仅 `hc_combine_norm`）：按流做 Gemma RMSNorm 写 `normalized`，优先从 shared memory 缓存读取，缓存超出 44 KiB（如超长 `K`）时回退重读 global。
  - `hs % vec_width == 0` 且所有指针 16B 对齐时走 128-bit 向量化路径（`RowVecTraits`，fp32 4 元素 / fp16、bf16 8 元素），否则走标量路径。使用 `CUDAGuard` + 当前 stream，无 host 同步，兼容 CUDA Graph。

## 测试

[tests/test_hc_combine.py](../../tests/test_hc_combine.py)（共 163 个用例）覆盖：

- `2 device × 3 dtype × 12 组 (leading, hs, hc)` 同时测 `hc_combine` 与 `hc_combine_norm`：decode 单行、`hs` 非 8 的倍数（24/40/12）、`hc = 1 / 3 / 8`、3-D 输入、多行块（`rows = 128 / 300`），与 PyTorch 参考实现对比并校验输入未被修改
- `hc_combine_norm` 多组 `eps`（`1e-6`、`1e-2`）；Qwen4 形状（`rows = 8, hs = 2560, hc = 4`，bf16，覆盖 shared memory 缓存路径）；零行张量
- 非法输入校验：不支持的 dtype、非连续、0-d 输入、维数 / 前导维 / 末维不匹配、`hc <= 0`、`K % hc != 0`、`inject_weight` 形状、dtype / device 不匹配、`norm_weight` 形状 / dtype / 连续性、`eps < 0`
- `torch.ops.tinyops.hc_combine` / `hc_combine_norm` 命名空间直调
- CUDA Graph capture / 多次 replay（3 dtype × 2 形状，同时覆盖两个算子）、非默认 CUDA stream、`tests/test_stream_arg.py` 显式 `stream=` 用例（默认流与侧流逐位一致）

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，912.1 GB/s）
- 形状：Qwen4 mHC `hc = 4, hidden = 2560` → `K = 10240`
- 扫描：`rows ∈ {1, 4, 16, 64, 256, 1024, 4096}`，与 PyTorch eager 组合实现（`sigmoid(normed @ inject.t() / hc)` + `unflatten` + 乘加）对比；`hc_combine_norm` 的 torch 基线为 eager combine 后再做 eager 分组 GemmaRMSNorm
- 指标：访存量 `hc_combine` 为 `(3 * numel + rows * hidden + hc * K) * elem_size`，`hc_combine_norm` 为 `(4 * numel + rows * hidden + hc * K + K) * elem_size`

![hc_combine benchmark](../../benchmark/hc_combine/benchmark.png)

### hc_combine

完整数据见 [benchmark_results.md](../../benchmark/hc_combine/benchmark_results.md)，关键尺寸：

| dtype | rows | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|---:|
| float32 | 1 | 0.0145 | 20.4 | 0.0611 | 4.9 | 4.21x |
| float32 | 64 | 0.0236 | 367.7 | 0.0596 | 145.6 | 2.53x |
| float32 | 1,024 | 0.3384 | 403.3 | 0.3228 | 422.8 | 0.95x |
| float32 | 4,096 | 1.3336 | 409.0 | 1.1633 | 468.9 | 0.87x |
| float16 | 1 | 0.0103 | 14.5 | 0.0647 | 2.3 | 6.30x |
| float16 | 64 | 0.0120 | 360.6 | 0.0613 | 70.9 | 5.09x |
| float16 | 1,024 | 0.1147 | 595.0 | 0.1849 | 369.1 | 1.61x |
| float16 | 4,096 | 0.4946 | 551.4 | 0.6243 | 436.8 | 1.26x |
| bfloat16 | 1 | 0.0109 | 13.6 | 0.0692 | 2.1 | 6.35x |
| bfloat16 | 64 | 0.0125 | 348.4 | 0.0606 | 71.7 | 4.86x |
| bfloat16 | 1,024 | 0.1146 | 595.6 | 0.1865 | 365.9 | 1.63x |
| bfloat16 | 4,096 | 0.5021 | 543.1 | 0.6260 | 435.6 | 1.25x |

### hc_combine_norm

![hc_combine_norm benchmark](../../benchmark/hc_combine/benchmark_norm.png)

完整数据见 [benchmark_norm_results.md](../../benchmark/hc_combine/benchmark_norm_results.md)，关键尺寸：

| dtype | rows | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|---:|
| float32 | 1 | 0.0169 | 22.4 | 0.1566 | 2.4 | 9.24x |
| float32 | 64 | 0.0281 | 403.4 | 0.1538 | 73.8 | 5.47x |
| float32 | 4,096 | 1.3367 | 533.6 | 2.6044 | 273.9 | 1.95x |
| float16 | 1 | 0.0139 | 13.7 | 0.1664 | 1.1 | 12.01x |
| float16 | 64 | 0.0161 | 352.6 | 0.1995 | 28.4 | 12.40x |
| float16 | 4,096 | 0.7100 | 502.3 | 2.6863 | 132.8 | 3.78x |
| bfloat16 | 1 | 0.0140 | 13.6 | 0.1689 | 1.1 | 12.11x |
| bfloat16 | 64 | 0.0160 | 354.0 | 0.1885 | 30.1 | 11.76x |
| bfloat16 | 4,096 | 0.7093 | 502.8 | 2.6863 | 132.8 | 3.79x |

- `hc_combine`：fp16 / bf16 大尺寸达到 ~550–595 GB/s（约 60–65% 峰值带宽），比 PyTorch eager 快 1.25–1.63x，decode 小 batch 快 5–8.6x；fp32 大尺寸 ~409 GB/s（0.87–0.95x，与 torch 的带宽受限路径接近），小 batch 快 2.5–5.7x。
- `hc_combine_norm`：单 kernel 融合 combine + 分组 GemmaRMSNorm，fp16 / bf16 ~500–526 GB/s、fp32 ~534 GB/s，比 eager 组合实现快 3.8–12.8x；`rows = 1–64` 由 launch 开销主导，加速 5.5–12.8x。

### 复现

```bash
python benchmark/hc_combine/benchmark.py
```

## 示例

```python
import torch
import tinyops

# Qwen4 mHC：4 条流拼成 (T, 10240)，hidden=2560
T, hc, hidden = 32, 4, 2560
K = hc * hidden
block = torch.randn(T, hidden, device="cuda", dtype=torch.bfloat16)
residual = torch.randn(T, K, device="cuda", dtype=torch.bfloat16)
normed = torch.randn(T, K, device="cuda", dtype=torch.bfloat16)
inject = (torch.randn(hc, K, device="cuda") * 0.02).to(torch.bfloat16)

out = tinyops.hc_combine(block, residual, normed, inject, hc)   # (T, 10240)

# 融合下一子层的 per-branch GemmaRMSNorm
weight = torch.zeros(K, device="cuda", dtype=torch.bfloat16)
combined, normalized = tinyops.hc_combine_norm(
    block, residual, normed, inject, weight, hc, eps=1e-6
)
```
