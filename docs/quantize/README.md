# 量化 / 反量化算子（W8A8 int8）

本目录包含 4 个 int8 量化相关算子：`quantize_per_token`、`quantize_per_channel`、`dequantize`、`silu_and_mul_quant`。W8A8 GEMM 见 [docs/linear_w8a8](../linear_w8a8/README.md)。

## 算子定义

对称 per-row int8 量化（行 = 最后一维之外的展平维度；激活按 token，权重按输出通道）：

```
scale[r] = max_c |x[r, c]| / 127
q[r, c]   = clamp(round_half_to_even(x[r, c] / scale[r]), -127, 127)
```

全零行输出 `scale = 0`、`q = 0`（不做除零）。

| 算子 | 定义 | 输入 | 输出 |
|---|---|---|---|
| `quantize_per_token` | 对称 per-token int8 量化 | contiguous `(..., K)` float32/float16/bfloat16（CPU/CUDA） | `(q int8 (..., K), scale fp32 (...,))` |
| `quantize_per_channel` | 对称 per-channel（每输出行）int8 权重量化 | contiguous 2-D `(N, K)` float32/float16/bfloat16 | `(q int8 (N, K), scale fp32 (N,))` |
| `dequantize` | `y = q * scale`，fp32 计算后单次舍入 | contiguous int8 `(..., K)` + float32 scale（per-row `(...,)` 或标量 `numel==1`） | `out_dtype`（默认 float32，可选 float16/bfloat16）`(..., K)` |
| `silu_and_mul_quant` | 融合 SwiGLU + per-token int8 量化：`y = silu(gate) * up` 后按 `quantize_per_token` 量化（`silu_and_mul` 的舍入边界：`silu(gate)` 先舍入回输入 dtype 再与 `up` 相乘、乘积再舍入回输入 dtype） | `gate` / `up` 同 shape、同 dtype、同 device，contiguous `(..., K)`（`dim >= 1`） | `(q int8 (..., K), scale fp32 (...,))` |

`dequantize` 的 scale 形状规则：
- `scale.shape == q.shape[:-1]`：per-row / per-channel scale；
- 否则要求 `scale.numel() == 1`：per-tensor 标量 scale（0-d 或 `(1,)` 等）。

## 接口

- C++/CUDA 实现：[csrc/ops/quantize.cu](../../csrc/ops/quantize.cu)
- 注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.quantize_per_token(Tensor x) -> (Tensor, Tensor)`
  - `torch.ops.tinyops.quantize_per_channel(Tensor w) -> (Tensor, Tensor)`
  - `torch.ops.tinyops.dequantize(Tensor q, Tensor scale, ScalarType? out_dtype=None) -> Tensor`
  - `torch.ops.tinyops.silu_and_mul_quant(Tensor gate, Tensor up) -> (Tensor, Tensor)`
- Python 封装：[tinyops/ops/quantize.py](../../tinyops/ops/quantize.py)、[tinyops/ops/silu_and_mul_quant.py](../../tinyops/ops/silu_and_mul_quant.py)，均支持 `stream=` 关键字参数

## 设计思路

### CUDA

- **`quantize_per_token` / `quantize_per_channel`**：共用同一个行量化 kernel（`per_channel` 即对 2-D 权重的每行做 per-token 量化）。一个 block（256 线程）处理一行：两趟算法（第一趟求 `max_abs` → `BlockReduceMax` 归约；第二趟 `round_half_to_even(x / scale)` 并 clamp 到 `[-127, 127]`）；`scale = max_abs / 127.0f`。对齐时（`K % kElems == 0` 且 16B 对齐）走向量化路径：`RowVecTraits` 128-bit 读取（fp32 4 元素 / fp16/bf16 8 元素）、第二趟将 int8 打包为 `uint32` / `uint2` 写回；否则走标量路径。全零行直接写 0。`K == 0` 时用 `cudaMemsetAsync` 将 scale 清零。
- **`dequantize`**：grid-stride 向量化 kernel：每线程处理 `kElems`（fp32 4 / fp16·bf16 8）个连续元素，`LoadInt8Vec` 一次读 `uint32` / `uint2` 解出 int8，乘 fp32 scale 后由 `RowVecTraits::Pack` 128-bit 写回；非对齐走标量路径。scale 支持 per-row 与标量（kernel 内用 `scalar_scale` 标志索引 `scale[0]` / `scale[row]`）。
- **`silu_and_mul_quant`**：一个 block 一行、两趟算法：第一趟读 `gate` / `up` 计算 `y`（fp32，与 `silu_and_mul` 相同舍入边界）并求行 `max_abs`；第二趟重算 `y` 并量化打包写回（避免物化浮点中间张量）。对齐时 `gate` / `up` 走向量化 128-bit 读取 + 打包 int8 写回。`K == 0` 时 scale 清零。

### CPU

逐行标量实现：fp32 计算 `max_abs`、`scale = max_abs / 127`、`std::nearbyint`（round-half-to-even）量化并 clamp；`silu_and_mul_quant` 用与 `silu_and_mul` 一致的 `SiluFloat` 与舍入边界；`dequantize` 逐元素 `float(q) * scale` 后 cast。

## 测试

- [tests/test_quantize.py](../../tests/test_quantize.py)（146 个用例）：
  - `quantize_per_token`：3 dtype × CPU/CUDA × 8 种 shape（含 1-D、3-D、非对齐 `1024x33`、`5x17x129`）、全零行、极值（±127、1e-30）、空张量 / `K=0`、校验、CUDA Graph、非默认 stream
  - `quantize_per_channel`：3 dtype × CPU/CUDA × 4 种 2-D shape、校验
  - `dequantize`：per-row / per-tensor（0-d 与 `(1,)`）× 3 输出 dtype × CPU/CUDA × 多种 shape、默认 dtype、空张量、校验、CUDA Graph、非默认 stream
  - `torch.ops.tinyops` 命名空间
- [tests/test_silu_and_mul_quant.py](../../tests/test_silu_and_mul_quant.py)（62 个用例）：
  - 3 dtype × CPU/CUDA × 7 种 shape，反量化结果相对 `silu_and_mul` 参考值误差不超过一个量化步长（含 fast-exp 差异裕量）
  - 全零行、空张量、校验、命名空间、CUDA Graph、非默认 stream

## Benchmark

脚本：[benchmark/benchmark.py](../../benchmark/quantize/benchmark.py)，结果：[benchmark_results.md](../../benchmark/quantize/benchmark_results.md)、[benchmark_bandwidth.png](../../benchmark/quantize/benchmark_bandwidth.png)。

配置：`K = 4096`，rows ∈ {1024, 4096}，RTX 3080 Ti，对比 eager PyTorch 参考实现（`quantize` 参考为 `absmax` + `round/clamp` 多 kernel 组合，`dequantize` 参考为 `q.float() * scale` 后 cast，`silu_and_mul_quant` 参考为 `quantize(F.silu(gate) * up)`）。带宽按算法最小流量计（输入读一次 + 输出写；行 kernel 实际读两趟，第二趟命中 L1/L2）。

| 算子（bf16，rows=4096） | tinyops | torch 参考 | 加速 |
|---|---:|---:|---:|
| `quantize_per_token` | 0.0774 ms (651 GB/s) | 1.3458 ms | 17.4x |
| `quantize_per_channel` | 0.0772 ms (652 GB/s) | 1.3455 ms | 17.4x |
| `dequantize` (bf16 输出) | 0.0653 ms (772 GB/s) | 0.4080 ms | 6.3x |
| `silu_and_mul_quant` | 0.1653 ms (508 GB/s) | 1.5553 ms | 9.4x |

其他 dtype（rows=4096）：`quantize_per_token` f32 0.1366 ms (614 GB/s, 9.0x) / f16 0.0773 ms (652 GB/s, 17.5x)；`dequantize` f32 0.1074 ms (781 GB/s, 2.6x) / f16 0.0653 ms (772 GB/s, 6.3x)；`silu_and_mul_quant` f32 0.3385 ms (446 GB/s, 4.8x) / f16 0.1645 ms (510 GB/s, 9.5x)。

- `dequantize` 达到 ~780 GB/s（HBM 屋顶 912 GB/s 的 ~86%）；`quantize_per_token` / `quantize_per_channel` ~650 GB/s（按最小流量计；两趟读取中第二趟命中缓存，实际读取约 5 字节/元素）。
- `silu_and_mul_quant` 按最小流量计 ~510 GB/s，考虑两趟读取实际有效带宽 ~900 GB/s，已接近 HBM 屋顶。
- **后续优化方向**：单趟量化（寄存器缓存整行或 block 级 tile 暂存以省去第二趟读取）、per-token 量化与 `linear_w8a8` 的 epilogue 融合、group-wise（如 128 一组）量化。
