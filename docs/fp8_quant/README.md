# FP8 / MXFP8 量化与 GEMM 算子

Qwen4-35B-A3B 低精度变体（`-FP8` / `-NVFP4`）与 indexer fp8 打分所需的量化算子：per-token-group FP8 量化、带 scale 的 FP8 GEMM、MXFP8（E4M3 + E8M0 block-32）量化与反量化。NVFP4（E2M1 + block-16 E4M3 scale）由 [docs/fp4_kv](../fp4_kv/README.md) 的 `quantize_compressed_kv_fp4` / `dequant_compressed_kv_fp4` / `fake_quant_compressed_kv` 覆盖。

实现见 [csrc/ops/fp8_quant.cu](../../csrc/ops/fp8_quant.cu)，Python 封装见 [tinyops/ops/fp8.py](../../tinyops/ops/fp8.py)。

## 算子定义

- **`per_token_group_quant_fp8(x, group_size=128, eps=1e-10, scale_ue8m0=False)`**：沿最后一维每 `group_size` 个元素一组：
  ```
  scale = clamp(amax, min=eps) / 448.0                  # 精确 fp32 除法
  scale = 2^ceil(log2(scale))                           # scale_ue8m0=True 时（frexpf 实现，2 的幂）
  q_i   = clamp(x_i / scale, -448.0, 448.0) -> float8_e4m3fn
  ```
  返回 `(q, scale)`：`q` 形状同 `x`（`torch.float8_e4m3fn`），`scale` fp32 形状 `x.shape[:-1] + (D / group_size,)`。
- **`fp8_scaled_mm(x_q, x_scale, w_q, w_scale, bias=None, out_dtype=None)`**：
  ```
  y = (x_q @ w_q^T) * x_scale * w_scale + bias
  ```
  `x_q (M, K)`、`w_q (N, K)` 为 `float8_e4m3fn`；`x_scale` / `w_scale` 为 fp32 标量（`numel == 1`）或 per-row `(M,)` / per-column `(N,)`；`bias` 可选 `(N,)` f32/f16/bf16；`out_dtype` 默认 `bfloat16`（可选 f32/f16/bf16）。内积以 fp32 累加，乘 scale 加 bias 后单次舍入到 `out_dtype`。
- **`mxfp8_group_quant(x)`**：OCP MXFP8（1×32 block，E8M0 scale）：
  ```
  amax  = max(max_i |x_i|, 2^-126)
  e     = ceil(log2(amax / 448.0))                      # frexpf，2 的幂指数
  biased = clamp(e + 127, 0, 254)                       # E8M0 偏置指数，uint8
  scale = 2^(biased - 127)
  q_i   = clamp(x_i / scale, -448, 448) -> float8_e4m3fn
  ```
  返回 `(q, scale)`：`q` 同 `x` 形状（fp8），`scale` uint8 形状 `x.shape[:-1] + (D / 32,)`。
- **`mxfp8_dequantize(q, scale, out_dtype=None)`**：`out_i = float(q_i) * 2^(int(scale) - 127)`；`scale == 255` 视为 NaN；`out_dtype` 默认 `bfloat16`。

## 接口

```python
q, scale = tinyops.per_token_group_quant_fp8(x, group_size=128, eps=1e-10, scale_ue8m0=False, *, stream=None)
y = tinyops.fp8_scaled_mm(x_q, x_scale, w_q, w_scale, bias=None, out_dtype=None, *, stream=None)
q, scale = tinyops.mxfp8_group_quant(x, *, stream=None)
y = tinyops.mxfp8_dequantize(q, scale, out_dtype=None, *, stream=None)
```

| 参数 | 说明 |
|---|---|
| `x` | 连续张量，CPU/CUDA，float32/float16/bfloat16（dispatch 也含 double）；最后一维分别需被 `group_size` / 32 整除 |
| `x_q` / `w_q` | 连续 2-D `torch.float8_e4m3fn`，`K` 维一致 |
| `x_scale` / `w_scale` | 连续 fp32，标量或 `(M,)` / `(N,)` |
| `bias` | 可选连续 `(N,)`，f32/f16/bf16 |
| `out_dtype` | `None`（默认 bfloat16）、f32、f16、bf16 |
| `scale_ue8m0` | `per_token_group_quant_fp8` 的 scale 是否向上取整到 2 的幂 |
| `stream` | 可选 CUDA stream |

## 设计思路

- **`per_token_group_quant_fp8`**：CUDA 每个 warp 处理一个 `(row, group)`，lane 以 stride-32 合并读取元素并求 amax，用 `__shfl_xor_sync` warp 归约后按精确 fp32 除法计算 scale（`scale_ue8m0` 时用 `frexpf` 判 2 的幂向上取整），再逐 lane 合并写出 `x * (1/scale)`、clamp 到 ±448 的 fp8（lane 0 写 scale）；支持任意 `group_size`，每 block 8 个 warp。CPU 路径使用相同公式与舍入。
- **`mxfp8_group_quant` / `mxfp8_dequantize`**：CUDA 每个 warp 处理一个 32 元素 block（每 lane 1 个元素）：warp shuffle 求 amax，`CeilLog2` 用 `frexpf` 实现，scale 偏置指数 clamp 到 `[0, 254]`，lane 0 写 scale；反量化对 `scale == 255` 写 NaN，支持 f32/f16/bf16 输出；每 block 8 个 warp。
- **`fp8_scaled_mm`**：当前为软件反量化回退路径（每线程计算一个输出元素，逐元素将 fp8 转为 fp32 做点积，再乘 `x_scale * w_scale + bias` 并写出），因此可在任意 CUDA 架构（含 sm_86）运行；原生 FP8 Tensor Core 需要 SM90+（Hopper）或 Blackwell，留作后续硬件路径优化。CPU 路径逐元素相同语义。
- 所有算子无 host 同步，兼容 CUDA Graph 与非默认 `stream=`。

## 测试

[tests/test_fp8_quant.py](../../tests/test_fp8_quant.py) 共 69 个用例：

- `per_token_group_quant_fp8`：3 dtype × CPU/CUDA × `group_size ∈ {32, 64, 128}` × `scale_ue8m0 ∈ {False, True}`，含全零行（`eps` 下限）与 scale / fp8 结果逐元素精确对比；
- `fp8_scaled_mm`：3 种 `out_dtype` × 标量/per-row-per-col scale × 有无 bias，与 torch fp32 参考对比（容差）；
- `mxfp8_group_quant` + `mxfp8_dequantize`：3 dtype × CPU/CUDA，scale uint8 与反量化结果精确对比（含 3 种 `out_dtype`）；
- 非法输入校验（group 不整除、非连续、K 不匹配、scale/bias 形状错误、非 fp8 输入、dtype 错误）；
- CUDA Graph capture/replay、非默认 stream。

## Benchmark

脚本：[benchmark/fp8_quant/benchmark.py](../../benchmark/fp8_quant/benchmark.py)（RTX 3080 Ti，`D=2048`，`group_size=128`，rows=64/256/1024；基线为 torch amax/scale/clamp/cast 组合；结果见 [benchmark_results.md](../../benchmark/fp8_quant/benchmark_results.md) 与 [benchmark.png](../../benchmark/fp8_quant/benchmark.png)）。

| dtype | rows=64 | rows=256 | rows=1024 |
|---|---:|---:|---:|
| float32 | 13.23x | 12.43x | 6.51x |
| float16 | 12.40x | 8.79x | 8.44x |
| bfloat16 | 14.45x | 8.80x | 8.07x |

rows=1024 时 tinyops 0.0186–0.0198 ms（338–533 GB/s，从 warp 串行版约 0.11 ms 提升约 5.6x）；rows=256 约 0.0086–0.0088 ms；rows=64 约 0.0062–0.0063 ms（以 kernel 启动开销为主）。

复现：

```bash
python benchmark/fp8_quant/benchmark.py
```

## 示例

```python
import torch
import tinyops

x = torch.randn(32, 2048, device="cuda", dtype=torch.bfloat16)
q, scale = tinyops.per_token_group_quant_fp8(x, group_size=128)
# q: (32, 2048) float8_e4m3fn, scale: (32, 16) float32

w = torch.randn(1024, 2048, device="cuda", dtype=torch.bfloat16)
wq, ws = tinyops.per_token_group_quant_fp8(w, group_size=128)
y = tinyops.fp8_scaled_mm(q, scale[:, 0], wq, ws[:, 0], out_dtype=torch.bfloat16)

mq, ms = tinyops.mxfp8_group_quant(x)
# mq: (32, 2048) float8_e4m3fn, ms: (32, 64) uint8 E8M0
mx = tinyops.mxfp8_dequantize(mq, ms, torch.bfloat16)
```
