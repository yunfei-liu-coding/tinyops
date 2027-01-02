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
- **`fp8_scaled_mm_quant(x, w_q, w_scale, bias=None, out_dtype=None)`**：等价于
  ```
  x_q, x_scale = per_token_group_quant_fp8(x, group_size=K)
  y = fp8_scaled_mm(x_q, x_scale.reshape(M), w_q, w_scale, bias, out_dtype)
  ```
  `x (M, K)` 为 f32/f16/bf16，其余参数同 `fp8_scaled_mm`。SM89+/SM120 CUDA 且 `M <= 16`、`K % 256 == 0` 时量化融进 GEMM kernel（省去单独 quant kernel 及其全局读写）；其余情况内部回退到上面两步。
- **`fp8_scaled_mm_quant_silu_mul(x, w_q, w_scale, bias=None, out_dtype=None)`**：融合 gate_up GEMM + SwiGLU：
  ```
  gate_up = fp8_scaled_mm_quant(x, w_q, w_scale, bias, out_dtype)   # w_q: (2N, K)
  y = gated_activation(gate_up, "silu")                             # y: (M, N)
  ```
  `w_q` 前 `N` 行为 gate、后 `N` 行为 up；`w_scale` / `bias` 为标量或 `(2N,)`。SM89+/SM120 CUDA 且 `M <= 16`、`K % 256 == 0` 时两个 GEMM 半区与 SwiGLU epilogue 在一个 kernel 内完成（省去 `(M, 2N)` 中间张量和激活 kernel）；其余情况内部回退到上面两步。bf16/f16 与两步结果逐位一致，f32 仅存在 1 ulp 级舍入差异。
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
y = tinyops.fp8_scaled_mm_quant(x, w_q, w_scale, bias=None, out_dtype=None, *, stream=None)
y = tinyops.fp8_scaled_mm_quant_silu_mul(x, w_q, w_scale, bias=None, out_dtype=None, *, stream=None)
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

- **`per_token_group_quant_fp8`**：CUDA 每个 warp 处理一个 `(row, group)`，lane 以 stride-32 合并读取元素并求 amax，用 `__shfl_xor_sync` warp 归约后按精确 fp32 除法计算 scale（`scale_ue8m0` 时用 `frexpf` 判 2 的幂向上取整），再逐 lane 合并写出 `x * (1/scale)`、clamp 到 ±448 的 fp8（lane 0 写 scale）；支持任意 `group_size`，每 block 8 个 warp。`group_size >= 512` 时改为每个 block（256 线程）协作处理一个 group，避免 decode 单行量化被单个 warp 串行化。CPU 路径使用相同公式与舍入。
- **`mxfp8_group_quant` / `mxfp8_dequantize`**：CUDA 每个 warp 处理一个 32 元素 block（每 lane 1 个元素）：warp shuffle 求 amax，`CeilLog2` 用 `frexpf` 实现，scale 偏置指数 clamp 到 `[0, 254]`，lane 0 写 scale；反量化对 `scale == 255` 写 NaN，支持 f32/f16/bf16 输出；每 block 8 个 warp。
- **`fp8_scaled_mm`**：CUDA 上设备算力 ≥ SM89 且 `K % 128 == 0` 时走原生 FP8 Tensor Core 路径：`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`，`cp.async` 双缓冲经 shared memory 分块（`M <= 16` 用 16×32×256 块、`K % 256 != 0` 时 16×32×128；`M > 16` 用 64×32×128），fp32 累加后在 epilogue 乘 `x_scale * w_scale` 加 bias 单次舍入写出；其余情况（含 sm_86、`K` 不整除 128）回退到软件反量化路径（每线程计算一个输出元素，逐元素将 fp8 转为 fp32 做点积），因此可在任意 CUDA 架构运行。CPU 路径逐元素相同语义。
- **`fp8_scaled_mm_quant`**：沿用 `fp8_scaled_mm` 的 decode 分块（16×32×256，4 warp，128 线程），但 `x` 直接以 f32/f16/bf16 读入：每个 block 先做一次 per-row amax/scale 归约（128 线程 × 4 元素合并读取，且与预取的 weight tiles 的 `cp.async` 重叠），随后每个 K tile 只把当前 `m × BK` 的 A 量化结果（用 `QuantPack4` 逐 4 元素乘 inv、clamp、转 fp8 并打包成 uint32）写入 shared memory 一次，再与 3 级 `cp.async` 流水线（3 个 weight tile 缓冲，最多提前 2 个 tile 在途）一起做 `mma.sync`；行 `>= m` 的 A 行保持为 0，A shared 按 `m <= 8`/`m > 8` 分别使用 8/16 行（约 28.5/30.7KB shared，3 blocks/SM）。实测冷 L2 下 3 级流水比双缓冲提升中等 N（如 qkv/gate_up）约 4–5%，大 N（lm_head）维持约 800 GB/s。epilogue 与 `fp8_scaled_mm` 相同（`acc * s_scale[row] * w_scale[col] + bias`），结果与先量化再 GEMM 逐位一致。
- **`fp8_scaled_mm_quant_silu_mul`**：同一 decode 分块（16×32×256，4 warp，3 级 `cp.async` 流水线）下每个 block 依次跑 gate 半区与 up 半区两遍 K 循环（phase 1 的 per-row amax/scale 只算一次，A tile 量化每遍复用 `QuantPack4`），第二遍 epilogue 将 gate/up 各自按 `out_dtype` 舍入后按 `gated_activation("silu")` 的同一舍入边界计算 `silu(gate) * up` 并只写 `(M, N)`；共享内存与 occupancy 与普通融合 GEMM 相同。
- 所有算子无 host 同步，兼容 CUDA Graph 与非默认 `stream=`。

## 测试

[tests/test_fp8_quant.py](../../tests/test_fp8_quant.py) 共 357 个用例：

- `per_token_group_quant_fp8`：3 dtype × CPU/CUDA × `group_size ∈ {32, 64, 128}` × `scale_ue8m0 ∈ {False, True}`，含全零行（`eps` 下限）与 scale / fp8 结果逐元素精确对比；另有 `group_size ∈ {512, 1024}` 在 CPU 和全部 CUDA 设备上覆盖 block-per-group 路径；
- `fp8_scaled_mm`：3 种 `out_dtype` × 标量/per-row-per-col scale × 有无 bias，与 torch fp32 参考对比（容差）；另有 `K % 128 == 0` 的大 K 形状在 CPU 和全部 CUDA 设备上覆盖原生 mma 路径；
- `fp8_scaled_mm_quant`：3 dtype × CPU 和全部 CUDA 设备 × 有无 bias × 6 种形状（覆盖 `M <= 16`/`M > 16`、`K % 256 == 0`/`!= 0` 的融合与回退路径），与先量化再 `fp8_scaled_mm` 的结果逐位对比；
- `fp8_scaled_mm_quant_silu_mul`：3 dtype × CPU 和全部 CUDA 设备 × 有无 bias × 6 种形状（融合与回退路径），与 `gated_activation(fp8_scaled_mm_quant(...), "silu")` 对比（f16/bf16 逐位相等，f32 1e-4 容差）；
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
