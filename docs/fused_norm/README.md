# Fused Norm（`fused_add_rmsnorm` / `fused_qk_norm_rope`）

## 算子定义

两个层内归一化融合算子，语义对齐 SGLang 的 `fused_add_rmsnorm` 与 `fused_qk_norm_rope`：

### `fused_add_rmsnorm`

```
s          = float(x) + float(residual)          # fp32 未舍入
residual'  = cast_T(s)
normed     = cast_T(s * rsqrt(mean(s^2) + eps) * float(weight))
```

注意：`residual'` 舍入到输入 dtype，而 RMSNorm 的均值/缩放使用未舍入的 fp32 `s`；`weight` 直接相乘（无 Gemma 的 `1 + w`）。

- 支持 dtype：`float32` / `float16` / `bfloat16`（另支持 `float64` 校验/计算）
- 支持设备：CPU、CUDA
- `x` / `residual`：contiguous，同 shape / dtype / device，shape `(..., D)`（至少 1 维，任意前导维展平为 `rows`）
- `weight`：contiguous `(D,)`，dtype / device 同 `x`
- 返回 `(normed, residual_out)`，两者 shape / dtype / device 同 `x`
- `rows == 0` 时返回空张量；`eps >= 0`

### `fused_qk_norm_rope`

```
n    = cast_T(x * rsqrt(mean(x^2) + eps) * float(weight))   # 每个 head 单独 RMSNorm，无 1+w
out  = RoPE(n, cos_sin_cache[positions])                    # 仅前 rotary_dim 通道
```

- 支持 dtype：`q / k / q_weight / k_weight` 为 `float32 / float16 / bfloat16`（另支持 `float64`），需一致
- 支持设备：CPU、CUDA
- `q`：contiguous `(T, Hq, D)`；`k`：contiguous `(T, Hk, D)`，`T / D` 与 `q` 一致
- `q_weight` / `k_weight`：contiguous `(D,)`
- `cos_sin_cache`：contiguous float32 `(cap, rotary_dim)`，每行布局 `[cos(rot/2) | sin(rot/2)]`
- `positions`：contiguous 1-D `(T,)`，`int32` 或 `int64`，取值 `[0, cap)`
- `rotary_dim`：偶数且 `0 < rotary_dim <= D`；Python wrapper 省略时默认 `D`
- `is_neox_style=True`（默认）：rotate-half，`p ∈ [0, R/2)` 配对 `(p, p + R/2)`，`c = cache[p]`，`s = cache[R/2 + p]`
- `is_neox_style=False`：GPT-J / interleaved，配对 `(2p, 2p+1)`
- 旋转公式（两种风格相同）：`out[i1] = n1*c - n2*s`，`out[i2] = n2*c + n1*s`；RMSNorm 输出先舍入到输入 dtype 再旋转，旋转结果再舍入回输入 dtype；尾部 `[R, D)` 直接写舍入后的 normed
- 返回 `(q_out, k_out)`，shape / dtype / device 同输入

### `fused_rmsnorm_silu`

```
normed = x * rsqrt(mean(x^2) + eps) * weight
y      = cast_T(silu(normed))
```

- 对齐 flashinfer `fused_rmsnorm_silu`：fp32 计算，最后一次性舍入回输入 dtype；无 `1 + weight`
- `x`：contiguous `(..., H)`，`weight`：contiguous `(H,)`，同 dtype / device；支持 `float32/float16/bfloat16`（另支持 `float64` CPU）

### `rmsnorm_sigmoid_gate`

```
y = cast_T(x * rsqrt(mean(x^2) + eps) * sigmoid(gate))
```

- 对齐 flashinfer `rmsnorm_sigmoid_gate`：逐行（或逐 head 展平）RMSNorm 后乘 sigmoid gate，无 weight
- `x` / `gate`：contiguous 同 shape / dtype / device，shape `(..., H)`（例如 `(tokens, heads, head_dim)`），支持 `float32/float16/bfloat16`（另支持 `float64` CPU）

### `gated_residual_rmsnorm`

```
v   = branch * (weight + gain_center)        # 未提供 weight 时 v = branch
out = alpha * residual + beta * (v * rsqrt(mean(v^2) + eps))
```

- 对齐 flashinfer `gated_residual_rmsnorm`：`branch` 可为 fp16/bf16/fp32，`residual` 可为 fp16/bf16/fp32（决定输出 dtype），`weight` 可选且 dtype 同 `branch`，`alpha` / `beta` 为 fp32 `(H,)`；`gain_center` 默认 `0.0`（Gemma 风格权重可传 `1.0`）
- 输出 shape 同 `branch`，dtype 同 `residual`；支持 `eps >= 0`

## 接口

- C++/CUDA 实现：[csrc/ops/fused_norm.cu](../../csrc/ops/fused_norm.cu)（前两个）、[csrc/ops/fused_norm_act.cu](../../csrc/ops/fused_norm_act.cu)（后三个）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.fused_add_rmsnorm(Tensor x, Tensor residual, Tensor weight, float eps=1e-6) -> (Tensor, Tensor)`
  - `torch.ops.tinyops.fused_qk_norm_rope(Tensor q, Tensor k, Tensor q_weight, Tensor k_weight, Tensor cos_sin_cache, Tensor positions, float eps=1e-6, bool is_neox_style=True, int rotary_dim=0) -> (Tensor, Tensor)`
  - `torch.ops.tinyops.fused_rmsnorm_silu(Tensor x, Tensor weight, float eps=1e-6) -> Tensor`
  - `torch.ops.tinyops.rmsnorm_sigmoid_gate(Tensor x, Tensor gate, float eps=1e-5) -> Tensor`
  - `torch.ops.tinyops.gated_residual_rmsnorm(Tensor branch, Tensor residual, Tensor? weight, Tensor alpha, Tensor beta, float eps=1e-6, float gain_center=0.0) -> Tensor`
- Python 封装：[tinyops/ops/fused_norm.py](../../tinyops/ops/fused_norm.py)，对外暴露
  - `tinyops.fused_add_rmsnorm(x, residual, weight, eps=1e-6, *, stream=None) -> (normed, residual_out)`
  - `tinyops.fused_qk_norm_rope(q, k, q_weight, k_weight, cos_sin_cache, positions, eps=1e-6, is_neox_style=True, rotary_dim=None, *, stream=None) -> (q_out, k_out)`
  - `tinyops.fused_rmsnorm_silu(x, weight, eps=1e-6, *, stream=None) -> y`
  - `tinyops.rmsnorm_sigmoid_gate(x, gate, eps=1e-5, *, stream=None) -> y`
  - `tinyops.gated_residual_rmsnorm(branch, residual, weight, alpha, beta, eps=1e-6, gain_center=0.0, *, stream=None) -> out`

## 设计思路

- **校验**：设备（CPU/CUDA）、dtype（fp32/fp16/bf16/fp64）、contiguous、`dim >= 1`、`D > 0`、shape/dtype/device 匹配、`eps >= 0`；`fused_qk_norm_rope` 额外校验 `q/k` 为 3-D、`rotary_dim` 偶数且 `<= D`、`cos_sin_cache` 为 fp32 2-D 且第二维等于 `rotary_dim`、`positions` 1-D int32/int64。
- **`FusedAddRmsnormKernel`**（CUDA）：
  - 一个 block 处理一行（256 threads，grid = `rows`，每线程跨步遍历 `D`）；
  - 第一遍：`v = float(x) + float(residual)`，写 `res_out = cast_T(v)` 并累加 `v^2`；block 归约（8 warp shuffle + shared）得到 fp32 平方和；
  - 第二遍重新计算 `v`（避免额外 shared 缓冲，`D` 任意大）并写 `normed = cast_T(v * rsqrt(mean + eps) * float(weight))`；
  - 使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步，兼容 CUDA Graph。
- **`FusedQkNormRopeKernel`**（CUDA）：
  - grid `(T, Hq + Hk)`，block 256 threads：`h < Hq` 处理 `q` 的第 `h` 个 head，否则处理 `k` 的第 `h - Hq` 个 head；
  - 先计算该 head 的 fp32 平方和并 block 归约；
  - 再按旋转对分配线程：`p ∈ [0, R/2)` 并行计算 `n1/n2`（含 `RoundNorm<T>` 舍入）、从 `cos_sin_cache + pos * R` 读取 `c = crow[p]`、`s = crow[half + p]`，写回旋转后的两个通道；尾部 `[R, D)` 线程并行写舍入后的 normed；
  - `positions` 支持 int32/int64，kernel 内通过 `pos64` 标志分支，无 host 同步。
- **`FusedRmsnormSiluKernel` / `RmsnormSigmoidGateKernel`**（CUDA）：一个 block 处理一行（grid-stride，最多 65535 blocks），两趟计算；`hidden` 对齐且指针 16B 对齐时走 `RowVecTraits` 128-bit 向量路径（fp32 `float4`、fp16/bf16 8 元素），否则标量路径；block 大小按每行工作量自适应 `{32, 64, 128, 256}`；RMSNorm 平方和用 `BlockReduceSum`，输出一次舍入。
- **`GatedResidualRmsnormKernel`**（CUDA）：按 `(branch dtype, residual dtype)` 嵌套分派（支持混合精度）；一个 block 处理一行，两趟读取 `branch`/`weight` 计算平方和与归一化，第二趟结合 fp32 `alpha`/`beta` 与 `residual` 写出到 `residual` dtype；支持 `weight` 为空（模板内 `has_weight` 标志）。
- **CPU 路径**：按相同舍入边界逐行 / 逐 head 标量实现（fp32 中间计算，`RoundNorm` 处显式舍入；新算子平方和用 double 累加）。
- 典型收益：省去 residual add、RMSNorm、RoPE 的中间张量读写与多次 kernel launch；`fused_qk_norm_rope` 单 kernel 同时处理 Q/K 且逐 head 共享权重读取。

## 测试

[tests/test_fused_norm.py](../../tests/test_fused_norm.py) 共 110 个用例：

- `fused_add_rmsnorm`：`2 device × 3 dtype × 3 shape`（`(4,32)` / `(2,3,64)` / 奇数 `(7,17)`），校验 `residual_out` 与 `normed` 的舍入语义；fp64 CPU 用例；
- `fused_qk_norm_rope`：`2 device × 3 dtype × 2 RoPE 风格 × 2 rotary_dim`（`16 < D=32`、`32 == D`），int32/int64 positions，默认 `rotary_dim=D`；
- `fused_rmsnorm_silu` / `rmsnorm_sigmoid_gate`：`2 device × 3 dtype × 3 shape`；`gated_residual_rmsnorm`：`2 device × 5` 组 `(branch_dtype, residual_dtype)` 混合精度组合 × 2 shape × 3 组 `(weight, gain_center)`（含 `weight=None`、`gain_center=0/1`）；fp64 CPU 与空 rows；
- 空输入（`T=0` / 空 rows）、完整非法输入校验（shape、dtype、contiguous、`rotary_dim`、`cos_sin_cache`、positions、eps、alpha/beta 长度与 dtype、weight dtype）；
- CUDA Graph capture/replay（新旧算子同时入图）、非默认 CUDA stream；
- [tests/test_stream_arg.py](../../tests/test_stream_arg.py) 增加五个显式 `stream=` 用例（默认流与 side stream 输出逐位一致）。

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，理论带宽 912 GB/s）
- dtype：`float32` / `float16` / `bfloat16`
- `fused_add_rmsnorm`：`hidden=4096`，`rows ∈ {1, 16, 128, 1024, 4096, 16384}`，对比 PyTorch composite（`x + residual` + RMSNorm）
- `fused_qk_norm_rope`：Qwen3 GQA（`Hq=16, Hk=8, head_dim=128, rotary_dim=128`），`tokens ∈ {1, 16, 64, 256, 1024}`，对比 PyTorch composite（RMSNorm + NeoX RoPE）
- 指标：`fused_add_rmsnorm` 访存 `(4 * numel + hidden) * elem_size`、`5 FLOPs/elem`；`fused_qk_norm_rope` 访存 `2 * numel * elem_size + cache/weight`、`6 FLOPs/elem`

![fused_add_rmsnorm benchmark](../../benchmark/fused_norm/benchmark.png)

![fused_qk_norm_rope benchmark](../../benchmark/fused_norm/benchmark_qk.png)

完整数据见 [benchmark_results.md](../../benchmark/fused_norm/benchmark_results.md)。

新增三个算子的 benchmark（`hidden=4096`，`rows ∈ {1,16,128,1024,4096}`，对比 PyTorch 组合实现）见
[benchmark_rmsnorm_silu_results.md](../../benchmark/fused_norm/benchmark_rmsnorm_silu_results.md)、
[benchmark_sigmoid_gate_results.md](../../benchmark/fused_norm/benchmark_sigmoid_gate_results.md)、
[benchmark_gated_residual_results.md](../../benchmark/fused_norm/benchmark_gated_residual_results.md)。关键尺寸 `rows=4096`：

| 算子 | dtype | tinyops (ms) | torch (ms) | speedup |
|---|---|---:|---:|---:|
| `fused_rmsnorm_silu` | float32 | 0.2202 | 0.7699 | 3.50x |
| `fused_rmsnorm_silu` | float16 | 0.0928 | 1.0250 | 11.04x |
| `fused_rmsnorm_silu` | bfloat16 | 0.0931 | 1.0248 | 11.00x |
| `rmsnorm_sigmoid_gate` | float32 | 0.3038 | 0.8466 | 2.79x |
| `rmsnorm_sigmoid_gate` | float16 | 0.1402 | 1.2246 | 8.74x |
| `rmsnorm_sigmoid_gate` | bfloat16 | 0.1404 | 1.2243 | 8.72x |
| `gated_residual_rmsnorm` | float32 | 0.3180 | 1.1869 | 3.73x |
| `gated_residual_rmsnorm` | float16 | 0.2312 | 1.3170 | 5.70x |
| `gated_residual_rmsnorm` | bfloat16 | 0.2312 | 1.3175 | 5.70x |

### 复现

```bash
python benchmark/fused_norm/benchmark.py
python benchmark/fused_norm/benchmark_ext.py
```
