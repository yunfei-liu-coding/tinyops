# gemma_rmsnorm_quant 算子

## 算子定义

Gemma RMSNorm 与 per-token 对称 int8 量化融合（以及再融合残差相加的三合一版本），用于 W8A8 线性层输入：

```
# gemma_rmsnorm_quant(x, weight, eps)
normed = gemma_rmsnorm(x, weight, eps)          # 先舍入到 x.dtype
q, scale = quantize_per_token(normed)           # scale = max|normed| / 127, q = clamp(round_half_even(normed / scale), -127, 127)

# add_gemma_rmsnorm_quant(x, residual, weight, eps)
residual_out = (x + residual).to(x.dtype)
q, scale = quantize_per_token(gemma_rmsnorm(residual_out, weight, eps))
```

- `x` / `residual`：contiguous float32 / float16 / bfloat16 `(..., H)`，CPU 或 CUDA，`residual` 与 `x` 同 shape / dtype / device
- `weight`：contiguous 1-D `(H,)`，与 `x` 同 dtype / device（raw 权重，算子内 `1 + weight`）
- 返回：`gemma_rmsnorm_quant` 返回 `(q, scale)`；`add_gemma_rmsnorm_quant` 返回 `(residual_out, q, scale)`。`q` 为 int8、形状同 `x`；`scale` 为 float32、形状 `x.shape[:-1]`；全零行 `scale = 0`、`q = 0`
- 与 `quantize_per_token(gemma_rmsnorm(...))` 逐位一致（归一化结果按输入 dtype 舍入后再求 `max_abs`）

## 接口

- C++/CUDA 实现：[csrc/ops/norm_quant.cu](../../csrc/ops/norm_quant.cu)
- 注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.gemma_rmsnorm_quant(Tensor x, Tensor weight, float eps) -> (Tensor, Tensor)`
  - `torch.ops.tinyops.add_gemma_rmsnorm_quant(Tensor x, Tensor residual, Tensor weight, float eps, bool inplace=False) -> (Tensor, Tensor, Tensor)`
- Python 封装：[tinyops/ops/gemma_rmsnorm_quant.py](../../tinyops/ops/gemma_rmsnorm_quant.py)
  - `tinyops.gemma_rmsnorm_quant(x, weight, eps=1e-6, *, stream=None)`
  - `tinyops.add_gemma_rmsnorm_quant(x, residual, weight, eps=1e-6, *, inplace=False, stream=None)`（`inplace=True` 时 `residual` 原地更新并作为 `residual_out` 返回，不再分配残差张量）
- 相关算子：[add_gemma_rmsnorm](../add_gemma_rmsnorm/README.md)、[gemma_rmsnorm](../gemma_rmsnorm/README.md)、[quantize](../quantize/README.md)

## 设计思路

- **CUDA**：每个 block 负责一行（grid-stride），`RowVecTraits` 128-bit 向量化（hidden 非对齐时退化为标量路径），线程数按每线程工作量取 32 / 64 / 128 / 256。
  - pass 1：读 `x`（三合一版同时读 `residual`、舍入相加并写 `residual_out`），累加平方和；
  - `BlockReduceSum` 求 `inv_rms`；
  - pass 2：读 `x`（或缓存）与 `weight`，计算 `round_dtype(v * inv_rms * (1 + w))`，在舍入后的值上求 `max_abs`；三合一版的输入是 `residual_out`；
  - `BlockReduceMax` 求 `max_abs`，`scale = max_abs / 127`（thread 0 写出）；
  - pass 3：`q = clamp(__float2int_rn(y / scale), -127, 127)`，按 4/8 元素向量写 int8；`scale == 0` 时整行写 0。
  - 当 `H * sizeof(scalar_t) <= 47 KiB` 时使用动态 shared memory 缓存：`gemma_rmsnorm_quant` 在 pass 1 缓存 `x`、pass 2 覆盖为 `normed`；`add_gemma_rmsnorm_quant` 在 pass 1 缓存 `residual_out`、pass 2 覆盖为 `normed`；pass 3 直接从 shared memory 量化，global 只读一遍 `x` / `residual` / `weight`、写一遍 `residual_out` / `q`。超出容量时 pass 3 重新计算 `normed`。
- **CPU**：逐行计算归一化（`double` 平方和，与 `gemma_rmsnorm` CPU 一致）写入临时 `normed`，再按 `quantize_per_token` 的 CPU 规则量化（`std::nearbyint` 半偶舍入，`scale = max_abs / 127`，`scale == 0` 输出 0）。
- 支持非默认 stream 与 CUDA Graph capture/replay；`rows == 0` 返回空张量。

## 测试

[tests/test_norm_quant.py](../../tests/test_norm_quant.py) 覆盖（4 个融合算子共 293 个用例）：

- 8 种 shape × 3 种 dtype × CPU / CUDA：与 PyTorch 参考、分步 tinyops 组合（`q` 逐位一致、`scale` 1e-6 内一致）对照
- `rows == 0`、全零输入（`scale = 0`、`q = 0`）、非法输入校验
- CUDA Graph capture/replay、非默认 stream

## Benchmark

脚本：[benchmark/add_gemma_rmsnorm/benchmark.py](../../benchmark/add_gemma_rmsnorm/benchmark.py)，结果：[benchmark_results.md](../../benchmark/add_gemma_rmsnorm/benchmark_results.md)（hidden=4096，RTX 3080 Ti）。

| rows | bf16 norm+quant 融合 / 分步 | 加速 | bf16 add+norm+quant 融合 / 分步 | 加速 |
|---:|---|---:|---|---:|
| 1 | 0.0074 / 0.0171 ms | 2.31x | 0.0093 / 0.0202 ms | 2.17x |
| 128 | 0.0074 / 0.0130 ms | 1.76x | 0.0088 / 0.0195 ms | 2.22x |
| 1024 | 0.0235 / 0.0452 ms | 1.92x | 0.0433 / 0.0807 ms | 1.86x |
| 4096 | 0.0695 / 0.1766 ms | 2.54x | 0.1507 / 0.3025 ms | 2.01x（780 GB/s） |

- 分步基线为 `gemma_rmsnorm` + `quantize_per_token`（三合一再加 `torch` add）；大 rows 下三合一有效带宽约 780 GB/s（HBM 屋顶 ~85%）。
