# add_gemma_rmsnorm 算子

## 算子定义

残差相加与 Gemma RMSNorm 融合（Qwen3.5 每个 decoder layer / final norm 的 residual add + norm）：

```
residual_out = (x + residual).to(x.dtype)                      # 与 torch 的 dtype 舍入一致
normed       = residual_out * rsqrt(mean(residual_out^2) + eps) * (1 + weight)
```

- `x`：contiguous float32 / float16 / bfloat16 `(..., H)`，CPU 或 CUDA
- `residual`：与 `x` 同 shape / dtype / device 的 contiguous 张量
- `weight`：contiguous 1-D `(H,)`，与 `x` 同 dtype / device（raw 权重，算子内做 `1 + weight`）
- `eps`：非负，加到平方均值上
- 返回 `(residual_out, normed)`，均为新分配的与 `x` 同 shape / dtype 的张量；`x` / `residual` 不被修改

等价于 `residual_out = x + residual; normed = gemma_rmsnorm(residual_out, weight, eps)`，其中归一化读取的是舍入到 `x.dtype` 后的 `residual_out`（与两步算子逐位一致）。

## 接口

- C++/CUDA 实现：[csrc/ops/norm_quant.cu](../../csrc/ops/norm_quant.cu)
- 注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，`torch.ops.tinyops.add_gemma_rmsnorm(Tensor x, Tensor residual, Tensor weight, float eps, bool inplace=False) -> (Tensor, Tensor)`
- Python 封装：[tinyops/ops/add_gemma_rmsnorm.py](../../tinyops/ops/add_gemma_rmsnorm.py)，`tinyops.add_gemma_rmsnorm(x, residual, weight, eps=1e-6, *, inplace=False, stream=None)`
- `inplace=True`：`residual` 原地更新并作为 `residual_out` 返回（不再分配残差张量；残差流复用同一缓冲区时逐层零分配）
- 相关算子：[gemma_rmsnorm_quant](../gemma_rmsnorm_quant/README.md)（norm + 量化、add + norm + 量化）、[gemma_rmsnorm](../gemma_rmsnorm/README.md)

## 设计思路

- **CUDA**：每个 block 负责一行（`rows > 65535` 时 grid-stride），按 `RowVecTraits` 做 128-bit 向量化（hidden 非向量对齐时退化为标量路径）；线程数按每线程工作量取 32 / 64 / 128 / 256。
  - pass 1：读 `x` / `residual`，在 fp32 相加后舍入到输入 dtype 得到 `residual_out`，写出并累加平方和；
  - block 内 `BlockReduceSum` 求 `inv_rms`；
  - pass 2：读 `residual_out` 与 `weight`，计算 `v * inv_rms * (1 + w)` 并单次舍入写 `normed`。
  - 当 `H * sizeof(scalar_t) <= 47 KiB` 时（如 hidden=2560/4096 的 bf16/fp32），pass 1 把 `residual_out` 缓存进动态 shared memory，pass 2 不再回读 global；否则回读 `residual_out`（L2 热）。
- **CPU**：逐行 fp32 相加并舍入，`double` 累加平方和（与 `gemma_rmsnorm` CPU 一致），再归一化输出。
- 支持非默认 stream 与 CUDA Graph capture/replay；`rows == 0` 直接返回空张量。

## 测试

[tests/test_norm_quant.py](../../tests/test_norm_quant.py) 覆盖（4 个融合算子共 293 个用例）：

- 8 种 shape（`(1,1)`、奇数 hidden `127/1023`、3-D 输入、`4096` 等）× 3 种 dtype × CPU / CUDA
- 与 PyTorch 参考及分步 tinyops 组合对照（`residual_out` 逐位一致、`normed` 按 dtype 容差、输入不被修改）
- `rows == 0`、全零输入、非法输入校验
- CUDA Graph capture/replay（多组输入 replay 结果正确）、非默认 stream

## Benchmark

脚本：[benchmark/add_gemma_rmsnorm/benchmark.py](../../benchmark/add_gemma_rmsnorm/benchmark.py)，结果：[benchmark_results.md](../../benchmark/add_gemma_rmsnorm/benchmark_results.md)（hidden=4096，RTX 3080 Ti）。

| rows | bf16 add+norm 融合 / 分步 | 加速 | bf16 add+norm+quant 融合 / 分步 | 加速 |
|---:|---|---:|---|---:|
| 1 | 0.0085 / 0.0139 ms | 1.64x | 0.0093 / 0.0202 ms | 2.17x |
| 128 | 0.0082 / 0.0117 ms | 1.44x | 0.0088 / 0.0195 ms | 2.22x |
| 1024 | 0.0453 / 0.0615 ms | 1.36x | 0.0433 / 0.0807 ms | 1.86x |
| 4096 | 0.1676 / 0.2249 ms | 1.34x | 0.1507 / 0.3025 ms | 2.01x（780 GB/s） |

- 分步基线为 `gemma_rmsnorm` + `torch` add + `quantize_per_token` 的 tinyops 组合；小 rows 收益主要来自少启动 kernel，大 rows 来自少读/写一遍 hidden。
