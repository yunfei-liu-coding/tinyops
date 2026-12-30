# Gemma RMSNorm 算子

## 算子定义

对输入最后一维做 Gemma 风格的 RMSNorm（权重按 `1 + weight` 缩放）：

```
y = x * rsqrt(mean(x^2, dim=-1) + eps) * (1 + weight)
```

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `x`：contiguous 张量，shape `(..., hidden)`
- 输入 `weight`：contiguous 1-D 张量，shape `(hidden,)`，dtype / device 与 `x` 相同；零初始化时等价于恒等缩放
- 输出：新分配的同 shape / dtype / device 张量
- 用途：pi0.5 中 PaliGemma LLM 的 `input_layernorm` / `post_attention_layernorm` / 最终 `norm`

## 接口

- C++/CUDA 实现：[csrc/ops/gemma_rmsnorm.cu](../../csrc/ops/gemma_rmsnorm.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.gemma_rmsnorm(Tensor x, Tensor weight, float eps) -> Tensor`
- Python 封装：[tinyops/ops/gemma_rmsnorm.py](../../tinyops/ops/gemma_rmsnorm.py)，对外暴露 `tinyops.gemma_rmsnorm(x, weight, eps=1e-6)`

## 设计思路

- **校验**：与 `rmsnorm` 相同（设备、dtype、contiguous、`x.dim() >= 1`、`weight` 为 1-D 且长度等于 `hidden`、与 `x` 同 dtype / device、`hidden > 0`、`eps >= 0`）。
- **数值实现**：平方和归约与缩放均在 `float32` 下进行；仿射因子为 `1.0f + weight`，最后按 round-to-nearest 转回输入 dtype；CPU 端平方和用 `double` 累加。
- **CUDA Kernel**：与 `rmsnorm` 一致的两趟算法（平方和归约 → 归一化缩放），复用 [csrc/include/tinyops/row_norm.h](../../csrc/include/tinyops/row_norm.h) 的 `RowVecTraits`（fp32 `float4` / fp16、bf16 8 元素 `uint4`）与 `BlockReduceSum`；一个 block 处理一行，block 大小随 `hidden` 在 `{32, 64, 128, 256}` 中自适应；不满足向量化条件时走标量路径。使用 `CUDAGuard` + 当前 stream，无 host 同步，兼容 CUDA Graph。

## 测试

[tests/test_gemma_rmsnorm.py](../../tests/test_gemma_rmsnorm.py) 覆盖（共 75 个用例）：

- `2 device × 3 dtype × 8 shape`（含标量/尾部路径与大尺寸），与 `x.float() * rsqrt(mean(x^2)+eps) * (1 + weight.float())` 参考实现对比
- 多组 `eps` 与默认 `eps=1e-6`
- 空行张量、非连续 `x` / `weight`、weight 形状/dtype/device 不匹配、0-d 输入、`hidden == 0`、`eps < 0`、不支持的 dtype
- `torch.ops.tinyops.gemma_rmsnorm` 命名空间直调
- CUDA Graph capture / 多次 replay、非默认 CUDA stream

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- dtype：`float32` / `float16` / `bfloat16`
- 扫描：`hidden=4096`，`rows ∈ {1, 16, 128, 256, 1024, 4096, 16384}`，与 PyTorch eager 组合实现对比
- 指标：访存量 `(2 * numel + hidden) * elem_size`，算力按 `4 FLOPs/elem` 估算

![Gemma RMSNorm benchmark](../../benchmark/gemma_rmsnorm/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/gemma_rmsnorm/benchmark_results.md)，关键尺寸（`rows=16,384, hidden=4096`）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 0.6556 | 819.0 | 2.2910 | 234.3 | 3.49x |
| float16 | 0.3287 | 816.7 | 3.2737 | 82.0 | 9.96x |
| bfloat16 | 0.3288 | 816.4 | 3.2730 | 82.0 | 9.95x |

结论：单次全局读取 `x`（fp32 值寄存器缓存，归约后直接归一化）后达到 ~816–819 GB/s（约 90% 峰值带宽）；相比 PyTorch eager 组合实现（`float()` 提升 + `pow/mean/rsqrt` 多次遍历）在 fp16/bf16 上快 ~10x，在 fp32 上快 3.5x。

### 复现

```bash
python benchmark/gemma_rmsnorm/benchmark.py
```
