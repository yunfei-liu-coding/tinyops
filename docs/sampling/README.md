# Sampling / Logits 管线

一组面向推理生成阶段的 logits 后处理与采样算子，全部按最后一维（vocab）逐行处理，前导维展平为 `rows`；支持 CPU / CUDA、float32 / float16 / bfloat16（softmax / argmax / top_k / renorm 等同时支持 float64），CUDA Graph 兼容，无 host 同步。

## 算子定义

### `softmax` / `log_softmax`

```
softmax(x)[r, d]     = exp(x[r, d] - max_d x[r, :]) / sum_d exp(...)
log_softmax(x)[r, d] = (x[r, d] - max_d x[r, :]) - log(sum_d exp(...))
```

- 输入 `x`：contiguous `(..., V)`，`V > 0`
- 输出：**float32**，shape 同 `x`

### `argmax`

```
argmax(x)[r] = argmax_d x[r, d]    # 并列时取最小索引
```

- 输出：int32 `(rows,)`

### `top_k`

```
values[r, :k], indices[r, :k] = top-k(x[r, :])  # 降序；并列取最小索引
```

- 输入 `x`：`(..., V)`；`1 <= k <= V`
- 返回 `(values float32 (..., k), indices int32 (..., k))`

### `top_k_renorm_probs` / `top_p_renorm_probs` / `min_p_renorm_prob`

对每行概率（负值按 0 处理）筛选后重归一化，输出 dtype / shape 同输入：

- `top_k_renorm_probs(probs, topk)`：保留降序前 `topk` 个（并列取最小索引），其余置 0，再除以保留项之和；`topk >= V` 直接返回 `probs` 拷贝；`topk >= 1`
- `top_p_renorm_probs(probs, topp)`：按 `(值降序, 索引升序)` 取最短前缀使累计和 `>= topp * sum`，其余置 0，再除以保留项之和；`topp <= 0` 或 `topp >= 1` 返回 `probs` 拷贝
- `min_p_renorm_prob(probs, min_p)`：保留 `p >= min_p * max(p)`，其余置 0，再归一化；`min_p <= 0` 返回 `probs` 拷贝；`0 <= min_p <= 1`

### `sampling_from_probs`

```
u = clamp(uniform_samples[r], 0, 1)
target = u * sum_d probs[r, d]
index = min { d : sum_{i<=d} probs[r, i] > target }   # 无满足时取最后一个正值索引
```

- `uniform_samples`：contiguous float32，元素数等于 `rows`（shape `(rows,)` 或 `(rows, 1)`）
- 输出：int32 `(rows, 1)`

### `sampling_from_logits`

```
temperature > 0: p = softmax(logits / temperature) -> sampling_from_probs(p, uniform)
temperature <= 0: argmax(logits)
```

- 输出：int32 `(rows, 1)`

## 接口

- C++/CUDA 实现：[csrc/ops/sampling.cu](../../csrc/ops/sampling.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
- Python 封装：[tinyops/ops/sampling.py](../../tinyops/ops/sampling.py)，均支持 `stream=` 关键字参数：

```python
tinyops.softmax(x, *, stream=None) -> Tensor
tinyops.log_softmax(x, *, stream=None) -> Tensor
tinyops.argmax(x, *, stream=None) -> Tensor
tinyops.top_k(x, k, *, stream=None) -> (values, indices)
tinyops.top_k_renorm_probs(probs, topk, *, stream=None) -> Tensor
tinyops.top_p_renorm_probs(probs, topp, *, stream=None) -> Tensor
tinyops.min_p_renorm_prob(probs, min_p, *, stream=None) -> Tensor
tinyops.sampling_from_probs(probs, uniform_samples, *, stream=None) -> Tensor
tinyops.sampling_from_logits(logits, uniform_samples, temperature=1.0, *, stream=None) -> Tensor
```

## 设计思路

- **校验**：CPU/CUDA、dtype、contiguous、`dim >= 1`、`V > 0`；`top_k` 校验 `1 <= k <= V`；`min_p ∈ [0, 1]`；`uniform_samples` 为同设备 contiguous fp32 且元素数等于 `rows`；`topk >= 1`。
- **CUDA 实现**（每个 block 处理一行，256 threads，8 warp）：
  - `SoftmaxKernel`：两遍 block 归约（max、sum exp），直接写 fp32；`log_softmax` 同 kernel 复用。
  - `ArgmaxKernel`：每线程跨步扫描维护 `(value, index)`（并列取小索引），warp shuffle + shared 归约。
  - `TopKKernel`：dynamic shared 位图标记已选元素，迭代 `k` 次 block argmax 选出降序 top-k；输出直接写全局 `values/indices`，不依赖排序库。
  - `TopKRenormKernel`：与 `TopKKernel` 相同的位图迭代选择，随后 block 求和并写回归一化概率；`topk >= V` 在 host 侧直接 `copy_`。
  - `TopPRenormKernel`：为避免 `O(V log V)` 排序，使用 **非负 float 位序单调性** 做 32 轮二分，找满足 `sum_{p >= t} p >= topp * sum` 的最大阈值 `t`；对 `p == t` 的并列项按索引升序用 256 线程分块前缀和（Hillis-Steele block scan）补齐到目标累计和，再归一化。复杂度 `O(32 * V / 256)`，适合大词表。
  - `MinPRenormKernel`：block 求 `max(p)`，阈值 `min_p * max`，筛选后 block 归约求和并归一化。
  - `SamplingFromProbsKernel` / `SamplingFromLogitsKernel`：每个线程负责连续 chunk（`ceil(V/256)`），计算 chunk 和并用 block inclusive scan 得到前缀；定位包含 `target = u * total` 的 chunk 后在该线程内顺序扫描找到首个 `acc > target` 的索引；`u = 1` 或无满足时回退到最后一个正值索引。`sampling_from_logits` 在同一 kernel 内先做 max 归约再计算 `exp((x - max) / temperature)`，避免物化概率张量；`temperature <= 0` 走 argmax 分支。
  - 所有 kernel 使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步；`top_k` / `top_k_renorm_probs` 位图 dynamic shared 超过 48 KB 时调用 `cudaFuncSetAttribute`。
- **CPU 路径**：逐行实现；`top_k` / renorm 使用 `std::partial_sort`（`top_k`）或排序（`top_p`）匹配并列规则；采样用双精度累加。
- **与 `fused_sampler` 的关系**：`fused_sampler` 仍是单算子 Gumbel-max 融合采样（repetition penalty → temperature → top-k → top-p → 采样）；本组算子提供可组合的 logits / probs 管线与确定性逆 CDF 采样（显式 `uniform_samples` 便于测试与投机采样复用）。

## 测试

[tests/test_sampling.py](../../tests/test_sampling.py) 共 162 个用例：

- `softmax` / `log_softmax`：`2 device × 3 dtype × 3 shape`（1-D / 2-D / 3-D 非 2 次幂词表）；
- `argmax`：`2 device × 3 dtype` + 并列取最小索引、全相等、全负；
- `top_k`：`2 device × 3 dtype × 2 shape × k∈{1,5}`，并列与 `k == V`；
- `top_k_renorm_probs`：`2 device × 3 dtype × topk∈{1,5,32}`（含 `topk >= V` 拷贝路径）；
- `top_p_renorm_probs`：`2 device × 3 dtype × topp∈{0,0.3,0.6,0.9,1.0}`，并列与全零行；
- `min_p_renorm_prob`：`2 device × 3 dtype × min_p∈{0,0.1,0.5,1.0}`；
- `sampling_from_probs`：显式分布 + `u ∈ {0,0.1,0.25,0.45,0.55,0.9,1.0}` 边界（含 `u=0` 与 `u=1` 回退）；
- `sampling_from_logits`：与 `softmax + sampling_from_probs` 对比、`temperature ∈ {0, -1, 0.5, 1.0, 2.0}`；
- 空 rows、完整非法输入校验（dtype、contiguous、0-d、k 范围、min_p 范围、uniform_samples 元素数/dtype/contiguous）；
- CUDA Graph capture/replay（`softmax` + `top_k` + `top_p_renorm_probs` + `sampling_from_logits` 入图）、非默认 CUDA stream；
- [tests/test_stream_arg.py](../../tests/test_stream_arg.py) 增加 9 个采样/管线算子的显式 `stream=` 用例。

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，理论带宽 912 GB/s）
- dtype：`float32` / `float16` / `bfloat16`
- 词表 `V = 151936`，`rows ∈ {1, 8, 32, 128}`，`top_k=50`、`top_p=0.9`、`min_p=0.1`
- 基线：`torch.softmax` / `torch.log_softmax`、`torch.topk`、sort+cumsum 的 top-p 组合实现、mask+renorm 的 min-p 组合实现、`softmax + torch.multinomial`

![softmax benchmark](../../benchmark/sampling/benchmark.png)

![logits pipeline benchmark](../../benchmark/sampling/benchmark_pipeline.png)

完整数据见 [benchmark_results.md](../../benchmark/sampling/benchmark_results.md)。关键观察（`V = 151936`）：

- `softmax` / `log_softmax` 为每行一个 256-thread block 的两遍归约，小 batch（rows=1/8/32）受单 block 串行读取与 block 同步限制（fp32 rows=1 约 0.41 ms vs torch 0.07 ms），rows=128 fp32 约 0.67 ms（231 GB/s，torch 的 0.57x）；后续可改为 split-V 多 block 归约；
- `top_k` 当前用位图迭代选择（每个 k 做一轮 block argmax），`k=50` 时 rows=1/8/32 约 7.2–15.6 ms，显著慢于 `torch.topk`（0.21–0.53 ms），大 batch 下差距缩小；后续可改 warp-level bitonic / radix 选择；
- `top_p_renorm_probs` 在 rows>=8 时与 sort+cumsum 基线相当或更快（1.08–1.13x），`min_p_renorm_prob` 在 rows=32 时约 2.89x，`sampling_from_logits` 在 rows=1/8/32 约 1.18–2.20x（融合 temperature softmax 与逆 CDF 采样，避免物化概率与 multinomial 中间步骤）；小 batch 吞吐仍受单 block/行限制，后续可做 split-V 与融合 top-k/top-p 采样。

### 复现

```bash
python benchmark/sampling/benchmark.py
```
