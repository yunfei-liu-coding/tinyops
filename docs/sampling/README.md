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

### `row_logsumexp`

```
mx[r] = max_d x[r, d]
log_sum[r] = log(sum_d exp(x[r, d] - mx[r]))
```

- 输出两个 **float32** 张量 `(mx, log_sum)`，shape 均为 `x.shape[:-1]`
- 与直接返回单个 `logsumexp` 不同，保留 `(max, logsumexp - max)` 两项可让调用方按
  `logprob = (x - max) - log_sum` 计算，避免大偏移 logits 下把小项舍入掉；全 NaN 行输出 NaN，全 `-inf` 行输出 `(-inf, 0)`

### `chain_speculative_sampling`

链式投机采样（对应 flashinfer `chain_speculative_sampling` / sglang speculative chain），显式传入均匀样本以保证确定性：

- `draft_probs`：`(B, S, V)`；`draft_token_ids`：`(B, S)` int32/int64；`target_probs`：`(B, S+1, V)`（比 draft 多一行 bonus）
- `uniform_samples`：contiguous float32，元素数 `B * (S + 1)`；每行前 `S` 个用于逐步接受判定，最后一个用于最终采样
- 逐请求顺序判定：`i = 0..S-1` 中 `u_i * draft_probs[b, i, id] < target_probs[b, i, id]` 则接受；遇到首个拒绝位置 `pos` 时，用 `max(target_probs[b, pos] - draft_probs[b, pos], 0)` 作为残差分布做逆 CDF 采样；若全部接受则从 `target_probs[b, S]` 采样 bonus token；`pos` 之后填 `-1`
- 返回 `(output_token_ids int32 (B, S+1), accepted_token_num int32 (B,), emitted_draft_token_num int32 (B,))`：前者为独立判定下可接受的 draft token 总数（包含前缀拒绝后的后续位置），后者为最终输出的 draft token 前缀长度（不含采样/ bonus token）；非法 draft id 视为拒绝
- 残差总质量退化到 0 时回退到 `target_probs[b, pos]` 采样；`S = 0` 时直接采样 `target_probs[:, 0]`，计数为 0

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
tinyops.row_logsumexp(x, *, stream=None) -> (max, log_sum)
tinyops.chain_speculative_sampling(
    draft_probs, draft_token_ids, target_probs, uniform_samples, *, stream=None
) -> (output_token_ids, accepted_token_num, emitted_draft_token_num)
```

## 设计思路

- **校验**：CPU/CUDA、dtype、contiguous、`dim >= 1`、`V > 0`；`top_k` 校验 `1 <= k <= V`；`min_p ∈ [0, 1]`；`uniform_samples` 为同设备 contiguous fp32 且元素数等于 `rows`；`topk >= 1`；`chain_speculative_sampling` 校验 `(B,S,V)/(B,S)/(B,S+1,V)` shape、dtype、设备、`draft_token_ids` 为 int32/int64 且 contiguous、`uniform_samples` 为 contiguous fp32 且元素数 `B*(S+1)`。
- **CUDA 实现**（通用行扫描 / 变换辅助函数 `RowScan` / `RowTransform`：对齐时 128-bit 向量化、4 路展开预取，非对齐或尾部回退标量；默认每 block 一行 256 threads，8 warp）：
  - `SoftmaxKernel`：两遍 block 归约（max、sum exp），直接写 fp32；`log_softmax` 同 kernel 复用。`V >= 16384` 时走 split-V 两阶段路径：`SoftmaxPartialKernel` 按 `chunk=2048/4096`（rows<=16 用 2048，否则 4096）在 `(rows * chunks)` 个 block 上并行计算每块 `(max, sum_exp)`，`SoftmaxFinalizeKernel` 合并 partial 得到全局 max/sum 并归一化输出，提升小 batch 的 SM 利用率。
  - `RowLogsumexpKernel`：每行单 block，向量化扫描先求 max 并检测 NaN，再求 `sum exp(x - max)`（fp16/bf16 用单次全局读的在线 max + exp-sum）；写出 `(max, log(sum))`，对 `±inf`/NaN 做稳定处理。
  - `ArgmaxKernel` / `TopK1Kernel`：128-bit 向量化跨步扫描维护 `(value, index)`（并列取小索引），warp shuffle + shared 归约。
  - `TopKRadixKernel`：对 fp32 值做保序 uint32 位键变换（`-0/+0` 归一为同键），用 4 轮 8-bit radix histogram（warp `match_any` + `popc` 聚合后单次 shared atomic）选出第 k 大阈值键；再收集严格大于阈值的元素和阈值并列元素（并列超过 k 时用 per-tile warp ballot 按索引升序取前若干），最后用 shared bitonic sort 输出降序 `(value, index)`；`k == 1` 走专用 `TopK1Kernel`，`k > 1024` 回退原 `TopKKernel` 位图迭代路径。`rows <= 32 && k <= 1024` 时走 **multi-block split-V radix**：每轮把每行切到 `S ∈ [2, 16]` 个 block（`S = clamp(128 / rows, 2, 16)`）分别用 128-bit 向量读取建立 shared histogram，写入全局 partial 缓冲区，再由 merge kernel 选择桶并更新设备端状态（prefix / remaining / equal_count），4 轮后由 gather kernel 完成候选收集与排序；全程无 host 同步，兼容 CUDA Graph。
  - `TopKRenormRadixKernel`：复用同一 radix 阈值/候选收集逻辑，用 shared 位图标记选中的 top-k 索引，再 block 归约求和并写回归一化概率；`topk >= V` 在 host 侧直接 `copy_`，`topk > 1024` 回退 `TopKRenormKernel`。
  - `TopPRenormKernel`：为避免 `O(V log V)` 排序与 32 轮全量扫描，使用 **冲突自由的 per-thread 5-bit radix 直方图**（256 线程各持 33 槽 float 直方图、padding 错开 bank；6 轮 5-bit + 1 轮 2-bit 共 7 轮）按非负 float 位序选出满足 `sum_{p >= t} p >= topp * sum` 的最大阈值键，并直接从直方图得到严格大于阈值的和；`p == t` 的并列项数在最后一轮一并统计，常见情况（并列项全部或全部不保留）用单次向量化读写完成，部分并列时用向量化 tile + warp 前缀计数按索引升序保留前若干项，再归一化。非 16B 对齐行回退标量 kernel。
  - `MinPRenormKernel`：向量化扫描求 `max(p)`，阈值 `min_p * max`，第二遍归约求和，第三遍向量化读写筛选归一化。
  - `SamplingFromProbsKernel` / `SamplingFromLogitsKernel`：单 block 路径先用 `RowScan` 向量化合并读取求 total（logits 先求 max 再算 `sum exp((x - max) / temperature)`），再用 `BlockFindCrossing`（tile 级 warp 前缀和）按索引顺序定位首个 `acc > target = u * total` 的元素，无满足时 `BlockLastPositive` 回退最后正值索引；`temperature <= 0` 走向量化 argmax 分支。`V >= 16384` 走 **split-V 两阶段**：`SamplingProbsPartialKernel` / `SamplingLogitsPartialKernel` 按 `chunk=2048/4096` 在 `(rows * chunks)` 个 block 上并行读一遍并写 partial（logits 寄存器缓存 chunk 值、按 `inv_t` 缩放）；`SamplingProbsFinalizeKernel` / `SamplingLogitsFinalizeKernel` 每行 1 block 合并 partial 定位目标 chunk，只重读该 chunk 做逆 CDF 交叉定位。
  - `ChainSpeculativeSamplingKernel`：thread 0 串行完成每请求的接受/拒绝链与前缀输出，并统计独立接受数和实际输出前缀长度；随后全 block 协作对 `max(target - draft, 0)` 残差分布（全接受时为 `target[b, S]`）做一次 block 前缀和逆 CDF 采样，写入拒绝位置/ bonus token，尾部填 `-1`。
  - 所有 kernel 使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步；`TopKKernel` / `TopKRenormKernel` / `TopKRenormRadixKernel` 的动态 shared 位图超过 48 KB 时调用 `cudaFuncSetAttribute`。
- **CPU 路径**：逐行实现；`top_k` / renorm 使用 `std::partial_sort`（`top_k`）或排序（`top_p`）匹配并列规则；采样用双精度累加。
- **与 `fused_sampler` 的关系**：`fused_sampler` 仍是单算子 Gumbel-max 融合采样（repetition penalty → temperature → top-k → top-p → 采样）；本组算子提供可组合的 logits / probs 管线与确定性逆 CDF 采样（显式 `uniform_samples` 便于测试与投机采样复用）。

## 测试

[tests/test_sampling.py](../../tests/test_sampling.py) 共 216 个用例：

- `softmax` / `log_softmax`：`2 device × 3 dtype × 3 shape`（1-D / 2-D / 3-D 非 2 次幂词表）；CUDA 大词表 split-V 路径 `3 dtype × shape ∈ {(1,20000),(8,20000),(40,20000)}`；
- `argmax`：`2 device × 3 dtype` + 并列取最小索引、全相等、全负；
- `top_k`：`2 device × 3 dtype × 2 shape × k∈{1,5}`，并列与 `k == V`；CUDA 大词表 radix 路径 `V=20000, k=50`；大量重复值（`k < equal_count` 触发 tile ballot）与 `-0/+0` 并列；
- `top_k_renorm_probs`：`2 device × 3 dtype × topk∈{1,5,32}`（含 `topk >= V` 拷贝路径）及并列行；
- `top_p_renorm_probs`：`2 device × 3 dtype × topp∈{0,0.3,0.6,0.9,1.0}`，并列与全零行；
- `min_p_renorm_prob`：`2 device × 3 dtype × min_p∈{0,0.1,0.5,1.0}`；
- `sampling_from_probs`：显式分布 + `u ∈ {0,0.1,0.25,0.45,0.55,0.9,1.0}` 边界（含 `u=0` 与 `u=1` 回退）；
- `sampling_from_logits`：与 `softmax + sampling_from_probs` 对比、`temperature ∈ {0, -1, 0.5, 1.0, 2.0}`；
- CUDA 大词表 split-V 采样路径：`V=20000`、`3 dtype`，`sampling_from_probs` / `sampling_from_logits`（`temperature ∈ {0.5, 1.0, 2.0}`）与 CPU 结果一致（含 `u=0`/`u=1` 与全零行回退）；
- `row_logsumexp`：`2 device × 3 dtype × 3 shape`、大偏移/全相等/double CPU、大词表与 NaN/`-inf` 行、空 rows 与校验；
- `chain_speculative_sampling`：手写接受/拒绝示例、全接受 bonus、前缀拒绝但独立接受计数、`S=0`、非法 draft id、`2 device × 3 dtype` 随机分布对比参考实现、空 batch 与完整校验；
- 空 rows、完整非法输入校验（dtype、contiguous、0-d、k 范围、min_p 范围、uniform_samples 元素数/dtype/contiguous、chain 输入 shape/dtype/设备）；
- CUDA Graph capture/replay（`softmax` + `top_k` + `top_p_renorm_probs` + `sampling_from_logits` 以及大词表 split softmax / `row_logsumexp` / `chain_speculative_sampling`）、非默认 CUDA stream；
- [tests/test_stream_arg.py](../../tests/test_stream_arg.py) 增加 11 个采样/管线算子的显式 `stream=` 用例（含 `row_logsumexp`、`chain_speculative_sampling`）。

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，理论带宽 912 GB/s）
- dtype：`float32` / `float16` / `bfloat16`
- 词表 `V = 151936`，`rows ∈ {1, 8, 32, 128}`，`top_k=50`、`top_p=0.9`、`min_p=0.1`
- 基线：`torch.softmax` / `torch.log_softmax`、`torch.topk`、sort+cumsum 的 top-p 组合实现、mask+renorm 的 min-p 组合实现、`softmax + torch.multinomial`、`amax + logsumexp`；另测 `chain_speculative_sampling`（B=rows, S=2）延迟

![softmax benchmark](../../benchmark/sampling/benchmark.png)

![logits pipeline benchmark](../../benchmark/sampling/benchmark_pipeline.png)

完整数据见 [benchmark_results.md](../../benchmark/sampling/benchmark_results.md)。关键观察（`V = 151936`）：

- `softmax` / `log_softmax`：split-V 路径使小 batch 从 0.41 ms 降到约 0.020–0.022 ms（rows=1 fp32，快于 torch 的 0.051 ms）；partial 归约 kernel 将 chunk 值缓存到寄存器（单次全局读），rows=128 fp32 从 0.378 降到 0.324 ms（快于 torch 0.379 ms，1.17x），fp16/bf16 rows=128 从 0.278 降到 0.240 ms（torch 0.523 ms，2.2x）；
- `top_k`：向量化 radix-select + 小 batch multi-block split-V（`rows <= 32`）使 `k=50` 达到 rows=1/8/32/128 约 0.11/0.11/0.22/0.47 ms（fp32）与 0.11/0.11/0.18/0.33 ms（fp16/bf16），对比 `torch.topk` 约 1.1–2.6x；
- `top_p_renorm_probs`：per-thread 5-bit radix 直方图 + 单次 coalesced 输出使 fp32 rows=1/8/32/128 约 0.16/0.19/0.29/0.83 ms（对比 sort+cumsum 基线最高 9.2x），fp16/bf16 rows=128 约 0.44 ms（约 17x）；fp16/bf16 rows=1 约 0.20 ms（约 0.9x，单 block 延迟受限）；
- `min_p_renorm_prob`：向量化三遍读写使 fp32 rows=1/128 约 0.039/0.38 ms（1.6–2.5x），fp16/bf16 rows=1/128 约 0.025/0.20 ms（约 3–6x）；
- `sampling_from_logits`：split-V 两阶段使 rows=1/8/32/128 达到 fp32 约 0.024/0.026/0.047/0.116 ms（对比 `softmax + torch.multinomial` 约 5.2–9.8x），fp16/bf16 约 0.025–0.030/0.026–0.031/0.035/0.071 ms（约 4.2–18x）；`sampling_from_probs` 同结构（无 exp）延迟更低，fp32 rows=1 约 0.015 ms；
- `row_logsumexp`：向量化扫描使 fp32 rows=1/8/32/128 约 0.028/0.029/0.054/0.185 ms（对比 torch 组合实现 0.074/0.093/0.240/0.744 ms，2.6–4.5x）；fp16/bf16 在线 max + exp-sum 单次全局读取，rows=1/8/32/128 约 0.054/0.055/0.059/0.071 ms（对比 torch 0.080/0.102/0.277/0.891 ms，最高 12.6x）；
- `chain_speculative_sampling`（B=rows, S=2）：B=1/8/32/128 约 0.14/0.20/0.27/0.99 ms（fp32），延迟主要来自最终残差/目标分布的逆 CDF 扫描。

### 复现

```bash
python benchmark/sampling/benchmark.py
```
