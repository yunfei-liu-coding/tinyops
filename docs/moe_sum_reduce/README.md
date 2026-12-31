# moe_sum_reduce 算子

## 算子定义

MoE 专家输出按 top-k 权重加权并 unpermute 归约回 token 顺序（配合 `moe_permute` 的重排顺序）：

```
moe_sum_reduce(x, topk_weights, sorted_token_ids, topk, num_tokens):
  对每个 padded 行 p，id = sorted_token_ids[p]:
    若 0 <= id < num_tokens * topk:
      token = id // topk, slot = id % topk
      out[token] += topk_weights[token, slot] * x[p]
    否则跳过（padding sentinel / 负 id）
  fp32 累加、单次舍入到 x.dtype
```

- `x`：contiguous `(P, H)`，float32 / float16 / bfloat16，CPU / CUDA（专家输出，padded 顺序）
- `topk_weights`：contiguous float32 `(num_tokens, topk)`，同设备（与 `topk_softmax` 输出一致）
- `sorted_token_ids`：contiguous int32 / int64 1-D `(P,)`，同设备，长度等于 `x.size(0)`
- `topk >= 1`，`num_tokens >= 0`
- 返回新分配的 `(num_tokens, H)`，同 `x` dtype/设备；输入不被修改
- CUDA 大 tokens 路径按 token 归并求和（fp32 累加、单次舍入），无 H 维全局 atomic；小 tokens（`<= 8`）走低延迟 atomic scatter 路径；求和顺序未指定（数值误差在 fp32 舍入内）

## 接口

- C++/CUDA 实现：[csrc/ops/moe.cu](../../csrc/ops/moe.cu)（`MoeSumReduce`）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.moe_sum_reduce(Tensor x, Tensor topk_weights, Tensor sorted_token_ids, int topk, int num_tokens) -> Tensor`
- Python 封装：[tinyops/ops/moe.py](../../tinyops/ops/moe.py)
  - `tinyops.moe_sum_reduce(x, topk_weights, sorted_token_ids, topk, num_tokens, *, stream=None) -> out`

## 设计思路

- **CPU**：分配 `num_tokens * H` 的 fp32 累加缓冲，遍历 padded 行做 `acc[token, h] += w * x[p, h]`，最后统一舍入到 `x.dtype`。
- **CUDA（`num_tokens > 8` 且 `padded_rows <= INT32_MAX`）**：按 token 紧凑归并，避免 fp32 临时缓冲和 H 维 `atomicAdd`：
  1. `MoeSumReduceSetupKernel`（单 block 256 线程）：统计每个 token 的有效 assignment 数（`num_tokens <= 4096` 时用共享内存计数，否则临时全局计数），块内 warp-shuffle 前缀和写出 `offsets (num_tokens+1)` 与写游标 `cursor`；
  2. `MoeSumReduceScatterListKernel`：遍历 padded 行，跳过 sentinel / 负 id，按 `cursor` 原子分配位置，生成紧凑的 `row_list` / `w_list`（权重按 `id = token*topk+slot` 直接读 `topk_weights[id]`）；
  3. `MoeSumReduceGatherKernel`：每 token 一个 block（grid-stride，256 线程）；对齐时按 `RowVecTraits<scalar_t>` 128-bit 向量读取每个归并行、fp32 累加、一次 `Pack` 写回，最后统一舍入到 `x.dtype`；支持重复 id / 缺失 slot。
  - 三次 kernel launch，与旧路径一致；无 host 同步，兼容 CUDA Graph。
- **CUDA（`num_tokens <= 8` 或 `padded_rows > INT32_MAX`）**：保留低延迟 atomic scatter 路径（每 padded 行一个 block，对 H 维向量化 `atomicAdd` 到 fp32 累加缓冲，再用转换 kernel 写回），小 batch 下减少准备阶段开销。
- 分配合并：`offsets` 与 `cursor` 共用一次 `torch::empty(2 * num_tokens + 1)`，仅 `num_tokens > 4096` 时额外分配计数缓冲。
- **校验**：`x` 2-D、浮点 dtype、contiguous、`topk_weights` float32 `(num_tokens, topk)`、`sorted_token_ids` 1-D int32/int64 且长度等于 `x.size(0)`、设备一致、`topk >= 1`、`num_tokens >= 0`。

## 测试

[tests/test_moe.py](../../tests/test_moe.py) 中 `moe_sum_reduce` 部分共 17 个用例：

- CPU / CUDA × f32/f16/bf16：由 `topk_softmax` + `moe_align_block_size` 生成真实布局，与 `index_add_` 参考对比（含 padding 行）
- 手工 padded 布局：混合 sentinel（`>= num_tokens * topk`）、负 id、int64 `sorted_token_ids`，并逐 token 核对加权结果
- 空输入 `num_tokens=0`、非法输入（weights dtype/shape、ids 长度/dtype、x 非 2-D、`topk=0`、不支持的 dtype）
- 完整 MoE 层端到端、CUDA Graph capture/replay

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- 配置：`hidden=2560, experts=64, topk=8, block_size=64`，`tokens ∈ {1, 8, 32, 128, 512}`，对比 torch eager `index_add_` 参考；脚本 [benchmark/moe_sum_reduce/benchmark.py](../../benchmark/moe_sum_reduce/benchmark.py)

| dtype | tokens=1 ours (ms) | tokens=128 ours (ms) | tokens=512 ours (ms) | tokens=512 GB/s | speedup 范围 |
|---|---:|---:|---:|---:|---:|
| float32 | 0.0174 | 0.0374 | 0.0882 | 535.4 | 8.62–20.81x |
| float16 | 0.0176 | 0.0243 | 0.0570 | 414.0 | 13.66–22.54x |
| bfloat16 | 0.0161 | 0.0244 | 0.0569 | 414.9 | 13.86–23.08x |

说明：相对 torch 多 kernel 参考（`nonzero`/掩码 + `index_add_` + cast）加速 9–23x；大 tokens（512）通过按 token 归并 + 128-bit 向量读取，fp32 有效带宽从 ~376 GB/s 提升到 ~535 GB/s、fp16/bf16 从 ~257/263 GB/s 提升到 ~414/415 GB/s，延迟分别由 0.1257/0.0920/0.0896 ms 降至 0.0882/0.0570/0.0569 ms（约 1.4–1.6x）；小 tokens 保持原低延迟 atomic 路径。完整数据见 [benchmark/moe_sum_reduce/benchmark_results.md](../../benchmark/moe_sum_reduce/benchmark_results.md)。

### 复现

```bash
python benchmark/moe_sum_reduce/benchmark.py
```
