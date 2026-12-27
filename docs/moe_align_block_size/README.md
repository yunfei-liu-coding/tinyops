# moe_align_block_size 算子

## 算子定义

MoE 专家分块对齐（vLLM / flashinfer 布局），把扁平 top-k assignment 按 expert 分组并向上补齐到 `block_size` 的倍数，使 grouped GEMM 的每个 block 只属于一个 expert：

```
moe_align_block_size(topk_ids, num_experts, block_size):
  扁平 assignment id i = token * k + slot
  counts[e] = #{i : topk_ids.reshape(-1)[i] == e}
  padded[e] = ceil(counts[e] / block_size) * block_size
  max_padded = numel + num_experts * (block_size - 1)
  max_blocks = ceil(max_padded / block_size)

  sorted_token_ids int32 (max_blocks * block_size,):
    expert e 的 assignments 连续放在 [sum_{<e} padded, sum_{<e} padded + counts[e])，
    其后 padding 槽位填 sentinel = numel；末尾未使用块全部为 sentinel
  expert_ids int32 (max_blocks,):
    第 b 个 block 的 expert 下标；未使用的 block 为 -1
  num_tokens_post_pad int32 (1,):
    sum_e padded[e]（实际使用的 padded 行数）
```

- `topk_ids`：contiguous int32 / int64，任意 shape（通常 `(T, k)`），CPU / CUDA；值域 `[0, num_experts)`
- `num_experts >= 1`（CUDA 受 shared memory 限制 `<= 4095`），`block_size >= 1`
- expert 内部顺序未指定（CPU 为稳定递增；CUDA 用 shared atomic）；`sorted_token_ids` 可直接喂给 `moe_permute`，`expert_ids` / `num_tokens_post_pad` 可直接喂给 `grouped_gemm`
- CPU 路径校验 id 范围；CUDA 不校验（避免 host 同步）

## 接口

- C++/CUDA 实现：[csrc/ops/moe.cu](../../csrc/ops/moe.cu)（`MoeAlignBlockSize`）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.moe_align_block_size(Tensor topk_ids, int num_experts, int block_size=16) -> (Tensor, Tensor, Tensor)`
- Python 封装：[tinyops/ops/moe.py](../../tinyops/ops/moe.py)
  - `tinyops.moe_align_block_size(topk_ids, num_experts, block_size=16, *, stream=None) -> (sorted_token_ids, expert_ids, num_tokens_post_pad)`

## 设计思路

- **CPU**：统计 counts → 按 expert 顺序写 `expert_ids` 与 offsets → 稳定 scatter（`cursor[e]++`）写 `sorted_token_ids`，预填 sentinel / `-1`；校验每个 id 在 `[0, num_experts)`。
- **CUDA**：单 block kernel（256 线程；dynamic shared 存 `counts / offsets / cursors` 三个长度 `E` 的 int32 数组，要求 `E <= 4095`），无 host 同步、兼容 CUDA Graph：
  1. 并行清零 `counts`，并把 `sorted_token_ids` 填 sentinel、`expert_ids` 填 `-1`；
  2. shared atomic 直方图统计每个 expert 的 assignment 数；
  3. thread 0 串行前缀和：写 `offsets[e]`、`cursors[e] = 0`、按 block 数把 `expert_ids[block_cursor + b] = e`、写 `num_tokens_post_pad`；
  4. shared atomic 游标 scatter：`pos = offsets[e] + atomicAdd(&cursors[e], 1)`，`sorted_token_ids[pos] = i`。
- **校验**：设备、int32/int64、contiguous、`num_experts >= 1`、`block_size >= 1`、`numel <= INT32_MAX - 1`、CUDA `num_experts <= 4095`、CPU id 越界。

## 测试

[tests/test_moe.py](../../tests/test_moe.py) 中 `moe_align_block_size` 部分共 31 个用例：

- CPU / CUDA × int32/int64 × 7 组 `(rows, k, experts, block_size)`（含 `block_size=1`、`E=1`、`E=128`、空输入 `rows=0`）校验：输出 shape/dtype、`num_tokens_post_pad` 与 `expert_ids`（含未使用 block 为 `-1`）精确匹配参考、`sorted_token_ids` 每个 expert 段内的有效 assignment 集合一致且每个 assignment 恰好出现一次、padding 槽位为 sentinel
- 与 `moe_permute` 往返：`sorted_token_ids` 有效项恰好为 `x` 每个 token 重复 k 次，padding 行输出全零
- CPU 非法输入：`block_size=0`、`num_experts=0`、float dtype、非 contiguous、id 越界（int32/int64）

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- 配置：`topk_ids (tokens, 8)` int32、`experts=64, block_size=64`，`tokens ∈ {1, 8, 32, 128, 512}`，对比 torch eager 参考（`bincount + argsort + 构造 padded`）；脚本 [benchmark/moe_align_block_size/benchmark.py](../../benchmark/moe_align_block_size/benchmark.py)

| tokens | ours (ms) | torch (ms) | speedup |
|---:|---:|---:|---:|
| 1 | 0.0149 | 0.9527 | 64.08x |
| 8 | 0.0169 | 0.9065 | 53.62x |
| 32 | 0.0257 | 0.9339 | 36.29x |
| 128 | 0.0192 | 0.9644 | 50.17x |
| 512 | 0.0251 | 1.0216 | 40.72x |

说明：数据量很小（KB 级），耗时以 kernel 启动 / 串行前缀和延迟为主；单 kernel 无 host 同步实现相对 torch 多 kernel 参考加速 36–64x。完整数据见 [benchmark/moe_align_block_size/benchmark_results.md](../../benchmark/moe_align_block_size/benchmark_results.md)。

### 复现

```bash
python benchmark/moe_align_block_size/benchmark.py
```
