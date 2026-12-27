# grouped_gemm 算子

## 算子定义

MoE 分组 expert GEMM（配合 `moe_align_block_size` 的 `expert_ids` / `num_tokens_post_pad`）：

```
grouped_gemm(x, weight, expert_ids, block_m, bias=None, num_rows=None):
  num_blocks = ceil(M / block_m)
  block b 使用 expert e = expert_ids[b]，行范围 [b * block_m, (b+1) * block_m):
    y[r, n] = sum_k x[r, k] * weight[e, n, k] + bias[e, n]
  fp32 累加、单次舍入到 x.dtype
  e < 0 / e >= E / block 起始行 >= num_rows 的 block 置零（不加 bias）；
  行 >= num_rows 也置零（num_rows 为设备端标量，如 num_tokens_post_pad）
```

- `x`：contiguous `(M, K)`，float32 / float16 / bfloat16，CPU / CUDA
- `weight`：contiguous `(E, N, K)`，同 dtype/设备（`y = x @ weight[e]^T + bias[e]`，与 `linear` 的 `(N, K)` 布局一致）
- `expert_ids`：contiguous int32 / int64 1-D `(num_blocks,)`，同设备；`num_blocks == ceil(M / block_m)`
- `block_m >= 1`，必须与 `moe_align_block_size` 的 `block_size` 一致
- `bias`：可选 contiguous `(E, N)`，同 dtype/设备
- `num_rows`：可选标量 int32 / int64 tensor（1 个元素，同设备），在设备端读取，decode 时跳过 padding block 且无 host 同步
- 返回新分配的 `(M, N)`，同 dtype/设备；输入不被修改

## 接口

- C++/CUDA 实现：[csrc/ops/moe.cu](../../csrc/ops/moe.cu)（`GroupedGemm`）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.grouped_gemm(Tensor x, Tensor weight, Tensor expert_ids, int block_m, Tensor? bias=None, Tensor? num_rows=None) -> Tensor`
- Python 封装：[tinyops/ops/moe.py](../../tinyops/ops/moe.py)
  - `tinyops.grouped_gemm(x, weight, expert_ids, block_m, *, bias=None, num_rows=None, stream=None) -> y`
- 量化版本：`grouped_gemm_w8a8`（[docs/grouped_gemm_w8a8](../grouped_gemm_w8a8/README.md)）、`grouped_gemm_w4a8`（[docs/grouped_gemm_w4a8](../grouped_gemm_w4a8/README.md)）

## 设计思路

- **CUDA tiled kernel（`block_m ∈ {8, 16, 32, 64}`）**：
  - 每个 block 负责 `BM x BN` 输出 tile（`BN = 64, BK = 32`），4×4 寄存器分块（`TM = TN = 4`），线程数 `block_m * 4`（32/64/128/256），每线程 16 个 fp32 累加器；
  - 每个 k-tile 协作把 `x` 与 `weight[e]` 转 fp32 装入 shared（行步长 `BK + 1` 缓解 bank conflict），内层按 `kk` 顺序复用寄存器 `xv[4] / wv[4]` 做 16 次 FMA；
  - epilogue 加 bias（fp32）后单次舍入写回；`e < 0 / e >= E` 或 `r_base >= num_rows` 时直接写 0；`gr >= limit` 的行也写 0。
  - grid 为 `(num_blocks, ceil(N / 64))`，`num_rows` 在 kernel 内读设备端标量，无 host 同步、兼容 CUDA Graph。
- **per-row 回退 kernel**：`block_m` 不在 `{8, 16, 32, 64}` 时，grid 为 `(M, ceil(N / 256))`，每 block 一行一列块（`e = expert_ids[r / block_m]`），fp32 累加。
- **CPU**：按 block 遍历，double 累加、单次舍入；无效 / 跳过 block 用 `std::fill` 置零。
- **校验**：x 2-D、weight 3-D 且 `weight.size(2) == K`、同 dtype/设备、contiguous、`block_m >= 1`、`expert_ids` 1-D int32/int64 且长度等于 `ceil(M / block_m)`、bias `(E, N)`、`num_rows` 单元素 int32/int64。

## 测试

[tests/test_moe.py](../../tests/test_moe.py) 中 `grouped_gemm` 部分共 110 个用例：

- CPU / CUDA × f32/f16/bf16 × 7 组配置：tiled `block_m ∈ {8, 16, 32, 64}`、per-row 回退 `block_m=5`、`M` 非 `block_m` 整数倍、奇数 `N`/`K`（65/33、40/17）、重复 expert、`E=1`，对比逐 block 参考
- bias：`block_m ∈ {4, 8, 16, 32, 64}` × 3 dtype × 2 设备
- `num_rows`：tiled / 回退路径下跳过 padding block（含部分有效的最后一个 block）、int64 `num_rows`、`num_rows > M` 截断
- 无效 expert block：`-1` 与 `>= E` 的 block 置零（不加 bias）
- `K=0`（有/无 bias）、int64 `expert_ids`、空输入 `M=0`
- 非法输入：x 非 2-D、weight 非 3-D、K 不匹配、`expert_ids` 长度/维度/dtype 错误、`block_m=0`、bias shape 错误、`num_rows` dtype/元素个数错误、dtype 不一致、不支持的 dtype
- 完整 MoE 层端到端、CUDA Graph capture/replay、`tests/test_stream_arg.py` 显式 `stream=` 用例

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB；名义 FP32 FMA 34.71 TFLOPS / f16-bf16 Tensor Core 69.43 TFLOPS）
- 配置：`N=1024, K=2560, experts=64, topk=8, block_m=64`，`num_rows = num_tokens_post_pad`，`tokens ∈ {1, 32, 128, 512}`（active rows 512–6080），对比 torch eager 按 expert 循环 `x[r] @ w[e].T`（cuBLAS matmul）；脚本 [benchmark/grouped_gemm/benchmark.py](../../benchmark/grouped_gemm/benchmark.py)

| dtype | tokens=1 ours (ms / TFLOPS) | tokens=128 ours (ms / TFLOPS) | tokens=512 ours (ms / TFLOPS) | tokens=512 %roof | speedup 范围 |
|---|---:|---:|---:|---:|---:|
| float32 | 0.3788 / 7.09 | 2.4517 / 8.76 | 3.5400 / 9.00 | 25.9% | 1.41–1.95x |
| float16 | 0.3142 / 8.54 | 2.2665 / 9.47 | 3.3084 / 9.64 | 13.9% | 0.97–1.42x |
| bfloat16 | 0.3188 / 8.42 | 2.2672 / 9.47 | 3.2991 / 9.66 | 13.9% | 0.95–1.64x |

说明：当前为 fp32 累加的 4×4 寄存器分块 SIMT 基线，达到约 9–10 TFLOPS（FP32 FMA 屋顶的 26%、Tensor Core 屋顶的 14%）；小 M（decode，`tokens=1`）因跳过 padding block 并减少 kernel 启动开销快于 torch 按 expert 循环 1.4–2.0x，大 M 时与 cuBLAS 逐 expert matmul 基本持平（0.95–1.12x）。后续计划用 `mma.sync.m16n8k16` Tensor Core 路径、更优 block 调度与 `fused_experts` 融合提升大 M 吞吐。完整数据见 [benchmark/grouped_gemm/benchmark_results.md](../../benchmark/grouped_gemm/benchmark_results.md)。

### 复现

```bash
python benchmark/grouped_gemm/benchmark.py
```
