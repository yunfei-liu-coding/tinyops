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

- **CUDA Tensor Core kernel（`float16` / `bfloat16` 且 `block_m ∈ {16, 32, 64}`）**：
  - `block_m == 64` 走宽 tile kernel `GroupedGemmTcWideKernel<T, BN, Threads>`：`BN = 128`（8 warp，256 threads）或 `BN = 256`（16 warp，512 threads，当 `num_blocks * ceil(N/256) >= 64` 时启用，进一步把 x 重读次数从 8 次降到 4 次）；4 个 warp 沿 M 各负责 16 行，其余 warp 沿 N 切分，每 warp 固定 16×64（`kNTiles = 8`）输出 tile、32 个 fp32 累加器；K tile 先以 `uint4` 预取到寄存器，写 shared 后与 MMA 重叠；`K > 0 && K % 32 == 0` 且 `x` / `weight` 16B 对齐时走 16B 向量化路径（每线程 1 个 A + 2 个 B `uint4`），否则逐 32-bit 字加载回退（`LoadPairU16` 兼容奇数 K、任意 N/尾块）；
  - `block_m ∈ {16, 32}` 保留 `GroupedGemmTcKernel<T, BM>`：每个 block `BM x 64` tile，128 threads，`kWarpsM = BM/16`、`kWarpsN = 4/kWarpsM`、`kNTiles = 64/kWarpsN/8`；
  - 两者均使用 `ldmatrix.x4/x2` + `mma.sync.m16n8k16`（fp32 累加）、shared 行步长 20 words 避免 bank conflict；epilogue 逐元素读 bias（`LoadBias1`，避免奇数 N 时的对齐/越界问题），对 4-byte 对齐地址使用 `StoreOut2` 双元素写回，否则逐元素写；`e < 0 / e >= E` 或 `r_base >= num_rows` 时写 0（不加 bias），`gr >= limit` 的行写 0；
  - grid 为 `(num_blocks, ceil(N / BN))`，`num_rows` 在 kernel 内读设备端标量，无 host 同步、兼容 CUDA Graph。
- **CUDA tiled SIMT kernel（`float32` 且 `block_m ∈ {8, 16, 32, 64}`，或 `block_m=8` 的 fp16/bf16）**：
  - `float32` 且 `block_m == 64` 走宽 tile kernel `GroupedGemmF32WideKernel<128, 256>`：`BN = 128`、256 threads，每线程 4×8 寄存器 tile（32 个 fp32 累加器）；线程列按 `kColGroups = 16` 交错（`col = col_group + j * kColGroups`）避免 padded shared 读取 bank conflict；`K > 0 && K % 32 == 0` 且 16B 对齐时用 `float4` 寄存器预取下一 K tile 与 FMA 重叠，否则逐元素加载回退；
  - 其它（`block_m=8/16/32` 或 double）：每个 block 负责 `BM x 64` 输出 tile（`BN = 64, BK = 32`），4×4 寄存器分块（`TM = TN = 4`），线程数 `block_m * 4`（32/64/128/256），每线程 16 个 fp32 累加器；
  - 每个 k-tile 协作把 `x` 与 `weight[e]` 转 fp32 装入 shared（行步长 `BK + 1` 缓解 bank conflict），内层按 `kk` 顺序复用寄存器 `xv[4] / wv[4]` 做 FMA；
  - epilogue 加 bias（fp32）后单次舍入写回；`e < 0 / e >= E` 或 `r_base >= num_rows` 时直接写 0；`gr >= limit` 的行也写 0。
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
| float32 | 0.2968 / 9.04 | 1.8341 / 11.71 | 2.6141 / 12.19 | 35.1% | 1.89–2.46x |
| float16 | 0.1940 / 13.83 | 0.9653 / 22.25 | 1.0576 / 30.14 | 43.4% | 2.25–2.51x |
| bfloat16 | 0.1940 / 13.84 | 0.9664 / 22.22 | 1.0583 / 30.12 | 43.4% | 2.19–3.23x |

说明：float32 在 `block_m=64` 走宽 tile SIMT kernel（`BN=128`、256 threads、每线程 4×8 寄存器 tile、线程列交错消除 shared bank conflict、`float4` 寄存器预取），tokens=512 达 12.2 TFLOPS（FP32 FMA 屋顶的 35.1%，较原 `BN=64` 路径提升约 1.35x）；float16 / bfloat16 走 `mma.sync.m16n8k16` Tensor Core 路径（FP32 累加），宽 tile（`BN=128/256`）+ 寄存器预取使 tokens=512 达 30.1 TFLOPS（Tensor Core 屋顶的 43.4%，较原 `BN=64` 路径提升约 1.6x），较 torch 按 expert 循环的 cuBLAS matmul 快 2.19–3.23x。完整数据见 [benchmark/grouped_gemm/benchmark_results.md](../../benchmark/grouped_gemm/benchmark_results.md)。

### 复现

```bash
python benchmark/grouped_gemm/benchmark.py
```
