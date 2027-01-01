# linear_w4a16 算子

## 算子定义

AWQ W4A16 线性层（AWQ int4 权重在 kernel 内实时反量化为 fp16/bf16，与激活走 Tensor Core，fp32 累加，融合 bias）：

```
W[n, k] = (q[k, n] - zp[k / G, n]) * scale[k / G, n]     # 反量化后先舍入到 x 的 dtype
y[m, n] = sum_k x[m, k] * W[n, k] + bias[n]              # fp16/bf16 Tensor Core，fp32 累加
```

- `x`：contiguous 激活 `(..., K)`，前导维展平为 `M = prod(x.shape[:-1])`；dtype 为 float16 / bfloat16（Tensor Core 路径）或 float32（朴素参考路径）
- `qweight`：AWQ int4 权重 int32 `(K, N/8)`（见 [docs/awq](../awq/README.md)）
- `scales`：per-group scale `(K/G, N)`，dtype 必须与 `x` 相同；`G = K / scales.shape[0]`
- `qzeros`：AWQ 零点 int32 `(K/G, N/8)`
- `bias`：可选 contiguous `(N,)`，dtype 可为 float32 / float16 / bfloat16（fp32 下相加）
- `out_dtype`：可选 float32（默认）/ float16 / bfloat16，单次舍入
- 支持设备：CPU、CUDA；输出形状 `x.shape[:-1] + (N,)`

## 接口

- C++/CUDA 实现：[csrc/ops/linear_w4a16.cu](../../csrc/ops/linear_w4a16.cu)
- 注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，`torch.ops.tinyops.linear_w4a16(Tensor x, Tensor qweight, Tensor scales, Tensor qzeros, Tensor? bias, ScalarType? out_dtype=None) -> Tensor`
- Python 封装：[tinyops/ops/linear_w4a16.py](../../tinyops/ops/linear_w4a16.py)，`tinyops.linear_w4a16(x, qweight, scales, qzeros, bias=None, *, out_dtype=None, stream=None)`
- 配套算子：`quantize_awq_weight` / `awq_dequantize`（[docs/awq](../awq/README.md)）

## 设计思路

### CUDA：手写 Tensor Core kernel（`mma.sync.m16n8k16`）

- **AWQ 反量化（无需整数转换）**：nibble `q` 直接 OR 进 fp32 魔法数 `2^23` 位型 `0x4B000000` 的低尾数位，浮点读数为 `2^23 + q`；减去 `float(2^23 + z)` 精确得到 `q - z`，乘 fp32 `scale` 后用一条 `cvt.rn.{f16,bf16}x2.f32` 把两个结果打包成一个 32 位字写入 smem。结果与 `static_cast<T>(float(q - z) * float(scale))` 逐位一致，但避开了低吞吐的整数→浮点转换。
- **shared memory 布局**：A/B tile 行步长 20 个 4 字节字 = 80 字节（`BK = 32` 个 16-bit 元素 = 16 字 + 4 字 padding）：16 字节对齐（`cp.async` / `ldmatrix` 可用）且 `ldmatrix` fragment 读取无 bank conflict。
- **decode 路径（`M <= 16`，BM=16, BN=64, 4 warps）**：3 缓冲 smem 环 + 2 个 tile 的寄存器预取流水线（迭代 t 发起 tile t+2 的 global 加载，迭代 t+1 才写入 smem）；输出网格较小时（`blocks_n * split < 256` 且 `K/32 >= 4`）沿 K 切分（split-K，最大 8 路），写 fp32 partial 后由 `LinearW4A16ReduceKernel` 合并 + bias + 单次舍入。`N = 4096, M <= 16` 时 split = 4（256 blocks），延迟 ~0.042–0.049 ms。
- **prefill 路径（`M > 16`，BM=64/BN=64 4 warps 或 BM=128/BN=128 8 warps）**：warp 划分 `kWarpsN = 2`、沿 M 每 warp 负责 2 个 m16 行块（`kMTiles = 2`）、每 warp `kNTiles = BN/2/8` 个 `16x8` 累加块；每 k-tile 2 个 `k = 16` step（`ldmatrix.x4` 读 A、`ldmatrix.x2` 读 B + `mma`）。`ldmatrix` / `mma` 为 `asm volatile` 无法由编译器重排，因此 `mma_tile` 内做软件流水：A 分片提前一个 k-step 预取（`a[2][kMTiles][4]`），B 分片提前一个 n-tile 双缓冲（`b[2][2]`），隐藏 ldmatrix 写后读延迟（原实现所有 warp 在 `__syncthreads` 后同相位卡在 `ldmatrix.x2 → mma`）。k-tile 走 2 级 smem 流水：
  - 迭代开始 `cp.async` 16B 把下一个 A tile 异步搬入另一块 A 缓冲，同时把下一个 B tile 的 `qweight` / `scale` / `qzero` 预取进寄存器（`load_b`）；
  - 当前 tile 的 mma 执行（覆盖 global 延迟），随后把寄存器里的权重反量化写入另一块 B 缓冲（`store_b`）；
  - 每个 k-tile 仅 1 次 `__syncthreads()`（双缓冲保证写的缓冲上一轮已被读完）。
  - 128×128 tile 用 `__launch_bounds__(256, 2)` 把寄存器限制在 128（64 个累加器）以保持 2 blocks/SM；grid `x` 沿 N、`y` 沿 M，并发 block 共享同一批激活行。
- **tile 选择**：`ceil(M/128) * ceil(N/128) >= 512` 用 128×128（权重反量化与同步开销摊薄 4 倍；流水化后 512..1023 block 的中间网格也全面快于 128×64，故不再使用 mid tile）；更小网格用 64×64（更细的调度粒度）；输出网格 `blocks_m * blocks_n < 256` 时沿 K split-K（≤8 路，`split * 4 <= k_tiles`），fp32 partial + reduce kernel。
- **epilogue**：bias 在 fp32 相加、单次舍入到 `out_dtype`；prefill 输出用流式存储（`__stcs`，evict-first），避免输出写入挤占 L2 中的 A/B tile。
- **group 跟踪**：`G % 32 == 0` 且 `x` 16B 对齐时走快速路径（每个 k-tile 落在单个组内，运行计数器 `group_end` 推进，避免循环内 int64 除法，A 用 `cp.async` 16B 搬运）；其余情况走通用路径（逐元素 `gk0 / G`，支持任意 `G`、奇数 `K`、部分 k-tile、非对齐张量）。
- **float32 激活**：`LinearW4A16F32Kernel` 标量参考实现（反量化权重先 cast 到 fp32 再乘，fp32 累加，bias 后单次舍入）。
- 无 host 同步，兼容 CUDA Graph（split-K 的 partial 张量通过 PyTorch caching allocator 在流内分配）。

### CPU 实现

逐 `(m, n)` 反量化（权重先 cast 到 `x` 的 dtype）后 fp32 累加，加 bias，单次舍入到 `out_dtype`。

## 测试

[tests/test_linear_w4a16.py](../../tests/test_linear_w4a16.py)（共 121 个用例）覆盖：

- 12 种 `(M, N, K, G)` 形状（含 `G < BK`、奇数 `K/G = 9`、非对齐 M/N、`M=1`/`M=65`/`M=300` 多块、单组/多组）× 3 种 `x` dtype × CPU / CUDA，与参考实现（反量化权重 cast 到 x dtype 后 fp32 matmul）比对
- 输出 dtype（f32/f16/bf16）× bias（None / f32 / f16 / bf16）组合、对称权重
- 3-D `(2, 3, K)` 输入与 1-D `(K,)` 输入；`M == 0` / `N == 0`；全零权重输出等于 bias
- 输入校验（dtype、维度、K/N 不匹配、scales dtype、out_dtype、contiguous、设备、bias）
- `torch.ops.tinyops.linear_w4a16`、CUDA Graph capture/replay、非默认 stream

## Benchmark

配置均为 `N = K = 4096`、AWQ group_size = 128、bfloat16 激活、fp32 bias，RTX 3080 Ti（80 SM，HBM 屋顶 912.1 GB/s，fp16/bf16 Tensor Core 屋顶 69.43 TFLOPS）。torch 基线为每次调用先 `tinyops.awq_dequantize`（int4 → bf16）再 `F.linear`；正确性用 fp32 参考（反量化权重 fp32 matmul + bias）校验。

### Prefill（`M ∈ {128, 512, 2048, 4096}`）

脚本：[benchmark_prefill.py](../../benchmark/linear_w4a16/benchmark_prefill.py)，结果：[prefill_results.md](../../benchmark/linear_w4a16/prefill_results.md)、[prefill_tflops.png](../../benchmark/linear_w4a16/prefill_tflops.png)。

| M | out=f32 ours / torch | out=f16 ours / torch | out=bf16 ours / torch |
|---:|---|---|---|
| 128 | 0.1272 ms (33.8 TFLOPS, 1.22x) / 0.1548 ms | 0.1090 ms (39.4 TFLOPS, 1.31x) / 0.1427 ms | 0.1096 ms (39.2 TFLOPS, 1.21x) / 0.1327 ms |
| 512 | 0.3783 ms (45.4 TFLOPS, 1.06x) / 0.4018 ms | 0.3254 ms (52.8 TFLOPS, 1.08x) / 0.3502 ms | 0.3273 ms (52.5 TFLOPS, 1.03x) / 0.3379 ms |
| 2048 | 1.2941 ms (53.1 TFLOPS, 0.92x) / 1.1923 ms | 1.1198 ms (61.4 TFLOPS, 0.95x) / 1.0686 ms | 1.1237 ms (61.2 TFLOPS, 0.89x) / 1.0056 ms |
| 4096 | 2.3507 ms (58.5 TFLOPS, 0.94x) / 2.1987 ms | 2.1367 ms (64.3 TFLOPS, 0.99x) / 2.1219 ms | 2.1434 ms (64.1 TFLOPS, 0.95x) / 2.0294 ms |

- prefill 在 `M = 4096` 达到 64.1–64.3 TFLOPS（fp16/bf16 Tensor Core 屋顶的 92–93%，tile 内融合反量化；fp32 输出受写回开销影响 58.5 TFLOPS），`M = 128/512` 超过 torch 基线 1.0–1.3x；`M = 2048` 达到 61.2–61.4 TFLOPS（0.89–0.95x）。
- 关键优化（本轮）：`ldmatrix` / `mma` 都是 `asm volatile`，编译器无法重排，原本 `LdMatrixX2(b) → 2×Mma` 的相邻写后读依赖在 `__syncthreads` 后所有 warp 同相位卡顿。把 `mma_tile` 改为软件流水：A 分片提前一个 k-step 预取（`a[2][kMTiles][4]`）、B 分片提前一个 n-tile 双缓冲（`b[2][2]`）再成对发射 mma。128×128 tile（launch_bounds 2 block/SM）在 M=4096 从 60.7–61.3 提升到 64.1–64.3 TFLOPS（f32 输出 55.0→58.5 TFLOPS），M=2048 从 59.5–59.9 提升到 61.2–61.4 TFLOPS；64×64 小 tile（M≤1024/1536 或小 N）同样受益。流水化后的 128×128 在 M=2048–3584 全面快于原 128×64 mid tile（M=2048 61.2 vs 55.2 TFLOPS），因此移除 mid tile 分支，big 阈值保持 `blocks128 >= 512`。
- 剩余差距（torch 先 `awq_dequantize` 再跑 cuBLAS bf16 GEMM，~63–68 TFLOPS）：`M = 2048` 的 512 个 block 在 80 SM × 2 block/SM 上有 3.2 波尾部量化；f32 输出（67 MB vs fp16/bf16 的 34 MB）写回开销；每 k-tile 的反量化/`__syncthreads` 固定开销。
- **后续优化方向**：对 2048 附近的 M 用 stream-K/持久化调度消除尾部 wave、epilogue 走 shared memory 中转做 16B 向量写回以降低 f32 写回开销。

### Decode（`M ∈ {1, 4, 8, 16, 32, 64}`）

脚本：[benchmark_decode.py](../../benchmark/linear_w4a16/benchmark_decode.py)，结果：[decode_results.md](../../benchmark/linear_w4a16/decode_results.md)、[decode.png](../../benchmark/linear_w4a16/decode.png)、[decode_tflops.png](../../benchmark/linear_w4a16/decode_tflops.png)。

| M | out=f32 ours / torch | out=f16 ours / torch | out=bf16 ours / torch |
|---:|---|---|---|
| 1 | 0.0481 ms (182 GB/s, 2.45x) / 0.1177 ms | 0.0479 ms (183 GB/s, 2.42x) / 0.1162 ms | 0.0427 ms (205 GB/s, 2.54x) / 0.1085 ms |
| 4 | 0.0479 ms (185 GB/s, 2.43x) / 0.1163 ms | 0.0428 ms (206 GB/s, 2.69x) / 0.1151 ms | 0.0421 ms (209 GB/s, 2.58x) / 0.1088 ms |
| 8 | 0.0486 ms (184 GB/s, 2.40x) / 0.1166 ms | 0.0429 ms (207 GB/s, 2.68x) / 0.1148 ms | 0.0429 ms (207 GB/s, 2.54x) / 0.1086 ms |
| 16 | 0.0493 ms (185 GB/s, 2.39x) / 0.1179 ms | 0.0433 ms (208 GB/s, 2.68x) / 0.1161 ms | 0.0434 ms (207 GB/s, 2.52x) / 0.1095 ms |
| 32 | 0.0678 ms (140 GB/s, 1.76x) / 0.1195 ms | 0.0586 ms (158 GB/s, 1.98x) / 0.1158 ms | 0.0584 ms (158 GB/s, 1.87x) / 0.1095 ms |
| 64 | 0.0720 ms (143 GB/s, 1.66x) / 0.1196 ms | 0.0642 ms (153 GB/s, 1.82x) / 0.1168 ms | 0.0641 ms (153 GB/s, 1.72x) / 0.1102 ms |

- Decode 比 torch 基线快 1.7–2.7x：`M <= 16` 走 BM=16 decode kernel，~0.042–0.049 ms（有效带宽 180–210 GB/s，HBM 屋顶的 ~20–23%），受限于单 block 串行 k-tile 的延迟（`N = 4096` 仅 64 个 N-block，split-K=4 后 256 blocks）；`M = 32/64` 走 BM=64/BN=64 prefill kernel（split-K=4），从 1.4–1.7x 提升到 1.7–2.0x。
- **后续优化方向**：更高 split-K（受 partial 写回与 reduce 开销约束，实测 8 路反而变慢）、专用 GEMV/小 M SIMT 路径（避免 Tensor Core tile 的固定开销）、`BN=32` 提升 N 方向并行度。
