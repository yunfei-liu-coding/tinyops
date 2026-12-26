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

- **tile**：`BN = 64`、`BK = 32`、4 warps（128 线程）；`BM = 16`（decode，`M <= 16`）或 `BM = 64`（prefill）。warp 划分 `kWarpsM = BM/16`、`kWarpsN = 4/kWarpsM`，每 warp `kNTiles = BN/kWarpsN/8` 个 `16x8` 累加块。
- **AWQ 反量化直写 shared memory**：每个 k-tile 由 128 线程把 64×32 的 int4 权重反量化成 fp16/bf16 写入 padded smem（行步长 20 个 4 字节字 = 80 字节，16 字节对齐且 `ldmatrix` 无 bank conflict）。线程映射：`r = tid & 63` 固定输出通道 `n = n0 + r`，`k2 = (tid >> 6) + 2*it` 负责 8 个 k-pair；nibble 移位、`qzeros` 与 `scale` 在整组内为常量，被提到展开循环外；16 个 `qweight` 加载先批量发到寄存器再统一反量化/打包，隐藏 global 延迟。
- **激活加载**：`K` 为偶数时按 32-bit 字对齐批量加载（`BM=64` 每线程 4 字、`BM=16` 每线程 1 字），`m >= M` 的行置 0；奇数 `K` 或跨组 tile 走带谓词的对齐安全路径（`LoadPairU16`）。
- **`ldmatrix` + `mma`**：每 k-tile 2 个 `k=16` step：`ldmatrix.x4` 读 A、`ldmatrix.x2` 读 B，`mma.sync.aligned.m16n8k16.row.col.f32.f16/bf16.f16/bf16.f32` 累加 fp32。
- **decode 路径（`BM=16`）**：3 缓冲 smem 环 + 2 个 tile 的寄存器预取流水线（迭代 t 发起 tile t+2 的 global 加载，迭代 t+1 才写入 smem），把 global 延迟与 mma 解耦；输出网格较小时（`blocks_m * blocks_n < 256` 且 `K/32 >= 4`）沿 K 切分（split-K，最大 8 路），写 fp32 partial 后由 `LinearW4A16ReduceKernel` 合并 + bias + 单次舍入。`N = 4096, M <= 16` 时 split = 4（256 blocks），decode 延迟 ~0.041–0.048 ms。
- **prefill 路径（`BM=64`）**：单缓冲 + 批量加载 + 每 tile 1 次 `__syncthreads()`，4 warps 各负责 8 个 `16x8` 块（`kNTiles = 8`），`gridDim.x` 沿 N、`gridDim.y` 沿 M 排布（并发 block 共享同一批激活行）。
- **group 跟踪**：`G % 32 == 0` 且 `K` 为偶数时走快速路径（每个 k-tile 落在单个组内，用运行计数器 `g_tile / group_end` 推进，避免循环内 int64 除法）；其余情况走通用路径（逐元素 `gk0 / G`，支持任意 `G`、奇数 `K`）。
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
| 128 | 0.1505 ms (28.5 TFLOPS, 1.03x) / 0.1548 ms | 0.1305 ms (32.9 TFLOPS, 1.10x) / 0.1434 ms | 0.1305 ms (32.9 TFLOPS, 1.03x) / 0.1337 ms |
| 512 | 0.4403 ms (39.0 TFLOPS, 0.91x) / 0.4020 ms | 0.3813 ms (45.1 TFLOPS, 0.92x) / 0.3510 ms | 0.3809 ms (45.1 TFLOPS, 0.88x) / 0.3355 ms |
| 2048 | 1.5688 ms (43.8 TFLOPS, 0.76x) / 1.1921 ms | 1.4418 ms (47.7 TFLOPS, 0.77x) / 1.1127 ms | 1.4131 ms (48.6 TFLOPS, 0.76x) / 1.0727 ms |
| 4096 | 3.1257 ms (44.0 TFLOPS, 0.70x) / 2.1996 ms | 2.9989 ms (45.8 TFLOPS, 0.72x) / 2.1711 ms | 2.9981 ms (45.8 TFLOPS, 0.70x) / 2.0896 ms |

- 大 M 达到 44–49 TFLOPS（fp16/bf16 Tensor Core 屋顶的 63–70%），但低于 torch 基线（先反量化再跑 CUTLASS bf16 GEMM，~58–66 TFLOPS）：瓶颈是 kernel 内逐 tile 的 AWQ 反量化（每线程 16 个 `qweight` 加载 + 移位/转换/打包 + 写 smem）与 8 线程共享同一 int32 字的 8× 冗余加载。
- **后续优化方向**：用 warp shuffle 在 8 个共享同一 `j` 的线程间广播 nibble 字（16 次 LDG → 2 次）、`PRMT` 批量解包、B tile 双缓冲与更深流水线、更大 `BN`（128）提高计算访存比。

### Decode（`M ∈ {1, 4, 8, 16, 32, 64}`）

脚本：[benchmark_decode.py](../../benchmark/linear_w4a16/benchmark_decode.py)，结果：[decode_results.md](../../benchmark/linear_w4a16/decode_results.md)、[decode.png](../../benchmark/linear_w4a16/decode.png)、[decode_tflops.png](../../benchmark/linear_w4a16/decode_tflops.png)。

| M | out=f32 ours / torch | out=f16 ours / torch | out=bf16 ours / torch |
|---:|---|---|---|
| 1 | 0.0460 ms (190 GB/s, 2.56x) / 0.1176 ms | 0.0458 ms (191 GB/s, 2.59x) / 0.1187 ms | 0.0406 ms (216 GB/s, 2.67x) / 0.1085 ms |
| 4 | 0.0453 ms (195 GB/s, 2.59x) / 0.1172 ms | 0.0451 ms (195 GB/s, 2.62x) / 0.1180 ms | 0.0408 ms (216 GB/s, 2.67x) / 0.1087 ms |
| 8 | 0.0466 ms (192 GB/s, 2.54x) / 0.1181 ms | 0.0455 ms (195 GB/s, 2.61x) / 0.1186 ms | 0.0412 ms (215 GB/s, 2.63x) / 0.1085 ms |
| 16 | 0.0475 ms (192 GB/s, 2.48x) / 0.1180 ms | 0.0476 ms (189 GB/s, 2.44x) / 0.1162 ms | 0.0420 ms (214 GB/s, 2.61x) / 0.1096 ms |
| 32 | 0.0800 ms (119 GB/s, 1.48x) / 0.1185 ms | 0.0691 ms (134 GB/s, 1.70x) / 0.1174 ms | 0.0697 ms (133 GB/s, 1.57x) / 0.1097 ms |
| 64 | 0.0856 ms (121 GB/s, 1.40x) / 0.1202 ms | 0.0745 ms (131 GB/s, 1.57x) / 0.1169 ms | 0.0739 ms (132 GB/s, 1.49x) / 0.1102 ms |

- Decode 比 torch 基线快 1.4–2.7x：`M <= 16` 时 ~0.041–0.048 ms（有效带宽 189–216 GB/s，HBM 屋顶的 ~21–24%），受限于单 block 串行 k-tile 的延迟（`N = 4096` 仅 64 个 N-block，split-K=4 后 256 blocks）。
- **后续优化方向**：更高 split-K（受 partial 写回与 reduce 开销约束，实测 8 路反而变慢）、专用 GEMV/小 M SIMT 路径（避免 Tensor Core tile 的固定开销）、`BN=32` 提升 N 方向并行度。
