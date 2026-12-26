# linear_w8a8 算子

## 算子定义

W8A8 int8 线性层（int8 输入 × int8 权重，int32 精确累加，反量化 + bias 融合输出）：

```
acc[m, n] = sum_k x_q[m, k] * w_q[n, k]            # int32 精确累加
y[m, n]   = fp32(acc[m, n]) * (x_scale[m] * w_scale[n]) + bias[n]
```

- `x_q`：contiguous int8 `(..., K)`，前导维展平为 `M = prod(x_q.shape[:-1])`
- `x_scale`：contiguous float32 `(...,)`（per-token，形状 `x_q.shape[:-1]`）
- `w_q`：contiguous int8 `(N, K)`；`w_scale`：contiguous float32 `(N,)`（per-output-channel）
- `bias`：可选 contiguous `(N,)`，dtype 可为 float32 / float16 / bfloat16（fp32 下相加）
- `out_dtype`：可选 float32（默认）/ float16 / bfloat16，单次舍入
- 支持设备：CPU、CUDA；输出形状 `x_q.shape[:-1] + (N,)`

## 接口

- C++/CUDA 实现：[csrc/ops/linear_w8a8.cu](../../csrc/ops/linear_w8a8.cu)
- 注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，`torch.ops.tinyops.linear_w8a8(Tensor x_q, Tensor x_scale, Tensor w_q, Tensor w_scale, Tensor? bias, ScalarType? out_dtype=None, Tensor? out=None) -> Tensor`
- Python 封装：[tinyops/ops/linear_w8a8.py](../../tinyops/ops/linear_w8a8.py)，`tinyops.linear_w8a8(x_q, x_scale, w_q, w_scale, bias=None, *, out_dtype=None, out=None, stream=None)`
- `out`：可选的预分配连续输出张量（形状 `x_q.shape[:-1] + (N,)`，dtype 与 `out_dtype` 一致；`out_dtype=None` 时取 `out.dtype`），写入后直接返回，不再分配输出（decode 静态缓冲复用用）
- 配套量化算子见 [docs/quantize](../quantize/README.md)：`quantize_per_token` / `quantize_per_channel` / `dequantize` / `silu_and_mul_quant`

## 设计思路

### CUDA：三条路径（decode GEMV / CUTLASS 融合 epilogue / 朴素回退）

- **小 M（decode，`M <= 4`）dp4a GEMV kernel**：每 warp 负责 2 个输出通道，lane 以 16B 向量读 `w_q` 与 `x_q`，`__dp4a` 做 int32 精确累加，warp 内 `__shfl_down_sync` 归约后由 lane 0 乘 `x_scale[m] * w_scale[n]`、加 bias 并写回。无共享内存、无 workspace、单 kernel；要求 `K % 16 == 0` 且 `x_q / w_q` 16B 对齐。`M = 1` 时权重 16.8 MB 只读一次，实测 ~0.025 ms（~680 GB/s，HBM 屋顶 ~75%）。
- **中大 M：CUTLASS int8 Tensor Core + 自定义 epilogue visitor**：`cutlass::gemm::kernel::DefaultGemm<int8_t, RowMajor, 16, int8_t, ColumnMajor, 16, float, RowMajor, int32_t, OpClassTensorOp, Sm80, ...>`（`mma.sync.m16n8k32.s8`，`OpMultiplyAddSaturate`，int32 精确累加），epilogue 用 `EpilogueWithVisitorFromExistingEpilogue` 接入自定义 `W8A8EpilogueVisitor`：
  - visitor 按 `OutputTileIterator::thread_start() + ThreadMap::iteration_offset(frag_idx)` 得到每个 4 元素访问的 `(row, col)`，直接从 int32 累加器算出 `fp32(acc) * (x_scale[row] * w_scale[col]) + bias[col]`，单次舍入后用 `float4`（fp32）/ `uint2`（fp16/bf16，4 元素 8B）直接写回输出张量；
  - 不再分配 int32 中间张量，也不再启动独立的 `DequantBiasKernel`：每层 GEMM 从 2 kernel + 2 分配降为 1 kernel + 1 分配，且省去 `M×N×4` 字节的 int32 写回与重读。
- **tile 选择**：默认 `Large = 128x128x64`（warp `64x64x64`，3 stages）；`M <= 128` 或 128×128 网格 CTA 数不足（`large_blocks * 2 < sm_count`）时用 `Small = 64x128x64`（warp `32x64x64`）提升并行度。
- **对齐要求**：GEMV 要求 `K % 16 == 0`；CUTLASS 路径要求 `K % 16 == 0`、`N % 16 == 0` 且 `x_q / w_q` 16B 对齐（int8 的 128-bit 向量化对齐为 16 元素，epilogue 4 元素访问在 N 对齐下不越界）；否则回退到朴素 int32 累加 kernel（单 kernel 内融合累加 + 反量化 + bias）。
- `K == 0` 时直接输出 bias（无 bias 则全 0），不再对可能未初始化的 scale 做 `0 * NaN` 乘法。

### CPU 实现

逐 `(m, n)` 做 int32 精确累加，随后在 fp32 下乘以 `x_scale[m] * w_scale[n]` 并加 bias，单次舍入到 `out_dtype`。

## 测试

[tests/test_linear_w8a8.py](../../tests/test_linear_w8a8.py) 覆盖（共 82 个用例）：

- 11 种 `(M, N, K)` 形状（含 `M=1..4` GEMV 路径、CUTLASS 融合 epilogue 路径、奇数/非 16 对齐回退路径、`M=17` 等）× CPU / CUDA
- 输出 dtype（f32/f16/bf16）× bias（None / f32 / f16 / bf16）组合
- 3-D `(B, S, K)` 输入与 1-D `(K,)` + 0-d scale 输入；`K=0` / `M=0` / `N=0`
- 输入校验（dtype、维度、K 不匹配、scale/bias 形状与 dtype、out_dtype、contiguous、设备）
- `torch.ops.tinyops.linear_w8a8`、CUDA Graph capture/replay、非默认 stream

## Benchmark

Benchmark 按 prefill / decode 拆分为两个脚本（与 `linear` 一致），配置均为 `N = K = 4096`、per-token `x_scale` + per-channel `w_scale` + fp32 bias，RTX 3080 Ti。int8 算力屋顶（名义时钟 1695 MHz）= 277.71 TOPS（GeForce Ampere 每 SM 2048 int8 ops/clk = 8× FP32 FMA 峰值）。torch 基线为 `torch._int_mm`（M > 16）+ 单独的 dequant/bias 逐元素 kernel；`M <= 16` 时 `torch._int_mm` 不支持，基线退化为 fp32 matmul + dequant。

### Prefill（`M ∈ {128, 512, 2048, 4096}`）

脚本：[benchmark/benchmark_prefill.py](../../benchmark/linear_w8a8/benchmark_prefill.py)，结果：[prefill_results.md](../../benchmark/linear_w8a8/prefill_results.md)、[prefill_tops.png](../../benchmark/linear_w8a8/prefill_tops.png)。

| M | out=f32 ours / torch | out=f16 ours / torch | out=bf16 ours / torch |
|---:|---|---|---|
| 128 | 0.0389 ms (110.4 TOPS, 39.7% roof, 1.62x) / 0.0631 ms | 0.0365 ms (117.8 TOPS, 42.4%, 2.19x) / 0.0799 ms | 0.0371 ms (115.9 TOPS, 41.7%, 1.87x) / 0.0694 ms |
| 512 | 0.0967 ms (177.7 TOPS, 64.0%, 2.26x) / 0.2185 ms | 0.0877 ms (196.0 TOPS, 70.6%, 2.61x) / 0.2286 ms | 0.0891 ms (192.8 TOPS, 69.4%, 2.58x) / 0.2300 ms |
| 2048 | 0.3058 ms (224.7 TOPS, 80.9%, 2.33x) / 0.7133 ms | 0.2757 ms (249.3 TOPS, 89.8%, 2.73x) / 0.7533 ms | 0.2793 ms (246.0 TOPS, 88.6%, 2.68x) / 0.7485 ms |
| 4096 | 0.5652 ms (243.1 TOPS, 87.6%, 2.28x) / 1.2882 ms | 0.5296 ms (259.5 TOPS, 93.4%, 2.62x) / 1.3883 ms | 0.5292 ms (259.7 TOPS, 93.5%, 2.77x) / 1.4668 ms |

- 融合 epilogue 后大 M 下 f16/bf16 输出达到 246–260 TOPS（int8 屋顶的 ~89–94%，已超过单独 `torch._int_mm` 的 ~0.64 ms / 214 TOPS），比 `torch._int_mm` + 分离 dequant/bias 快 2.3–2.8x；`M = 128` 受网格并行度限制为 40–42% 屋顶。

### Decode（`M ∈ {1, 4, 8, 16, 32, 64}`）

脚本：[benchmark/benchmark_decode.py](../../benchmark/linear_w8a8/benchmark_decode.py)，结果：[decode_results.md](../../benchmark/linear_w8a8/decode_results.md)、[decode.png](../../benchmark/linear_w8a8/decode.png)、[decode_tops.png](../../benchmark/linear_w8a8/decode_tops.png)。

| M | out=f32 ours / torch | out=f16 ours / torch | out=bf16 ours / torch |
|---:|---|---|---|
| 1 | 0.0250 ms (673 GB/s, 1.3 TOPS, 9.16x) / 0.2290 ms | 0.0246 ms (683 GB/s, 9.02x) / 0.2224 ms | 0.0247 ms (682 GB/s, 9.08x) / 0.2240 ms |
| 4 | 0.0346 ms (489 GB/s, 3.9 TOPS, 6.75x) / 0.2334 ms | 0.0332 ms (507 GB/s, 6.84x) / 0.2272 ms | 0.0334 ms (505 GB/s, 6.84x) / 0.2282 ms |
| 8 | 0.0334 ms (508 GB/s, 8.0 TOPS, 7.76x) / 0.2594 ms | 0.0306 ms (552 GB/s, 8.06x) / 0.2466 ms | 0.0307 ms (550 GB/s, 8.09x) / 0.2486 ms |
| 16 | 0.0345 ms (497 GB/s, 15.6 TOPS, 7.23x) / 0.2492 ms | 0.0312 ms (545 GB/s, 7.96x) / 0.2486 ms | 0.0313 ms (544 GB/s, 7.94x) / 0.2483 ms |
| 32 | 0.0339 ms (515 GB/s, 31.6 TOPS, 1.56x) / 0.0529 ms | 0.0334 ms (515 GB/s, 2.64x) / 0.0881 ms | 0.0334 ms (515 GB/s, 1.72x) / 0.0575 ms |
| 64 | 0.0356 ms (509 GB/s, 60.3 TOPS, 1.56x) / 0.0553 ms | 0.0345 ms (511 GB/s, 1.75x) / 0.0602 ms | 0.0346 ms (509 GB/s, 1.76x) / 0.0608 ms |

- `M = 1` 走 dp4a GEMV：0.0247 ms、有效带宽 682 GB/s（HBM 屋顶 912 GB/s 的 ~75%），比 torch 基线快 9.1x；`M = 4..64` 走 CUTLASS 融合 epilogue 路径，0.031–0.035 ms（~490–550 GB/s），比 torch 快 1.6–8.1x。
- 权重 16.8 MB / 912 GB/s ≈ 18 µs 为 `M = 1` 理论下限；`M = 8..64` 仍受 `Small = 64x128x64` tile 的 CTA 数与 K 方向串行限制，后续可用 split-K 逼近屋顶。
