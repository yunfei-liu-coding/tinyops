# Linear 算子

## 算子定义

线性层（GEMM）：`y = x @ weight^T + bias`。

- `x`：contiguous `(..., K)`，前导维展平为 `M = prod(x.shape[:-1])`
- `weight`：contiguous `(N, K)`
- `bias`：可选 contiguous `(N,)`
- 输出：`y` shape 为 `x.shape[:-1] + (N,)`，dtype / device 与 `x` 相同
- 支持 dtype：`float32 / float16 / bfloat16`（`x / weight / bias` 需一致），支持设备：CPU / CUDA

## 接口

- C++/CUDA 实现：[csrc/ops/linear.cu](../../csrc/ops/linear.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.linear(Tensor x, Tensor weight, Tensor? bias) -> Tensor`
- Python 封装：[tinyops/ops/linear.py](../../tinyops/ops/linear.py)，对外暴露 `tinyops.linear(x, weight, bias=None) -> y`
- 构建：`tinyops/_ext.py` 在检测到 `3rdparty/cutlass/include` 时自动加入 include 路径；缺失时 `linear.cu` 通过 `__has_include` 检测并回退到 naive kernel

## 设计思路

- **校验**：`x.dim() >= 1`、`weight.dim() == 2`、`weight.size(1) == x.size(-1)`、dtype ∈ {f32, f16, bf16} 且 `x / weight / bias` 一致、同设备、全部 contiguous；`bias` 若给出须为 `(N,)`；`M == 0` 或 `N == 0` 直接返回空张量；`K == 0` 输出为零（+ bias 广播）。
- **CUDA 分派**（按 `M` 与 dtype 选择路径；`bias` 一律在 fp32 下相加、仅一次输出舍入）：
  1. **Tiny-M GEMV kernel**（`float16/bfloat16: M <= 4`，`float32: M <= 8`，要求 `K % kVec == 0` 且 `x / weight` 16 字节对齐）：每个 warp 负责一个输出特征行 `n`，用 128-bit 向量加载流式读取 weight 行（只读一次），`x` 行直接从 global/L1 读取（数据量小、跨 warp 复用命中缓存），无共享内存与 barrier；warp 内归约后在 fp32 加 bias 并写出。
  2. **小 M split-K CUTLASS**（`float16/bfloat16: 5 <= M <= 64`，`float32: 9 <= M <= 128`）：`cutlass::gemm::device::GemmSplitKParallel`，沿 K 维切分以提升 block 数量与占用率（每个 block 只读自己那段 K 切片，weight 总量仍只读一次），GEMM kernel 将 fp32 部分和写入 workspace，再由 reduction kernel 汇总并在 fp32 下加 bias（`beta = 1`，输出预先填充 bias 广播值）后一次舍入写出。`split_k` 按目标 block 数（约 256）计算并限制在 `[1, 8]` 且不超过 K 方向的迭代数；`split_k == 1` 时退回普通 `device::Gemm`。
  3. **中/大 M Tensor Core**（`float16/bfloat16: M > 64`）：`OpClassTensorOp` + `Sm80`，`MmaShape 16x8x16`，fp32 累加，`LinearCombination<Element, 8, float, float>`；`65 <= M <= 128` 用 `32x128x32`（warp `32x64x32`）tile 保证 block 数；`M > 128` 默认用 `128x128x32`（warp `64x64x32`）tile（3 stages），若 128×128 tile 的 CTA 数不足（`large_blocks * 2 < sm_count`，如 patch_embed `M=256, N=1152` 仅 18 CTA）则回退到 `32x128x32` 以暴露更多并行度（SM 数首次调用时缓存）。要求 `K % 8 == 0`、`N % 8 == 0` 且 `x / weight / y` 16 字节对齐。
  4. **fp32 中大 M**（`M > 128`）：`OpClassSimt` + `Sm80`，`128x128x8`（warp `32x64x8`，2 stages，标量访问），CTA 数不足（`large_blocks * 2 < sm_count`）时回退到 `64x64x8`；`M <= 128` 的奇数/非对齐回退用 `64x64x8`（warp `32x32x8`）。
  5. **回退**：奇数/非对齐 shape（16-bit 不满足对齐或 `K % 8 != 0`）、`K == 0` 或缺少 CUTLASS 时使用 fp32 累加的 naive CUDA kernel（bias 直接参与 fp32 累加）。
- **bias 精度**：CUTLASS 路径先以向量化 kernel 将输出预填充为 bias 广播值，GEMM/reduction 以 `beta = 1` 在 fp32 下完成 `accum + bias` 后一次舍入，避免低精度二次舍入。
- 使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步；split-K 的 workspace 通过 PyTorch CUDA caching allocator 申请，兼容 CUDA Graph。
- **CPU 路径**：三重循环 fp32 累加（含 bias），最后一次舍入。

## 测试

[tests/test_linear.py](../../tests/test_linear.py) 覆盖（共 169 个用例）：

- `2 device × 3 dtype × 11 组 shape × 有无 bias`：1-D / 2-D / 3-D / 4-D `x`，Tiny-M、split-K、`32x128` Mid、`128x128` Large、奇数 shape naive 回退路径
- 非 16B 对齐指针（storage offset）回退路径
- 空维度：`M = 0`、`N = 0`、`K = 0`（含 bias 广播）
- bias 大数抵消测试（对齐 / 奇数 shape）：验证 bias 在 fp32 下相加、仅一次输出舍入
- 输出为新分配张量
- 非法输入校验（维度、dtype、设备、contiguous、shape、bias）
- `torch.ops.tinyops.linear` 命名空间直调
- CUDA Graph capture / 多次 replay（decode `M=1` 与 prefill `M=64`）、非默认 CUDA stream

## Benchmark

prefill 与 decode 分别由独立脚本测量：

- prefill：[benchmark/linear/benchmark_prefill.py](../../benchmark/linear/benchmark_prefill.py) → [prefill_results.md](../../benchmark/linear/prefill_results.md)、[prefill.png](../../benchmark/linear/prefill.png)
- decode：[benchmark/linear/benchmark_decode.py](../../benchmark/linear/benchmark_decode.py) → [decode_results.md](../../benchmark/linear/decode_results.md)、[decode.png](../../benchmark/linear/decode.png)、[decode_tflops.png](../../benchmark/linear/decode_tflops.png)

设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，理论带宽 912 GB/s，FP32 FMA 峰值 34.71 TFLOPS）。形状固定 `N = K = 4096`，带 bias，对比 `torch.nn.functional.linear`（cuBLAS）。

计算屋顶（名义时钟 1695 MHz）：fp32 为 FP32 SIMT FMA 峰值 **34.71 TFLOPS**；f16/bf16 为 Tensor Core（FP32 累加）峰值 **69.42 TFLOPS**（GeForce Ampere 每 SM 512 FLOPs/clk，即 FP32 FMA 的 2 倍；实际 boost 时钟约 1.75 GHz，故实测可略超名义屋顶，视为满载）。

### Prefill（`M ∈ {128, 512, 2048, 4096}`）

![Linear prefill benchmark](../../benchmark/linear/prefill.png)

| dtype | M=128 | M=512 | M=2048 | M=4096 |
|---|---:|---:|---:|---:|
| float32 | 11.83 TFLOPS (34.1% roof, 0.76x) | 18.39 (53.0%, 0.90x) | 20.62 (59.4%, 0.99x) | 21.15 (60.9%, 1.10x) |
| float16 | 47.34 (68.2%, 1.19x) | 59.88 (86.2%, 0.97x) | 70.01 (100.8%, 0.98x) | 71.64 (103.2%, 1.00x) |
| bfloat16 | 50.41 (72.6%, 0.88x) | 59.83 (86.2%, 0.97x) | 70.05 (100.9%, 0.93x) | 71.95 (103.6%, 1.03x) |

### Decode（`M ∈ {1, 4, 8, 16, 32, 64}`）

![Linear decode benchmark](../../benchmark/linear/decode.png)

![Linear decode TFLOPS](../../benchmark/linear/decode_tflops.png)

| dtype | M=1 | M=4 | M=8 | M=16 | M=32 | M=64 |
|---|---:|---:|---:|---:|---:|---:|
| float32 | 0.083 ms (1.03x) | 0.086 (1.33x) | 0.103 (1.05x) | 0.246 (0.44x) | 0.187 (0.59x) | 0.301 (0.46x) |
| float16 | 0.046 (1.04x) | 0.058 (0.88x) | 0.061 (0.83x) | 0.061 (0.83x) | 0.063 (0.81x) | 0.065 (0.78x) |
| bfloat16 | 0.043 (1.08x) | 0.057 (0.88x) | 0.059 (0.85x) | 0.060 (0.84x) | 0.062 (0.82x) | 0.065 (0.79x) |

结论：

- prefill 大 M 下 f16/bf16 达 70–72 TFLOPS，相当于名义 Tensor Core 屋顶（69.42 TFLOPS）的 ~100%（实际 boost 时钟更高，略超 100%），与 cuBLAS 基本持平（0.93–1.03x）；fp32 大 M 达 20.6–21.2 TFLOPS（FP32 屋顶的 59–61%，0.99–1.10x）；`M = 128` 的 f16 快于 cuBLAS（1.19x），bf16 0.88x，fp32 0.76x。
- decode 为权重流式读取的带宽受限场景（M=1 有效带宽 732–810 GB/s，约 80–89% HBM 屋顶，但算力仅 0.40–0.77 TFLOPS = 1.1–1.2% 屋顶）；随 M 增大算力升至 M=64 的 7.1–33.1 TFLOPS（21–48% 屋顶）。f16/bf16 的 M=1 略快于 cuBLAS（1.04–1.08x），M=4..64 为 0.78–0.88x（有效带宽 ~530–590 GB/s，cuBLAS ~660 GB/s）；fp32 的 M=1..8 为 1.03–1.33x，但 M=16..64 仅 0.44–0.59x（CUTLASS SIMT 为标量访存，cuBLAS 使用向量化 split-K）。后续可优化方向：fp32 中 M decode 的向量化 split-K / 自研 SIMT tile，以及把 bias 融合进 GEMM epilogue 省去预填充。

### 复现

```bash
python benchmark/linear/benchmark_prefill.py
python benchmark/linear/benchmark_decode.py
```
