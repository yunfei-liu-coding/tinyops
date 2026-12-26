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
  3. **中/大 M Tensor Core**（`float16/bfloat16: M > 64`）：`OpClassTensorOp` + `Sm80`，`MmaShape 16x8x16`，fp32 累加，`LinearCombination<Element, 8, float, float>`；`65 <= M <= 128` 用 `32x128x32`（warp `32x64x32`）tile 保证 block 数，`M > 128` 用 `128x128x32`（warp `64x64x32`）tile（3 stages）。要求 `K % 8 == 0`、`N % 8 == 0` 且 `x / weight / y` 16 字节对齐。
  4. **fp32 中大 M**（`M > 128`）：`OpClassSimt` + `Sm80`，`128x128x8`（warp `32x64x8`，2 stages，标量访问）；`M <= 128` 的奇数/非对齐回退用 `64x64x8`（warp `32x32x8`）。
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
- decode：[benchmark/linear/benchmark_decode.py](../../benchmark/linear/benchmark_decode.py) → [decode_results.md](../../benchmark/linear/decode_results.md)、[decode.png](../../benchmark/linear/decode.png)

设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，理论带宽 912 GB/s）。形状固定 `N = K = 4096`，带 bias，对比 `torch.nn.functional.linear`（cuBLAS）。

### Prefill（`M ∈ {128, 512, 2048, 4096}`）

![Linear prefill benchmark](../../benchmark/linear/prefill.png)

| dtype | M=128 | M=512 | M=2048 | M=4096 |
|---|---:|---:|---:|---:|
| float32 | 11.77 TFLOPS (0.76x) | 18.38 (0.90x) | 21.10 (1.01x) | 20.34 (1.07x) |
| float16 | 46.29 (1.24x) | 58.50 (0.96x) | 70.01 (0.96x) | 71.01 (0.99x) |
| bfloat16 | 50.17 (0.88x) | 59.83 (0.97x) | 70.02 (0.91x) | 71.66 (1.04x) |

### Decode（`M ∈ {1, 4, 8, 16, 32, 64}`）

![Linear decode benchmark](../../benchmark/linear/decode.png)

| dtype | M=1 | M=4 | M=8 | M=16 | M=32 | M=64 |
|---|---:|---:|---:|---:|---:|---:|
| float32 | 0.083 ms (1.09x) | 0.086 (1.35x) | 0.103 (1.06x) | 0.188 (0.58x) | 0.188 (0.58x) | 0.179 (0.69x) |
| float16 | 0.045 (1.06x) | 0.057 (0.91x) | 0.069 (0.75x) | 0.060 (0.86x) | 0.062 (0.84x) | 0.065 (0.81x) |
| bfloat16 | 0.044 (1.09x) | 0.057 (0.90x) | 0.059 (0.87x) | 0.060 (0.86x) | 0.062 (0.84x) | 0.065 (0.81x) |

结论：

- prefill 大 M 下 f16/bf16 达 70–72 TFLOPS，与 cuBLAS 基本持平（0.91–1.04x）；fp32 大 M 达 20–21 TFLOPS（1.01–1.07x）；`M = 128` 的 f16 明显快于 cuBLAS（1.24x），bf16 0.88x，fp32 0.76x。
- decode 下 f16/bf16 的 M=1 略快于 cuBLAS（1.06–1.09x），M=4..64 为 0.75–0.91x（有效带宽 ~530–590 GB/s，cuBLAS ~660 GB/s）；fp32 的 M=1..8 为 1.06–1.35x，但 M=16..64 仅 0.58–0.69x（CUTLASS SIMT 为标量访存，cuBLAS 使用向量化 split-K）。后续可优化方向：fp32 中 M decode 的向量化 split-K / 自研 SIMT tile，以及把 bias 融合进 GEMM epilogue 省去预填充。

### 复现

```bash
python benchmark/linear/benchmark_prefill.py
python benchmark/linear/benchmark_decode.py
```
