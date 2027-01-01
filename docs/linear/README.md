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
  1. **Tiny-M GEMV kernel**（`float32: M <= 4`，`float16/bfloat16: M <= 2`，要求 `K % kVec == 0` 且 `x / weight` 16 字节对齐）：每个 warp 负责一个输出特征行 `n`，用 128-bit 向量加载流式读取 weight 行（只读一次），`x` 行直接从 global/L1 读取（数据量小、跨 warp 复用命中缓存），无共享内存与 barrier；warp 内归约后在 fp32 加 bias 并写出。
  2. **小 M fp32 SIMT tile kernel**（`5 <= M <= 32`，以及 `128 < M <= 256` 且 `large_blocks * 2 < sm_count` 的小网格形状，要求 `K % 4 == 0` 且 `x / weight` 16 字节对齐）：手写 `LinearSmallMF32Kernel<BM, BN>`（`M <= 16` 用 `16x32`、`17 <= M <= 32` 用 `32x64`、其余小网格用 `64x64` 且 `grid.y = ceil(M/64)`，均 128 线程）。`BK = 32`，4 级 `cp.async` 环形流水线（3 个 K tile 在途，谓词为假时零填充，不占用寄存器预取空间）；共享内存按行步长 36 float（16B 对齐且 `float4` 读无 bank conflict）填充，`M <= 16` 用 `BN = 32` 使 block 数翻倍以调用全部 SM 流式读 weight；线程寄存器分块为 `2x2 / 4x4 / 4x8`（`BM = 64` 的 4x8 分块把共享内存读/FMA 比降到 1.5B/FMA）。bias 直接在 epilogue 以 fp32 相加、单次写出。`M = 33..64` 与 `M = 65..128` 不走此 kernel，分别用 `SplitKF32Mid`（`64x128x8` + split-K）与 `SplitKF32Large`（`128x128x8` + split-K，见下文），`N=K=4096` 的 fp32 prefill `M=128` 从 12.3 提升到 18.6 TFLOPS（1.20x torch）。
  3. **小 M f16/bf16 Tensor Core tile kernel**（`3 <= M <= 64`，要求 `K % 8 == 0`、`N % 2 == 0` 且 `x / weight / y / bias` 16 字节对齐，不满足时回退 CUTLASS 路径）：手写 `LinearSmallMTCKernel<T, BM, BN>`（`M <= 16` 用 `16x32`/128 线程、`M <= 32` 用 `32x64`/128 线程、`M > 32` 用 `64x64`/256 线程，epilogue 融合 bias）。`BK = 64`（4 个 k16 step），4 级 `cp.async` 环形流水线 + 行步长 36 字的 padded smem，`ldmatrix.x4/x2` + `mma.sync.m16n8k16`（fp32 累加），每个 warp 负责 16 行与若干 8 列 fragment；B 分片用双缓冲提前一个 n-tile 预取（`ldmatrix`/`mma` 为 `asm volatile` 无法重排，避免相邻写后读停顿）；epilogue 向量化 `StoreOut2` 一次舍入输出，bias 在 fp32 加入。
  4. **中/大 M Tensor Core**（`float16/bfloat16: M > 64`）：`OpClassTensorOp` + `Sm80`，`MmaShape 16x8x16`，fp32 累加，`LinearCombination<Element, 8, float, float>`（bias 作为 C 操作数融合，见下）；`M <= 128` 用 `32x128x32`（warp `32x64x32`）tile 保证 block 数；`M > 128` 默认用 `128x128x32`（warp `64x64x32`）tile（3 stages），若 128×128 tile 的 CTA 数不足（`large_blocks * 2 < sm_count`，如 patch_embed `M=256, N=1152` 仅 18 CTA）时回退到更小 tile：当 `64x64` tile 的 CTA 数满足 `small_blocks * 4 >= sm_count` 时用 4-warp `64x64x32`（warp `32x32x32`，4 stages，比 Mid 的 2 warp 每 SM 更多 warp 隐藏指令延迟，如 patch_embed `M=256, N=1152` → 72 CTA，去掉预填充 kernel 后 0.0193 ms / 1.02x torch），否则用 `32x128x32`（SM 数首次调用时缓存）。要求 `K % 8 == 0`、`N % 8 == 0` 且 `x / weight / y` 16 字节对齐。
  5. **fp32 中大 M**（`M > 128`）：`OpClassSimt` + `Sm80`，`128x128x8`（warp `32x64x8`，3 stages，标量访问），CTA 数不足（`large_blocks * 2 < sm_count`）时回退到 `64x64x8`：若 `small_blocks * 8 < sm_count * 16` 用 8-warp 版本（warp `16x32x8`，3 stages，每 SM warp 数翻倍以隐藏 FMA 延迟），否则用 4-warp `64x64x8`。`M = 65..128` 使用 `SplitKF32Large`（`GemmSplitKParallel` + `128x128x8` Large tile，`split_k = ceil(160 / ceil(N/128))` 限制在 `<= 8` 且每 split 至少 4 个 k-tile，如 `N=4096` 取 5 → 160 CTA 正好 2 波，18.6 TFLOPS / 1.20x torch；split<2 回退 `GemmF32Large`）。另外 `M <= 32` 或 `128 < M <= 256` 且 `large_blocks * 2 < sm_count` 的 fp32 形状直接走手写 `LinearSmallMF32Kernel`（`64x64x4` 128 线程、cp.async 4 级流水、float4 寄存器复用，如 patch_embed `M=256, N=1152, K=1536`：72 CTA，12.7 TFLOPS）；`M = 33..64`（如 decode M=64）或 `M <= 32` 但被 SIMT tile 拒绝（`K % 4 != 0` 或非对齐）时用 `SplitKF32Mid`（`GemmSplitKParallel` + `64x128x8` tile，warp `32x64x8` 与 Large 相同的 64 累加器分块，2 stages；`split_k = ceil(160 / (ceil(M/64) * ceil(N/128)))` 限制 `<= 8` 且每 split 至少 4 个 k-tile，如 `M=64, N=4096` 取 5 → 160 CTA 正好 2 波；split<2 回退 `GemmF32Small`；reduction 以 `beta = 1` 合并并在 fp32 下加 bias 后一次舍入），fp32 decode `M=64` 从 0.165 ms 降到 0.132 ms（0.81x → 1.01x torch）。
  6. **回退**：奇数/非对齐 shape（16-bit 不满足对齐或 `K % 8 != 0`）、`K == 0` 或缺少 CUTLASS 时使用 fp32 累加的 naive CUDA kernel（bias 直接参与 fp32 累加）。
- **bias 精度与融合**：新 kernel 在 epilogue 中以 fp32 直接加 bias 并单次舍入（无需预填充输出）；CUTLASS 常规 GEMM 路径把 bias 行作为 C 操作数传入（`TensorRef<ElementC const>` + `RowMajor(0)`，即 leading dimension 为 0，每行输出都读到同一份 bias 向量，16-bit 需 bias 16B 对齐，否则回退预填充），epilogue 以 `beta = 1` 在 fp32 下完成 `alpha * accum + bias` 后一次舍入，省去一次预填充 kernel（patch_embed `M=256, N=1152, K=1536` f16 0.0245 → 0.0193 ms，prefill f16 `M=2048` 0.974 → 0.952 ms、`M=4096` 1.919 → 1.862 ms，`M=128` 0.0903 → 0.0874 ms）；仅 split-K 路径（`GemmSplitKParallel` 不读 C）仍先用向量化 kernel 预填充 bias 广播值再以 `beta = 1` 合并。
- 使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步；`> 48 KiB` 的共享内存 kernel 通过 `cudaFuncSetAttribute` 提升动态 smem 上限；split-K 的 workspace 通过 PyTorch CUDA caching allocator 申请，兼容 CUDA Graph。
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
| float32 | 18.71 TFLOPS (53.9% roof, 1.20x) | 19.10 (55.0%, 0.94x) | 22.03 (63.5%, 1.05x) | 21.81 (62.8%, 1.17x) |
| float16 | 49.16 (70.8%, 1.34x) | 59.30 (85.4%, 0.99x) | 72.19 (104.0%, 1.00x) | 73.80 (106.3%, 1.03x) |
| bfloat16 | 53.52 (77.1%, 0.93x) | 61.64 (88.8%, 0.99x) | 72.14 (103.9%, 0.93x) | 73.82 (106.3%, 1.06x) |

### Decode（`M ∈ {1, 4, 8, 16, 32, 64}`）

![Linear decode benchmark](../../benchmark/linear/decode.png)

![Linear decode TFLOPS](../../benchmark/linear/decode_tflops.png)

| dtype | M=1 | M=4 | M=8 | M=16 | M=32 | M=64 |
|---|---:|---:|---:|---:|---:|---:|
| float32 | 0.083 ms (1.02x) | 0.085 (1.33x) | 0.099 (1.10x) | 0.100 (1.10x) | 0.114 (0.95x) | 0.133 (1.01x) |
| float16 | 0.045 (1.03x) | 0.046 (1.08x) | 0.046 (1.09x) | 0.046 (1.08x) | 0.050 (1.01x) | 0.055 (0.93x) |
| bfloat16 | 0.044 (1.06x) | 0.045 (1.08x) | 0.046 (1.09x) | 0.046 (1.08x) | 0.049 (1.01x) | 0.055 (0.92x) |

结论：

- prefill 大 M 下 f16/bf16 达 72–74 TFLOPS，相当于名义 Tensor Core 屋顶（69.42 TFLOPS）的 ~104–106%（实际 boost 时钟更高，略超 100%），与 cuBLAS 基本持平（0.93–1.06x，torch 小样本时快时慢）；fp32 大 M 达 21.8–22.0 TFLOPS（FP32 屋顶的 62.8–63.5%，1.05–1.17x，torch 在 M=4096 波动较大），`GemmF32Large` 从 2 stages 提升到 3 stages 后 M=512/2048/4096 分别从 18.40/20.88/21.99 提升到 19.10/22.03/21.81 TFLOPS（M=512 仍受 128 CTA / 2 波尾部量化限制）；`M = 128` 的 fp32 通过 `SplitKF32Large`（`128x128x8` tile + 5 路 split-K → 160 CTA）达 18.71 TFLOPS（1.20x，旧 64x64 tile 0.80x、中间 wide tile 0.91x），f16 1.34x，bf16 0.93x（CUTLASS Mid）；CUTLASS 路径的 bias 改为通过 C 操作数（ld = 0）在 epilogue 融合，省去预填充 kernel，`M=128` f16/bf16 从 0.0903/0.0850 ms 降到 0.0874/0.0802 ms，大 M 也各减少约 10–25 us（M=4096 f16 1.919 → 1.862 ms）。
- decode 为权重流式读取的带宽受限场景（M=1 有效带宽 747–809 GB/s，约 82–89% HBM 屋顶，算力仅 0.40–0.77 TFLOPS = 1.1% 屋顶）；随 M 增大算力升至 M=64 的 17.4–37.8 TFLOPS（50–55% 屋顶）。新的 `cp.async` 4 级流水 tile kernel 让 f16/bf16 的 M=4..32 达到 718–727 GB/s（1.04–1.30x cuBLAS），fp32 的 M=8..16 达 1.06–1.11x；fp32 M=64 改走 `SplitKF32Mid`（`64x128x8` tile + 5 路 split-K → 160 CTA 正好 2 波，64 累加器/线程）从 0.174 ms 降到 0.123 ms（0.76x → 1.00x）；SmallMTC kernel 把 B 分片改为提前一个 n-tile 双缓冲预取后，f16/bf16 M=32/64 绝对耗时从 0.050/0.057 ms 降到 0.049–0.050/0.055 ms，M=4..16 约 0.045–0.046 ms（~730–745 GB/s）；剩余差距在 fp32 M=32（0.95x，64 个 CTA 仅覆盖 64/80 SM）与 f16/bf16 M=64（0.92–0.93x，64 个 CTA 仅覆盖 64/80 SM；试过 `BN = 32`、换序 grid、`16x64`/`32x64` SM 覆盖变体因算术强度/ILP 或 L2 复用下降反而更慢，均已回退）。

### 复现

```bash
python benchmark/linear/benchmark_prefill.py
python benchmark/linear/benchmark_decode.py
```
