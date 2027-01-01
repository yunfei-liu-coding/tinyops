# hc_mix 算子

## 算子定义

Qwen4-35B-A3B 的 mHC（multi-stream HyperConnection）低秩读算子：把 `hc` 条残差流 `x (..., hc * hs)` 通过低秩瓶颈 `lowrank` 做两次线性投影，经 `silu / sigmoid` 门控后对 `hc` 条流加权平均，输出 `(..., hs)`。语义对齐 sglang `hyperconnection.py::_mix_compute` 与 `kernels/ops/gemm/hc_mix.py::fused_hc_mix`：

```
K = hc * hs
a = (x @ w_down^T) / hc          # fp32 累加
t = cast_T(silu(a))              # 舍入到 x.dtype（作为 up GEMM 的输入）
g = sigmoid(t @ w_up^T)          # fp32 累加，reshape 为 (..., hc, hs)
y = mean_{hc}(g * x.reshape(..., hc, hs))   # fp32 计算，单次舍入到 x.dtype
```

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `x`：contiguous 张量，shape `(..., K)`，`K = hc * hs`
- 输入 `w_down`：contiguous 2-D 张量，shape `(L, K)`（`L = lowrank`），dtype / device 与 `x` 相同
- 输入 `w_up`：contiguous 2-D 张量，shape `(K, L)`，dtype / device 与 `x` 相同
- `hc`：流数，`>= 1` 且整除 `x.size(-1)`
- 输出：新分配的同 dtype / device 张量，shape `x.shape[:-1] + (hs,)`；输入不被修改
- 用途：Qwen4-35B-A3B 每层 attn / FFN 的 mHC 低秩 mix（`hidden = 2560, hc = 4, K = 10240, lowrank = 320, hs = 2560`）

## 接口

- C++/CUDA 实现：[csrc/ops/hc_mix.cu](../../csrc/ops/hc_mix.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.hc_mix(Tensor x, Tensor w_down, Tensor w_up, int hc) -> Tensor`
- Python 封装：[tinyops/ops/hc_mix.py](../../tinyops/ops/hc_mix.py)
  - `tinyops.hc_mix(x, w_down, w_up, hc, *, stream=None) -> y`
- 相关算子：`grouped_gemma_rmsnorm`（[docs/grouped_gemma_rmsnorm](../grouped_gemma_rmsnorm/README.md)）、`linear`（[docs/linear](../linear/README.md)）

## 设计思路

- **校验**：`x` 在 CPU 或 CUDA、dtype 为 f32/f16/bf16、contiguous、`dim >= 1`；`w_down` / `w_up` 与 `x` 同 dtype、contiguous、2-D、同设备；`K > 0`、`L > 0`、`hc >= 1`、`K % hc == 0`、`w_down.shape == (L, K)`、`w_up.shape == (K, L)`；`M = prod(x.shape[:-1]) == 0` 时返回空张量。
- **数值实现**：两次 GEMM 均 fp32 累加；stage 1 输出 `silu(acc / hc)` 先舍入到 `x.dtype`（与参考实现中间张量 `t` 的 dtype 一致）；stage 2 在 fp32 下计算 `sigmoid(acc) * x` 并对 `hc` 条流求平均，最后一次性舍入到 `x.dtype`。CPU 端为朴素参考实现。
- **CUDA（fp16 / bf16）**：两个手写 Tensor Core kernel，复用 [csrc/include/tinyops/awq.h](../../csrc/include/tinyops/awq.h) 的 `MmaF16`（`mma.sync.m16n8k16`，fp32 累加）、`LdMatrixX4` / `LdMatrixX2` 与 `StoreOut2`；`128` 线程、`BN = 64`、`BK = 32`、`BM = 16`（`M <= 16` decode）或 `64`（prefill）。`M == 1`、`K % 16 == 0`、`L % 8 == 0` 且输入/权重/输出 16B 对齐时改走 warp GEMV fast path（`HcMixDownGemvKernel` 每 warp 一个 lowrank 输出、shared 缓存 x；`HcMixUpGemvKernel` 每 warp 一个输出通道、shared 缓存 t；4 warps/block，warp shuffle 归约），避免 Tensor Core 路径对单 token 的填充与共享内存开销。
  - **Stage 1（down）**：`t = cast(silu((x @ w_down^T) / hc))`。`K % 32 == 0` 且 `x` / `w_down` 16B 对齐时走 fast 路径（`uint4` 16 字节向量化加载、双缓冲 shared memory + 寄存器预取）；否则走带边界检查的通用慢路径。`BM` 按 batch 选择 `16`（`M <= 16`）/ `64`（`M > 16`，单个 m-block 使权重只读一遍）；输出 tile 数不足时按 K 维 split-K（最多 64 路，`split` 使 block 数接近 160，partial 缓冲减半），partial 存 fp32 后由 `HcMixDownReduceKernel` 归约并写回 `t`。
  - **Stage 2（up + 门控平均）**：外层循环 `g = 0 .. hc-1`，每个 `g` 计算 `t @ w_up[g*hs : (g+1)*hs]^T`，结束后在 fp32 中累加 `sigmoid(acc) * x[..., g*hs : (g+1)*hs]`，`hc` 组全部完成再乘 `1 / hc` 一次性写回；`blockIdx.x` 为 m-tile 以提升权重 L2 复用；同样具备 fast（双缓冲向量化）与 slow 两条路径。`M <= 64` 且 `hc > 1` 时把 `hc` 组拆到 `grid.z`（`kSplitGroups` 路径 + `HcMixUpReduceKernel` 归约 fp32 partial）提升占用：`M <= 16` 用 `BM = 16, BN = 32`（80 × hc CTA），`17 <= M <= 64` 用 `BM = 64, BN = 32`（单个 m-block 权重只读一遍，80 × hc = 320 CTA）。未拆分（`hc == 1`）时 `M > 64` 用 `BM = 64, BN = 64`，`M <= 32` 用 `BN = 32`。
- **CUDA（fp32）**：`M == 1` 且 `K % 4 == 0`、`L % 4 == 0`、16B 对齐、shared 可容纳 `x`/`t` 时走双阶段 fp32 GEMV fast path（`float4` 向量加载 + shared 缓存 `x`/`t`、每 warp 一个输出、warp shuffle 归约，权重只读一遍）。`M > 16` 且 `K % 4 == 0`（stage 1）/ `L % 4 == 0`（stage 2）且 16B 对齐时走 cp.async 4 级流水 + `float4` shared 读取的 fast kernel（`BK = 32`、行步长 36 float、`BM = 32/64`）：stage 1 `HcMixDownF32FastKernel<BM>`（128 线程、`BM × 64` tile、`4 × kTN` 寄存器分块，支持 split-K + `HcMixDownReduceKernel<float>` 归约）；stage 2 `HcMixUpF32FastKernel<BM, BN, kStages>`（256 线程、block 内按 `hc` 组循环，`sigmoid(acc) * x` 直接累加进寄存器 `comb` 后一次写回）：`BM=32` 用 `BN=64`、4 stages、`4 × 4` 分块；`BM=64`（`rows > 64`）用宽 `BN=128`、3 stages、`4 × 8` 分块（1.5 B/FMA、8 warp/SM）。其余（`M <= 16`、非 4 倍数 `K`/`L` 或非对齐）回退到 256 线程、`BK = 16` 的标量 `HcMixDownF32Kernel` / `HcMixUpF32Kernel`；stage 2 对 `M <= 16 && hc > 1` 仍拆分 `hc` 组为 fp32 partial 后由 `HcMixUpReduceKernel<float>` 归约。
- **流与 Graph**：使用 `CUDAGuard` + 当前 stream（或显式 `stream=`），无 host 同步；split-K 的 partial 缓冲通过 `torch::empty` 分配，兼容 CUDA Graph capture / replay。

## 测试

[tests/test_hc_mix.py](../../tests/test_hc_mix.py)（共 99 个用例）覆盖：

- `2 device × 3 dtype × 12 组 (leading, hs, hc, lowrank)`：decode 单行、`hc = 1 / 3 / 8`、奇数 `lowrank`、`hs` 非 64 倍数、`BM = 64` 多块（`rows = 128 / 300`）、3-D 输入，与 PyTorch 参考实现对比，并校验输入未被修改
- Qwen4 mHC 形状（`hidden = 2560, hc = 4, lowrank = 320`）bf16 测试、零行张量
- 非法输入校验：不支持的 dtype、非连续、0-d 输入、`w_down` / `w_up` 形状 / dtype / device 不匹配、`hc <= 0`、`K % hc != 0` 等
- `torch.ops.tinyops.hc_mix` 命名空间直调
- CUDA Graph capture / 多次 replay（3 dtype × 2 形状，含 split-K 路径）、非默认 CUDA stream、`tests/test_stream_arg.py` 显式 `stream=` 用例（默认流与侧流逐位一致）

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，912.1 GB/s，FP32 FMA 34.71 TFLOPS，FP16/BF16 Tensor Core 69.43 TFLOPS）
- 形状：Qwen4 mHC `hc = 4, hidden = 2560` → `K = 10240, lowrank = 320, hs = 2560`
- 扫描：`rows ∈ {1, 4, 16, 64, 256, 1024, 4096}`，与 PyTorch eager 组合实现（`F.linear / HC → F.silu → sigmoid(F.linear) → reshape + mean`）对比
- 指标：算力 `4 * K * lowrank` FLOPs/row（两次 GEMM），访存量 `(rows * K + 2 * K * lowrank + rows * hidden) * elem_size`

![hc_mix benchmark](../../benchmark/hc_mix/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/hc_mix/benchmark_results.md)，关键尺寸：

| dtype | rows | tinyops (ms) | tinyops TFLOPS | torch (ms) | torch TFLOPS | speedup |
|---|---:|---:|---:|---:|---:|---:|
| float32 | 1 | 0.0445 | 0.29 | 0.0684 | 0.19 | 1.54x |
| float32 | 4 | 0.0828 | 0.63 | 0.1270 | 0.41 | 1.53x |
| float32 | 16 | 0.0852 | 2.46 | 0.1274 | 1.65 | 1.49x |
| float32 | 64 | 0.1077 | 7.79 | 0.1209 | 6.94 | 1.12x |
| float32 | 256 | 0.2638 | 12.72 | 0.3164 | 10.60 | 1.20x |
| float32 | 1,024 | 0.9977 | 13.45 | 1.0035 | 13.37 | 1.01x |
| float32 | 4,096 | 3.9076 | 13.74 | 3.9813 | 13.48 | 1.02x |
| float16 | 1 | 0.0271 | 0.48 | 0.0562 | 0.23 | 2.08x |
| float16 | 4 | 0.0445 | 1.18 | 0.0766 | 0.68 | 1.72x |
| float16 | 16 | 0.0480 | 4.37 | 0.0606 | 3.46 | 1.26x |
| float16 | 64 | 0.0599 | 14.01 | 0.1184 | 7.09 | 1.98x |
| float16 | 256 | 0.1223 | 27.44 | 0.1235 | 27.17 | 1.01x |
| float16 | 1,024 | 0.3622 | 37.06 | 0.4994 | 26.88 | 1.38x |
| float16 | 4,096 | 1.3387 | 40.10 | 1.6138 | 33.27 | 1.21x |
| bfloat16 | 1 | 0.0298 | 0.44 | 0.0620 | 0.21 | 2.08x |
| bfloat16 | 4 | 0.0449 | 1.17 | 0.1127 | 0.47 | 2.51x |
| bfloat16 | 16 | 0.0555 | 3.78 | 0.0603 | 3.48 | 1.09x |
| bfloat16 | 64 | 0.0606 | 13.84 | 0.1226 | 6.84 | 2.02x |
| bfloat16 | 256 | 0.1225 | 27.40 | 0.1370 | 24.49 | 1.12x |
| bfloat16 | 1,024 | 0.3594 | 37.34 | 0.4932 | 27.21 | 1.37x |
| bfloat16 | 4,096 | 1.3438 | 39.95 | 1.6108 | 33.33 | 1.20x |

- fp16 / bf16：`rows = 1024 / 4096` 达到 ~38–40 TFLOPS（约 54–58% Tensor Core 峰值），比 PyTorch 快 1.17–1.40x；decode（`rows = 1–16`）比 PyTorch 快 1.3–2.4x（小尺寸 torch 基线波动较大）；`rows = 64` 将 stage 1 改为 `BM = 64`（权重只读一遍、split 目标 160）并把 stage 2 的 `hc` 组拆到 `grid.z`（`BM = 64, BN = 32`，320 CTA + reduce），延迟从 0.0732 / 0.0735 ms 降至 0.0596 / 0.0603 ms（11.45 / 11.41 → 14.07 / 13.91 TFLOPS，0.88x / 0.91x → 1.07x / 1.12x torch）。
- fp32：`M == 1` GEMV + `M <= 16` stage 2 split-hc 之后，两个 GEMM 的 fast path 改为 cp.async 流水 + `float4` shared 读取（`BK = 32`）；stage 2 对 `M > 64` 再改为宽 `BN = 128`（3 stages、`4 × 8` 分块）：`rows = 64` 0.1640 → 0.108 ms（torch 基线在 0.114–0.129 ms 间波动，约 1.06–1.20x），`rows = 256` 0.3328 → 0.264 ms（约 1.20x torch），`rows = 1024 / 4096` 1.136 / 4.759 → 0.983 / 4.026 ms（13.7 / 13.3 TFLOPS，1.03x / 0.95x torch）。
- 上述结果为当前实现的如实记录；fp32 大 batch 已接近 cuBLAS（约 0.97–1.02x），剩余差距主要来自 SIMT 每线程寄存器分块（1.5 B/FMA shared 读取）与 tile 划分。

### 复现

```bash
python benchmark/hc_mix/benchmark.py
```

## 示例

```python
import torch
import tinyops

# Qwen4 mHC：4 条流拼成 (T, 10240)，低秩 320
T, hc, hidden, lowrank = 32, 4, 2560, 320
K = hc * hidden
x = torch.randn(T, K, device="cuda", dtype=torch.bfloat16)
w_down = (torch.randn(lowrank, K, device="cuda") * 0.02).to(torch.bfloat16)
w_up = (torch.randn(K, lowrank, device="cuda") * 0.05).to(torch.bfloat16)
y = tinyops.hc_mix(x, w_down, w_up, hc)   # (T, 2560)
```
