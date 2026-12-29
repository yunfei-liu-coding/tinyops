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
  - **Stage 1（down）**：`t = cast(silu((x @ w_down^T) / hc))`。`K % 32 == 0` 且 `x` / `w_down` 16B 对齐时走 fast 路径（`uint4` 16 字节向量化加载、双缓冲 shared memory + 寄存器预取）；否则走带边界检查的通用慢路径。输出 tile 数不足时按 K 维 split-K（最多 64 路，`split` 使 block 数接近 320），partial 存 fp32 后由 `HcMixDownReduceKernel` 归约并写回 `t`。
  - **Stage 2（up + 门控平均）**：外层循环 `g = 0 .. hc-1`，每个 `g` 计算 `t @ w_up[g*hs : (g+1)*hs]^T`，结束后在 fp32 中累加 `sigmoid(acc) * x[..., g*hs : (g+1)*hs]`，`hc` 组全部完成再乘 `1 / hc` 一次性写回；`blockIdx.x` 为 m-tile 以提升权重 L2 复用；同样具备 fast（双缓冲向量化）与 slow 两条路径。
- **CUDA（fp32）**：256 线程、`BK = 16`、`BM × 64` tile（`BM = 16` / `64`），每线程 4 列 × `BM/16` 行寄存器分块；stage 1 同样支持 split-K + `HcMixDownReduceKernel<float>` 归约，stage 2 外层按 `hc` 组循环累加 `sigmoid(acc) * x`。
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
| float32 | 1 | 0.1312 | 0.10 | 0.0690 | 0.19 | 0.53x |
| float32 | 256 | 0.2978 | 11.27 | 0.3178 | 10.56 | 1.07x |
| float32 | 4,096 | 4.7206 | 11.37 | 3.9028 | 13.76 | 0.83x |
| float16 | 1 | 0.0542 | 0.24 | 0.0604 | 0.22 | 1.11x |
| float16 | 16 | 0.0603 | 3.48 | 0.0873 | 2.40 | 1.45x |
| float16 | 64 | 0.0920 | 9.12 | 0.0640 | 13.11 | 0.70x |
| float16 | 1,024 | 0.3519 | 38.14 | 0.4980 | 26.95 | 1.42x |
| float16 | 4,096 | 1.3735 | 39.09 | 1.6145 | 33.25 | 1.18x |
| bfloat16 | 1 | 0.0540 | 0.24 | 0.0624 | 0.21 | 1.15x |
| bfloat16 | 16 | 0.0602 | 3.48 | 0.0624 | 3.36 | 1.04x |
| bfloat16 | 64 | 0.0916 | 9.16 | 0.0748 | 11.22 | 0.82x |
| bfloat16 | 1,024 | 0.3505 | 38.29 | 0.4939 | 27.17 | 1.41x |
| bfloat16 | 4,096 | 1.3773 | 38.98 | 1.6067 | 33.42 | 1.17x |

- fp16 / bf16：`rows = 1024 / 4096` 达到 ~38–39 TFLOPS（约 55–56% Tensor Core 峰值），比 PyTorch 快 1.17–1.42x；decode（`rows = 1–16`）比 PyTorch 快 1.04–1.45x；`rows = 64` 时 stage 2 仅 40 个 CTA（`ceil(hs/64) = 40`），GPU 利用率不足，略慢于 torch（0.70–0.82x）。
- fp32：SIMT 路径在 `rows = 256` 附近约 11.3 TFLOPS（1.07x），大 batch 约 0.83–0.93x；decode 的 stage 2 仍按 16 行 tile 计算，小 `rows` 下慢于 cuBLAS（0.53–0.60x）。
- 上述结果为当前实现的如实记录；后续可通过 stage 2 按 `hc` 组或 L 维 split-K、更细的 fp32 decode tile 进一步优化 `rows = 64` 与 fp32 小 batch。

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
