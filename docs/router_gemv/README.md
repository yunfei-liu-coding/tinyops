# router_gemv

MoE router 小 M logits 计算：`y = x @ weight^T`，输出固定为 float32，面向 decode / 小 batch 路由（`M <= 64`），与 `moe_fused_gate` 串联使用。

## 算子定义

```
y[..., n] = fp32(sum_k x[..., k] * weight[n, k])
```

- `x (..., K)`：float32 / float16 / bfloat16，前导维展平为 `M`；
- `weight (N, K)`：与 `x` 同 dtype、同设备；
- 输出 `(..., N)` **float32**（router logits 精度），fp32 累加。

## 接口

```python
y = tinyops.router_gemv(x, weight, *, stream=None)
```

## 设计思路

- **CPU**（[router_gemv.cu](../../csrc/ops/router_gemv.cu)）：逐元素 double 累加后舍入到 float32。
- **CUDA**：基于 row/col 寄存器分块的 GEMV / 小 GEMM（`RouterGemvFullKernel` / `RouterGemvTiledKernel<T, kRows, kCols, kThreads>`）：
  - `M <= 1`：`(kRows=1, kCols=1, 256t)`；`M <= 2`：`(2,1,256t)`；`M <= 4`：`(4,2,256t)`；`M <= 8`：`(4,4,128t)`；
  - `9 <= M <= 32`：fp32 用 `(4,8,128t)`，fp16/bf16 用 `(4,4,128t)`（`kElems` 更大，减少每列寄存器压力）；
  - `M > 32`：`(4,4,64t)`，64 线程降低每列归约开销；
  - **full-tile 特化**：当 `M % kRows == 0 && N % kCols == 0`（Qwen4 router `N = 128` 与常见 `M` 均满足）时走 `RouterGemvFullKernel`，热点 K 循环中不再有 `rows_valid / cols_valid` 谓词和分支，epilogue 也无需边界判断；否则走带边界处理的 `RouterGemvTiledKernel`。`M = 32/64` 下内核时间降低约 25–35%；
  - 每个线程在 `nvec` 循环外先加载 `kCols` 个 weight 向量、再逐行加载 x 向量并累加到 `acc[kCols][kRows]`；
  - `K % kElems == 0` 且 16B 对齐（`kElems = 8` for fp16/bf16、`4` for fp32）走 128-bit 向量加载（`RowVecTraits<T>`）与上述分块 kernel；奇数 K / 非对齐走原标量或单通道向量 kernel（`m0` 维 grid-stride，256 线程/8 行）；
  - 归约：warp shuffle + shared `[kWarps][kCols][kRows]` 完成 block 归约，warp 0 写出 `out[(m0 + r) * N + n0 + c]`。
- 无 host 同步，兼容 CUDA Graph 与非默认 stream；输出始终 float32。
- 适用边界：`M <= 32` 全部优于 torch `F.linear`（fp16/bf16 约 1.96–2.85x，fp32 约 1.06–1.94x）；`M = 64` 下 fp16/bf16 约 1.18–1.28x，fp32 约 0.94x（torch 基线 fp32 的 `.float()` 为 no-op，仅一次 cuBLAS GEMM；更大 M 时通用 `linear` / CUTLASS GEMM 更合适），benchmark 中已如实反映。

## 测试

[tests/test_router_gemv.py](../../tests/test_router_gemv.py) 共 69 个用例：

- 3 种 dtype × CPU/CUDA × 9 组 `(M, N, K)`（覆盖向量化路径、奇数 K / 非对齐标量路径、M <= 8 与多 row-tile）；
- 1-D / 3-D 前导维、空维度（`M=0` / `N=0` / `K=0`）；
- 非法输入校验、`torch.ops.tinyops.router_gemv`、CUDA Graph capture/replay、非默认 stream。

## Benchmark

脚本：[benchmark/router_gemv/benchmark.py](../../benchmark/router_gemv/benchmark.py)（RTX 3080 Ti，`K=2560`，`N=128`，结果见 [benchmark_results.md](../../benchmark/router_gemv/benchmark_results.md) 与 [benchmark.png](../../benchmark/router_gemv/benchmark.png)）。基线：`F.linear(x, weight).float()`。

| dtype | M=1 | M=4 | M=8 | M=16 | M=32 | M=64 |
|---|---:|---:|---:|---:|---:|---:|
| bfloat16 | 2.09x | 2.45x | 2.24x | 1.96x | 2.07x | 1.18x |
| float16 | 2.09x | 2.51x | 2.35x | 2.09x | 2.85x | 1.28x |
| float32 | 1.06x | 1.94x | 1.63x | 1.45x | 1.11x | 0.94x |

full-tile 特化后 decode 区间（M<=16）fp16/bf16 约 1.96–2.68x、f32 约 1.06–1.94x；M=32 下 fp16/bf16 约 2.1–2.85x、f32 1.11x；M=64 下 fp16/bf16 约 1.18–1.28x、f32 0.94x（较旧版 0.78–0.80x 明显收敛，M=32/64 绝对耗时 fp32 0.0188/0.0234 → 0.0134/0.0194 ms，fp16 0.0140/0.0206 → 0.0109/0.0139 ms，bf16 0.0140/0.0207 → 0.0108/0.0139 ms）。

复现：

```bash
python benchmark/router_gemv/benchmark.py
```

## 示例

```python
import torch
import tinyops

x = torch.randn(4, 2560, device="cuda", dtype=torch.bfloat16)      # 4 decode tokens
router_w = torch.randn(128, 2560, device="cuda", dtype=torch.bfloat16)
logits = tinyops.router_gemv(x, router_w)                           # (4, 128) float32
weights, ids = tinyops.moe_fused_gate(logits, 8, scoring_func="sigmoid")
```
