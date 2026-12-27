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
- **CUDA**：grid = `(N, min(ceil(M / 8), 65535))`，每 block 256 线程，一个 block 负责一个输出通道与最多 8 个 token 行（`m0` 维 grid-stride 覆盖任意 M）：
  - 一次读取 weight 行即可同时计算 8 个 token 的点积，decode 时权重只读一遍；
  - `K % kElems == 0` 且 16B 对齐（`kElems = 8` for fp16/bf16、`4` for fp32）时使用 128-bit 向量加载（`RowVecTraits<T>`），否则走标量循环；
  - 每个线程维护 8 个 fp32 累加器，warp shuffle + shared `[8 warps][8 rows]` 完成 block 归约，由 warp 0 写出 `out[(m0 + r) * N + n]`。
- 无 host 同步，兼容 CUDA Graph 与非默认 stream；输出始终 float32。
- 适用边界：`M <= 16` 时相比 torch `F.linear` 的 decode 开销优势明显；`M` 较大（>= 32）时通用 `linear` / CUTLASS GEMM 更合适，benchmark 中已如实反映。

## 测试

[tests/test_router_gemv.py](../../tests/test_router_gemv.py) 共 69 个用例：

- 3 种 dtype × CPU/CUDA × 9 组 `(M, N, K)`（覆盖向量化路径、奇数 K / 非对齐标量路径、M <= 8 与多 row-tile）；
- 1-D / 3-D 前导维、空维度（`M=0` / `N=0` / `K=0`）；
- 非法输入校验、`torch.ops.tinyops.router_gemv`、CUDA Graph capture/replay、非默认 stream。

## Benchmark

脚本：[benchmark/router_gemv/benchmark.py](../../benchmark/router_gemv/benchmark.py)（RTX 3080 Ti，`K=2560`，`N=128`，结果见 [benchmark_results.md](../../benchmark/router_gemv/benchmark_results.md) 与 [benchmark.png](../../benchmark/router_gemv/benchmark.png)）。基线：`F.linear(x, weight).float()`。

| dtype | M=1 | M=4 | M=8 | M=16 | M=32 | M=64 |
|---|---:|---:|---:|---:|---:|---:|
| bfloat16 | 1.89x | 2.07x | 1.68x | 1.38x | 2.13x | 0.65x |
| float16 | 1.87x | 1.99x | 1.77x | 1.44x | 0.97x | 0.79x |
| float32 | 0.97x | 1.68x | 1.28x | 0.94x | 0.71x | 0.51x |

decode 区间（M=1–16）fp16/bf16 约 1.4–2.4x 加速；f32 在 M=2–8 约 1.3–1.7x，M=1 与 torch 持平；M>=32 时 torch/cuBLAS 更优（`router_gemv` 的每 block 单通道设计以低延迟为目标）。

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
