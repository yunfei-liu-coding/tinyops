# Apply RoPE 算子

## 算子定义

使用预计算 `cos` / `sin` 表对 Q、K 施加 NeoX rotate-half RoPE：

```
rotate_half([a, b]) = [-b, a]
out = x * cos + rotate_half(x) * sin
```

- 支持 dtype：`q` / `k` 为 `float32`、`float16`、`bfloat16`（二者同 dtype）；`cos` / `sin` 可为任意上述浮点 dtype（二者同 dtype），允许与 `q` / `k` 不同（pi0.5 中 `cos` / `sin` 为 fp32、`q` / `k` 为 bf16）
- 支持设备：CPU、CUDA
- 输入 `q`：contiguous 张量，shape `(..., Hq, D)`，`D` 为偶数
- 输入 `k`：contiguous 张量，shape `(..., Hk, D)`，前导维与 `q` 相同，`Hk` 可与 `Hq` 不同（GQA）
- 输入 `cos` / `sin`：contiguous 张量，shape `q.shape[:-2] + (D,)`，最后一维为完整 `head_dim`（两半重复，`[c0..c_{D/2-1}, c0..c_{D/2-1}]`），与 phyai `gather_cos_sin` 的布局一致
- 输出：二元组 `(q_out, k_out)`，新分配，shape / dtype / device 与 `q` / `k` 相同
- 用途：pi0.5 中 PaliGemma LLM 与 action expert 共享的 RoPE

## 接口

- C++/CUDA 实现：[csrc/ops/apply_rope.cu](../../csrc/ops/apply_rope.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.apply_rope(Tensor q, Tensor k, Tensor cos, Tensor sin) -> (Tensor, Tensor)`
- Python 封装：[tinyops/ops/apply_rope.py](../../tinyops/ops/apply_rope.py)，对外暴露 `tinyops.apply_rope(q, k, cos, sin)`

## 设计思路

- **校验**：设备一致、dtype 支持、全部 contiguous；`q.dim() >= 2`、`q`/`k` 同 rank 且前导维相同；`D > 0` 且为偶数、`q`/`k` 的 `D` 一致；`cos` 形状必须为 `q.shape[:-2] + (D,)`，`sin` 与 `cos` 同形；`q`/`k` 同 dtype，`cos`/`sin` 同 dtype。
- **数值实现**：旋转在 `float32` 下计算后按 round-to-nearest 转回 `q`/`k` 的 dtype；`cos`/`sin` 以各自 dtype 读取并提升为 `float`，因此支持 fp32 cos/sin + bf16 q/k 的混合精度组合。
- **CUDA Kernel**：
  - 对 `q`、`k` 各启动一次 kernel（同一 stream 顺序执行），每个 block 处理一个 `(token, head)` 行，grid-stride 覆盖 `tokens * heads`（上限 65535）。
  - 按 pair 处理：同时读取 `x[..., :D/2]` 与 `x[..., D/2:]` 两段 128-bit 向量（`RowVecTraits`），在寄存器中完成 `a*c - b*s` 与 `b*c + a*s` 后写回；`D/2` 不是 4/8 的倍数或指针未对齐时走标量路径；block 大小按工作量在 `{32, 64, 128, 256}` 中自适应。
  - 使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步，兼容 CUDA Graph。
- **CPU 路径**：按 `(token, head, pair)` 标量计算，优先正确性与可读性。

## 测试

[tests/test_apply_rope.py](../../tests/test_apply_rope.py) 覆盖（共 72 个用例）：

- `2 device × 3 dtype × 5 组 (q, k, cos) 形状`：ragged 3-D GQA `(T, Hq/Hk, D)`、4-D `(B, T, Hq/Hk, D)`、`D=64` 向量化路径、`D=12`（`D/2=6` 标量路径）、极小尺寸，与 fp32 rotate-half 参考实现对比
- `q` 与 `cos`/`sin` dtype 的全部 3×3 混合组合
- 极端 cos/sin（`cos=1, sin=0` 恒等；`cos=0, sin=1` 等价于 `rotate_half`）
- 空 token（`tokens=0`）、空 head（`Hq=0`）、非连续输入、形状/rank/dtype 错误、不支持的 dtype
- `torch.ops.tinyops.apply_rope` 命名空间直调
- CUDA Graph capture / 多次 replay（3 dtype × 2 种布局）、非默认 CUDA stream（fp32 cos/sin 配低精度 q/k）

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- dtype：`float32` / `float16` / `bfloat16`（`cos` / `sin` 为 fp32）
- 形状：`q=(T, 8, 64)`，`k=(T, 2, 64)`，`cos/sin=(T, 64)`，`T ∈ {16, 128, 1024, 4096, 16384}`，与 PyTorch 组合实现（`rotate_half` + 两次乘加）对比
- 指标：访存量 `2 * qk_numel * elem_size + 2 * T * 64 * 4`，算力按 `3 FLOPs/元素` 估算

![Apply RoPE benchmark](benchmark.png)

完整数据见 [benchmark_results.md](benchmark_results.md)，关键尺寸（`T=16,384`）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 0.1465 | 629.9 | 0.6265 | 147.3 | 4.28x |
| float16 | 0.1340 | 375.5 | 0.3661 | 137.5 | 2.73x |
| bfloat16 | 0.1348 | 373.5 | 0.3667 | 137.2 | 2.72x |

结论：比 PyTorch 组合实现快 2.7–4.3x。fp32 下达到 ~630 GB/s；fp16/bf16 下带宽较低（~375 GB/s），主要因为每个 `(token, head)` 行只有 64 个元素（32 个 pair，向量化后仅 4 个 128-bit 块/线程块），且 fp32 `cos`/`sin` 按标量读取；后续可把多个 head 合并到一个 block 或向量化读取 cos/sin 以提升低精度带宽。

### 复现

```bash
python docs/apply_rope/benchmark.py
```
