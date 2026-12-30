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
- 输入 `cos` / `sin`：contiguous 张量，shape `q.shape[:-2] + (R,)`（`R = rotary_dim`，偶数且 `0 < R <= D`，两半重复 `[c0..c_{R/2-1}, c0..c_{R/2-1}]`），与 phyai `gather_cos_sin` 的布局一致
  - `R == D`：全量旋转（pi0.5 / Qwen3 文本 / Qwen3-VL 文本与视觉 2D RoPE）
  - `R < D`：partial rotary（Qwen3.5 `partial_rotary_factor=0.25`，`rotary_dim=64 / head_dim=256`），仅旋转前 `R` 个通道，尾部 `D - R` 个通道原样透传
  - 3-D M-RoPE 预计算 cos/sin：`cos/sin` 的 shape 为 `q.shape[:-2] + (R,)`（例如 Qwen3.5 `(B, S, 64)` 配 `q (B, S, H, 256)`），weaving 后的 3 轴频率表直接传入即可
- 输出：二元组 `(q_out, k_out)`，新分配，shape / dtype / device 与 `q` / `k` 相同
- 用途：pi0.5 中 PaliGemma LLM 与 action expert 共享的 RoPE；Qwen3 / Qwen3-VL 全量 M-RoPE；Qwen3.5 partial M-RoPE

## 接口

- C++/CUDA 实现：[csrc/ops/apply_rope.cu](../../csrc/ops/apply_rope.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.apply_rope(Tensor q, Tensor k, Tensor cos, Tensor sin) -> (Tensor, Tensor)`
- Python 封装：[tinyops/ops/apply_rope.py](../../tinyops/ops/apply_rope.py)，对外暴露 `tinyops.apply_rope(q, k, cos, sin)`

## 设计思路

- **校验**：设备一致、dtype 支持、全部 contiguous；`q.dim() >= 2`、`q`/`k` 同 rank 且前导维相同；`D > 0` 且为偶数、`q`/`k` 的 `D` 一致；`cos` 形状必须为 `q.shape[:-2] + (R,)`，`sin` 与 `cos` 同形；`R > 0`、`R` 为偶数、`R <= D`；`q`/`k` 同 dtype，`cos`/`sin` 同 dtype。
- **数值实现**：旋转在 `float32` 下计算后按 round-to-nearest 转回 `q`/`k` 的 dtype；`cos`/`sin` 以各自 dtype 读取并提升为 `float`，因此支持 fp32 cos/sin + bf16 q/k 的混合精度组合；`R < D` 时尾部 `D - R` 通道按原始 dtype 原样拷贝（无舍入）。
- **CUDA Kernel**：
  - 对 `q`、`k` 各启动一次 kernel（同一 stream 顺序执行），每个 block 处理一个 `(token, head)` 行，grid-stride 覆盖 `tokens * heads`（上限 65535）。
  - 按 pair 处理：同时读取 `x[..., :R/2]` 与 `x[..., R/2:R]` 两段 128-bit 向量（`RowVecTraits`），在寄存器中完成 `a*c - b*s` 与 `b*c + a*s` 后写回；尾部 `x[..., R:D]` 用 128-bit 向量直接拷贝；`R/2` / `D` 不是 4/8 的倍数或指针未对齐时走标量路径（旋转 + 标量透传）；block 大小按工作量在 `{32, 64, 128, 256}` 中自适应。
  - 使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步，兼容 CUDA Graph。
- **CPU 路径**：按 `(token, head, pair)` 标量计算并拷贝尾部通道，优先正确性与可读性。

## 测试

[tests/test_apply_rope.py](../../tests/test_apply_rope.py) 覆盖（共 126 个用例）：

- `2 device × 3 dtype × 8 组 (q, k, cos) 形状`：ragged 3-D GQA `(T, Hq/Hk, D)`、4-D `(B, T, Hq/Hk, D)`、`D=64` 向量化路径、`D=12`（`D/2=6` 标量路径）、极小尺寸，以及 3 组 partial rotary（`head_dim=256, rotary_dim=64` 向量化 3-D / 4-D M-RoPE 布局，`head_dim=12, rotary_dim=4` 标量路径），与 fp32 rotate-half 参考实现对比并校验尾部透传
- `q` 与 `cos`/`sin` dtype 的全部 3×3 混合组合（全量旋转与 partial rotary 各一组）
- 极端 cos/sin（`cos=1, sin=0` 恒等；`cos=0, sin=1` 等价于 `rotate_half`）、partial rotary 恒等 + 尾部原样透传
- Qwen3.5 partial M-RoPE 端到端：`(3, B, S)` position_ids weave 出 `(B, S, 64)` cos/sin 后作用于 `(B, S, H, 256)` 的 Q/K
- 空 token（`tokens=0`）、空 head（`Hq=0`）、非连续输入、形状/rank/dtype 错误、不支持的 dtype
- `torch.ops.tinyops.apply_rope` 命名空间直调
- CUDA Graph capture / 多次 replay（3 dtype × 3 种布局，含 partial rotary）、非默认 CUDA stream（全量与 partial 各一组）

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- dtype：`float32` / `float16` / `bfloat16`（`cos` / `sin` 为 fp32）
- 形状：
  - full rotary（pi0.5 风格）：`q=(T, 8, 64)`，`k=(T, 2, 64)`，`cos/sin=(T, 64)`
  - partial rotary（Qwen3.5 风格）：`q=(T, 8, 256)`，`k=(T, 2, 256)`，`cos/sin=(T, 64)`（前 64 通道旋转，后 192 通道透传）
  - `T ∈ {16, 128, 1024, 4096, 16384}`，与 PyTorch 组合实现（`rotate_half` + 两次乘加）对比
- 指标：访存量 `2 * qk_numel * elem_size + 2 * T * rotary_dim * 4`，算力按 `3 * rotary_dim / head_dim FLOPs/元素` 估算

![Apply RoPE full benchmark](../../benchmark/apply_rope/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/apply_rope/benchmark_results.md)，关键尺寸（`T=16,384`，full rotary）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 0.1411 | 654.2 | 0.5913 | 156.1 | 4.19x |
| float16 | 0.1325 | 379.8 | 0.3945 | 127.6 | 2.98x |
| bfloat16 | 0.1258 | 400.1 | 0.3885 | 129.6 | 3.09x |

![Apply RoPE partial benchmark](../../benchmark/apply_rope/benchmark_partial.png)

partial rotary 完整数据见 [benchmark_partial_results.md](../../benchmark/apply_rope/benchmark_partial_results.md)，关键尺寸（`T=16,384`，`head_dim=256, rotary_dim=64`）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 0.4366 | 787.8 | 1.0496 | 327.7 | 2.40x |
| float16 | 0.2420 | 728.0 | 0.7158 | 246.1 | 2.96x |
| bfloat16 | 0.4199 | 419.5 | 0.7114 | 247.6 | 1.69x |

结论：full rotary 比 PyTorch 组合实现快 3.0–4.2x（小 token 数可达 10–15x）；partial rotary 下 Qwen3.5 形状达到 ~788 GB/s（fp32），比 PyTorch 组合实现快 1.7–3.0x。cos/sin 已按 chunk 向量化读取（fp16 partial 从 418 提升到 728 GB/s）；fp16/bf16 full rotary 带宽仍低于 fp32，主要因为旋转只覆盖 1/2 通道且 16-bit 向量宽度下每个 warp 的活跃 lane 较少。

### 复现

```bash
python benchmark/apply_rope/benchmark.py
```
