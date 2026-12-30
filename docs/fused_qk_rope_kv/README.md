# Fused QK-Norm + RoPE + Paged KV Append（`fused_qk_norm_rope_append_paged_kv_cache`）

## 算子定义

单 kernel 融合三个层内步骤，语义对齐 SGLang `fused_qk_norm_rope` 与 FlashInfer `append_paged_kv_cache` 的组合：

1. 对 `q`（`(T, Hq, D)`）与 `k`（`(T, Hk, D)`）的每个 head 做 per-head RMSNorm（无 `1 + w` 偏移）：

```
n = RoundNorm_T(x * rsqrt(mean(x^2) + eps) * weight)
```

2. 对前 `rotary_dim` 个通道做 RoPE（NeoX rotate-half 或 GPT-J interleaved），cos/sin 由 `cos_sin_cache[positions[t]]` 提供（fp32 行布局 `[cos(R/2) | sin(R/2)]`）；尾部 `[rotary_dim, D)` 透传归一化后的值：

```
out[i1] = cast_T(n1 * c - n2 * s)
out[i2] = cast_T(n2 * c + n1 * s)
```

3. 将旋转后的 `k` 与原始 `v`（`(T, Hk, D)`）写入 paged KV cache（flashinfer `append_paged_kv_cache` 槽位语义）：

```
b = batch_indices[t], pos = positions[t]
phys = kv_indices[kv_indptr[b] + pos // page_size]
entry = pos % page_size
NHD: k_cache[phys, entry, h, :] = k_rot[t, h]; v_cache[phys, entry, h, :] = v[t, h]
HND: k_cache[phys, h, entry, :] = k_rot[t, h]; v_cache[phys, h, entry, :] = v[t, h]
```

`q` 的归一化 + 旋转结果作为返回值 `q_out` 返回；`k_cache` / `v_cache` 原地更新。`positions` 同时用于 RoPE 查表与 cache 槽位定位（要求 `0 <= pos < cos_sin_cache.size(0)`；CUDA 端不做越界检查以保持 CUDA Graph 兼容）。

### 舍入语义（与 `fused_qk_norm_rope` 一致）

- RMSNorm 的平方和、缩放与权重相乘在 fp32 中完成，归一化结果先舍入到输入 dtype（`RoundNorm_T`），再以 fp32 做旋转，旋转结果再舍入回输入 dtype；
- 尾部 `[rotary_dim, D)` 直接写入舍入到输入 dtype 的归一化值；
- `v` 不做任何数值变换，按 dtype 原样拷贝进 `v_cache`。

### 支持范围

- dtype：`q / k / v / q_weight / k_weight / k_cache / v_cache` 为 `float32 / float16 / bfloat16`（CPU 另支持 `float64`），需一致；
- 设备：CPU、CUDA（同一设备）；
- `q`：contiguous `(T, Hq, D)`；`k` / `v`：contiguous `(T, Hk, D)`，`T / D` 与 `q` 一致；
- `q_weight` / `k_weight`：contiguous `(D,)`；
- `cos_sin_cache`：contiguous float32 `(cap, rotary_dim)`；
- `positions` / `batch_indices`：contiguous 1-D `(T,)`，`int32` 或 `int64`；
- `kv_indices`：contiguous 1-D `(total_pages,)`；`kv_indptr`：`(B + 1,)`；`kv_last_page_len`：`(B,)`，均为 `int32` 或 `int64`；
- `k_cache` / `v_cache`：4-D 同 shape / 同 stride，dtype 与 `q` 相同，最后一维连续；`kv_layout` 为 `"NHD"`（`0`）时 shape `(num_pages, page_size, Hk, D)`，`"HND"`（`1`）时 shape `(num_pages, Hk, page_size, D)`；
- `rotary_dim`：偶数且 `0 < rotary_dim <= D`，Python wrapper 省略时默认 `D`；
- `eps >= 0`；`T == 0` 时返回空的 `q_out` 且不改动 cache；
- `Hq` 与 `Hk` 可不同（GQA / MQA）。

## 接口

- C++/CUDA 实现：[csrc/ops/fused_qk_rope_kv.cu](../../csrc/ops/fused_qk_rope_kv.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.fused_qk_norm_rope_append_paged_kv_cache(Tensor q, Tensor k, Tensor v, Tensor q_weight, Tensor k_weight, Tensor cos_sin_cache, Tensor positions, Tensor batch_indices, Tensor k_cache, Tensor v_cache, Tensor kv_indices, Tensor kv_indptr, Tensor kv_last_page_len, float eps=1e-6, bool is_neox_style=True, int rotary_dim=0, int kv_layout=0) -> Tensor`
- Python 封装：[tinyops/ops/fused_qk_rope_kv.py](../../tinyops/ops/fused_qk_rope_kv.py)，对外暴露
  - `tinyops.fused_qk_norm_rope_append_paged_kv_cache(q, k, v, q_weight, k_weight, cos_sin_cache, positions, batch_indices, k_cache, v_cache, kv_indices, kv_indptr, kv_last_page_len, eps=1e-6, is_neox_style=True, rotary_dim=None, kv_layout="NHD", *, stream=None) -> q_out`

## 设计思路

- **校验**：设备一致（CPU / CUDA）、dtype 一致（CPU 另支持 fp64，CUDA 拒绝 fp64）、contiguous、3-D shape、`k` / `v` shape 匹配、`D` 匹配、`q_weight` / `k_weight` 为 `(D,)`、`cos_sin_cache` 为 fp32 2-D 且第二维等于 `rotary_dim`、`rotary_dim` 偶数且 `<= D`、索引张量 1-D 且为 int32/int64、`kv_indptr` 长度 `B + 1`、cache 4-D 同 shape/同 stride 且最后一维连续、cache 的 head / head_dim 与 `k` 一致、`kv_layout ∈ {0, 1}`、`eps >= 0`；Python wrapper 负责 `kv_layout` 字符串/整数解析与 `rotary_dim` 默认值。
- **CUDA kernel**（`FusedQkNormRopeAppendKvKernel`）：
  - grid `(T, Hq + 2 * Hk)`，每 block 128 threads（4 warp）：`slot < Hq` 处理 `q` 的某个 head，`slot < Hq + Hk` 处理 `k` 的某个 head 并写 `k_cache`，其余处理 `v` 的某个 head 并拷贝进 `v_cache`；
  - 归一化平方和用 warp shuffle + shared 做 block 归约；`q` / `k` 在寄存器层面按旋转对分配线程写回；`v` 分支直接逐元素拷贝；
  - 槽位映射在 kernel 内按 `batch_indices` / `positions` / `kv_indptr` / `kv_indices` 计算，无 host 同步；使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，兼容 CUDA Graph；
  - `positions` / `batch_indices` / `kv_indices` / `kv_indptr` 的 int32/int64 类型通过 kernel 内 `bool` 标志分支（无模板膨胀、无 host 同步）。
- **CPU 路径**：逐 token 计算槽位并做 bounds 检查（batch index、page iterator、physical page 越界均报错），逐 head 执行与 CUDA 相同舍入边界的 RMSNorm + RoPE，`v` 用 `memcpy` 写入 cache 行。
- **典型收益**：相比「RMSNorm + RoPE（多次读写 Q/K）+ 单独 KV 写入」的组合，省去中间张量读写与 2 次 kernel launch，并把 Q/K 的归一化、旋转与 KV cache 写入合并为单次访问；decode 小 batch 时 launch 开销占比显著下降。

## 测试

[tests/test_fused_qk_rope_kv.py](../../tests/test_fused_qk_rope_kv.py) 共 108 个用例：

- 基础正确性：`2 device × 3 dtype × 2 layout（NHD/HND）× 2 RoPE 风格（NeoX/GPT-J）`，校验 `q_out`、`k_cache`（容差内）与 `v_cache`（逐位一致）；
- partial rotary：`2 device × 3 dtype × 2 rotary_dim（16 < D=32、32 == D）`；
- 位置偏移（`pos_offset=3`，覆盖跨页槽位映射）`2 × 3`；索引 dtype int32/int64 `2 × 3 × 2`；整数 `kv_layout` `2 × 3 × 2`；
- 非对齐 head_dim `(D=6, R=6)` / `(D=10, R=4)` `2 × 3 × 2`；GQA/MQA head 配置 `(Hq=8, Hk=1)` / `(4, 4)` `2 × 3 × 2`；默认 `rotary_dim` `2 × 3`；
- 空输入（`T=0`）`2 × 3`；CPU `float64` 1 个；非法输入校验 1 个（layout 字符串/类型、dtype、contiguous、shape、weight、cos_sin_cache、rotary_dim、eps、索引 shape/dtype、cache shape/stride 等）；CPU 越界检查 1 个（batch index / page iterator / physical page）；设备不一致与 CUDA fp64 拒绝 1 个（仅 CUDA）；
- CUDA Graph capture/replay 1 个；非默认 CUDA stream 1 个；
- [tests/test_stream_arg.py](../../tests/test_stream_arg.py) 增加 1 个显式 `stream=` 用例（默认流与 side stream 输出逐位一致）。

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，理论带宽 912 GB/s）
- 配置：GQA `Hq=16, Hk=4, head_dim=128, rotary_dim=128`，`page_size=16`，`batch=4`，`tokens ∈ {4, 16, 64, 256, 1024}`，dtype `float32 / float16 / bfloat16`
- 对比基线：PyTorch 组合实现（per-head RMSNorm + NeoX RoPE + 高级索引写入 paged KV cache）
- 指标：访存 `2 * tokens * (Hq + 2*Hk) * head_dim * elem + tokens * rotary_dim * 4 + 2 * head_dim * elem`，`6 FLOPs/elem`

![fused_qk_norm_rope_append_paged_kv_cache benchmark](../../benchmark/fused_qk_rope_kv/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/fused_qk_rope_kv/benchmark_results.md)。关键尺寸 `tokens=1024`：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | speedup |
|---|---:|---:|---:|---:|
| float32 | 0.0367 | 700.3 | 0.4621 | 12.60x |
| float16 | 0.0253 | 517.6 | 0.5575 | 22.01x |
| bfloat16 | 0.0266 | 492.6 | 0.5690 | 21.38x |

- 满旋转（`rotary_dim == head_dim`）快路径：每个 warp 处理一个 `(token, head)` 项，按 pair group 使用 128-bit 向量化读写，`x`/`weight`/`cos`/`sin` 各读取一次并寄存器缓存，warp shuffle 归约免去 block barrier；V 的 paged cache 拷贝同样 128-bit 向量化。`tokens=1024` 相比标量两趟实现 fp32 528→700 GB/s、fp16 223→518 GB/s、bf16 219→493 GB/s。
- decode 小批量（`tokens=4/16`）下单 kernel 融合相对 PyTorch 组合实现提速 41–56x（主要为多次 kernel launch 与中间张量开销的消除）。

### 复现

```bash
python benchmark/fused_qk_rope_kv/benchmark.py
```
