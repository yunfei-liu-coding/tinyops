# AWQ 格式层算子（pack_int4 / unpack_int4 / quantize_awq_weight / awq_dequantize / quantize_per_token_group_int8）

## 算子定义

AWQ int4 打包格式与配套量化算子，供 `linear_w4a16`（[docs/linear_w4a16](../linear_w4a16/README.md)）与 `linear_w4a8`（[docs/linear_w4a8](../linear_w4a8/README.md)）使用。

### AWQ 打包顺序

每 8 个连续输出通道（列 `n`）打包进一个 int32：输出列 `c ∈ [0, 8)` 存放在 nibble `(c & 1) * 4 + (c >> 1)`，即沿 `n` 的 nibble 移位顺序为 `[0, 4, 1, 5, 2, 6, 3, 7]`（AutoAWQ / vLLM / sglang 的 `reverse_awq_order`）。因此一个 int32 的 nibble 内容顺序（低到高）为 `[c=0, 2, 4, 6, 1, 3, 5, 7]`。

### 1. `pack_int4` / `unpack_int4`

```
packed[..., j] = OR_{c=0..7} (x[..., 8j + c] & 0xF) << 4 * order[c]
x[..., 8j + c] = (packed[..., j] >> 4 * order[c]) & 0xF
```

- `pack_int4(x)`：输入 contiguous int8 / uint8 `(..., K)`（`K % 8 == 0`，只取低 4 位），输出 int32 `(..., K/8)`
- `unpack_int4(packed)`：输入 contiguous int32 `(..., P)`，输出 int8 `(..., P*8)`，值域 `[0, 15]`
- 支持设备：CPU、CUDA

### 2. `quantize_awq_weight(w, group_size=128, symmetric=False) -> (qweight, scales, qzeros)`

将 2-D 权重 `w (N, K)` 量化为 AWQ int4 格式（`N % 8 == 0`、`K % group_size == 0`）：

```
每个 (group g, 输出通道 n)，组内 G = group_size 个输入通道：
非对称：scale = max(max - min, 1e-5) / 15，zp = clamp(rint(-min / scale), 0, 15)
对称  ：scale = max(max(|min|, |max|), 1e-8) / 7，zp = 8
q = clamp(rint(w / scale) + zp, 0, 15)          # scale 先舍入到 w 的 dtype 再参与量化
```

- 计算在 fp32 下进行；`scale` 先 cast 到 `w.dtype`（fp32 / fp16 / bf16）并作为存储值，再用于计算 `zp` 与 `q`（与参考 AWQ 实现一致）；`scale == 0` 时 `q = zp`
- 返回：`qweight int32 (K, N/8)`、`scales (K/G, N)`（dtype 同 `w`）、`qzeros int32 (K/G, N/8)`（nibble 存 0..15 整型零点，AWQ 顺序）
- `w` 为 contiguous `(N, K)`，支持 CPU / CUDA

### 3. `awq_dequantize(qweight, scales, qzeros) -> w`

```
W[k, n] = (q[k, n] - zp[k / G, n]) * scale[k / G, n]
```

- `qweight` int32 `(K, N/8)`、`scales (K/G, N)`（fp32 / fp16 / bf16）、`qzeros` int32 `(K/G, N/8)`，`G = K / scales.shape[0]`
- 返回 `(K, N)`，dtype 同 `scales`（先 fp32 计算再单次舍入）
- 支持空张量（`K == 0` 或 `N == 0`）；支持 CPU / CUDA

### 4. `quantize_per_token_group_int8(x, group_size=128) -> (q, scale)`

W4A8 所需的对称 per-token per-group int8 激活量化（2-D `x (M, K)`，`K % group_size == 0`）：

```
每个 (行 m, 组 g)：
scale[m, g] = max_k |x[m, k]| / 127
q[m, k]     = clamp(round_half_to_even(x[m, k] / scale[m, g]), -127, 127)
```

- 全零组输出 `scale = 0, q = 0`
- 返回 `q int8 (M, K)`、`scale float32 (M, K/G)`；输入 dtype 可为 fp32 / fp16 / bf16；支持 CPU / CUDA

## 接口

- C++/CUDA 实现：[csrc/ops/awq.cu](../../csrc/ops/awq.cu)
- 公共头文件：[csrc/include/tinyops/awq.h](../../csrc/include/tinyops/awq.h)（AWQ nibble 辅助 `AwqNibbleShift` / `AwqGetNibble` / `AwqPack8`，Tensor Core `MmaF16` / `MmaInt8` / `LdMatrixX4` / `LdMatrixX2`，epilogue 辅助 `LoadBias2` / `StoreOut2` / `LoadPairU16` / `PackPairBits`）
- 注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.pack_int4(Tensor x) -> Tensor`
  - `torch.ops.tinyops.unpack_int4(Tensor packed) -> Tensor`
  - `torch.ops.tinyops.quantize_awq_weight(Tensor w, int group_size=128, bool symmetric=False) -> (Tensor, Tensor, Tensor)`
  - `torch.ops.tinyops.awq_dequantize(Tensor qweight, Tensor scales, Tensor qzeros) -> Tensor`
  - `torch.ops.tinyops.quantize_per_token_group_int8(Tensor x, int group_size=128) -> (Tensor, Tensor)`
- Python 封装：[tinyops/ops/awq.py](../../tinyops/ops/awq.py)（`pack_int4` / `unpack_int4` / `quantize_awq_weight` / `awq_dequantize`，支持 `stream=`）、[tinyops/ops/quantize.py](../../tinyops/ops/quantize.py)（`quantize_per_token_group_int8`）

## 设计思路

### CUDA

- **`pack_int4` / `unpack_int4`**：每线程处理一个 int32 字（8 个 nibble），逐 nibble 移位拼接；`pack_int4` 通过 `AwqPack8` 一次性打包，`unpack_int4` 用 128-bit 向量化写出 8 个 int8。
- **`quantize_awq_weight`**：grid `(ceil(N/128), groups)`，block 128 线程；线程 `j = blockIdx.x * 128 + tid` 负责一个输出通道 `n` 的整组 `G` 个输入通道（沿 K 连续读取，8 个相邻通道的 nibble 由 `AwqPack8` 打包）。scale 计算用 double 除法后 cast 到 fp32 再 cast 到 `w.dtype`，与参考实现的舍入路径一致；`RowVecTraits` 提供 8 元素向量化加载与写回。
- **`awq_dequantize`**：每线程处理 `(k, j)`，解包 8 个输出通道并写回 8 个连续元素（fp32 / fp16 / bf16 向量化存储）。
- **`quantize_per_token_group_int8`**：每个 warp 处理一个 `(m, g)` 组，warp 内归约 `max |x|`（fp32），`scale = absmax / 127`（double 除法后 cast 到 fp32，匹配参考实现），再按 `round_half_to_even` 量化并 clamp 到 `[-127, 127]`；全零组 `scale = 0, q = 0`。

### CPU

逐元素参考实现（与 CUDA 相同的公式与舍入路径）。

## 测试

[tests/test_awq.py](../../tests/test_awq.py)（共 145 个用例）覆盖：

- `pack_int4` / `unpack_int4`：int8 / uint8、1-D / 2-D / 3-D 形状、已知 AWQ nibble 顺序、空张量、校验错误；pack→unpack 恒等
- `quantize_awq_weight`：多组 `(N, K, group_size)`（含 `G=8`、奇数 `G`）× fp32/fp16/bf16 × 对称/非对称；零组、饱和 clamp、重建误差、校验错误
- `awq_dequantize`：手工构造 packed 值精确校验、空张量与校验
- `quantize_per_token_group_int8`：`group_size ∈ {32, 64, 128}` × 3 dtype、全零组 / 极值、空张量与校验
- `torch.ops.tinyops` 命名空间、CUDA Graph capture/replay、非默认 stream

## 示例

```python
import torch
import tinyops

w = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
qw, scales, qzeros = tinyops.quantize_awq_weight(w, group_size=128)

# 反量化（fp16/bf16/fp32 由 scales dtype 决定）
w_deq = tinyops.awq_dequantize(qw, scales, qzeros)  # (4096, 4096) bf16

# 低层打包工具
packed = tinyops.pack_int4(torch.randint(0, 16, (4096, 4096), dtype=torch.int8, device="cuda"))
vals = tinyops.unpack_int4(packed)  # (4096, 4096) int8 in [0, 15]

# W4A8 激活量化
x = torch.randn(64, 4096, dtype=torch.bfloat16, device="cuda")
x_q, x_scale = tinyops.quantize_per_token_group_int8(x, 128)  # int8 (64, 4096), fp32 (64, 32)
```

## CPU / CPU+GPU 混合 MoE 算子

用于把 MoE 路由专家的冷门专家放在宿主机 CPU 上计算（权重为转置 AWQ 布局 `(N // 8, K)` int32 + per-channel
fp32 scales；CPU 路径复刻 GPU W4A8 语义：per-token int8 激活量化、bf16 舍入、per-token int8 SwiGLU 量化）：

```python
# 单专家 CPU GEMV：返回与 x 相同 dtype
y = tinyops.awq_gemv_cpu(x, qweight_t, scales)

# 一批 (token, expert) assignment 的 per-assignment 输出（float32 (A, hidden)）
assign = tinyops.awq_moe_cpu_assign(
    x, gu_qweight_t, gu_scales, dn_qweight_t, dn_scales, token_ids, expert_ids
)
# 加权归约到 (T, hidden)，返回与 x 相同 dtype
out = tinyops.awq_moe_cpu(
    x, gu_qweight_t, gu_scales, dn_qweight_t, dn_scales, token_ids, expert_ids, weights
)

# CPU+GPU 混合：hot_assign (T, top_k, hidden) 为 GPU 热点专家结果，
# slot_of_id >= 0 的专家直接取 hot_assign，< 0 的冷专家在 CPU 计算；
# 按 k = 0..top_k-1 顺序 fp32 加权归约并原地累加 hit_counts
out = tinyops.awq_moe_hybrid_cpu(
    hot_assign, x, gu_qweight_t, gu_scales, dn_qweight_t, dn_scales,
    expert_ids, weights, slot_of_id, hit_counts,
)
```

## GPU 专家缓存算子（moe_cache_remap / moe_cache_fill）

用于“全部专家常驻 pinned host + GPU 每层 LRU 槽位池”的 MoE 推理（如单张 16GB 显卡跑 Qwen4-35B-A3B）。
两个算子都可直接在 CUDA Graph 内 replay，无需逐层 host 同步：

```python
# cache state（每层一份，CUDA 张量）：
#   expert_slot (E,) int32 初始 -1，前 slots 个为 0..slots-1
#   slot_expert (S,) int32、slot_stamp (S,) int32
#   ctl int32[4] = [clock, live_slots, job_count, 0]
#   job_expert / job_slot int32[S]；stats int64[2] = [hits, misses]（可选）
slot_ids = tinyops.moe_cache_remap(
    ids, expert_slot, slot_expert, slot_stamp, ctl,
    job_expert, job_slot, stats=stats,
)  # ids: int32/int64 1-D CUDA，len <= slots；返回 int32 slot_ids

# 把 miss 专家（由 job_expert/job_slot 指定）从 pinned host 流式拷入 GPU 槽位。
# host 权重为 AWQ int4 布局：gate_up_qweight (E,K,2I/8) int32、gate_up_scales (E,2I) fp32、
# down_qweight (E,I,H/8) int32、down_scales (E,H) fp32；GPU 槽位布局首维为 S，
# scales 为 (S,1,N)；host 必须 pinned + contiguous，GPU 必须 contiguous。
tinyops.moe_cache_fill(
    host_gu_qw, host_gu_sc, host_dn_qw, host_dn_sc,
    gpu_gu_qw, gpu_gu_sc, gpu_dn_qw, gpu_dn_sc,
    job_expert, job_slot, ctl,
)
```

`moe_cache_remap` 为单 block LRU（`key=(stamp+1)<<32|slot`，miss 按 rank 选未 pinned 最小 key 槽位）；
`moe_cache_fill` 按 `ctl[2]` 个 job 从 pinned host 读取 4 个 plane（16B 向量路径 + 标量 fallback），
受平台 UVA 读带宽限制（实测约 9–10 GB/s，同尺寸 DMA `cudaMemcpyAsync` 约 27 GB/s）。
[tests/test_moe_cache.py](../../tests/test_moe_cache.py)（5 个用例）覆盖 LRU 映射（int32/int64）、参数校验、
pinned host 填充与 CUDA Graph capture/replay。
