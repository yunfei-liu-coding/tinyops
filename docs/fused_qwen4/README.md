# Qwen4 融合算子

Qwen4-35B-A3B 层内热点路径的 5 个融合算子：QK-Norm + partial M-RoPE + output gate、mHC 边界（grouped GemmaRMSNorm + `hc_mix`）、RoPE + QK-Norm + paged KV cache 写入、GDN `in_proj` 切分/reshape/cat、以及 lm_head 采样管线。语义分别对齐 sglang `fused_qk_gemma_rmsnorm_rope_gate.py`、`fused_qkvzba_split_reshape_cat` 与 `hpc-ops` 的 `rope_norm_store_kv` / `sampler.py`。

实现见 [csrc/ops/fused_qwen4.cu](../../csrc/ops/fused_qwen4.cu)，Python 封装见 [tinyops/ops/fused_qwen4.py](../../tinyops/ops/fused_qwen4.py)。

## 算子定义

- **`fused_qk_gemma_rmsnorm_rope_gate(q_gate, k, q_weight, k_weight, cos_sin_cache, positions, eps, num_q_heads, num_kv_heads, head_dim, rotary_dim, has_gate=True, mrope_axis_map=None)`**：
  - `q_gate (T, nq * (1 + has_gate) * D)`：每个 query head 的前 `D` 为 x，后 `D`（`has_gate=True`）为 gate；`k (T, nk * D)`。
  - 每个 head 做 GemmaRMSNorm（`x * rsqrt(mean(x^2) + eps) * (1 + w)`，舍入回输入 dtype），随后对前 `rotary_dim` 做 NeoX rotate-half RoPE（`positions` 为 `(T,)` 或 `(3, T)`；2-D 时必须提供 `mrope_axis_map (rotary_dim/2,)`，cos/sin 先舍入到输入 dtype、乘积先舍入再加减、结果舍入回输入 dtype），尾部通道透传；gate 原样拷贝。
  - 返回 `(q_out (T, nq * D), k_out (T, nk * D), gate_out (T, nq, D) 或 None)`。
- **`fused_hc_mix(x, norm_weight, w_down, w_up, hc, eps=1e-6)`**：等价于 `grouped_gemma_rmsnorm(x, norm_weight, hc * hidden 的 hidden 分组, eps)` 后接 `hc_mix(normed, w_down, w_up, hc)`；返回 `(normed, mixed)`，其中 `norm_weight` 形状为 `(hc * hidden,)`（与 `grouped_gemma_rmsnorm` 一致），`mixed (T, hidden)`。
- **`rope_norm_store_kv(q, k, v, cos, sin, k_cache, v_cache, block_ids, offsets, q_weight=None, k_weight=None, eps=1e-6, qk_norm_policy=0, k_scale=1.0, v_scale=1.0)`**：
  - `q (T, Hq, D)`、`k/v (T, Hk, D)`，`cos/sin` fp32 `(T, R)` 或 `(T, 1, R)`（rotate-half，`R <= D`）。
  - `qk_norm_policy`：0 = 仅 RoPE；1 = RoPE 后 RMSNorm（权重 `q_weight/k_weight`）；2 = RMSNorm 后 RoPE。每个阶段结果舍入回输入 dtype。
  - 处理后的 K 与原始 V 乘以 `k_scale / v_scale` 后写入 `k_cache/v_cache (num_blocks, Hk, block_size, D)` 的 `[block_ids[t], :, offsets[t], :]`（支持 f32/f16/bf16 与 `float8_e4m3fn` cache）；返回 `(q_out, k_out)`。
- **`fused_qkvzba_split_reshape_cat(mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v)`**：对齐 sglang 交错 checkpoint 布局：把 `mixed_qkvz (T, Hqk * (2*Dqk + 2*VPG*Dv))` 拆成 `q (T, Hqk*Dqk)`、`k`、`v (T, Hv*Dv)` 并拼接为 `mixed_qkv (T, Hqk*2*Dqk + Hv*Dv)`，同时得到 `z (T, Hv, Dv)`；`mixed_ba` 拆成 `b (T, Hv)` 与 `a (T, Hv)`，其中 `VPG = Hv / Hqk`。返回 `(mixed_qkv, z, b, a)`。
- **`fused_sampler(logits, penalty_mask=None, repetition_penalty=0.0, temperature=1.0, topk=0, topp=0.0, gumbel_noise=None, seed=0)`**：
  - `logits (B, V)`（f32/f16/bf16）；`repetition_penalty > 0` 时必须提供 `penalty_mask`（uint8 `(B, ceil(V/8))`，bit 置位表示历史 token）：正分除以 penalty、负分乘以 penalty。
  - `temperature <= 0`：确定性 argmax（返回 int32 `(B, 1)`）。
  - `temperature > 0`：先除温度，再按 `topk ∈ (0, V)` 截断到最高分候选，再在候选 softmax 上按 `topp ∈ (0, 1)` 做 nucleus 截断（累计概率首次 `>= topp` 处截止）；使用 Gumbel-max：分数 + `gumbel_noise`（fp32 `(B, V)`，可选），未提供时使用由 `seed` 生成的确定性 SplitMix64 hash 噪声；并列时取较小 token 下标。

## 接口

```python
q_out, k_out, gate_out = tinyops.fused_qk_gemma_rmsnorm_rope_gate(
    q_gate, k, q_weight, k_weight, cos_sin_cache, positions, eps,
    num_q_heads, num_kv_heads, head_dim, rotary_dim,
    has_gate=True, mrope_axis_map=None, *, stream=None,
)
normed, mixed = tinyops.fused_hc_mix(x, norm_weight, w_down, w_up, hc, eps=1e-6, *, stream=None)
q_out, k_out = tinyops.rope_norm_store_kv(
    q, k, v, cos, sin, k_cache, v_cache, block_ids, offsets,
    q_weight=None, k_weight=None, eps=1e-6, qk_norm_policy=0,
    k_scale=1.0, v_scale=1.0, *, stream=None,
)
mixed_qkv, z, b, a = tinyops.fused_qkvzba_split_reshape_cat(
    mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v, *, stream=None,
)
ids = tinyops.fused_sampler(
    logits, penalty_mask=None, repetition_penalty=0.0, temperature=1.0,
    topk=0, topp=0.0, gumbel_noise=None, seed=0, *, stream=None,
)
```

| 参数 | 说明 |
|---|---|
| `q_gate` / `k` / `q_weight` / `k_weight` | CPU/CUDA，f32/f16/bf16（权重 dtype 同输入）；`q_gate` / `k` 为 2-D 且最后一维连续，可传入 merged qkv 的列切片（允许任意行 stride） |
| `cos_sin_cache` / `positions` / `mrope_axis_map` | 同 `qsa_index_*`：fp32 `(cap, rot)`、int32/int64、`(rot/2,)` int32/int64 |
| `q/k/v` / `cos/sin` | 3-D `(T, H, D)` 与 fp32 `(T, R)` 或 `(T, 1, R)`，`R` 为偶数且 `<= D` |
| `k_cache` / `v_cache` | 连续 `(num_blocks, Hk, block_size, D)`，f32/f16/bf16/fp8_e4m3fn |
| `block_ids` / `offsets` | int32/int64 `(T,)`；CPU 路径校验范围 |
| `qk_norm_policy` | `0` / `1` / `2`；`policy != 0` 时必须提供 `q_weight` 与 `k_weight` |
| `logits` / `penalty_mask` / `gumbel_noise` | 连续 `(B, V)`；mask 为 uint8 `(B, ceil(V/8))`；噪声为 fp32 `(B, V)` |
| `topk` / `topp` | `topk <= 1024`；`topp ∈ [0, 1]`；`temperature == 0` 时不允许 `topp` |
| `stream` | 可选 CUDA stream |

## 设计思路

- **`fused_qk_gemma_rmsnorm_rope_gate` CUDA**：grid = `(tokens, ceil((nq + nk) / 4))`，4 warps/block，每个 warp 处理一个 head（query 或 KV，query 可选同时拷出 gate），因此 decode 单 token 也能把 head 分散到多个 SM；warp shuffle 归约平方和，GemmaNorm 结果缓存 shared 后做部分 RoPE（逐轴 cos/sin 按 `EagerRound` 舍入）；与 `qsa_indexer` 共享相同的舍入语义。输入支持任意行 stride（如直接传 merged qkv 的列切片，省去拷贝）。
- **`fused_hc_mix`**：直接复用 `GroupedGemmaRmsNorm` 与 `HcMix` 两个实现（无额外中间 kernel 修改），返回 normed 便于调用方复用；因此数值与分步调用逐位一致。
- **`rope_norm_store_kv`**：每 token 一个 block 处理 q/k/v 的所有 head；按 policy 组合 RoPE 与 RMSNorm（阶段间舍入回输入 dtype），q/k 输出与 cache 写入使用同一份计算结果（k_out 即写入前的 k 值）；cache 写入支持 fp32/fp16/bf16/fp8 与 scale 乘法，fp8 通过 `c10::Float8_e4m3fn` 转换（不依赖原生指令）。
- **`fused_qkvzba_split_reshape_cat`**：纯索引重排拷贝 kernel（CPU/CUDA 相同索引公式），与 sglang 交错 checkpoint 布局逐元素一致。
- **`fused_sampler`**：单 kernel 完成 penalty → temperature → top-k → top-p → Gumbel-max 采样：CUDA 每行一个 block（256 线程），先按元素应用 penalty/temperature，argmax 路径用 block 归约；采样路径用动态 shared 保存最多 `topk <= 1024` 个幸存者分数/下标（先选 top-k，再在幸存者上做 softmax 与 top-p 截断），最后对幸存者计算 `score + noise` 取最大值（并列取较小 token 下标）；hash 噪声为 SplitMix64 的确定性函数（同一 seed/位置在 CPU 与 CUDA 上一致），也可传入外部 `gumbel_noise`。CPU 路径逐行顺序实现相同步骤。
- 所有算子无 host 同步（索引越界仅在 CPU 校验），兼容 CUDA Graph 与非默认 `stream=`。

## 测试

[tests/test_fused_qwen4.py](../../tests/test_fused_qwen4.py) 共 116 个用例：

- `fused_qk_gemma_rmsnorm_rope_gate`：3 dtype × CPU/CUDA × `has_gate ∈ {True, False}` × 1-D/2-D M-RoPE（含 `axis_map`），与 torch 参考对比（f32 1e-4 / f16 3e-3 / bf16 2e-2），gate 逐位相等；另有 merged qkv 非连续行切片输入与连续输入逐位一致；
- `fused_hc_mix`：3 dtype × 2 组 shape，与 torch 参考对比，并与 `grouped_gemma_rmsnorm` + `hc_mix` 分步结果逐位相等；
- `rope_norm_store_kv`：3 dtype × 3 种 policy × 3 种 cache dtype（f32/bf16/fp8），校验 q_out/k_out 与 cache 写入（scale 与 fp8 转换逐位精确）；
- `fused_qkvzba_split_reshape_cat`：3 dtype × CPU/CUDA，逐位精确；
- `fused_sampler`：4 组 topk/topp（0/0、5/0、0/0.8、5/0.8）gumbel 采样逐位对比；penalty + temperature + argmax；hash 噪声确定性与 top-k 成员校验；
- 非法输入校验（shape/参数约束）、CUDA Graph capture/replay、非默认 stream。

## Benchmark

脚本：[benchmark/fused_qwen4/benchmark.py](../../benchmark/fused_qwen4/benchmark.py)（RTX 3080 Ti，`nq=16, nkv=4, D=128, rot=64, gate=True`，tokens=64/256/1024；基线为 unfused torch norm + M-RoPE + gate split；结果见 [benchmark_results.md](../../benchmark/fused_qwen4/benchmark_results.md) 与 [benchmark.png](../../benchmark/fused_qwen4/benchmark.png)）。

| dtype | tokens=64 | tokens=256 | tokens=1024 |
|---|---:|---:|---:|
| float32 | 183.4x | 108.7x | 38.0x |
| float16 | 198.9x | 176.6x | 61.6x |
| bfloat16 | 203.4x | 175.4x | 62.0x |

tokens=1024 时 tinyops 0.042–0.059 ms（579–726 GB/s）；tokens=64/256 时约 0.012–0.020 ms（kernel 启动开销占主导）。

复现：

```bash
python benchmark/fused_qwen4/benchmark.py
```

## 示例

```python
import torch
import tinyops

T, nq, nkv, D, rot = 64, 16, 4, 128, 64
q_gate = torch.randn(T, nq * 2 * D, device="cuda", dtype=torch.bfloat16)
k = torch.randn(T, nkv * D, device="cuda", dtype=torch.bfloat16)
qw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
kw = torch.randn(D, device="cuda", dtype=torch.bfloat16)
cs = torch.randn(4096, rot, device="cuda")
positions = torch.arange(T, device="cuda")
axis_map = torch.arange(rot // 2, device="cuda", dtype=torch.int32) % 3

q_out, k_out, gate = tinyops.fused_qk_gemma_rmsnorm_rope_gate(
    q_gate, k, qw, kw, cs, positions, 1e-6, nq, nkv, D, rot, True, axis_map
)

# mHC boundary
hc, hidden = 4, 64
x = torch.randn(T, hc * hidden, device="cuda", dtype=torch.bfloat16)
nw = torch.randn(hc * hidden, device="cuda", dtype=torch.bfloat16)
wd = torch.randn(16, hc * hidden, device="cuda", dtype=torch.bfloat16)
wu = torch.randn(hc * hidden, 16, device="cuda", dtype=torch.bfloat16)
normed, mixed = tinyops.fused_hc_mix(x, nw, wd, wu, hc)

# sampler
logits = torch.randn(2, 4096, device="cuda")
ids = tinyops.fused_sampler(logits, None, 0.0, 0.8, topk=64, topp=0.9, seed=42)
```
