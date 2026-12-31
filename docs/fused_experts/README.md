# fused_experts

融合 MoE experts 前向：`moe_align_block_size` → token gather → gate_up GEMM → `silu_and_mul` → down GEMM → top-k 加权 unpermute 归约，单算子完成整个专家层计算，并保持与分步算子完全一致的中间舍入边界。

## 算子定义

对每个 token `t` 与 top-k 槽位 `j`（`e = topk_ids[t, j]`，`w = topk_weights[t, j]`）：

```
gate_up = round_T(x[t] @ w13[e]^T)                # w13: (E, 2I, H)，前 I 行为 gate，后 I 行为 up
act     = round_T(round_T(silu(gate)) * up)       # 与 silu_and_mul 一致
down    = round_T(act @ w2[e]^T)                  # w2: (E, H, I)
out[t]  = round_T(sum_j w * down)                 # fp32 加权累加，单次最终舍入
```

其中 `round_T` 表示舍入到 `hidden` 的 dtype（float32 时无额外舍入）。与分步 pipeline

```
sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, E, block_m)
xp   = moe_permute(hidden, sorted_ids, topk)
gu   = grouped_gemm(xp, w13, expert_ids, block_m, num_rows=num_post)
act  = silu_and_mul(gu[:, :I], gu[:, I:])
down = grouped_gemm(act, w2, expert_ids, block_m, num_rows=num_post)
out  = moe_sum_reduce(down, topk_weights, sorted_ids, topk, T)
```

语义等价；最终加权求和的浮点累加顺序未指定（fp32 atomicAdd），结果在浮点容差内一致。

## 接口

```python
out = tinyops.fused_experts(
    hidden, w13, w2, topk_weights, topk_ids, *, block_m=64, stream=None,
)
```

| 参数 | 说明 |
|---|---|
| `hidden` | 连续 `(T, H)`，CPU/CUDA，float32 / float16 / bfloat16 |
| `w13` | 连续 `(E, 2*I, H)`，dtype / 设备同 `hidden`；前 `I` 行 gate，后 `I` 行 up |
| `w2` | 连续 `(E, H, I)`，dtype / 设备同 `hidden` |
| `topk_weights` | 连续 float32 `(T, K)` router 权重 |
| `topk_ids` | 连续 int32 / int64 `(T, K)`，expert id 范围 `[0, E)`（CPU 校验；CUDA 不做越界检查） |
| `block_m` | grouped GEMM 每 block 行数（`>= 1`，默认 64） |
| `stream` | 可选 CUDA stream |

返回 `(T, H)` 张量，dtype / 设备同 `hidden`。`K == 0` 或 `I == 0` 时返回全零；`T == 0` 时返回空张量。

## 设计思路

实现见 [fused_experts.cu](../../csrc/ops/fused_experts.cu)：

- **CUDA 流程**（5 次 launch，无 host 同步，兼容 CUDA Graph）：
  1. 调用 `moe_align_block_size(topk_ids, E, block_m)` 得到 `sorted_ids` / `expert_ids` / `num_post`；
  2. `FusedExpertsGateUpTiledKernel`：A tile 直接从 `hidden[sorted_ids[r] // topk]` gather（每 block 起始把行 token 索引缓存在 shared `s_token[BM]`，padding / sentinel 行为 0），同时加载 w13 的 gate / up 两块权重 tile 并维护两组累加器（`BN=64, BK=32, TM=TN=4`，fp32 累加），epilogue 直接做舍入 + `silu(gate) * up` 写 `act (P, I)`，**不物化 `(P, 2I)` gate_up 与 permuted `xp`**；
  3. `FusedExpertsDownTiledKernel`：`act @ w2^T`（fp32 累加）后，epilogue 按 `sorted_ids[r]` 反查 `token = id // topk`、取 `topk_weights[id]`，将 `w * round_T(down)` 以 `atomicAdd` 累加到零初始化的 fp32 `acc (T, H)`，**不物化 `(P, H)` down 与单独归约 kernel**；
  4. `FusedExpertsCastKernel`：fp32 `acc` 单次舍入写出 `out`。
  5. 中间 `act` 复用同一 `(P, I)` 缓冲（有效 block 写入，无效 block 由 down kernel 跳过）。
- **Tensor Core 路径**（`float16` / `bfloat16` 且 `block_m ∈ {16, 32, 64}`，block 数 / tile 数在 grid 限制内）：
  - `FusedExpertsGateUpTcFastKernel<T, BM, BN, Threads, BK>` / `FusedExpertsDownTcFastKernel<...>`（`K % 8 == 0` 且张量 16 字节对齐）：`mma.sync.m16n8k16` 分块，`BM=64` 时采用 `BN=64, BK=64, 128 threads`（每行 128 字节连续读，3 blocks/SM），每轮 k-tile 用 16 字节向量加载把下一 tile 的 A / gate / up 预取到寄存器并与当前 tile 的 MMA 重叠；warp_m 组内 16 行全为 padding / 无效 token 时跳过该 warp 的 MMA（仍参与协作加载与同步），epilogue 舍入边界不变；
  - `FusedExpertsGateUpTcKernel<T, BM>` / `FusedExpertsDownTcKernel<T, BM>`：非对齐 / 奇数 K 或更小 `BM`（`BK=32` 通用路径）仍走原通用 Tensor Core kernel（`BN=64, BK=32, 128 threads`，2 字节成对加载回退），epilogue 按相同舍入边界执行 `g = round_T(acc_g)`、`u = round_T(acc_u)`、`act = round_T(round_T(silu(g)) * u)`，down epilogue 按 `sorted_ids` 反查 `token` / `topk_weights` 以 `atomicAdd` 累加到 fp32 `acc (T, H)`；
  - **float32 路径**（`block_m == 64` 且 `K % 4 == 0`、16 字节对齐）：`FusedExpertsGateUpTiledFastKernel` / `FusedExpertsDownTiledFastKernel` 以 `float4` 预取下一 k-tile 并与当前 4×4 寄存器分块 FMA 重叠；4 行全为无效 token 的线程组跳过内层 FMA，epilogue 舍入边界不变；
  - 其余 `block_m`（如 8、16、32 的 SIMT、5）与非对齐形状回退原 4×4 寄存器分块 SIMT kernel（线程数 `BM * 4`）与 per-row 回退 kernel。
- **CPU**：逐 token、逐 top-k 槽位按相同舍入边界计算（double 累加后舍入到 fp32 再舍入到 dtype），并在 CPU 上校验 `topk_ids` 范围。
- 融合收益来自省去 `xp` / gate_up / down 中间张量与 3 次 kernel launch；fp16/bf16 在 Tensor Core 路径下吞吐显著高于 SIMT fp32 路径，float32 仍走 SIMT。

## 测试

[tests/test_fused_experts.py](../../tests/test_fused_experts.py) 共 68 个用例：

- 3 种 dtype × CPU/CUDA × `block_m ∈ {8, 16, 32, 64, 5}`（tiled 与回退路径），与独立 torch 参考逐元素对比；
- 与 `moe_align_block_size` + `moe_permute` + `grouped_gemm` + `silu_and_mul` + `moe_sum_reduce` 组合 pipeline 对比；
- decode 单 token、重复 expert id + int64 `topk_ids`、`K=0` / `T=0` / `I=0`；
- 非法输入校验（CPU 越界 id 报错）、`torch.ops.tinyops.fused_experts`、CUDA Graph capture/replay、非默认 stream。

## Benchmark

脚本：[benchmark/fused_experts/benchmark.py](../../benchmark/fused_experts/benchmark.py)（RTX 3080 Ti，`H=2560`、`I=1024`、`experts=64`、`topk=8`、`block_m=64`，基线为分步 tinyops pipeline；结果见 [benchmark_results.md](../../benchmark/fused_experts/benchmark_results.md) 与 [benchmark.png](../../benchmark/fused_experts/benchmark.png)）。

| dtype | tokens=1 | tokens=32 | tokens=128 | tokens=512 |
|---|---:|---:|---:|---:|
| float32 | 2.64x | 1.93x | 1.97x | 1.51x |
| float16 | 4.44x | 2.20x | 2.23x | 1.86x |
| bfloat16 | 4.49x | 2.20x | 2.23x | 1.86x |

- float32（预取 SIMT 路径）：decode 0.41 ms（19.4 TFLOPS），tokens=32 2.64 ms / tokens=128 2.66 ms（约 24.4 / 24.2 TFLOPS，FP32 FMA 屋顶的 70%），tokens=512 5.46 ms（18.1 TFLOPS），相比分步 pipeline 1.51–2.64x；
- float16 / bfloat16（预取 Tensor Core 路径）：decode 0.22 ms（约 36 TFLOPS），tokens=32 1.32 ms（48.8 TFLOPS，Tensor Core 屋顶的 70%），tokens=128 1.35 ms（47.7 TFLOPS，69%），tokens=512 1.95 ms（50.5 TFLOPS，73%），相比分步 pipeline 1.86–4.49x。

复现：

```bash
python benchmark/fused_experts/benchmark.py
```

## 示例

```python
import torch
import tinyops

T, H, I, E, K = 32, 2560, 1024, 64, 8
hidden = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
w13 = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) * 0.02
w2 = torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) * 0.02
logits = tinyops.router_gemv(hidden, torch.randn(E, H, device="cuda", dtype=torch.bfloat16))
weights, ids = tinyops.moe_fused_gate(logits, K, scoring_func="sigmoid")
out = tinyops.fused_experts(hidden, w13, w2, weights, ids, block_m=64)
# out: (32, 2560) bfloat16
```
