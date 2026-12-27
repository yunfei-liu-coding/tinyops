# Attention GDN 算子

## 算子定义

Qwen3.5 GatedDeltaNet（线性注意力）核心：在已投影、已做因果卷积的 `q / k / v` 与门控 logits `a / b` 上执行 gated delta rule 递推。对每个 value head `hv`（`hk = hv // (HV // H)` 支持 GVA），状态 `S` 为 fp32 `(D_v, D_k)`（value 维在前、key 维在后）：

```
g_t     = -exp(a_log[hv]) * softplus(a[t, hv] + dt_bias[hv])
alpha_t = exp(g_t)
beta_t  = sigmoid(b[t, hv])

S <- alpha_t * S
delta = beta_t * (v[t, hv] - S @ k[t, hk])
S <- S + delta @ k[t, hk]^T
o[t, hv] = scale * (S @ q[t, hk])
```

其中 `scale` 默认 `1 / sqrt(D)`；`use_qk_l2norm=True`（默认）时先对每个 head 的 `q / k` 在 fp32 下做 L2 归一化 `x * rsqrt(sum(x^2) + l2norm_eps)`，再参与递推与输出。

- 支持 dtype：`q / k / v / a / b` 为 `float32 / float16 / bfloat16`（需一致）；`a_log` 必须为 `float32`；`dt_bias` 为 `float32 / float16 / bfloat16`；状态必须为 `float32`
- 支持设备：CPU、CUDA
- 输入布局：
  - padded：`q / k` 为 contiguous `(B, S, H, D)`，`v` 为 `(B, S, HV, D)`，`a / b` 为 `(B, S, HV)`（`HV % H == 0`）
  - ragged：`q / k` 为 `(T, H, D)`，`v` 为 `(T, HV, D)`，`a / b` 为 `(T, HV)`，需传 `cu_seqlens`（int32/int64 `(B + 1,)`）
- 状态：`initial_state` / `output_state` 为 contiguous fp32 `(B, HV, D, D)`；省略 `output_state` 且给出 `initial_state` 时原地更新并返回该张量；两者都省略时 `final_state = None`（零初始状态）
- decode（`q` 为 `(B, 1, H, D)`）支持 state pool：`state_indices` 为 int32/int64 `(B,)` 索引 `initial_state` 池（`(rows, HV, D, D)`），`output_state_indices` 可选（默认同 `state_indices`），池原地更新；索引为负或越界视为 inactive：对应输出行写 0、不写状态
- 输出：`out` shape / dtype / device 与 `v` 相同；返回 `(out, final_state)`
- 精度：状态递推、L2 归一化、门控与输出全部在 fp32 下计算，输出最后一次舍入回输入 dtype

## 接口

- C++/CUDA 实现：[csrc/ops/attention_gdn.cu](../../csrc/ops/attention_gdn.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.attention_gdn(Tensor q, Tensor k, Tensor v, Tensor a, Tensor b, Tensor a_log, Tensor dt_bias, float scale, bool use_qk_l2norm, float l2norm_eps, Tensor? initial_state, Tensor? output_state, Tensor? cu_seqlens, Tensor? state_indices, Tensor? output_state_indices) -> Tensor[]`
- Python 封装：[tinyops/ops/attention_gdn.py](../../tinyops/ops/attention_gdn.py)，对外暴露
  `tinyops.attention_gdn(q, k, v, a, b, a_log, dt_bias, *, scale=None, use_qk_l2norm=True, l2norm_eps=1e-6, initial_state=None, output_state=None, cu_seqlens=None, state_indices=None, output_state_indices=None) -> (out, final_state)`

## 设计思路

- **校验**：`q` 为 3-D（ragged，必须配 `cu_seqlens`）或 4-D（padded，不可传 `cu_seqlens`）；`k` 与 `q` 同 shape，`v` 同 rank、前导维一致、head dim 相同且 `HV % H == 0`、`head_dim <= 256`；`a / b` shape 为 `q.shape[:-2] + (HV,)`；`a_log / dt_bias` 为 `(HV,)`；所有输入同设备且 contiguous；状态 shape / dtype / 设备校验；state pool 仅允许 decode（`q.shape[1] == 1`）且必须原地更新（不可同时传 `output_state`）；inactive 索引由 kernel 内按 `0 <= idx < num_slots` 判断，不做 host 同步。
- **CUDA kernel**（单 kernel，prefill / decode / ragged / state pool 统一）：
  - 一个 block 处理 `(batch * HV)` 个 head 中一个 head 的 8 个 value 行（8 个 warp，每 warp 负责一个 `v_idx`）；
  - 每个 warp 把状态行 `S[v_idx, :]`（`D <= 256`，每 lane 最多 8 个 float）常驻寄存器，沿序列顺序遍历 token：`q / k` 行由 warp 合并加载到寄存器，`sum(x^2)` 用 `__shfl_xor_sync` warp 归约完成 L2 归一化；`S @ k` / `S @ q` 同样在寄存器中计算并 warp 归约；状态只在序列开始读一次、结束时写一次（decode 即整张状态读写各一次）；
  - `ITERS ∈ {1, 2, 4, 8}` 按 `D <= 32 / 64 / 128 / 256` 模板分派，减少小 head_dim 的寄存器占用；
  - 支持 `cu_seqlens`（int32/int64，ragged 时把 token 区间裁剪到 `[0, num_tokens]`）、`state_indices` / `output_state_indices`（int32/int64，inactive 时 lane 0 清零输出并跳过状态读写）、`output_state` 与 `initial_state` 别名（原地更新）；
  - 使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步，兼容 CUDA Graph。
  - **prefill 预计算路径**：当 `!state_indices` 且（padded `seq_len > 1` 或 ragged）且 `num_tokens >= 64` 时，先由两个轻量 kernel 一次性预计算：
    - `GdnGatePrecomputeKernel`：按 `(t, hv)` 计算 `alpha = exp(-exp(a_log) * softplus(a + dt_bias))`、`beta = sigmoid(b)`（fp32，共 `num_tokens * HV` 个元素，保持原 `expf`/`log1pf` 公式）；
    - `GdnQkNormKernel`：按 `(t, hk)` 一个 warp 做 fp32 q/k L2 归一化（lane-strided 布局与主 kernel 一致，归约顺序相同），写出 fp32 `qn / kn`；
    - `GdnRecurrentPrecomputedKernel`：主循环不再做 softplus/exp 与 L2 归一化，只流式读取 `qn / kn` 与 `alpha / beta` 做 delta-rule rank-1 更新；`head_dim == 128` 时每 lane 负责 4 个连续 key 列，`qn / kn` 读取与状态读写均为 `float4`（`kVec4`）。
    - 预计算把原先每个 value-row warp 每 token 重复计算的 softplus/exp 与 L2 归一化从主循环中移除，长序列 prefill 提速约 2.2x。
  - **chunked prefill 路径（opt-in，`TINYOPS_GDN_CHUNKED_PREFILL=1`）**：precompute 条件满足且 `head_dim <= 128` 时，可通过环境变量启用 `LaunchGdnChunked`：先发 `GdnQkNormKernel`（4 warps/block）完成 q/k L2 归一化，再由 `GdnChunkedPrefillKernel` 按 `(batch, hv, v_tile)` 一个 block（256 threads，`VT = 32` value 行）处理整条序列：
    - chunk 大小 `C = 32`；动态 shared 采用 padding stride（`Dp = D+1`、`Cp = C+1`、`VTp = VT+1`）消除 bank conflict，存放当前 chunk 的 `K/Q/W`（`C*Dp`）、`L/G` 与 `E/GE`（`C*Cp`）、`Uhat`（`C*VTp`）、`B`（`VT*Cp`）以及本 tile 的状态 `S`（`VT*Dp`）和 `gcum/gamma/beta/decay`（`4*C`）；`D=128` 时约 83.5 KB，超过 48 KB 时设置 `cudaFuncAttributeMaxDynamicSharedMemorySize`；
    - 状态 tile 常驻 shared，按 chunk 顺序执行：加载 K/Q → 计算 `gcum_i = sum_{l<=i} g_l`、`gamma_i = exp(gcum_i)`、`beta_i = sigmoid(b_i)`、`decay_j = exp(gcum_last - gcum_j)` → 构造 strict-lower `L[i,j] = beta_i * (k_i·k_j)` 与 `E[i,j] = exp(gcum_i - gcum_j)` → 每线程独立求解下三角方程 `(I + L) W = beta * K` 与 `(I + L) Uhat = beta * V`（后者 RHS 为 `beta_i * v_i`，不乘 gamma；同一 d/vt 跨行无同步依赖）→ 计算 causal `G[i,j] = q_i·k_j` 并将 `E` 覆盖为 `G*E` → 计算 `B[vt,j] = S[vt,:]·W[j,:]` → 输出 `o_i = scale * (gamma_i*(S q_i - sum_{j<=i} G[i,j] B[vt,j]) + sum_{j<=i} (G*E)[i,j] Uhat_j)` → 更新状态 `S_new[vt,k] = gamma_last*S[vt,k] + sum_j (decay_j*Uhat[j,vt] - gamma_last*B[vt,j]) * K[j,k]`；
    - 指数只出现 `exp(gcum_i - gcum_j)`（`i >= j`，非正指数）保证数值稳定；`B` / 输出 / 状态更新循环做 4-way ILP 展开；支持 padded / ragged、`initial_state` / `output_state`；
    - 注意：当前 chunked 路径为 fp32 SIMT 实现，每个 `(batch, hv)` 的 chunk 递推仍有串行依赖且共享内存占用较大（`D=128` 时仅 1 block/SM），实测慢于默认的 `GdnRecurrentPrecomputedKernel`（`seq=1024` 约 2.8 ms vs 0.78 ms），因此默认保持预计算递推路径，chunked 路径仅作为 opt-in 实验实现，后续需接入 Tensor Core matmul 才能体现分块优势。
  - 说明：decode（`seq_len == 1`）仍走单 kernel 融合递推路径（避免额外 launch 开销）。
- **CPU 路径**：按 `(batch, hv, t, v_idx)` 标量递推，fp32 计算，状态在局部缓冲中更新后写回。

## 测试

[tests/test_attention_gdn.py](../../tests/test_attention_gdn.py) 覆盖（共 107 个用例）：

- `2 device × 3 dtype × 5 组 padded 配置`（含 GQA `H=2, HV=4`、`S=1/33/65`、`D=4/8/16/32`、初始状态 + 独立 `output_state`），与 fp32 递推参考实现对比输出与最终状态，并校验 `initial_state` 未被修改
- `2 device × 3 dtype × 3 组 ragged 配置`（含空序列 `[1, 0, 4]`、跨 chunk 长度 `[64, 3, 17]`）
- decode：原地更新状态、state pool（含 `-1` inactive 槽位、`output_state_indices` 重映射、未触及槽位不变、默认输出索引）
- 仅 `output_state`（零初始状态）、无状态（`final_state is None`）、`use_qk_l2norm=False`、默认 `scale` 与自定义 `l2norm_eps`、int64 `cu_seqlens` / state indices
- 空输入：padded `seq=0` 状态拷贝、ragged 0 token（输出状态清零）、batch=0
- 因果性：扰动未来 token 不影响历史输出
- 非法输入校验（维度、head 数、`head_dim > 256`、dtype、设备、contiguous、`a / b / a_log / dt_bias` shape、`cu_seqlens`、状态 shape / dtype / 行数、state pool 约束）
- `torch.ops.tinyops.attention_gdn` 命名空间直调
- CUDA Graph capture / 多次 replay（padded prefill、decode state pool）、非默认 CUDA stream
- chunked prefill opt-in（`TINYOPS_GDN_CHUNKED_PREFILL=1`，`head_dim ∈ {32, 64, 128}`）与默认预计算递推路径、fp32 参考实现输出/状态一致

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，理论带宽 912 GB/s）
- dtype：`float32` / `float16` / `bfloat16`
- 形状：Qwen3.5 风格 `num_heads = num_value_heads = 16`，`head_dim = 128`
  - prefill：`batch = 1`，`seq ∈ {16, 64, 256, 1024}`，对比向量化 chunked PyTorch 参考实现（chunk=64，matmul + `solve_triangular`）
  - decode：`seq = 1` + state pool，`batch ∈ {1, 8, 32, 64}`，对比单步 eager PyTorch 递推
- 指标：每 token 每 head 约 `7 * D^2` FLOPs（decay + `S@k` + 状态更新 + `S@q`）；访存包含输入、输出与 fp32 状态读写
- 计算屋顶：kernel 为 fp32 SIMT 递推更新（无 Tensor Core），三种 dtype 均按 FP32 FMA 峰值 34.71 TFLOPS 计

![GDN prefill benchmark](../../benchmark/attention_gdn/benchmark.png)

![GDN prefill TFLOPS](../../benchmark/attention_gdn/benchmark_tflops.png)

![GDN decode benchmark](../../benchmark/attention_gdn/benchmark_decode.png)

![GDN decode TFLOPS](../../benchmark/attention_gdn/benchmark_decode_tflops.png)

完整数据见 [benchmark_results.md](../../benchmark/attention_gdn/benchmark_results.md) 与 [benchmark_results_decode.md](../../benchmark/attention_gdn/benchmark_results_decode.md)。关键尺寸：

prefill（`seq = 1,024`）：

| dtype | tinyops (ms) | tinyops TFLOPS (% roof) | torch (ms) | speedup |
|---|---:|---:|---:|---:|
| float32 | 0.7825 | 2.40 (6.9%) | 11.3818 | 14.54x |
| float16 | 0.6449 | 2.91 (8.4%) | 10.7725 | 16.70x |
| bfloat16 | 0.6447 | 2.91 (8.4%) | 9.9374 | 15.41x |

decode（`batch = 32`）：

| dtype | tinyops (ms) | tinyops GB/s | tinyops TFLOPS (% roof) | torch (ms) | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 0.0910 | 749.1 | 0.65 (1.9%) | 0.4722 | 5.19x |
| float16 | 0.0890 | 760.0 | 0.66 (1.9%) | 0.5269 | 5.92x |
| bfloat16 | 0.0890 | 760.2 | 0.66 (1.9%) | 0.5016 | 5.64x |

结论：decode 为状态读写带宽受限，达到 ~760 GB/s（理论峰值 912 GB/s 的 ~83%），算力仅 0.66 TFLOPS（屋顶的 1.9%），比 eager PyTorch 快 4.3–35.1x；prefill 经预计算 gates 与归一化 q/k 后（`seq = 1,024` 从 1.59 / 1.40 / 1.41 ms 降至 0.78 / 0.65 / 0.65 ms，约 2.0–2.2x），比 chunked PyTorch 组合实现快 11.7–14.6x；长序列仍受 token 间顺序递推依赖与 warp 归约延迟限制（2.4–2.9 TFLOPS，FP32 屋顶的 7–8%），后续可用 chunked prefill kernel（Tensor Core GEMM 分块）进一步提升算力利用率。

### 复现

```bash
python benchmark/attention_gdn/benchmark.py
```
