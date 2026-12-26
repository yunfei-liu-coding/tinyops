# tinyops

一个小型算子库：手写 C++/CUDA kernel，通过 PyTorch 自定义算子接口（`TORCH_LIBRARY`）注册并暴露为 `tinyops.<op>` / `torch.ops.tinyops.<op>`。

## 算子列表

### 已实现算子

| 算子 | 签名 | 公式 | 支持 dtype | 支持设备 | CUDA Graph | 文档 |
|---|---|---|---|---|---|---|
| `silu` | `silu(x) -> y` | `y = x / (1 + exp(-x))` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/silu](docs/silu/README.md) |
| `gelu` | `gelu(x) -> y` | `y = 0.5 * x * (1 + erf(x / sqrt(2)))` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/gelu](docs/gelu/README.md) |
| `gelu_tanh` | `gelu_tanh(x) -> y` | `y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/gelu_tanh](docs/gelu_tanh/README.md) |
| `gated_activation` | `gated_activation(x, activation="silu") -> y` | `gate, up = chunk(x, 2, -1); y = act(gate) * up`，`act ∈ {silu, gelu, gelu_tanh}` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/gated_activation](docs/gated_activation/README.md) |
| `silu_and_mul` | `silu_and_mul(gate, up) -> y` | `y = silu(gate) * up`（分离输入 SwiGLU） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/silu_and_mul](docs/silu_and_mul/README.md) |
| `sigmoid_gate_mul` | `sigmoid_gate_mul(x, gate) -> y` | `y = x * sigmoid(gate)`（full attention 输出门控） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/sigmoid_gate_mul](docs/sigmoid_gate_mul/README.md) |
| `gated_residual` | `gated_residual(residual, out, gate) -> y` | `y = residual + out * gate`（等价 `torch.addcmul`，支持广播） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/gated_residual](docs/gated_residual/README.md) |
| `rmsnorm` | `rmsnorm(x, weight, eps=1e-5) -> y` | `y = x * rsqrt(mean(x^2, dim=-1) + eps) * weight` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/rmsnorm](docs/rmsnorm/README.md) |
| `gemma_rmsnorm` | `gemma_rmsnorm(x, weight, eps=1e-6) -> y` | `y = x * rsqrt(mean(x^2, dim=-1) + eps) * (1 + weight)` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/gemma_rmsnorm](docs/gemma_rmsnorm/README.md) |
| `rmsnorm_silu_mul` | `rmsnorm_silu_mul(x, gate, weight, eps=1e-6) -> y` | `y = rmsnorm(x, weight, eps) * silu(gate)`（GatedRMSNorm） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/rmsnorm_silu_mul](docs/rmsnorm_silu_mul/README.md) |
| `l2_norm` | `l2_norm(x, eps=1e-6) -> y` | `y = x * rsqrt(sum(x^2, dim=-1) + eps)`（per-head L2 归一化） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/l2_norm](docs/l2_norm/README.md) |
| `causal_conv` | `causal_conv(x, weight, split_sizes, activation="silu", *, cu_seqlens=None) -> (q, k, v)` | `out[b,t,c] = act(sum_l weight[c,0,K-1-l] * x[b,t-l,c])`（depthwise 因果 Conv1d + 3 路切分；支持 padded `(B,S,C)` 与 ragged `(T,C)` + `cu_seqlens`） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/causal_conv](docs/causal_conv/README.md) |
| `causal_conv_decode` | `causal_conv_decode(x, conv_state, weight, split_sizes, activation="silu", *, state_indices=None) -> (q, k, v)` | 单 token 增量因果卷积：`y = act(W @ [state, x])`，原地左移更新 `conv_state (num_slots, C, K-1)`，支持 state pool / CUDA Graph | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/causal_conv_decode](docs/causal_conv_decode/README.md) |
| `attention_gdn` | `attention_gdn(q, k, v, a, b, a_log, dt_bias, *, scale=None, use_qk_l2norm=True, l2norm_eps=1e-6, initial_state=None, output_state=None, cu_seqlens=None, state_indices=None, output_state_indices=None) -> (out, state)` | Gated DeltaNet 核心：`g = -exp(a_log)*softplus(a+dt_bias); S = exp(g)*S + sigmoid(b)*(v - S@k)@k^T; o = scale*(S@q)`（支持 padded/ragged、state pool） | float32 / float16 / bfloat16（状态 fp32） | CPU / CUDA | ✅ | [docs/attention_gdn](docs/attention_gdn/README.md) |
| `layernorm` | `layernorm(x, weight, bias, eps=1e-5) -> y` | `y = (x - mean(x)) * rsqrt(var(x) + eps) * weight + bias` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/layernorm](docs/layernorm/README.md) |
| `adarmsnorm` | `adarmsnorm(x, modulation, eps=1e-6) -> (out, gate)` | `scale, shift, gate = chunk(modulation, 3, -1); out = x * rsqrt(mean(x^2)+eps) * (1+scale) + shift; gate = gate` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/adarmsnorm](docs/adarmsnorm/README.md) |
| `apply_rope` | `apply_rope(q, k, cos, sin) -> (q_out, k_out)` | `out = x * cos + rotate_half(x) * sin`（NeoX rotate-half，支持 `rotary_dim <= head_dim` partial rotary） | float32 / float16 / bfloat16（cos/sin 可为独立浮点 dtype） | CPU / CUDA | ✅ | [docs/apply_rope](docs/apply_rope/README.md) |
| `embedding` | `embedding(weight, indices) -> y` | `y[..., :] = weight[indices[..., :], :]`（indices 为 int32 / int64） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/embedding](docs/embedding/README.md) |
| `linear` | `linear(x, weight, bias=None) -> y` | `y = x @ weight^T + bias`（CUTLASS GEMM：f16/bf16 Tensor Core + fp32 累加，f32 SIMT） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/linear](docs/linear/README.md) |
| `quantize_per_token` | `quantize_per_token(x) -> (q, scale)` | 对称 per-token int8 量化：`scale = max(|x|)/127`，`q = clamp(round_half_to_even(x/scale), -127, 127)`（全零行 `scale=0, q=0`） | 输入 float32 / float16 / bfloat16，输出 int8 + float32 | CPU / CUDA | ✅ | [docs/quantize](docs/quantize/README.md) |
| `quantize_per_channel` | `quantize_per_channel(w) -> (q, scale)` | 对称 per-channel（每输出行）int8 权重量化：`w (N, K) -> q int8 (N, K) + scale fp32 (N,)` | 输入 float32 / float16 / bfloat16，输出 int8 + float32 | CPU / CUDA | ✅ | [docs/quantize](docs/quantize/README.md) |
| `dequantize` | `dequantize(q, scale, out_dtype=None) -> y` | `y = q * scale`（fp32 计算后单次舍入）；scale 支持 per-row `q.shape[:-1]` 或标量 per-tensor | 输入 int8 + float32，输出 float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/quantize](docs/quantize/README.md) |
| `silu_and_mul_quant` | `silu_and_mul_quant(gate, up) -> (q, scale)` | 融合 SwiGLU + per-token int8 量化：`q, scale = quantize_per_token(silu_and_mul(gate, up))`（单次 kernel，不物化浮点中间张量） | 输入 float32 / float16 / bfloat16，输出 int8 + float32 | CPU / CUDA | ✅ | [docs/quantize](docs/quantize/README.md) |
| `linear_w8a8` | `linear_w8a8(x_q, x_scale, w_q, w_scale, bias=None, out_dtype=None) -> y` | W8A8 int8 GEMM：`y = fp32(x_q @ w_q^T) * (x_scale[m] * w_scale[n]) + bias`（int32 精确累加，CUTLASS int8 Tensor Core + 融合反量化/bias） | 输入 int8 + float32 scale，输出 float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/linear_w8a8](docs/linear_w8a8/README.md) |
| `pack_int4` | `pack_int4(x) -> packed` | AWQ int4 打包：每 8 个连续值（低 4 位）按 AWQ nibble 顺序 `[0,4,1,5,2,6,3,7]` 打包进一个 int32 | 输入 int8 / uint8，输出 int32 | CPU / CUDA | ✅ | [docs/awq](docs/awq/README.md) |
| `unpack_int4` | `unpack_int4(packed) -> x` | AWQ int4 解包：int32 `(..., P)` → int8 `(..., P*8)`，值域 `[0, 15]` | 输入 int32，输出 int8 | CPU / CUDA | ✅ | [docs/awq](docs/awq/README.md) |
| `quantize_awq_weight` | `quantize_awq_weight(w, group_size=128, symmetric=False) -> (qweight, scales, qzeros)` | 权重 `(N, K)` 量化为 AWQ int4：非对称 `scale = (max-min)/15, zp = clamp(rint(-min/scale), 0, 15)`（对称 `scale = max(|min|,|max|)/7, zp = 8`），`q = clamp(rint(w/scale)+zp, 0, 15)` | 输入 float32 / float16 / bfloat16，输出 int32 + 同 dtype scales + int32 | CPU / CUDA | ✅ | [docs/awq](docs/awq/README.md) |
| `awq_dequantize` | `awq_dequantize(qweight, scales, qzeros) -> w` | AWQ int4 反量化：`W[k, n] = (q[k, n] - zp[k/G, n]) * scale[k/G, n]` | 输出 dtype 同 scales（float32 / float16 / bfloat16） | CPU / CUDA | ✅ | [docs/awq](docs/awq/README.md) |
| `quantize_per_token_group_int8` | `quantize_per_token_group_int8(x, group_size=128) -> (q, scale)` | 对称 per-token per-group int8 量化（W4A8 激活）：`scale[m, g] = max_k |x[m, k]| / 127`，`q = clamp(round_half_to_even(x/scale), -127, 127)` | 输入 2-D float32 / float16 / bfloat16，输出 int8 + float32 | CPU / CUDA | ✅ | [docs/awq](docs/awq/README.md) |
| `linear_w4a16` | `linear_w4a16(x, qweight, scales, qzeros, bias=None, out_dtype=None) -> y` | AWQ W4A16 GEMM：权重在 kernel 内反量化（先舍入到 x dtype）后走 `mma.m16n8k16` Tensor Core（fp32 累加）+ bias；decode 走 3 缓冲流水线 + split-K | 输入 float16 / bfloat16（float32 走朴素参考路径），输出 float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/linear_w4a16](docs/linear_w4a16/README.md) |
| `linear_w4a8` | `linear_w4a8(x_q, x_scale, qweight, w_scales, w_qzeros, bias=None, out_dtype=None) -> y` | AWQ W4A8 GEMM：int4 权重解包为 int8 `q - zp` 走 `mma.m16n8k32` int8 Tensor Core（组内 int32 精确累加），每组结束转 fp32 乘 `w_scale * x_scale`（per-token 或 per-group）+ bias；支持 split-K | 输入 int8 + float32 scale（`w_scales` 必须 float32），输出 float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/linear_w4a8](docs/linear_w4a8/README.md) |
| `attention_prefill` | `attention_prefill(q, k, v, is_causal=True, sm_scale=None, cu_seqlens_q=None, cu_seqlens_k=None) -> out` | GQA causal / non-causal attention prefill（padded / ragged，`head_dim ∈ {32,64,72,128,256}`，online softmax，fp32 累加） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/attention_prefill](docs/attention_prefill/README.md) |
| `attention_decode` | `attention_decode(q, k_cache, v_cache, block_table, seq_lens, sm_scale=None) -> out` | paged KV cache GQA decode attention（`(num_blocks, Hk, block_size, D)` + `block_table` / `seq_lens`，FlashDecoding split-K，fp32 累加） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/attention_decode](docs/attention_decode/README.md) |
| `patch_embed` | `patch_embed(x, weight, bias=None) -> y` | 视觉 patch embedding：无重叠 Conv3d/Conv2d（kernel = stride）→ patch 展平 + GEMM + bias；支持 2-D 图像 im2col | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/patch_embed](docs/patch_embed/README.md) |
| `bilinear_pos_embed` | `bilinear_pos_embed(pos_weight, indices, weights) -> y` | `y[n] = sum_{c=0..3} weights[c,n] * pos_weight[indices[c,n]]`（双线性位置编码 gather） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/bilinear_pos_embed](docs/bilinear_pos_embed/README.md) |
| `masked_scatter` | `masked_scatter(input, mask, source) -> y` | 按行掩码把 `source` 连续行注入 `input`（等价逐行 `masked_scatter`，视觉 token 注入） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/masked_scatter](docs/masked_scatter/README.md) |
| `deepstack_add` | `deepstack_add(hidden_states, mask, visual_embeds, inplace=False) -> y` | `hidden_states[mask] += visual_embeds`（DeepStack 特征注入视觉 token 位置） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/deepstack_add](docs/deepstack_add/README.md) |
| `mrope_cos_sin` | `mrope_cos_sin(position_ids, inv_freq, mrope_section, attention_scaling=1.0) -> (cos, sin)` | 3-D interleaved M-RoPE cos/sin（stride-3 交织 t/h/w，半重复布局，fp32 输出） | 输入位置 int32/int64，输出 float32 | CPU / CUDA | ✅ | [docs/mrope_cos_sin](docs/mrope_cos_sin/README.md) |
| `vision_rope_cos_sin` | `vision_rope_cos_sin(position_ids, inv_freq, attention_scaling=1.0) -> (cos, sin)` | 视觉塔轴向 2-D RoPE cos/sin（`(row, col)` 双轴频率拼接 + rotate-half 半重复，`head_dim = 4 * len(inv_freq)`，fp32 输出） | 输入位置 int32/int64，输出 float32 | CPU / CUDA | ✅ | [docs/vision_rope_cos_sin](docs/vision_rope_cos_sin/README.md) |
| `pack_rows` | `pack_rows(x, mask) -> (packed, index, cu_seqlens)` | 变长行打包：按 `(B, S)` bool mask 把 `(B, S, ...)` 的有效行按行主序压缩为 `(N_kept, ...)`，返回 int64 扁平行号 `index` 与 int32 `cu_seqlens`（每 batch 行有效数前缀和） | 任意 dtype（按字节拷贝） | CPU / CUDA | ✅ | [docs/pack_rows](docs/pack_rows/README.md) |
| `unpad` | `unpad(packed, index, padded_shape) -> padded` | `pack_rows` 的逆操作：把 packed 行 scatter 回全零 padded 张量（形状 `padded_shape + packed.shape[1:]`），未选中行保持 0 | 任意 dtype（按字节拷贝） | CPU / CUDA | ✅ | [docs/pack_rows](docs/pack_rows/README.md) |
| `cu_seqlens_from_grid` | `cu_seqlens_from_grid(grid_thw) -> cu_seqlens` | 视觉 patch 网格 `(num_images, 3)` 的 `(t, h, w)` → 每帧 `cu_seqlens`（int32，长度 `sum(t)+1`，供视觉 block-diagonal attention） | 输入网格 int32/int64，输出 int32 | CPU / CUDA | ✅ | [docs/cu_seqlens_from_grid](docs/cu_seqlens_from_grid/README.md) |
| `masked_embedding_lookup` | `masked_embedding_lookup(weight, indices, mask, source) -> y` | 融合 embedding 查表 + 视觉 token 注入：`out[r] = source[k] if mask[r] else weight[indices[r]]`（等价 `masked_scatter(embedding(...), mask, source)`，单趟完成） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/masked_embedding_lookup](docs/masked_embedding_lookup/README.md) |
| `sinusoidal_time_embed` | `sinusoidal_time_embed(time, dimension, *, min_period=4e-3, max_period=4.0) -> emb` | pi0.5 flow-matching 时间嵌入：`[sin(ω_k t), cos(ω_k t)]`，`ω_k = 2π / (min_period * (max_period/min_period)^(k/(dim/2-1)))` | float32 / float16 / bfloat16（fp32 计算后 cast） | CPU / CUDA | ✅ | [docs/sinusoidal_time_embed](docs/sinusoidal_time_embed/README.md) |
| `flow_update` | `flow_update(x, v, dt) -> y` | `y = x + dt * v`（pi0.5 flow-matching Euler 步，fp32 计算后单次舍入） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/flow_update](docs/flow_update/README.md) |

说明：

- 所有算子均支持非默认 CUDA stream 与 CUDA Graph capture/replay；所有 Python 封装均接受关键字参数 `stream=`（`torch.cuda.Stream | None`，默认 `None` 使用当前流），内部通过切换当前 stream 让 C++ kernel 在指定流上入队，不改变调用方的当前 stream。
- 共享 kernel 辅助头文件：`csrc/include/tinyops/activation.h`（`SiluFloat` / `GeluFloat` / `GeluTanhFloat` 与门控激活枚举）、`csrc/include/tinyops/row_norm.h`（128-bit `RowVecTraits` 与 block 归约 `BlockReduceSum`）、`csrc/include/tinyops/convert.h`（float / fp16 / bf16 转换与 ATen scalar → CUDA 类型映射）。
- `silu` / `gelu` / `gelu_tanh`：elementwise 算子，fp32 用 `float4`、fp16/bf16 用 `uint4`（8 元素）128-bit 向量化，尾部元素在 kernel 内标量处理；`gelu_tanh` 对应 `F.gelu(..., approximate="tanh")`。
- `gated_activation`：输入最后一维为 `2N`，按 `[gate, up]` 拆分；`act(gate)` 先舍入回输入 dtype 再与 `up` 相乘；一个 block 处理一行，block 大小随 `N` 自适应（32/64/128/256）。
- `silu_and_mul`：分离输入版 SwiGLU（Qwen3 / Qwen3.5 的 `gate_proj` / `up_proj` 输出），`gate` / `up` 需同 shape、同 dtype、同设备；elementwise 128-bit 向量化，舍入边界与 `gated_activation` 一致。
- `sigmoid_gate_mul`：Sigmoid 输出门控（Qwen3.5 full attention），`y = x * sigmoid(gate)`，`x` / `gate` 需同 shape、同 dtype、同设备；elementwise 128-bit 向量化，fp32 计算后一次性舍入回输入 dtype。
- `gated_residual`：门控残差 `y = residual + out * gate`（等价 `torch.addcmul`，pi0.5 / Qwen3.5 残差门控），支持广播（如 `gate=(B, 1, H)` 对 `(B, S, H)`）；同 shape 走 128-bit 向量化直接路径，`gate` 仅前导维广播时走向量化行广播快速路径，其余广播走向量化的通用 strided 路径（均不物化广播输入）。
- `rmsnorm` / `gemma_rmsnorm` / `layernorm`：对最后一维归一化，`x` 为 contiguous 张量 `(..., hidden)`，`weight`（`layernorm` 还有 `bias`）为 contiguous 1-D 张量 `(hidden,)`，与 `x` 同 dtype、同设备；归约与仿射在 fp32 下进行；一个 block 处理一行，block 大小随 `hidden` 自适应；`gemma_rmsnorm` 的缩放为 `(1 + weight)`；`layernorm` 采用 mean → var → affine 三趟算法。
- `rmsnorm_silu_mul`：GatedRMSNorm（Qwen3.5 GDN 输出），`x` / `gate` 同 shape、`weight` 为 `(hidden,)`；两趟算法（sum_sq → `x * inv_rms * weight * silu(gate)`），fp32 计算后一次性舍入回输入 dtype。
- `l2_norm`：对最后一维做 L2 归一化（Qwen3.5 GDN per-head q/k），两趟算法（`sum(x^2)` → `x * rsqrt(sum + eps)`），fp32 计算后一次性舍入回输入 dtype。
- `causal_conv`：token-major depthwise 因果 Conv1d + 激活 + 3 路切分（Qwen3.5 GDN 前置 conv），权重 `(C, 1, K)`，`split_sizes` 为 3 个非负宽度（和为 `C`），输出 3 个 contiguous 张量；左 padding `K-1` 实现因果性，激活支持 `silu` / `gelu` / `gelu_tanh`。padded 模式 `x (B, S, C) -> (B, S, s_i)`；ragged 模式传 `cu_seqlens (B+1,)`（int32/int64），`x (T, C) -> (T, s_i)`，每个序列段在边界处重置卷积历史（CUDA 端按行二分查找所属段，无 host 同步，兼容 CUDA Graph）。
- `causal_conv_decode`：单 token 增量解码（配合 `causal_conv` 的 padded/ragged prefill 使用），`x (B, C)` 或 `(B, 1, C)`，`conv_state (num_slots, C, K-1)` 同 dtype 原地更新（按时间顺序保存最近 `K-1` 个输入，最旧在前），每步计算 `act(sum_j weight[c,0,j] * state[s,c,j] + weight[c,0,K-1] * x[b,c])` 并左移写入新输入；`state_indices (B,)` 将 batch 行映射到 state pool 槽位（设备端读取，CUDA Graph 兼容）；从零状态逐 token 解码与整段 `causal_conv` 输出一致。
- `masked_embedding_lookup`：融合 embedding 查表与视觉 token 注入，`weight (vocab, hidden)`、`indices`（int32/int64 任意 shape）、`mask`（同 shape bool）、`source (num_selected, hidden)`，输出 `indices.shape + (hidden,)`；按行优先顺序，`mask` 为 True 的行依次取 `source` 的连续行，其余行取 `weight[indices]`；CUDA 两阶段（单 block 前缀和算源行号 + 每行一个 block，对齐时 `uint4` 128-bit 拷贝）；等价于 `masked_scatter(embedding(weight, indices), mask, source)` 但省去中间张量的写回与读取；CUDA 上不检查 `source` 行数与索引越界（避免 host 同步），CPU 路径检查报错。
- `sinusoidal_time_embed`：pi0.5 flow-matching 时间嵌入，`time (B,)` → `(B, dimension)`（`dimension` 为正偶数），`fraction[k] = k/(dim/2-1)`（`dim/2 == 1` 时为 0）、`period[k] = min_period * (max_period/min_period)^fraction[k]`、`scaling[k] = 2π/period[k]`，输出前半 `sin(scaling[k] * time)`、后半 `cos(scaling[k] * time)`，fp32 计算后 cast 回 `time.dtype`；配合 `linear` + `silu` 即构成 pi0.5 的 time MLP。
- `flow_update`：pi0.5 flow-matching Euler 更新 `y = x + dt * v`，`x` / `v` 同 shape/dtype/device（任意 shape，含 0-d 标量），`dt` 为标量 float（可正可负），fp32 计算后一次性舍入回输入 dtype；CUDA 上对齐时走 128-bit 向量化 grid-stride kernel（尾部标量处理）。
- `attention_gdn`：Qwen3.5 GDN 核心（gated delta rule），状态 `(B, HV, D, D)` fp32（value 维在前、key 维在后），支持 GVA（`HV % H == 0`）、padded `(B, S, H, D)` / ragged `(T, H, D)` + `cu_seqlens`、decode state pool（`state_indices` / `output_state_indices`，负索引为 inactive 输出 0）；融合 fp32 q/k L2 norm、`g = -exp(a_log) * softplus(a + dt_bias)`、`beta = sigmoid(b)` 与 `scale = 1/sqrt(D)`；省略 `output_state` 时原地更新 `initial_state`，两者都省略则 `final_state = None`；decode 与短 prefill 走寄存器常驻状态的融合 recurrent kernel，长 prefill（`num_tokens >= 64`）先由两个轻量 kernel 预计算 `alpha / beta` 与归一化 fp32 q/k，主循环只做 delta-rule rank-1 更新（`D = 128` 走 `float4` 路径，长序列提速约 2.2x）；chunked Tensor Core prefill 为后续优化。
- `adarmsnorm`：`modulation` 为 contiguous `(..., 3 * hidden)`，最后一维依次为 `[scale | shift | gate]`；调制行按连续分组广播到 `x` 的行（`rows / mod_rows`），`gate` 输出 shape 为 `modulation.shape[:-1] + (hidden,)`。
- `apply_rope`：`q` / `k` 为 contiguous `(..., Hq/Hk, D)`（`D` 为偶数，允许 GQA 不同 head 数），`cos` / `sin` 为 contiguous `q.shape[:-2] + (R,)` 且两半重复；`R == D` 为全量旋转，`R < D` 为 partial rotary（仅旋转前 `R` 通道、尾部原样透传，如 Qwen3.5 `rotary_dim=64 / head_dim=256`）；旋转在 fp32 下计算，支持 fp32 cos/sin 配 bf16 q/k 及 3-D M-RoPE 预计算 cos/sin。
- `embedding`：`weight` 为 contiguous `(vocab, hidden)`，`indices` 为 contiguous int32/int64 任意 shape，输出 `indices.shape + (hidden,)`；按行原始字节拷贝（CUDA 用 `uint4` 128-bit 向量拷贝），要求索引在 `[0, vocab)` 内（不做逐元素越界检查以保证 CUDA Graph 兼容）。
- `linear`：`x` 为 contiguous `(..., K)`，`weight` 为 contiguous `(N, K)`，`bias` 可选 `(N,)`，输出 `x.shape[:-1] + (N,)`；CUDA 路径按 `M = prod(x.shape[:-1])` 与 dtype 分派：极小 M（f16/bf16 `M <= 4`、f32 `M <= 8`）用专用向量化 GEMV kernel；小 M（f16/bf16 `M <= 64`、f32 `M <= 128`）用 CUTLASS `GemmSplitKParallel` 沿 K 切分提升占用率；f16/bf16 中/大 M 用 CUTLASS Tensor Core（`M <= 128` 用 `32x128x32`，更大默认 `128x128x32`，fp32 累加，128-bit 对齐要求 `K % 8 == 0`、`N % 8 == 0` 且指针 16B 对齐），fp32 大 M 默认用 SIMT `128x128x8`；当 `M > 128` 且 128×128 tile 的 CTA 数不足（`large_blocks * 2 < sm_count`，如 patch_embed 小 batch）时回退到更小的 `32x128x32` / `64x64x8` tile 以填满 GPU；bias 通过输出预填充 + epilogue/reduction `beta=1` 在 fp32 下相加（仅一次输出舍入）；奇数/非对齐 shape 或缺少 CUTLASS 时回退到 fp32 累加的 naive kernel。
- `attention_decode`：paged KV cache decode attention（FlashDecoding 风格），`q (B, Hq, D)`，`k_cache / v_cache (num_blocks, Hk, block_size, D)`，`block_table (B, max_blocks)` 与 `seq_lens (B,)` 支持 int32/int64，GQA `kv_head = hq // (Hq / Hk)`，`head_dim ∈ {32, 64, 128, 256}`；CUDA 每个 CTA 4 warps 各自流式处理 split 内 token 做在线 softmax（fp32 寄存器），warp 0 合并后归一化；split 数由静态缓存容量与 `B*Hq` 启发式选取（目标 ~4×SM 个 CTA，上限 32），token 范围由设备端 `seq_lens` 计算，`num_splits > 1` 时写 fp32 partial 并由 reduce kernel 合并，全程无 host 同步、兼容 CUDA Graph；`seq_len == 0` 输出 0。
- `patch_embed`：无重叠卷积（kernel = stride）等价为 patch 展平 + `linear`；支持展平 patches（`(N, K)` / `(N, C, kT, kH, kW)`，权重 2-D 或 5-D → `(N, out)`）与 2-D 图像（`(B, C, H, W)` + 权重 `(out, C, kh, kw)`，`H % kh == 0`、`W % kw == 0` → `(B, (H/kh)*(W/kw), out)`，CUDA 上先 `Im2Col2DKernel` 再 GEMM）；`K == 0` 时输出 bias 广播或 0。
- `bilinear_pos_embed`：`pos_weight (num_pos, hidden)` + `indices (4, N)`（int32/int64）+ `weights (4, N)` 浮点 → `(N, hidden)`；fp32 加权累加、单次舍入；每 block 处理一行（block 大小随 hidden 自适应），`weights` 非 fp32 时内部转 fp32；索引不做逐元素越界检查。
- `masked_scatter` / `deepstack_add`：按行掩码注入视觉 token / DeepStack 特征；`mask` 为 bool，支持逐行形状 `(...,)` 或行内常量全量形状 `(..., H)`（取每行首元素）；`source` / `visual_embeds` 为 `(num_selected, H)`；CUDA 两阶段（单 block 前缀和算源行号 + 每行一个 block 拷贝/加法，`masked_scatter` 对齐时用 `uint4` 128-bit 拷贝）；`deepstack_add` 默认 out-of-place（一次写出），`inplace=True` 原地更新并返回输入；CUDA 上不检查 source 行数是否足够（避免 host 同步），CPU 路径检查报错。
- `mrope_cos_sin`：`position_ids (3, B, S)` 或 `(B, S)`（int32/int64）、`inv_freq (rotary_dim/2,)`、`mrope_section (t, h, w)`（和为 `rotary_dim/2`）；temporal 填满槽位，height/width 按 stride 3 覆盖对应槽位，输出 `(cos, sin)` 各 `(B, S, rotary_dim)` fp32（半重复布局），可直接配 `apply_rope`（支持 partial rotary）；`attention_scaling` 同时乘入 cos/sin。
- `vision_rope_cos_sin`：Qwen3-VL 视觉塔轴向 2-D RoPE；`position_ids (N, 2)`（int32/int64，第 0 列 row、第 1 列 col）、`inv_freq (head_dim/4,)`（两轴共享），`freqs = cat([row_pos * inv_freq, col_pos * inv_freq])` 后 rotate-half 半重复到 `head_dim = 4 * len(inv_freq)`（`head_dim=72` 时 `inv_freq` 长 18），输出 `(cos, sin)` 各 `(N, head_dim)` fp32，可直接配 `apply_rope`；`attention_scaling` 同时乘入 cos/sin。
- `pack_rows` / `unpad`：变长打包与还原（对齐 phyai `pack_rows`）；`x (B, S, ...)` 任意 dtype 按行原始字节拷贝（CUDA 行 16 字节对齐时 `uint4` 128-bit 向量拷贝），`mask (B, S)` bool；输出 `packed (N_kept, ...)`、`index (N_kept,)` int64 扁平行号 `b*S+s`、`cu_seqlens (B+1,)` int32（可直接喂 `attention_prefill` ragged）；`unpad(packed, index, padded_shape)` 输出全零 padded 张量并 scatter 有效行；`N_kept` 依赖 mask 数据，`pack_rows` CUDA 需一次 host 同步（同 `nonzero`，不兼容 CUDA Graph），`unpad` 形状固定、兼容 CUDA Graph；CUDA `unpad` 不检查 index 越界，CPU 检查。
- `cu_seqlens_from_grid`：`grid_thw (num_images, 3)`（int32/int64，每行 `(t, h, w)`）→ int32 `(sum(t)+1,)` 每帧边界（`[0, h0*w0, ...]`，同 phyai `get_vision_cu_seqlens`）；输出长度依赖数据，CUDA 输入一次 host 同步（控制路径 helper）。
- `quantize_per_token` / `quantize_per_channel` / `dequantize` / `silu_and_mul_quant`（W8A8 int8）：对称 per-row 量化（`scale = max_abs / 127`，`q = clamp(round_half_to_even(x / scale), -127, 127)`，全零行 `scale = 0, q = 0`）；CUDA 每 block 256 线程处理一行、两趟算法（`BlockReduceMax` → 量化），对齐时 128-bit 向量化读取并打包 `uint32` / `uint2` 写回 int8；`silu_and_mul_quant` 保持 `silu_and_mul` 的舍入边界并避免物化浮点中间张量；`dequantize` 支持 per-row（`q.shape[:-1]`）与标量 per-tensor scale，`out_dtype` 默认 float32、可选 float16/bfloat16。`quantize_per_channel` 要求 2-D `(N, K)` 权重。
- `linear_w8a8`：W8A8 int8 线性层，`x_q (..., K)` int8 + `x_scale (...,)` fp32（per-token）+ `w_q (N, K)` int8 + `w_scale (N,)` fp32（per-channel）+ 可选 `bias (N,)`（fp32/fp16/bf16），int32 精确累加后 fp32 下乘 `x_scale[m] * w_scale[n]` 并加 bias，单次舍入到 `out_dtype`（默认 float32，可选 float16/bfloat16）；CUDA 在 `K % 16 == 0`、`N % 16 == 0` 且 16B 对齐时用 CUTLASS int8 Tensor Core（`mma.sync.m16n8k32`，`128x128x64` Large / `64x128x64` Small tile，`LinearCombinationClamp<int32_t>` 输出 int32 中间结果），随后 `DequantBiasKernel` 向量化融合反量化 + bias；奇数/非对齐 shape 回退到朴素 int32 累加 kernel（单 kernel 融合）；`K == 0` 输出 bias 广播或 0。
- `pack_int4` / `unpack_int4` / `quantize_awq_weight` / `awq_dequantize` / `quantize_per_token_group_int8`（AWQ 格式层）：AWQ 打包顺序为每 8 个连续输出通道打包进一个 int32、输出列 `c` 位于 nibble `(c & 1) * 4 + (c >> 1)`（移位顺序 `[0,4,1,5,2,6,3,7]`）；`quantize_awq_weight` 非对称 `scale = max(max-min, 1e-5)/15, zp = clamp(rint(-min/scale), 0, 15)` / 对称 `scale = max(|min|,|max|, 1e-8)/7, zp = 8`，scale 先舍入到 `w.dtype` 再算 `zp` 与 `q`；`awq_dequantize` 输出 `(K, N)` dtype 同 scales；`quantize_per_token_group_int8` 为 W4A8 激活量化（per-token per-group 对称 int8，`scale = max_abs / 127`，全零组 `scale=0, q=0`）。公共头 `csrc/include/tinyops/awq.h` 提供 AWQ nibble 辅助、`MmaF16` / `MmaInt8` / `LdMatrixX4` / `LdMatrixX2` 与 epilogue 辅助。
- `linear_w4a16`：AWQ W4A16 线性层，`x (..., K)` fp16/bf16（fp32 走朴素参考 kernel）+ AWQ `qweight (K, N/8)` / `scales (K/G, N)`（dtype 同 x）/ `qzeros (K/G, N/8)` + 可选 `bias (N,)`；CUDA 手写 Tensor Core kernel（`BN=64, BK=32`，4 warps，`BM=16` decode / `BM=64` prefill），每 k-tile 把 int4 权重反量化（先舍入到 x dtype）直写 padded shared memory（行步长 20 字，`ldmatrix` 无 bank conflict）后走 `mma.sync.m16n8k16`（fp32 累加），bias 在 epilogue 加、单次舍入到 `out_dtype`；decode 路径用 3 缓冲 smem + 2 tile 寄存器预取流水线，网格较小时 split-K（≤8 路，fp32 partial + reduce kernel）；`G % 32 != 0` 或奇数 K 走通用路径。
- `linear_w4a8`：AWQ W4A8 线性层，`x_q (..., K)` int8 + `x_scale` fp32（per-token `(...,)` 或 per-token per-group `(..., K/G)`）+ AWQ `qweight (K, N/8)` / `w_scales (K/G, N)`（必须 fp32）/ `w_qzeros (K/G, N/8)` + 可选 `bias (N,)`；CUDA 手写 int8 Tensor Core kernel（`BN=64, BK=32`，`BM=16`/`BM=64`），每 k-tile 把 AWQ int4 解包为 int8 `q - zp` 直写 padded smem（行步长 12 字）后走 `mma.sync.m16n8k32`（组内 int32 精确累加），每组结束 flush 到 fp32：`facc += fp32(iacc) * (w_scale[g,n] * x_scale[m,g or token])`，bias 一次舍入到 `out_dtype`；`G % 32 == 0` 走 Tensor Core 路径（支持按整组 split-K），否则走朴素标量 kernel。

更多算子规划（pi0.5 实现优先级、`hpc-ops` / `phyai` 参考算子清单）见 [docs/roadmap.md](docs/roadmap.md)。

## 使用示例

```python
import torch
import tinyops

# SiLU / GELU
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
y = tinyops.silu(x)
y = tinyops.gelu(x)
y = tinyops.gelu_tanh(x)

# 门控激活（GeGLU，pi0.5 的 gate_up_proj 输出布局 [gate, up]）
fused = torch.randn(1024, 16384, device="cuda", dtype=torch.bfloat16)
y = tinyops.gated_activation(fused, activation="gelu")   # -> (1024, 8192)

# 分离输入 SwiGLU（Qwen3 / Qwen3.5）
gate = torch.randn(1024, 8192, device="cuda", dtype=torch.bfloat16)
up = torch.randn(1024, 8192, device="cuda", dtype=torch.bfloat16)
y = tinyops.silu_and_mul(gate, up)

# RMSNorm / Gemma RMSNorm / LayerNorm
w = torch.ones(1024, device="cuda", dtype=torch.bfloat16)
y = tinyops.rmsnorm(x, w, eps=1e-5)
y = tinyops.gemma_rmsnorm(x, w, eps=1e-6)
b = torch.zeros(1024, device="cuda", dtype=torch.bfloat16)
y = tinyops.layernorm(x, w, b, eps=1e-5)

# GatedRMSNorm（Qwen3.5 GDN 输出）
gate = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
y = tinyops.rmsnorm_silu_mul(x, gate, w, eps=1e-6)

# per-head L2 归一化（Qwen3.5 GDN q/k）
y = tinyops.l2_norm(x, eps=1e-6)

# depthwise 因果 Conv1d + SiLU + 3 路切分（Qwen3.5 GDN 前置）
mixed = torch.randn(2, 128, 8192, device="cuda", dtype=torch.bfloat16)
conv_w = torch.randn(8192, 1, 4, device="cuda", dtype=torch.bfloat16)
q, k, v = tinyops.causal_conv(mixed, conv_w, [2048, 2048, 4096], activation="silu")

# Gated DeltaNet 核心（Qwen3.5 GDN）：padded prefill
q = q.reshape(2, 128, 16, 128)
k = k.reshape(2, 128, 16, 128)
v = v.reshape(2, 128, 16, 128)
a = torch.randn(2, 128, 16, device="cuda", dtype=torch.bfloat16)
b = torch.randn(2, 128, 16, device="cuda", dtype=torch.bfloat16)
a_log = torch.randn(16, device="cuda", dtype=torch.float32)
dt_bias = torch.randn(16, device="cuda", dtype=torch.bfloat16)
state = torch.zeros(2, 16, 128, 128, device="cuda", dtype=torch.float32)
out, state = tinyops.attention_gdn(
    q, k, v, a, b, a_log, dt_bias, initial_state=state, output_state=state
)
# decode（单 token，state pool 原地更新）
q1 = torch.randn(2, 1, 16, 128, device="cuda", dtype=torch.bfloat16)
k1 = torch.randn_like(q1)
v1 = torch.randn_like(q1)
a1 = torch.randn(2, 1, 16, device="cuda", dtype=torch.bfloat16)
b1 = torch.randn_like(a1)
state_indices = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
out1, _ = tinyops.attention_gdn(
    q1, k1, v1, a1, b1, a_log, dt_bias,
    initial_state=state, state_indices=state_indices,
)

# Sigmoid 输出门控（Qwen3.5 full attention）
y = tinyops.sigmoid_gate_mul(x, gate)

# 门控残差（等价 torch.addcmul，支持广播）
residual = torch.randn(1, 128, 1024, device="cuda", dtype=torch.bfloat16)
out = torch.randn(1, 128, 1024, device="cuda", dtype=torch.bfloat16)
gate = torch.randn(1, 1, 1024, device="cuda", dtype=torch.bfloat16)
y = tinyops.gated_residual(residual, out, gate)

# AdaRMSNorm（modulation 最后一维为 3 * hidden：[scale | shift | gate]）
modulation = torch.randn(1, 3 * 1024, device="cuda", dtype=torch.bfloat16)
out, gate = tinyops.adarmsnorm(x, modulation, eps=1e-6)  # gate: (1, 1024)

# RoPE（NeoX rotate-half，q/k 为 (..., heads, head_dim)，cos/sin 为 (..., head_dim)）
q = torch.randn(128, 8, 64, device="cuda", dtype=torch.bfloat16)
k = torch.randn(128, 2, 64, device="cuda", dtype=torch.bfloat16)
cos = torch.ones(128, 64, device="cuda", dtype=torch.float32)
sin = torch.zeros(128, 64, device="cuda", dtype=torch.float32)
q_out, k_out = tinyops.apply_rope(q, k, cos, sin)

# Embedding 查表（weight: (vocab, hidden)，indices: 任意 shape 的 int32/int64）
weight = torch.randn(151936, 4096, device="cuda", dtype=torch.bfloat16)
indices = torch.randint(0, 151936, (128,), device="cuda", dtype=torch.int64)
y = tinyops.embedding(weight, indices)  # -> (128, 4096)

# Linear（GEMM，CUTLASS 后端）：y = x @ weight.T + bias
x = torch.randn(128, 4096, device="cuda", dtype=torch.bfloat16)
weight = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
bias = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
y = tinyops.linear(x, weight, bias)  # -> (128, 4096)

# W8A8 int8 量化 + 融合 SwiGLU 量化 + int8 GEMM
x_q, x_scale = tinyops.quantize_per_token(x)          # x_q: int8 (128, 4096), x_scale: fp32 (128,)
w_q, w_scale = tinyops.quantize_per_channel(weight)   # w_q: int8 (4096, 4096), w_scale: fp32 (4096,)
y_q = tinyops.linear_w8a8(x_q, x_scale, w_q, w_scale, bias, out_dtype=torch.bfloat16)
x_deq = tinyops.dequantize(x_q, x_scale, out_dtype=torch.bfloat16)  # 反量化
gate = torch.randn(128, 4096, device="cuda", dtype=torch.bfloat16)
up = torch.randn(128, 4096, device="cuda", dtype=torch.bfloat16)
act_q, act_scale = tinyops.silu_and_mul_quant(gate, up)  # SwiGLU + per-token int8 量化

# AWQ int4 权重：量化 / 反量化 / W4A16 GEMM / W4A8 GEMM
qw, awq_scales, qzeros = tinyops.quantize_awq_weight(weight, group_size=128)  # int4 AWQ
w_deq = tinyops.awq_dequantize(qw, awq_scales, qzeros)                        # (4096, 4096) bf16
y_w4a16 = tinyops.linear_w4a16(x, qw, awq_scales, qzeros, bias, out_dtype=torch.bfloat16)
xq_g, xs_g = tinyops.quantize_per_token_group_int8(x, 128)  # int8 (128, 4096) + fp32 (128, 32)
y_w4a8 = tinyops.linear_w4a8(
    xq_g, xs_g, qw, awq_scales.float(), qzeros, bias, out_dtype=torch.bfloat16
)

# GQA attention prefill（padded / ragged，causal）
q = torch.randn(1, 8, 1024, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(1, 2, 1024, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn(1, 2, 1024, 128, device="cuda", dtype=torch.bfloat16)
out = tinyops.attention_prefill(q, k, v, is_causal=True)  # -> (1, 8, 1024, 128)

# Paged KV cache decode attention（GQA + split-K，兼容 CUDA Graph）
q1 = torch.randn(1, 8, 128, device="cuda", dtype=torch.bfloat16)
k_cache = torch.randn(64, 2, 16, 128, device="cuda", dtype=torch.bfloat16)  # (num_blocks, Hk, block_size, D)
v_cache = torch.randn(64, 2, 16, 128, device="cuda", dtype=torch.bfloat16)
block_table = torch.arange(32, device="cuda", dtype=torch.int32).reshape(1, 32)
seq_lens = torch.tensor([500], device="cuda", dtype=torch.int32)
out1 = tinyops.attention_decode(q1, k_cache, v_cache, block_table, seq_lens)  # -> (1, 8, 128)

# 视觉 patch embedding（展平 patches 或 2-D 图像）
patches = torch.randn(1024, 3 * 2 * 16 * 16, device="cuda", dtype=torch.bfloat16)
patch_w = torch.randn(1152, 3, 2, 16, 16, device="cuda", dtype=torch.bfloat16)
patch_b = torch.randn(1152, device="cuda", dtype=torch.bfloat16)
h = tinyops.patch_embed(patches, patch_w, patch_b)  # -> (1024, 1152)

# 双线性位置编码 gather
pos_weight = torch.randn(256, 1152, device="cuda", dtype=torch.bfloat16)
indices = torch.randint(0, 256, (4, 1024), device="cuda")
weights = torch.rand(4, 1024, device="cuda")
pos = tinyops.bilinear_pos_embed(pos_weight, indices, weights)  # -> (1024, 1152)

# 视觉 token 注入 / DeepStack 特征注入
text = torch.randn(1, 512, 2048, device="cuda", dtype=torch.bfloat16)
mask = torch.zeros(1, 512, dtype=torch.bool, device="cuda")
mask[0, 10:266] = True
visual = torch.randn(256, 2048, device="cuda", dtype=torch.bfloat16)
text = tinyops.masked_scatter(text, mask, visual)
text = tinyops.deepstack_add(text, mask, visual, inplace=True)

# 3-D interleaved M-RoPE cos/sin（Qwen3-VL / Qwen3.5）
pos_ids = torch.randint(0, 4096, (3, 1, 512), device="cuda")  # (t, h, w) position ids
inv_freq = 1.0 / (10000 ** (torch.arange(0, 128, 2, device="cuda", dtype=torch.float32) / 128))
cos, sin = tinyops.mrope_cos_sin(pos_ids, inv_freq, [24, 20, 20])  # -> (1, 512, 128) fp32

# Qwen3-VL 视觉塔轴向 2-D RoPE（head_dim=72，每个 patch 的 (row, col) 位置）
v_pos = torch.stack(
    [torch.randint(0, 32, (1024,), device="cuda"), torch.randint(0, 32, (1024,), device="cuda")],
    dim=-1,
)
v_inv = 1.0 / (10000 ** (torch.arange(0, 36, 2, device="cuda", dtype=torch.float32) / 36))
v_cos, v_sin = tinyops.vision_rope_cos_sin(v_pos, v_inv)  # -> (1024, 72) fp32

# Qwen3-VL 视觉塔每帧 cu_seqlens + 文本侧 ragged 打包 / 还原
grid_thw = torch.tensor([[1, 2, 2], [2, 2, 3]], device="cuda", dtype=torch.int32)
cu_vision = tinyops.cu_seqlens_from_grid(grid_thw)  # -> [0, 4, 10, 16] int32
x_pad = torch.randn(2, 8, 4096, device="cuda", dtype=torch.bfloat16)
valid = torch.tensor(
    [[False, True, True, True, False, True, True, True], [True, False, True, True, True, True, False, False]],
    device="cuda",
)
packed, row_index, cu_text = tinyops.pack_rows(x_pad, valid)  # packed (11, 4096), cu_text int32 (3,)
restored = tinyops.unpad(packed, row_index, (2, 8))  # invalid 行补 0

# P1 补充：ragged / decode causal_conv、融合 embedding 注入、pi0.5 时间嵌入与 flow update
conv_w = torch.randn(8192, 1, 4, device="cuda", dtype=torch.bfloat16)
cu = torch.tensor([0, 300, 512], device="cuda", dtype=torch.int32)
x_ragged = torch.randn(512, 8192, device="cuda", dtype=torch.bfloat16)
q_r, k_r, v_r = tinyops.causal_conv(x_ragged, conv_w, (2048, 2048, 4096), cu_seqlens=cu)  # (512, C)
state = torch.zeros(8, 8192, 3, device="cuda", dtype=torch.bfloat16)  # (num_slots, C, K-1)
slots = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
x_step = torch.randn(2, 8192, device="cuda", dtype=torch.bfloat16)
q_d, k_d, v_d = tinyops.causal_conv_decode(
    x_step, state, conv_w, (2048, 2048, 4096), state_indices=slots
)
ids = torch.randint(0, 151936, (1, 512), device="cuda")
embed_w = torch.randn(151936, 2048, device="cuda", dtype=torch.bfloat16)
text = tinyops.masked_embedding_lookup(embed_w, ids, mask, visual)  # 单趟查表 + 视觉注入
t = torch.rand(1, device="cuda", dtype=torch.bfloat16)
t_emb = tinyops.sinusoidal_time_embed(t, 1024)  # pi0.5 time MLP 输入 -> (1, 1024)
x_next = tinyops.flow_update(text, torch.randn_like(text), dt=0.1)  # Euler 步 y = x + dt * v

# 显式指定 CUDA stream（所有 Python 封装均支持关键字参数 stream=，默认 None 使用当前流）
side_stream = torch.cuda.Stream(device="cuda")
h = tinyops.linear(x, weight, bias, stream=side_stream)
out1 = tinyops.attention_decode(q1, k_cache, v_cache, block_table, seq_lens, stream=side_stream)

# 也可以直接走 PyTorch 算子命名空间
y = torch.ops.tinyops.silu(x)
```

首次调用会自动编译扩展模块（增量构建，产物在 `build/` 目录），之后直接加载。

## 编译与运行

无需 `pip install -e .`：在仓库根目录运行 Python 即可导入 `tinyops`，首次调用算子（或运行测试）时会自动用 `torch.utils.cpp_extension.load` + ninja 编译扩展，产物放在 `build/`，后续为增量构建。修改 C++/CUDA 源码后会自动重编；切换编译器或 CUDA 版本后若报错，删除 `build/` 重新编译即可。如需在任意工作目录导入，可执行 `pip install -e . --no-build-isolation --no-deps`（可编辑安装，扩展仍构建在仓库 `build/`）。

通用要求：

- PyTorch（**CUDA 版**，用于编译 CUDA kernel）
- CUDA Toolkit（`nvcc` 版本需与 PyTorch 的 CUDA 版本匹配）
- `ninja`（`pip install ninja`）
- 支持 C++17 及以上的编译器（Windows 用 MSVC，Ubuntu 用 `g++`）
- 可选：`pytest`（跑测试）、`matplotlib`（跑 docs 里的 benchmark 脚本）
- 可选：CUTLASS（`linear` / `linear_w8a8` 的 CUDA GEMM 后端需要 `3rdparty/cutlass/include`，缺失时自动回退到 naive kernel）

### Windows

1. 安装 **Visual Studio 2022**，勾选「使用 C++ 的桌面开发」工作负载（MSVC v143 + Windows SDK）。
   - 若机器上同时装了更新版本（如 VS 2026），`_ext.py` 会通过 `vswhere` 自动选择 CUDA 兼容的 VS 2022 的 `VsDevCmd.bat`，无需手动切换。
2. 安装与 PyTorch CUDA 版本匹配的 **CUDA Toolkit**（确保 `nvcc` 在 `PATH` 中，或设置 `CUDA_HOME` / `CUDA_PATH` 指向 CUDA 安装目录）。
3. 安装 Python 依赖（PowerShell）：

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu132  # 按本机 CUDA 选择版本
pip install ninja pytest
```

4. 编译并测试：

```powershell
python -c "import tinyops"          # 触发首次编译
python -m pytest -q                 # 运行全部测试
```

可选：手动指定目标架构（PowerShell）：

```powershell
$env:TORCH_CUDA_ARCH_LIST = "8.0;8.6;12.0"
python -m pytest -q
```

### Ubuntu

1. 安装与 PyTorch CUDA 版本匹配的 **CUDA Toolkit** 与 `g++`（版本需被对应 `nvcc` 支持，如 CUDA 11.8 配 g++ 11、CUDA 12.x/13.x 配 g++ 11~13），并确保 `nvcc` 可用：

```bash
export CUDA_HOME=/usr/local/cuda-12.8        # 按实际路径修改
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
```

2. 安装 Python 依赖：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128  # 按本机 CUDA 选择版本
pip install ninja pytest
```

3. 编译并测试：

```bash
python -c "import tinyops"          # 触发首次编译
python -m pytest -q                 # 运行全部测试
```

可选：手动指定目标架构：

```bash
TORCH_CUDA_ARCH_LIST="8.0;8.6;12.0" python -m pytest -q
```

### CUDA 目标架构

- 默认编译 `8.0`（A100）、`8.6`（RTX 30xx / A10）、`12.0`（RTX 50xx / Blackwell），构建时自动过滤本机 torch/nvcc 不支持的架构（例如 CUDA 11.8 会跳过 `12.0`），并为最新的架构附加 `+PTX` 以保持前向兼容。
- 设置 `TORCH_CUDA_ARCH_LIST` 可覆盖默认值（分号或空格分隔，支持 `8.6+PTX` 写法）。

> 已在 Windows（Python 3.12 / torch 2.15+cu132 / CUDA 13.0 / VS 2022）与 Ubuntu 22.04（Python 3.9 / torch 2.1+cu118 / CUDA 11.8 / g++ 11.4）验证构建与测试。

## 测试

```bash
python -m pytest -q
```

当前共 4179 个用例（silu 78 + rmsnorm 73 + gelu 78 + gelu_tanh 78 + gated_activation 133 + gated_residual 118 + silu_and_mul 79 + sigmoid_gate_mul 79 + layernorm 71 + gemma_rmsnorm 75 + rmsnorm_silu_mul 76 + l2_norm 70 + causal_conv 148 + causal_conv ragged/decode 266 + attention_gdn 104 + linear 169 + attention_prefill 453 + attention_decode 111 + adarmsnorm 67 + apply_rope 126 + embedding 132 + patch_embed 76 + bilinear_pos_embed 62 + masked_scatter 106 + deepstack_add 106 + mrope_cos_sin 58 + vision_rope_cos_sin 48 + pack_rows / unpad 62 + cu_seqlens_from_grid 21 + masked_embedding_lookup 91 + sinusoidal_time_embed 122 + flow_update 192 + quantize 146 + silu_and_mul_quant 62 + linear_w8a8 56 + awq 140 + linear_w4a16 121 + linear_w4a8 87 + stream 参数 39），覆盖：

- 3 种 dtype × CPU / CUDA × 多种 shape（含标量、非对齐/尾部路径、大尺寸）
- 极值/空张量/非法输入校验
- CUDA Graph capture/replay、非默认 stream、所有算子显式 `stream=` 参数（结果一致、当前流不被污染、非法类型报错、通过事件计时验证 kernel 确实入队到指定流）

## 目录结构

```
tinyops/
├── csrc/
│   ├── include/tinyops/   # 公共头文件（对齐判断/算子声明/激活函数/行归约向量 traits）
│   ├── ops/               # 各算子 C++/CUDA 实现（新增 *.cu 会自动参与构建）
│   └── tinyops.cpp        # TORCH_LIBRARY 算子注册
├── tinyops/
│   ├── _ext.py            # 编译加载扩展（ninja 增量构建、平台/架构适配）
│   └── ops/               # Python 封装
├── tests/                 # pytest 测试
├── benchmark/             # 性能测试脚本、结果表与图表（每算子一个子目录）
│   ├── _bench_common.py   # benchmark 共享工具（计时/峰值带宽与算力屋顶/带宽与 TFLOPS 绘图/结果表）
│   ├── silu/
│   ├── rmsnorm/
│   ├── gelu/
│   ├── gelu_tanh/
│   ├── gated_activation/
│   ├── gated_residual/
│   ├── silu_and_mul/
│   ├── sigmoid_gate_mul/
│   ├── layernorm/
│   ├── gemma_rmsnorm/
│   ├── rmsnorm_silu_mul/
│   ├── l2_norm/
│   ├── causal_conv/
│   ├── causal_conv_decode/
│   ├── attention_gdn/
│   ├── linear/
│   ├── linear_w8a8/
│   ├── linear_w4a16/
│   ├── linear_w4a8/
│   ├── quantize/
│   ├── attention_prefill/
│   ├── attention_decode/
│   ├── patch_embed/
│   ├── bilinear_pos_embed/
│   ├── masked_scatter/
│   ├── deepstack_add/
│   ├── mrope_cos_sin/
│   ├── masked_embedding_lookup/
│   ├── sinusoidal_time_embed/
│   ├── flow_update/
│   ├── vision_rope_cos_sin/
│   ├── pack_rows/
│   ├── unpad/
│   ├── cu_seqlens_from_grid/
│   ├── adarmsnorm/
│   ├── apply_rope/
│   └── embedding/
├── 3rdparty/
│   └── cutlass/           # 可选 CUTLASS 源码（linear 的 CUDA GEMM 后端）
└── docs/                  # 算子文档与规划
    ├── roadmap.md         # pi0.5 算子优先级与 hpc-ops / phyai 规划算子清单
    ├── silu/
    ├── rmsnorm/
    ├── gelu/
    ├── gelu_tanh/
    ├── gated_activation/
    ├── gated_residual/
    ├── silu_and_mul/
    ├── sigmoid_gate_mul/
    ├── layernorm/
    ├── gemma_rmsnorm/
    ├── rmsnorm_silu_mul/
    ├── l2_norm/
    ├── causal_conv/
    ├── causal_conv_decode/
    ├── attention_gdn/
    ├── linear/
    ├── linear_w8a8/
    ├── linear_w4a16/
    ├── linear_w4a8/
    ├── awq/
    ├── quantize/
    ├── attention_prefill/
    ├── attention_decode/
    ├── patch_embed/
    ├── bilinear_pos_embed/
    ├── masked_scatter/
    ├── deepstack_add/
    ├── mrope_cos_sin/
    ├── masked_embedding_lookup/
    ├── sinusoidal_time_embed/
    ├── flow_update/
    ├── vision_rope_cos_sin/
    ├── pack_rows/
    ├── cu_seqlens_from_grid/
    ├── adarmsnorm/
    ├── apply_rope/
    └── embedding/
```

## 新增算子

1. 在 `csrc/ops/` 下新增 `<op>.cu`，实现 kernel 与入口函数，并在 `csrc/include/tinyops/ops.h` 中声明；
2. 在 `csrc/tinyops.cpp` 中注册 schema 与 CPU/CUDA 实现；
3. 在 `tinyops/ops/<op>.py` 添加 Python 封装并在 `tinyops/ops/__init__.py`、`tinyops/__init__.py` 导出；
4. 在 `tests/` 添加测试，在 `docs/<op>/` 添加 README，在 `benchmark/<op>/` 添加 benchmark 脚本与结果。
