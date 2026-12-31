# 算子规划与 pi0.5 实现优先级

本文档汇总 pi0.5 的算子需求与实现优先级、Qwen3 / Qwen3.5 / Qwen3-VL / Qwen4-35B-A3B 的算子规划，以及参考仓库 `hpc-ops` / `phyai` / `flashinfer_org` / `sglang` 的算子规划清单。已实现算子的接口、公式与文档见 [README](../README.md#已实现算子)。

## pi0.5 算子需求与实现优先级

pi0.5（`lerobot/pi05_base`，bf16）由 PaliGemma（SigLIP 视觉编码器 + 18 层 Gemma LLM）+ action expert（18 层 Gemma，AdaRMSNorm）+ flow-matching 头组成。按其在模型中的位置与实现难度排序：

| 优先级 | 算子 | pi0.5 使用位置 | 状态 |
|---|---|---|---|
| P0 | `silu` | flow-matching 时间 MLP（`Linear → SiLU → Linear → SiLU`） | ✅ 已实现 |
| P0 | `gelu`（精确） | SigLIP MLP（`fc1 → GELU → fc2`）、PaliGemma/expert 门控 MLP 激活 | ✅ 已实现 |
| P0 | `gated_activation`（`gelu`） | PaliGemma LLM + action expert 的 `gate_up_proj` 输出（`[gate, up]`）→ `down_proj` 之间 | ✅ 已实现 |
| P0 | `layernorm`（weight+bias） | SigLIP 视觉编码器每层 `layer_norm1` / `layer_norm2` 与 `post_layernorm` | ✅ 已实现 |
| P0 | `gemma_rmsnorm`（`1+w`） | PaliGemma LLM 每层 `input_layernorm` / `post_attention_layernorm` 与最终 `norm` | ✅ 已实现 |
| P0 | `adarmsnorm` | action expert 18 层 ×2（attn / mlp 前）+ 最终 norm，调制来自 `dense(cond)` 或预计算表 | ✅ 已实现 |
| P0 | `apply_rope` | PaliGemma LLM 与 expert 共享 RoPE（预计算 cos/sin，cache 为 fp32） | ✅ 已实现 |
| P1 | Linear / GEMM | `qkv_proj`、`o_proj`、`gate_up_proj`、`down_proj`、`action_in_proj` / `action_out_proj`、`time_mlp`、`multi_modal_projector` | ✅ 已实现（`linear`） |
| P1 | `embedding` | PaliGemma `embed_tokens`（查表后乘 `sqrt(hidden)`） | ✅ 已实现（`embedding`） |
| P1 | gated residual（`addcmul`） | action expert 每层两次 `torch.addcmul(residual, out, gate)` | ✅ 已实现（`gated_residual`） |
| P1 | 时间嵌入 / flow update | sinusoidal 时间嵌入、`x_t + dt * v_t` | ✅ 已实现（`sinusoidal_time_embed` + `linear`/`silu`，`flow_update`） |
| P2 | Attention | PaliGemma prefix self-attn（paged KV cache/mask）+ expert joint attn | ⚠️ `attention_prefill` / `attention_decode` 已实现；prefix 变长/mask 组合待验证 |
| P2 | Conv2d patch embedding | SigLIP 14×14 stride 14 patch embed + position embedding | ✅ 已实现（`patch_embed` 2-D 图像路径） |

P0 的 8 个逐元素 / 行归约算子已全部落地（新增 6 个：`gelu`、`gated_activation`、`layernorm`、`gemma_rmsnorm`、`adarmsnorm`、`apply_rope`），覆盖了 pi0.5 除线性层、注意力、卷积与少量融合算子之外的全部归一化 / 激活 / RoPE 需求；P1 已全部实现（含 `sinusoidal_time_embed` / `flow_update`），P2（MoE 与融合算子）作为后续实现重点。

## Qwen3 / Qwen3.5 算子规划

参考实现位于 `D:/work2027/phyai/phyai/src/phyai/`：Qwen3 文本与 Qwen3-VL 见 `layers/backbones/qwen3_vl/`，Qwen3.5 见 `models/qwen3_5/`，公共层见 `layers/{layer_norm,conv,rotary_embedding,attention/}`。

### 模型结构与算子差异

| 模块 | Qwen3 文本（dense / MoE） | Qwen3-VL | Qwen3.5 |
|---|---|---|---|
| 归一化 | `RMSNorm`（weight 乘法） | 同 Qwen3 + 视觉 `LayerNorm` | `GemmaRMSNorm`（`1 + weight`）+ GDN 输出 `GatedRMSNorm` |
| QK-Norm | 每 head `RMSNorm`（`q_norm` / `k_norm`） | 同 Qwen3 | 每 head `GemmaRMSNorm` |
| RoPE | NeoX rotate-half，全 `head_dim` | 3-D interleaved M-RoPE（全 `head_dim`，`mrope_section`） | 3-D interleaved M-RoPE + `partial_rotary_factor=0.25`（`rotary_dim=64 / head_dim=256`） |
| Attention | causal GQA | 同 Qwen3 + 视觉 varlen block-diagonal attention | 混合层：3 层 GDN + 1 层 full attention（8 Q / 2 KV heads，`head_dim=256`），输出 `× sigmoid(gate)` 门控 |
| MLP | SwiGLU（`gate_proj` / `up_proj` 分离） | 同 Qwen3 | SwiGLU（同 Qwen3） |
| Linear Attention | — | — | GatedDeltaNet：`in_proj_qkv/z/a/b` + depthwise causal conv1d（kernel=4，SiLU，split q/k/v）+ q/k L2 norm + decay/beta + chunk/recurrent delta rule + `GatedRMSNorm` + `out_proj` |
| 视觉塔 | — | ViT：Conv3d patch embed（2×16×16）、bilinear pos embed、LayerNorm、tanh GELU、2D RoPE、varlen attention、merger（LayerNorm + Linear + GELU + Linear）、DeepStack 多层特征注入 | 原生 ViT：Conv3d patch embed（2×16×16）、bilinear pos embed、LayerNorm、tanh GELU、2D RoPE、varlen attention、merger（LayerNorm + Linear + GELU + Linear） |
| Embedding / LM head | `embedding` + `lm_head` | + `masked_scatter` 视觉 token 注入 | + `masked_scatter` 视觉 token 注入，`tie_word_embeddings=True` |
| MoE（部分模型） | router softmax/top-k + grouped GEMM / fused MoE | — | MoE 变体（A3B/A10B/A17B）复用 Qwen3 MoE 算子 |

### 与现有算子的复用关系

| 需求 | tinyops 对应 | 状态 |
|---|---|---|
| RMSNorm / GemmaRMSNorm / LayerNorm | `rmsnorm` / `gemma_rmsnorm` / `layernorm` | ✅ 已实现（Qwen3.5 QK-Norm 为 per-head，reshape 后按行调用即可） |
| GELU（精确）/ tanh GELU | `gelu` / `gelu_tanh` | ✅ 已实现（`gelu_tanh` 对齐 `F.gelu(approximate="tanh")`） |
| SwiGLU | `gated_activation(x, "silu")`（fused `[gate, up]`）/ `silu_and_mul(gate, up)`（分离输入） | ✅ 已实现（Qwen3 / Qwen3.5 用 `silu_and_mul`） |
| RoPE（全 `head_dim`、预计算 cos/sin） | `apply_rope` | ✅ Qwen3 文本 / Qwen3-VL 文本 / 视觉 2D RoPE 可直接复用 |
| RoPE（partial rotary） | `apply_rope` | ✅ 已实现：`cos/sin` 最后一维 `rotary_dim <= head_dim` 时仅旋转前 `rotary_dim` 通道，尾部透传；兼容 3-D M-RoPE 预计算 cos/sin |
| M-RoPE cos/sin 生成 | `mrope_cos_sin` | ✅ 已实现：3-D interleaved M-RoPE cos/sin（支持 2-D 位置退化为 1-D RoPE、partial rotary） |
| Embedding lookup / 视觉 token 注入 | `embedding` / `masked_scatter` / `masked_embedding_lookup` | ✅ 查表、按行掩码注入，以及融合查表 + 视觉注入（`masked_embedding_lookup`，单趟完成）均已实现 |
| LM head / 线性层 | `linear` | ✅ 已实现（`y = x @ W^T + b`，CUTLASS 后端：bf16/fp16 Tensor Core + fp32 累加、fp32 SIMT；支持 bias 与小 M decode / 大 M prefill；lm_head 直接复用） |
| Attention（causal GQA prefill/decode、视觉 varlen） | `attention_prefill` / `attention_decode` | ✅ prefill 已实现（padded/ragged，causal/non-causal，GQA，`head_dim ∈ {32,64,72,128,256}`；fp16/bf16 走 `mma.m16n8k16` Tensor Core 路径，fp32 走 SIMT）；decode 已实现（paged KV cache + GQA + split-K，兼容 CUDA Graph）；视觉 varlen 复用 prefill ragged 路径 |
| GatedRMSNorm | `rmsnorm_silu_mul` | ✅ 已实现：`rmsnorm(x, weight, eps) * silu(gate)`（fp32 归约/门控后 cast） |
| GDN q/k L2 normalize | `l2_norm` | ✅ 已实现（per-head 最后一维 L2 归一化，`eps=1e-6`，fp32 归约） |
| GDN 前置 causal conv | `causal_conv` / `causal_conv_decode` | ✅ 已实现（depthwise 因果 Conv1d，`kernel=4`，激活 + 3 路 split q/k/v；padded `(B,S,C)` + ragged `(T,C)` + `cu_seqlens`；decode 单 token 增量更新 `conv_state` 并支持 state pool / CUDA Graph；支持 `dilation > 1`，用于 Qwen4 PLE short conv） |
| Full attention 输出门控 | `sigmoid_gate_mul` | ✅ 已实现：`y = x * sigmoid(gate)`（fp32 计算后 cast） |
| Gated residual | `gated_residual` | ✅ 已实现：`residual + out * gate`（等价 `torch.addcmul`，支持广播） |
| GDN 核心 | `attention_gdn` | ✅ 已实现：融合 q/k L2 norm、gate/beta、scale 与 state pool/indices 的 recurrent kernel（prefill padded/ragged 与 decode 统一；预计算递推路径为默认；chunked prefill（C=32，v-tile 并行）已实现并通过 `TINYOPS_GDN_CHUNKED_PREFILL=1` opt-in 验证，SIMT 下慢于默认路径，Tensor Core 化留待后续） |
| Conv3d patch embed | `patch_embed` | ✅ 已实现：展平 patches（Conv3d 2×16×16）走 GEMM；2-D 图像（Conv2d 14×14 stride 14）走 im2col + GEMM |
| Bilinear pos embed | `bilinear_pos_embed` | ✅ 已实现：4 角索引 + 权重加权 gather（fp32 累加，单次舍入） |
| DeepStack 注入 | `deepstack_add` / `masked_scatter` | ✅ 已实现：按视觉 token 行掩码注入（scatter / add，支持 inplace） |
| MoE 路由与专家 GEMM | `topk_softmax` / `moe_fused_gate` / `moe_align_block_size` / `grouped_gemm` / `fused_experts` | ✅ 已实现：router 打分与 top-k、block 对齐、按 expert 分组 GEMM（float32 SIMT，float16/bfloat16 Tensor Core）、`fused_experts` 融合（gather + gate_up + silu_and_mul + down + 加权归约）及量化 expert GEMM（W8A8 / W4A8 / W4A16） |

### 实施优先级

**P0：语言模型主干可跑通（优先实现）**

1. ✅ `gelu_tanh`（已实现）——Qwen3 / Qwen3.5 视觉 MLP 与 merger。
2. ✅ `silu_and_mul(gate, up)`（已实现，分离输入 SwiGLU）——Qwen3 / Qwen3.5 SwiGLU。
3. ✅ `embedding`（已实现，vocab lookup，支持 int32/int64 索引）；`masked_embedding_lookup` 融合查表 + 视觉 token 注入已实现。
4. ✅ `apply_rope` 已扩展：支持 `rotary_dim < head_dim` 的 partial rotary（Qwen3.5，`rotary_dim = cos.size(-1)`），并兼容 3-D M-RoPE 预计算 cos/sin。
5. ✅ `rmsnorm_silu_mul`（已实现，GatedRMSNorm：`rmsnorm(x, weight, eps) * silu(gate)`）——Qwen3.5 GDN 输出。
6. ✅ `l2_norm`（已实现，per-head L2 normalize，`eps=1e-6`）——Qwen3.5 GDN q/k。
7. ✅ `causal_conv`（已实现，depthwise causal conv1d，`kernel=4`，激活 + split q/k/v，padded `(B,S,C)` + ragged `(T,C)` + `cu_seqlens`）与 `causal_conv_decode`（单 token 增量状态路径，state pool / CUDA Graph）——Qwen3.5 GDN 前置。
8. ✅ `sigmoid_gate_mul`（已实现，`y = x * sigmoid(gate)`）——Qwen3.5 full attention 输出门控。
9. ✅ `gated_residual`（已实现，`residual + out * gate`，支持广播，等价 `torch.addcmul`）——残差与门控融合。

**P1：矩阵乘、注意力与 GDN 核心（性能关键）**

10. ✅ GEMM / Linear（已实现 `linear`）：`y = x @ weight^T + bias`，覆盖 Qwen3 / Qwen3.5 所有投影（q/k/v/o、qkv、gate/up/down、GDN `in_proj_qkv/z/a/b`、`out_proj`、视觉 `qkv/proj/fc1/fc2`、merger linear、`lm_head`）。CUDA 按 M 与 dtype 分派：极小 M 用专用向量化 GEMV kernel，小 M 用 CUTLASS `GemmSplitKParallel` 沿 K 切分提升占用率，f16/bf16 中/大 M 用 Tensor Core（`32x128x32` / `128x128x32`），fp32 大 M 用 SIMT；bias 在 epilogue/reduction 中以 fp32 相加（单次输出舍入）；奇数/非对齐 shape 或缺少 CUTLASS 时回退 naive kernel。prefill 与 decode benchmark 已分离；后续可优化 fp32 中 M decode（向量化 split-K）与 fused epilogue。
11. Attention：
    - prefill：✅ 已实现 `attention_prefill`（padded `(B,Hq,Sq,D)` / ragged `(Tq,Hq,D)` + `cu_seqlens`，GQA，`is_causal` 右下角对齐，`head_dim ∈ {32,64,72,128,256}`，fp32/fp16/bf16，FlashAttention 风格 online-softmax，fp32 累加）。fp16/bf16 使用 `mma.sync.m16n8k16` Tensor Core 路径（P 寄存器直通 PV、O 寄存器 rescale、GQA 多 query head 共享 KV tile、8-warp CTA 自适应），达到 12–37 TFLOPS（torch SDPA 的 0.60–0.83x）；fp32 为 SIMT 路径（与 torch 持平/略优）。`ldmatrix`、`D = 256` 的 KV 共享等进一步优化留作后续。
    - decode：✅ 已实现 `attention_decode`（paged KV cache `(num_blocks, Hk, block_size, D)` + `block_table` / `seq_lens`，GQA，FlashDecoding 风格 split-K，fp32 累加，兼容 CUDA Graph；见 [docs/attention_decode](../attention_decode/README.md)）。
    - 视觉塔：varlen block-diagonal attention（`cu_seqlens` 分段，`causal=False`），可直接复用 `attention_prefill` 的 ragged 路径。
12. ✅ GDN 核心 `attention_gdn`（已实现）：
    - prefill：默认走预计算 recurrent kernel（padded `(B,S,H,D)` / ragged `(T,H,D)` + `cu_seqlens`）：`GdnGatePrecomputeKernel` + `GdnQkNormKernel` 一次性预计算 `alpha/beta/qn/kn`，`GdnRecurrentPrecomputedKernel` 将状态常驻寄存器、无全局中间缓冲，融合 `g = -exp(A_log) * softplus(a + dt_bias)`、`beta = sigmoid(b)`、`scale = 1/sqrt(head_dim)`，输出 `o` 与 final state。chunked prefill（C=32，按 `(batch, hv, v_tile)` 分块、shared 内求解 `(I+L)W=beta K` / `(I+L)Uhat=beta V`、预计算 `E/GE` 与 `decay`，支持 padded/ragged/初始与输出状态）已实现并通过 `TINYOPS_GDN_CHUNKED_PREFILL=1` opt-in；当前为 fp32 SIMT 实现，实测慢于默认预计算递推路径，后续需接入 Tensor Core matmul 才能体现分块优势。
    - decode：单 token recurrent 更新 `state(B, HV, D, D)`（fp32，value 维在前），支持 state pool / `state_indices` / `output_state_indices`、inactive 索引与 CUDA Graph。
13. ✅ 视觉相关：
    - `patch_embed`（Conv3d 2×16×16 展平 patches 走 GEMM；2-D 图像走 im2col + GEMM + bias）。
    - `bilinear_pos_embed`（四角索引 + 权重加权 gather）。
    - `deepstack_add` / `masked_scatter`（视觉 token 与 DeepStack 特征注入文本隐藏状态，支持 inplace）。
    - `mrope_cos_sin`（3-D interleaved M-RoPE cos/sin 生成，支持 2-D 位置与 partial rotary）。
14. ✅ P1 补充：
    - `causal_conv` 扩展 ragged `cu_seqlens` 路径（每段重置卷积历史，CUDA 端二分定位段、无 host 同步）与 `causal_conv_decode`（单 token 增量状态更新 + state pool，CUDA Graph 兼容），并支持 `dilation`（Qwen4 PLE short conv `kernel=4, dilation=3`）。
    - `masked_embedding_lookup`（融合 embedding 查表 + 视觉 token 注入，等价 `masked_scatter(embedding(...), mask, source)`，单趟完成）。
    - pi0.5 `sinusoidal_time_embed`（时间嵌入，配 `linear` + `silu` 构成 time MLP）与 `flow_update`（`y = x + dt * v`）。

**P2：MoE 变体与融合优化**

14. MoE：router softmax / top-k、`count_and_gather` token 重排、grouped GEMM / `fused_moe`（gate_up GEMM + `gated_activation` + down GEMM + 加权归约）。
15. 融合算子：`qk_rmsnorm_rope`（Q/K Norm + RoPE）、`fused_add_rmsnorm`、RoPE + KV cache 写入、attention epilogue 融合 sigmoid gate、`rmsnorm` + 量化等。
16. `lm_head` 大词表 logits GEMM + `fused_sampler`（若需要生成）。
17. FP8 低精度（可选，参考 `hpc-ops` 规划）。

### 最小可用算子集合（按模型）

- **Qwen3 文本（dense）**：`rmsnorm`、`apply_rope`、`gated_activation`（SwiGLU）、`embedding`、GEMM、Attention、`lm_head`。
- **Qwen3-VL 增量**：M-RoPE cos/sin、`patch_embed`、`bilinear_pos_embed`、`layernorm`、`gelu_tanh`、`vision_rope_cos_sin`（视觉 2D 轴向 RoPE cos/sin，配合 `apply_rope`）、varlen attention、merger、`masked_scatter`、`deepstack_add`、`pack_rows` / `unpad`、`cu_seqlens_from_grid`；完整算子清单与缺口见下文「Qwen3-VL 算子需求与规划」。
- **Qwen3.5 增量**：`gemma_rmsnorm`、partial M-RoPE（扩展 `apply_rope`）、`sigmoid_gate_mul`、`rmsnorm_silu_mul`、`l2_norm`、`causal_conv`、GDN 核心（`attention_gdn`，已实现 recurrent 版）、`gated_residual`、原生 ViT 相关算子。
- **MoE 变体增量**：`topk` router、token 重排、grouped GEMM / `fused_moe`。

## Qwen3-VL 算子需求与规划

参考实现：`D:/work2027/phyai/phyai/src/phyai/layers/backbones/qwen3_vl/{configuration.py,modeling.py}`。Qwen3-VL = 原生 ViT 视觉塔（depth 27、hidden 1152、16 heads、`head_dim=72`、Conv3d patch `2×16×16`、`spatial_merge_size=2`、`out_hidden_size=3584`、DeepStack 索引 `(8, 16, 24)`、`gelu_pytorch_tanh`）+ Qwen3 文本解码器（32 层、hidden 4096、32 heads、`head_dim=128`、GQA、3-D interleaved M-RoPE `mrope_section=(24,20,20)`、per-head QK-Norm、SwiGLU、RMSNorm）+ 多模态融合（视觉 token 注入 + DeepStack 注入）。

### 模块 → 算子映射

| 模块 | 算子需求 | tinyops 对应 | 状态 |
|---|---|---|---|
| 视觉 patch embedding | Conv3d `(2,16,16)` kernel=stride → patch 展平 + Linear + bias（视频 T 帧） | `patch_embed` | ✅ 已实现 |
| 视觉位置编码 | learned grid 四角双线性 gather + 加权求和 | `bilinear_pos_embed` | ✅ 已实现 |
| 视觉 2-D 轴向 RoPE | `(row, col)` 位置 ids → cos/sin（轴向 2-D）；rotate-half 旋转 q/k | `vision_rope_cos_sin` + `apply_rope` | ✅ 已实现 |
| 视觉 LayerNorm | `LayerNorm`（weight+bias，eps=1e-6） | `layernorm` | ✅ 已实现 |
| 视觉 block-diagonal attention | 每帧独立窗口 varlen attention（`cu_seqlens` 分段，non-causal，16 heads，`head_dim=72`） | `attention_prefill`（ragged non-causal，`head_dim=72` 已支持） | ✅ 已实现 |
| 视觉 MLP | `fc1 → gelu_tanh → fc2`（带 bias） | `linear` + `gelu_tanh` | ✅ 已实现 |
| Patch merger | LayerNorm → view(`merge²·C`) → `fc1 → gelu(精确) → fc2` | `layernorm` + `linear` + `gelu` | ✅ 已实现 |
| DeepStack merger | post-shuffle LayerNorm（`merge²·C`）→ Linear + GELU + Linear | `layernorm` + `linear` + `gelu` | ✅ 已实现 |
| DeepStack 注入 | 第 8/16/24 层视觉特征加到文本 hidden 的视觉 token 位置 | `deepstack_add` | ✅ 已实现 |
| 文本 embedding + 视觉 token 注入 | 词表查表 + image/video mask 的 `masked_scatter` | `embedding` + `masked_scatter`；融合版 `masked_embedding_lookup` | ✅ 已实现 |
| RMSNorm / QK-Norm | input / post-attn / final RMSNorm + per-head QK RMSNorm | `rmsnorm` | ✅ 已实现（per-head reshape 后按行调用） |
| 3-D M-RoPE | 3-D interleaved `(t,h,w)` cos/sin 生成 + partial/full 旋转 | `mrope_cos_sin` + `apply_rope` | ✅ 已实现 |
| 文本 causal GQA attention | padded/ragged prefill（`head_dim=128`）与 paged KV decode | `attention_prefill` / `attention_decode` | ✅ 已实现 |
| 文本 SwiGLU MLP | `gate_proj` / `up_proj` / `down_proj` + SwiGLU | `linear` + `silu_and_mul`（或 `gated_activation`） | ✅ 已实现 |
| 残差 / 输出 | residual add、LM head（`tie_word_embeddings=False`） | 逐元素 add、`linear` | ✅ 已实现 |
| 变长打包 / 位置工具 | `get_vision_cu_seqlens`（grid_thw → 每帧 `cu_seqlens`）、`get_vision_position_ids`、`get_rope_index`（3-D 位置 ids）、`pack_rows`（valid token 打包/还原） | `pack_rows` / `unpad` + `cu_seqlens_from_grid` | ✅ 已实现（`get_vision_position_ids` / `get_rope_index` 位置 ids 构造仍为 host/Python 逻辑） |
| 图像/视频前处理 | resize / normalize / temporal patch 拼接 / patchify | — | 不属于算子内核，保留在推理前端 |

### 实施优先级

**P0：跑通 Qwen3-VL 必需（已全部完成）**

1. ✅ `attention_prefill` 已支持视觉 `head_dim=72`（Qwen3-VL 视觉塔 `1152 / 16 = 72`；fp16/bf16 Tensor Core 路径将 D 零填充到 80 后按 16-k chunk 执行，fp32 SIMT 路径按 `ceil(D/32)=3` 边界保护读写）。
2. ✅ 新增视觉 2-D 轴向 RoPE cos/sin 生成 `vision_rope_cos_sin(position_ids, inv_freq, attention_scaling=1.0)`：`position_ids (N, 2)`（row, col）、`inv_freq (head_dim/4,)`，输出 `(N, head_dim)` fp32 半重复 cos/sin（`head_dim = 4 * len(inv_freq)`，Qwen3-VL 为 72），可直接送入 `apply_rope`。
3. ✅ 变长打包工具：`pack_rows(x, mask) -> (packed, index, cu_seqlens)` 与 `unpad(packed, index, padded_shape)`（任意 dtype 按字节拷贝，`uint4` 向量化）；`cu_seqlens_from_grid(grid_thw)` 由 `(t, h, w)` 网格生成每帧 `cu_seqlens`。`get_vision_position_ids` / `get_rope_index` 等位置 ids 构造保留在 host/Python 侧。

**P1：性能与融合（可选，参考 flashinfer / sglang）**

4. `fused_qk_norm_rope`（QK-Norm + RoPE）、`fused_add_rmsnorm`（残差 + RMSNorm）。
5. 视觉 attention 的**单 kernel 变长**实现（当前参考实现按帧 split 循环调用，多帧视频场景可合并为一次 ragged `attention_prefill` 调用；`head_dim=72` Tensor Core 路径已完成）。
6. 视觉 MLP / merger 的激活 epilogue 融合（`linear + gelu_tanh`、`linear + gelu`）与 `linear + silu_and_mul` epilogue 融合。
7. 视频多帧 `patch_embed` 批量化；`masked_embedding_lookup` 替代 `embedding + masked_scatter` 两步；`deepstack_add` inplace 路径已可用。

**P2：整块融合与量化**

8. 视觉塔整块融合、DeepStack 注入与 QK-Norm+RoPE 的全层融合；FP8/低精度视觉塔（参考 flashinfer/sglang 量化路径）。

## Qwen4-35B-A3B（Qwen4-Exp）算子规划

参考实现位于本地 sglang 仓库 `D:/work2027/sglang/python/sglang/`：模型 `srt/models/qwen4_exp.py`（配置 `srt/configs/qwen4_exp.py`，MTP `srt/models/qwen4_exp_mtp.py`），超连接 `srt/layers/hyperconnection.py`，QSA 稀疏注意力 `srt/layers/attention/qsa/`，专用 kernel `kernels/ops/{embeddings/qwen4_ngram.py, mamba/qwen4_short_conv.py, elementwise/qwen4_gate.py, elementwise/hc_combine*.py, gemm/hc_mix*.py, layernorm/{mhc*.py, grouped_gemma_rmsnorm.py}}`；部署配置见 `cli/_commands/Qwen--Qwen4-35B-A3B.json`（`--qsa-indexer-dtype fp8_e4m3`、NEXTN MTP、PLE offload）。

Qwen4-35B-A3B 的模型类型为 `qwen4_moe`（映射到 `Qwen4ExpForConditionalGeneration`），是在 Qwen3.5 混合架构（GDN 线性注意力层 + full attention 层）上的扩展：

- **MoE**：35B 总参数 / 3B 激活，`num_experts_per_tok=8`，`Qwen2MoeSparseMoeBlock`（共享专家 + `shared_expert_gate` sigmoid 门控）
- **mHC 超连接**：每层 attn / FFN 各一份 `GatedResidual`，`hc_count=4`、`hc_lowrank=320`（默认）、`hidden_size=2560`、`hc_per_branch_norm=True`；MTP 时流数 +1
- **PLE（Per-Layer Embedding）**：`ple_layer_ids` 指定层注入 n-gram 嵌入，`ngram_size=3`、`heads_per_ngram=8` → `16 heads`、`ngram_vocab_size_base≈20M`、`ple_conv_kernel_size=4`（dilation=3，state_len=9）
- **QSA（Qwen Sparse Attention）**：compressed indexer（MQA：1 KV head / 4 index heads / `head_dim=128`），`compress_ratio=4`（key 每 4 token 平均池化压缩），`budget=2048` → `block_topk=512`；打分 `sum_h relu(q·k)/sqrt(d)` → block top-k → 展开 token 索引 → 稀疏 GQA attention
- **Attention 细节**：`attn_output_gate=True`（sigmoid 输出门控）、per-head GemmaRMSNorm、partial M-RoPE（`partial_rotary_factor=0.25`、`mrope_interleaved=True`）、KV FP4（E2M1 + block16 scale）假量化 round-trip（`kv_fp4_quant`）
- **MTP**：NEXTN 草稿层（1 层 full attention，复用主模型算子，index top-k 可跨步复用）
- **视觉塔**：Qwen3-VL 系（`depth=27`、`hidden=1152`、`out_hidden_size=2048`）

### 与现有算子的复用关系

| 模块 | tinyops 对应 | 状态 |
|---|---|---|
| GDN 线性注意力层 | `causal_conv` / `causal_conv_decode`、`l2_norm`、`attention_gdn`、`rmsnorm_silu_mul`（对应 `RMSNormGated`） | ✅ 已实现（MTP verify 复用 `attention_gdn` padded `(B, W, H, D)` + initial/output state 路径，已由测试覆盖；short conv verify 为 `short_conv_verify`） |
| Full attention 基础 | `gemma_rmsnorm`、`mrope_cos_sin` + `apply_rope`（partial rotary + interleaved M-RoPE）、`sigmoid_gate_mul`（`attn_output_gate`）、`attention_prefill` / `attention_decode`、`paged_kv_write` | ✅ 已实现（dense 路径；QSA 稀疏路径见下） |
| 通用线性 / 嵌入 / 激活 | `linear`、`linear_w8a8` / `linear_w4a16` / `linear_w4a8`、`embedding`、`silu_and_mul`、`gelu_tanh`、`layernorm`、`add_gemma_rmsnorm`、`norm_quant` 融合系列 | ✅ 已实现 |
| 视觉塔 | `patch_embed`、`bilinear_pos_embed`、`vision_rope_cos_sin`、`deepstack_add`、`masked_scatter`、`masked_embedding_lookup`、`pack_rows` / `unpad`、`cu_seqlens_from_grid` | ✅ 基本覆盖 |
| MoE 全链路 | `topk_softmax`、`moe_fused_gate`、`router_gemv`、`shared_expert_gate`、`moe_align_block_size`、`moe_permute`、`moe_permute_quant`、`grouped_gemm`、`grouped_gemm_w8a8`、`grouped_gemm_w4a8`、`grouped_gemm_w4a16`、`moe_sum_reduce`、`moe_topk_sum`、`fused_experts` | ✅ 全部已实现：P0 基础链路 + 量化 expert GEMM（W8A8 / AWQ W4A8 / AWQ W4A16）+ MoE 可选项（`moe_fused_gate` / `router_gemv`、`moe_permute_quant` 融合重排量化、`fused_experts` 融合；各算子文档见 `docs/<op>/README.md`） |
| mHC 超连接 | `grouped_gemma_rmsnorm`、`hc_mix`、`hc_combine`、`hc_combine_norm`、`fused_hc_head` | ✅ 全部已实现（`hc_combine_apply_norm` 由 `hc_combine_norm` 覆盖；`gated_residual` 语义不同，未复用） |
| PLE | `qwen4_ngram_hash`、`ngram_embedding_gather`、`qwen4_gate_value` / `qwen4_gate_reduce`、`short_conv_state` / `short_conv_varlen` / `short_conv_verify` | ✅ 全部已实现（`qwen4_ngram_hash` 见 [docs/qwen4_ngram_hash](qwen4_ngram_hash/README.md)，`ngram_embedding_gather` 见 [docs/ngram_embedding_gather](ngram_embedding_gather/README.md)，`qwen4_gate_*` 见 [docs/qwen4_gate](qwen4_gate/README.md)，short conv 三算子见 [docs/short_conv](short_conv/README.md)；`ngram_embedding_gather` 支持 fp8_e4m3fn 表 → bf16 与 pinned host / mmap pageable offload 表；TP all-reduce 归约由通信层完成） |
| QSA 稀疏注意力 | `qsa_index_q_norm_rope_store` / `qsa_index_k_compress_store`、`qsa_mqa_logits` / `relative` / `decode`、`qsa_topk`、`expand_qsa_block_indices`、`gather_qsa_compressed_keys` / `pack_qsa_prefill_kv`、`sparse_gqa_prefill` / `sparse_gqa_decode` | ✅ 全部已实现（见 [docs/qsa](qsa/README.md)；MTP verify 复用 `sparse_gqa_decode` 的 `rows = B * W` + 重复 `row_req_indices` + 逐行 `seq_lens` 路径） |

### 需要新增的算子

| 类别 | 算子 | 说明 | 精度 |
|---|---|---|---|
| MoE | `topk_softmax` / `moe_fused_gate` | router 打分、top-k（`num_experts_per_tok=8`）、softmax、重归一化；decode 小 M 可加 `router_gemv`（✅ 均已实现：`topk_softmax`、`moe_fused_gate`（softmax/sigmoid/sqrtsoftplus + correction bias + 分组路由 + 重归一化/缩放）、`router_gemv`（decode 小 M float32 logits GEMV）） | BF16 / FP16 / FP32 |
| MoE | `moe_align_block_size` | token 按 expert 计数 + 前缀和，输出按 block 对齐的排序索引、每 block expert id 与有效 padded 行数（✅ 已实现） | int32 |
| MoE | `moe_permute_prepare` | 按 expert 重排 token（可选融合量化），记录回收索引（✅ `moe_permute` 基础行重排 + `moe_permute_quant` 融合重排与 per-token / per-token-group int8 量化已实现；归约阶段用 `sorted_token_ids` 直接反查 token，无需额外回收索引） | BF16 / FP16 |
| MoE | `grouped_gemm` / `fused_experts` | 按 expert 分组 GEMM：gate_up 投影 → `silu_and_mul` → down 投影；BF16 起步，后续做 W8A8 / W4A8 / W4A16 量化 expert GEMM（✅ `grouped_gemm` / `fused_experts` 浮点路径已实现：float32 为 SIMT，float16/bfloat16 走 `mma.sync.m16n8k16` Tensor Core（fp32 累加），`fused_experts` 融合 gather + gate_up + silu_and_mul + down + 加权归约；量化 `grouped_gemm_w8a8` / `grouped_gemm_w4a8` / `grouped_gemm_w4a16` 已实现） | BF16 / FP16 / W8A8 / W4A8 / W4A16 |
| MoE | `moe_topk_sum` / `moe_sum_reduce` | top-k 加权归约回 token 顺序（✅ 已实现） | FP32 / BF16 |
| MoE | `shared_expert_gate` | `sigmoid(x @ w) * shared_expert_out`（共享专家门控）（✅ 已实现） | BF16 / FP16 |
| mHC | `grouped_gemma_rmsnorm` | 对 `hc*hidden=10240` 按 `group=hidden=2560` 分组的 GemmaRMSNorm（`1 + weight`）；mHC 的 `hc_norm` 与 PLE 的三个 norm 共用（✅ 已实现，见 [docs/grouped_gemma_rmsnorm](grouped_gemma_rmsnorm/README.md)） | BF16 / FP16 / FP32 |
| mHC | `hc_mix` | 低秩读：`down(hc*hidden → lowrank) → silu(/hc) → up(lowrank → hc*hidden) → sigmoid → 4 流加权平均` → `(T, hidden)`（✅ 已实现，见 [docs/hc_mix](hc_mix/README.md)） | BF16 / FP16 |
| mHC | `hc_combine` | 写回：`g = 2 * sigmoid(x_norm @ W_inject^T / hc)`，`out = R + block_out ⊗ g` → `(T, hc*hidden)`（✅ 已实现，见 [docs/hc_combine](hc_combine/README.md)） | BF16 / FP16 |
| mHC | `hc_combine_norm` / `hc_combine_apply_norm` | combine 与下一层 `grouped_gemma_rmsnorm` 融合（decode 用 apply_norm 变体）（✅ 已实现为 `hc_combine_norm`，覆盖 `hc_combine_apply_norm`，见 [docs/hc_combine](hc_combine/README.md)） | BF16 / FP16 |
| mHC | `fused_hc_head` | 末层把 4 流合并为 hidden（MTP 时流数 +1）（✅ 已实现，见 [docs/fused_hc_head](fused_hc_head/README.md)） | BF16 / FP16 |
| PLE | `qwen4_ngram_hash` | 3-token 上下文 × 16 heads 的 splitmix64 哈希（含 eos 处理、每 head 词表大小与 offset）→ int64 ids（✅ 已实现，见 [docs/qwen4_ngram_hash](qwen4_ngram_hash/README.md)） | int64 |
| PLE | `ngram_embedding_gather` / `reduce` | 大表（`ngram_vocab_size_base≈20M` × 16 heads 分片）按 id gather + `weight_scale` + 16 head 拼接展平（sglang `flatten(-2)`，非求和）；TP 分片越界置零（✅ `ngram_embedding_gather` 已实现：支持 f32/f16/bf16/fp8_e4m3fn 表（fp8 反量化 → bf16）与 pinned host（UVA 零拷贝）/ mmap pageable（host staging）offload 表，见 [docs/ngram_embedding_gather](ngram_embedding_gather/README.md)；`reduce` 为 TP all-reduce 通信由 `torch.distributed` 完成） | BF16 / FP16 / FP32 / FP8 |
| PLE | `qwen4_gate_value` / `qwen4_gate_reduce` | `gate = (key_norm · query_norm).sum(-1) / sqrt(hidden)` → `|g|^0.5 * sign(g)` → sigmoid → × value；逐边界舍入对齐 sglang（✅ 两个算子均已实现，见 [docs/qwen4_gate](qwen4_gate/README.md)；`qwen4_gate_reduce` 即 key/query/value 单 kernel 融合版，对应 sglang `fused_qwen4_gate_reduce`，sglang 无额外的 norm+gate 融合 kernel） | BF16 / FP16 / FP32 |
| PLE | PLE short conv 扩展 | 现有 `causal_conv` / `causal_conv_decode` 支持 **dilation**（kernel=4、dilation=3、state_len=9）、channels=10240、varlen、state pool 写回；对应 `short_conv_state` / `varlen_conv` / MTP `verify_conv`（✅ 已全部实现：`causal_conv` / `causal_conv_decode` 增加 `dilation`，新增 `short_conv_state` / `short_conv_varlen` / `short_conv_verify`，含 track state、intermediate cache、CUDA Graph，见 [docs/short_conv](short_conv/README.md)） | BF16 / FP16 / FP32 |
| QSA | `qsa_index_q_norm_rope_store` | indexer Q：GemmaRMSNorm + M-RoPE + 写缓冲（可选 fp8 量化）（✅ 已实现，逐边界 eager 舍入对齐 sglang，3 轴 M-RoPE，padding head 置零，见 [docs/qsa](qsa/README.md)） | BF16 / FP8 |
| QSA | `qsa_index_k_compress_store` | indexer K：按 `compress_ratio=4` 平均池化压缩 + GemmaRMSNorm + M-RoPE + 写缓冲（✅ 已实现，见 [docs/qsa](qsa/README.md)） | BF16 / FP8 |
| QSA | `qsa_mqa_logits` | MQA 打分（1 KV head / 4 index heads / d=128）：`sum_h relu(q·k)/sqrt(d)`，paged / varlen（✅ 已实现 `qsa_mqa_logits` / `qsa_mqa_logits_relative` / `qsa_mqa_logits_decode`，支持 f32/f16/bf16/fp8，见 [docs/qsa](qsa/README.md)） | BF16 / FP8 |
| QSA | `qsa_topk` | block 级 top-k（`block_topk = budget / compress_ratio ∈ {512, 2048}`）（✅ 已实现，并列取小索引、`-1` 补齐，见 [docs/qsa](qsa/README.md)） | FP32 |
| QSA | `expand_qsa_block_indices` | block top-k → token 索引（排序 + 有效计数）（✅ 已实现，含未完成尾块追加，见 [docs/qsa](qsa/README.md)） | int32 |
| QSA | `sparse_gqa_prefill` / `sparse_gqa_decode` | 按 topk 索引的稀疏 GQA attention（prefill padded/ragged，decode paged + split-K 合并；含 MTP verify 变体）（✅ 已实现：prefill packed varlen 因果截断；decode KV pool + split-K 自动/指定合并，`rows = B * W` + 重复 `row_req_indices` 覆盖 MTP verify，见 [docs/qsa](qsa/README.md)） | BF16 / FP16 |
| QSA | `gather_qsa_compressed_keys` / `pack_qsa_prefill_kv` | 把选中块的压缩 KV 聚合成连续 KV（✅ 已实现，见 [docs/qsa](qsa/README.md)） | BF16 / FP16 |
| QSA / KV | `fake_quant_compressed_kv` / `quantize_compressed_kv_fp4` / `dequant_compressed_kv_fp4` | Qwen4 checkpoint 的 KV FP4（E2M1 + block16 E4M3 scale）假量化 round-trip、量化与反量化（✅ 已实现，见 [docs/fp4_kv](fp4_kv/README.md)） | FP4 / BF16 |
| 量化（P2） | `per_token_group_quant_fp8`、`fp8_scaled_mm` | FP8 量化与 GEMM（indexer fp8 打分、FP8 checkpoint 线性层）；原生 FP8 Tensor Core **需 SM90+**（✅ 已实现：per-token-group 量化（可选 ue8m0 scale）与软件反量化回退 GEMM，sm_86 可运行，见 [docs/fp8_quant](fp8_quant/README.md)） | FP8 |
| 量化（P2） | NVFP4 / MXFP8 系列 | `Qwen4-35B-A3B-NVFP4` / `-FP8` 变体的低精度权重与 expert GEMM（✅ NVFP4 由 `quantize/dequantize/fake_quant_compressed_kv` 覆盖；MXFP8 由 `mxfp8_group_quant` / `mxfp8_dequantize` 覆盖；expert GEMM 已有 `grouped_gemm_w8a8` / `w4a8` / `w4a16`，见 [docs/fp4_kv](fp4_kv/README.md)、[docs/fp8_quant](fp8_quant/README.md)） | NVFP4 / MXFP8 |
| 融合（P2） | `fused_qk_gemma_rmsnorm_rope_gate`、`fused_hc_mix`、`rope_norm_store_kv`、`fused_qkvzba_split_reshape_cat`、`fused_sampler` | QK-Norm + partial M-RoPE + output gate 融合、mHC 边界融合、GDN 投影切分、lm_head 采样（✅ 全部已实现，见 [docs/fused_qwen4](fused_qwen4/README.md)） | BF16 / FP16 |

### 实施优先级

**P0：文本主干（BF16，可跑通 GDN + full attention + MoE + mHC + PLE）**

1. ✅ MoE 全链路（基础原语与可选项均已实现）：`topk_softmax` / `moe_fused_gate` + `router_gemv` → `moe_align_block_size` → `moe_permute` / `moe_permute_quant` → `grouped_gemm` / `fused_experts` → `moe_sum_reduce` / `moe_topk_sum`，加 `shared_expert_gate`，以及量化 expert GEMM `grouped_gemm_w8a8` / `grouped_gemm_w4a8` / `grouped_gemm_w4a16`（各算子文档见 `docs/<op>/README.md`）；浮点 `grouped_gemm` / `fused_experts` 的 float16/bfloat16 路径走 `mma.sync.m16n8k16` Tensor Core（fp32 累加），float32 保持 SIMT。
2. mHC：✅ `grouped_gemma_rmsnorm`、`hc_mix`、`hc_combine`、`hc_combine_norm`、`fused_hc_head` 全部已实现。
3. PLE：✅ 全部实现：`qwen4_ngram_hash` → `ngram_embedding_gather`（TP 分片越界置零 + scale + 16 head 展平；支持 fp8_e4m3fn 表 → bf16、pinned host UVA 直读、mmap/pageable 表 host staging；跨 rank reduce 为 TP all-reduce 通信）→ `qwen4_gate_value` / `qwen4_gate_reduce` → `causal_conv` / `causal_conv_decode` 扩展 dilation + `short_conv_state` / `short_conv_varlen` / `short_conv_verify`（PLE short conv，含 track state 与 MTP verify intermediate cache）。

**P1：QSA 稀疏注意力、MTP 与视觉收尾**

4. ✅ QSA indexer：`qsa_index_q_norm_rope_store`、`qsa_index_k_compress_store`、`qsa_mqa_logits`（含 `relative` / `decode` paged 变体）、`qsa_topk`、`expand_qsa_block_indices` 已全部实现（见 [docs/qsa](qsa/README.md)）。
5. ✅ QSA sparse attention：`sparse_gqa_prefill`、`sparse_gqa_decode`（KV pool + split-K）、`gather_qsa_compressed_keys` / `pack_qsa_prefill_kv`；`fake_quant_compressed_kv` / `quantize_compressed_kv_fp4` / `dequant_compressed_kv_fp4` 已全部实现（见 [docs/qsa](qsa/README.md)、[docs/fp4_kv](fp4_kv/README.md)）。
6. ✅ MTP（NEXTN）verify 变体：GDN verify 复用 `attention_gdn` padded `(B, W, H, D)` + initial/output state 路径；稀疏 attention verify 复用 `sparse_gqa_decode`（`rows = B * W`、重复 `row_req_indices`、逐行 `seq_lens`），均有测试覆盖；PLE short conv verify 为 `short_conv_verify`（含 intermediate state cache）；视觉塔按 Qwen3-VL 路径复用现有算子收尾。

**P2：低精度与融合**

7. ✅ FP8：`per_token_group_quant_fp8`（含可选 `scale_ue8m0`）、`fp8_scaled_mm`（软件反量化回退，可在 sm_86 运行；原生 FP8 Tensor Core 路径需 SM90+ 留作后续）；NVFP4 由 `quantize_compressed_kv_fp4` / `dequant_compressed_kv_fp4` / `fake_quant_compressed_kv` 覆盖，MXFP8 由 `mxfp8_group_quant` / `mxfp8_dequantize` 覆盖（见 [docs/fp8_quant](fp8_quant/README.md)、[docs/fp4_kv](fp4_kv/README.md)）。
8. ✅ 量化 expert GEMM：`grouped_gemm_w8a8`（int8 Tensor Core + per-token/per-channel 反量化）、`grouped_gemm_w4a8`（AWQ int4→int8 解包 + int8 Tensor Core + 分组反量化）与 `grouped_gemm_w4a16`（AWQ int4 实时反量化 + fp16/bf16 Tensor Core）已实现（[docs/grouped_gemm_w8a8](grouped_gemm_w8a8/README.md)、[docs/grouped_gemm_w4a8](grouped_gemm_w4a8/README.md)、[docs/grouped_gemm_w4a16](grouped_gemm_w4a16/README.md)）；`fused_experts` 融合（gather + gate_up + silu_and_mul + down + 加权归约）已实现：float32 走 SIMT fp32 累加，float16/bfloat16 走 `mma.sync.m16n8k16` Tensor Core（fp32 累加）；量化 expert 仍通过独立的 `grouped_gemm_*` 组合实现。
9. ✅ 融合：`fused_qk_gemma_rmsnorm_rope_gate`、`fused_hc_mix`、mHC 边界融合、`rope_norm_store_kv`、`fused_qkvzba_split_reshape_cat`、`fused_sampler` 已全部实现（见 [docs/fused_qwen4](fused_qwen4/README.md)）。

### 最小可用算子集合与硬件约束

- **Qwen4-35B-A3B 增量**：MoE 全链路 + mHC（`grouped_gemma_rmsnorm`、`hc_mix`、`hc_combine(_norm)`、`fused_hc_head`）+ PLE（`qwen4_ngram_hash`、`ngram_embedding_gather`（含 fp8 表 → bf16 与 pinned host / mmap offload）、`qwen4_gate_value` / `qwen4_gate_reduce`、`causal_conv` / `causal_conv_decode` dilation 扩展、`short_conv_state` / `short_conv_varlen` / `short_conv_verify` 均已实现；跨 rank reduce 为 TP all-reduce 通信）+ QSA（indexer + sparse GQA + 压缩 KV FP4 量化/反量化）+ FP8/MXFP8 量化与 GEMM + Qwen4 融合算子（QK-Norm+RoPE+gate、mHC 边界、RoPE+Norm+KV store、GDN `in_proj` 切分、采样器），其余复用 Qwen3.5 / Qwen3-VL 算子。
- **硬件约束**：sglang 官方配置要求 `--qsa-indexer-dtype fp8_e4m3`（SM90+）；本机 RTX 3080 Ti（sm_86）无 FP8 Tensor Core，indexer 的 fp8 存储/打分与 `fp8_scaled_mm` 通过软件 fp8 转换/反量化在 fp32 中计算（可运行但非峰值性能），稀疏 attention 走 BF16/FP16；原生 FP8 Tensor Core 路径（SM90+）留作后续性能优化；MoE expert GEMM 用 BF16 或 W8A8 / W4A8 / W4A16 量化路径（`grouped_gemm_w8a8` / `grouped_gemm_w4a8` 使用 sm_80+ 的 int8 `mma.m16n8k32`，`grouped_gemm_w4a16` 使用 `mma.m16n8k16`）；浮点 `grouped_gemm` / `fused_experts` 的 float16/bfloat16 走 `mma.m16n8k16` Tensor Core（fp32 累加），float32 走 SIMT；mHC / PLE 全程 BF16 / FP32。

## 规划算子（参考 `D:/work2027/hpc-ops`）

以下算子清单来自本地参考仓库 `D:/work2027/hpc-ops`（`hpc/` 目录的对外接口，面向 LLM 推理热路径，主要目标 SM90/SM100/SM120 + BF16/FP8），当前 `tinyops` 尚未实现，列出作为后续实现规划：

| 类别 | 算子 / 入口（hpc-ops） | 说明 | 精度 |
|---|---|---|---|
| Activation | `act_mul_and_quant`、`masked_act_mul_and_quant`、`masked_act_mul_and_blockwise_quant` | 对 gate_up 投影做「激活 + 相乘 + 量化」融合，支持按 expert mask | BF16 / FP8 |
| Activation | `scaled_fp8_quant` | 带 per-tensor scale 的 FP8 量化 | FP8 |
| Normalization | `fused_rmsnorm_with_scale` | RMSNorm + 缩放融合，输出 fp8_e4m3（含 MoE 变体） | BF16 / FP8 |
| RoPE | `rope_norm_store_kv`、`rope_norm_store_kv_fp8` | RoPE + 可选 QK RMSNorm + 写入 paged KV cache（BF16 / FP8） | BF16 / FP8 |
| TopK | `topk` | 变长 FP32 行的精确 Top-K 索引 | FP32 |
| Sampler | `fused_sampler` | 2-kernel 融合采样：repetition penalty、temperature、Top-K、Top-P、Softmax、随机采样 | BF16 / FP32 |
| Attention | `attention_prefill_bf16` | 变长 prefill attention | BF16 |
| Attention | `attention_with_kvcache_prefill_bf16`、`attention_with_kvcache_prefill_fp8` | 带 paged KV cache 的 prefill attention | BF16 / FP8 |
| Attention | `attention_with_kvcache_blocksparse_prefill_fp8` | 块稀疏（block-sparse）paged FP8 KV prefill attention | FP8 |
| Attention | `attention_decode_bf16`、`attention_decode_fp8`、`assign_attention_decode_task` | decode attention（split-k + 动态任务调度） | BF16 / FP8 |
| GEMM | `gemm_bf16xfp32` | BF16 x FP32 GEMM（FP32 权重拆成两个 BF16 走 Tensor Core） | BF16 x FP32 |
| GEMM | `gated_mla_gemm` | gated GEMM：`y = atten_output * sigmoid(x @ weight.T)`（SM100） | BF16 |
| Grouped GEMM | `group_gemm_pertensor_fp8`、`group_gemm_blockwise_fp8`、`group_gemm_fp8`、`reformat_x_scale` | 专家分组 GEMM（per-tensor / blockwise FP8）及 scale 重排 | FP8 |
| Fused MoE | `count_and_gather`、`reduce` | MoE token 按专家分配排序聚合与加权归约 | BF16 / FP8 |
| Fused MoE | `fuse_moe`、`fuse_moe_pertensor_fp8`、`fuse_moe_blockwise_fp8`、`fuse_moe_blockwise`、`fuse_moe_mxfp8` | 融合 MoE 流水线：routing + gate-up GEMM + 激活量化 + down GEMM + top-k 归约 | BF16 / FP8 / MXFP8 |
| Stem | `stem_paged_kv`、`stem_oam_prep_paged_kv`、`stem_oam_prep_varlen_q`、`stem_oam_gemm`、`stem_tpd` | 稀疏 attention 的 block mask 生成：OAM GEMM + top-k policy denoising | FP8 |
| iHC | `fuse_ihc_pre`、`fuse_ihc_post`、`fuse_ihc_head`、`fuse_ihc_post_pre` | 独立 Hyper-Connections（iHC）pre / post / head 融合块 | BF16 |

## 规划算子（参考 `D:/work2027/phyai`）

以下算子清单来自本地参考仓库 `D:/work2027/phyai`（`phyai/src/phyai/kernel/ops/` 的算子注册表与 `phyai-kernel/phyai_kernel/{triton,cuda,iluvatar}` 的 kernel 实现，面向 Physical AI 低延迟推理，支持 NVIDIA / AMD / MetaX / Iluvatar 等多后端）。其中 `rmsnorm`、`gemma_rmsnorm`、`layernorm`、`adarmsnorm`、`gated_activation`（`silu` / `gelu` / `gelu_tanh`）与 `apply_rope`（预计算 cos/sin 路径）已在 [README](../README.md#已实现算子) 的「已实现算子」中落地，下表保留尚未实现的部分：

| 类别 | 算子 / 入口（phyai） | 说明 | 精度 |
|---|---|---|---|
| Normalization | `rmsnorm_hf`、`rmsnorm_cast_affine`、`fused_add_rmsnorm`、`gemma_fused_add_rmsnorm` | RMSNorm 其余变体：HuggingFace 舍入语义、归一化后先 cast 再仿射、residual add 融合（in-place） | BF16 / FP16 / FP32 |
| Normalization | `layernorm_gated_residual`、`layernorm_modulate` | LayerNorm 与残差门控 / 调制融合 | BF16 / FP16 / FP32 |
| Normalization | `lingbot_rmsnorm`、`lingbot_layernorm`、`lingbot_adarmsnorm`、`channel_l2_norm` | LingBot 系列归一化、channel L2 归一化 | BF16 / FP16 / FP32 |
| Normalization / Activation | `rmsnorm_silu_mul` | `RMSNorm(x) * SiLU(gate)` 融合 | BF16 / FP16 / FP32 |
| Activation | `silu_and_mul`、`gelu_and_mul`、`gelu_tanh_and_mul`、`situ_and_mul` | 其余门控激活变体（SiTU 等），`gated_activation` 已覆盖 SwiGLU / GeGLU / tanh-GeGLU | BF16 / FP16 |
| Activation | `t5_gelu` | Wan/T5 的 tanh GELU（逐步低精度舍入语义） | FP16 / BF16 |
| Modulation | `modulate`、`layernorm_modulate` | `x * (1 + scale) + shift` 调制与调制 LayerNorm | BF16 / FP16 / FP32 |
| Embedding | `embedding` / `masked_embedding_lookup` | 融合 mask 的 vocab-parallel embedding lookup | BF16 / FP16 / FP32 |
| RoPE | `rope` / `rope_cached` | 按 positions 从 cache 取 cos/sin 并旋转（`apply_rope` 已覆盖预计算表路径） | BF16 / FP16（部分 FP32） |
| RoPE / Norm | `qk_rmsnorm_rope` | Q/K RMSNorm + RoPE 融合 | BF16 / FP16 / FP32 |
| Attention | `attention`、`attention_paged`、`batch_prefill_paged`、`batch_prefill_ragged`、`batch_prefill_padded` | FMHA：paged KV cache、cacheless ragged / padded prefill 与 decode | BF16 / FP16 / FP8 |
| Conv | `causal_conv` / `causal_conv1d_silu_split_qkv` | depthwise causal Conv1d + SiLU + QKV 切分融合 | BF16 / FP16 |
| GDN | `attention_gdn` / `fused_recurrent_gated_delta_rule` / `chunk_gated_delta_rule` / `chunk_gated_delta_rule_triton` | Gated DeltaNet：recurrent decode 与 chunk prefill | BF16 / FP16 |
| GEMM | `gemm` / `bf16_linear` / `linear_kpad32` | 通用 GEMM、BF16 线性层、K 方向 pad 到 32 的 GEMM | BF16 / FP16 |
| GEMM / MLP（SM110） | `Gemm`、`GemmBlackwellFP16`、`DenseMLPFusion`（`gated_table`、`prefix_gated`、`vision_gelu`） | Blackwell SM110 CUDA GEMM、专家 GEMM、Dense MLP 融合 | BF16 / FP16 |
| MoE | `moe` / `fused_moe` | 融合 SwiGLU 专家 MoE（ixmm group GEMM） | BF16 / FP16 |
| Dense MLP | `dense_mlp` | Dense MLP 融合（gate-up GEMM + 激活 + down） | BF16 / FP16 |
| KV Cache | `create_paged_kv_indices` | 生成 flashinfer 的 `paged_kv_indices` 页表 | int32 |
| Gather | `humanwam_goal_gather` | HumanWAM-Goal 张量 gather 辅助 kernel | FP16 / BF16 |

## 规划算子（参考 `D:/work2027/flashinfer_org`）

以下算子清单来自上层目录的本地 FlashInfer 仓库 `D:/work2027/flashinfer_org`（`flashinfer/` Python API + `csrc/` CUDA 内核，面向 LLM 推理服务；bf16/fp16 为基线，SM90+ 支持 FP8(e4m3/e5m2)，Blackwell SM100/120 主推 NVFP4 / MXFP8；多数为 TVM-FFI/JIT 内核，少量注册为 `torch.ops.flashinfer.*`）。其中 `rmsnorm`、`gemma_rmsnorm`、`layernorm`、`apply_rope`（预计算 cos/sin cache 路径）、`silu_and_mul`、`attention_prefill` / `attention_decode`（paged KV decode / ragged prefill 基础版）、`attention_gdn`、`causal_conv` 与 [README](../README.md#已实现算子) 有重叠，下表列出尚未实现的主要算子：

| 类别 | 算子 / 入口（flashinfer） | 说明 | 精度 |
|---|---|---|---|
| Attention / FMHA | `BatchPrefillWithPagedKVCacheWrapper`、`BatchPrefillWithRaggedKVCacheWrapper`、`single_prefill_with_kv_cache`、`BatchDecodeWithPagedKVCacheWrapper`、`CUDAGraphBatchDecodeWithPagedKVCacheWrapper`、`single_decode_with_kv_cache` | paged/ragged prefill 与 paged decode（plan/run 分离，支持 fp8 KV、attention sink、CUDA Graph） | BF16 / FP16 / FP8 |
| Attention / FMHA | `BatchAttention`、`BatchDecodeWithAttentionSinkWrapper`、`BatchPrefillWithCausalBidirectionalRangesWrapper`、`MultiLevelCascadeAttentionWrapper`、`BatchDecodeWithSharedPrefixPagedKVCacheWrapper`、`PODWithPagedKVCacheWrapper`、`BlockSparseAttentionWrapper`、`VariableBlockSparseAttentionWrapper` | 单 launch 融合 paged prefill+decode、attention sink、因果/双向混合区间、共享前缀级联、POD、块稀疏（BSR）注意力 | BF16 / FP16 / FP8 |
| Attention / 合并 | `merge_state`、`merge_state_in_place`、`merge_states` | split-KV 注意力输出与 LSE 合并（prefill/decode 分块结果的归并） | FP32 |
| Attention / MLA | `BatchMLAPagedAttentionWrapper`、`trtllm_batch_decode_with_kv_cache_mla`、`trtllm_prefill_with_kv_cache_mla`、`batch_decode_with_kv_cache_mla_swa`、`sparse_mla_decode`、`sparse_mla_decode_sm90`、`nvfp4_sparse_mla_decode`、`xqa_batch_decode_with_kv_cache_mla` | MLA 矩阵吸收 decode/prefill、滑动窗口、稀疏 MLA decode、NVFP4/XQA 变体 | BF16 / FP16 / FP8 / NVFP4 |
| Attention / 稀疏索引 | `fp8_paged_mqa_logits`、`fp4_paged_mqa_logits`、`FP8MQATopKWrapper`、`fp8_mqa_logits`、`dsa_indexer_logits`、`dsa_indexer_det_topk`、`msa_sparse_attention`、`msa_sparse_decode_attention`、`msa_topk_select`、`qsa_sparse_paged_attention`、`qsa_topk_indexer` | DeepSeek lightning indexer / DSA / MSA / QSA 稀疏注意力与 top-k indexer（paged MQA logits） | FP8 / FP4 / BF16 |
| Attention / 其他后端 | `trtllm_batch_decode_with_kv_cache`、`trtllm_batch_context_with_kv_cache`、`trtllm_ragged_attention_deepseek`、`cudnn_batch_decode_with_kv_cache`、`cudnn_batch_prefill_with_kv_cache`、`xqa_batch_decode_with_kv_cache`、`fmha_varlen`、`BatchAttentionWithAttentionSinkWrapper` | TRT-LLM Gen / cuDNN Frontend / XQA 后端与 varlen FMHA（attention sink、sliding-window、MTP 变体） | BF16 / FP16 / FP8 / NVFP4 |
| Normalization | `rmsnorm_quant`、`fused_add_rmsnorm`、`fused_add_rmsnorm_quant`、`fused_add_rmsnorm_fp8_block_quant`、`gemma_fused_add_rmsnorm`、`layernorm_quant`、`fused_rmsnorm_silu`、`rmsnorm_sigmoid_gate`、`gated_residual_rmsnorm`、`gated_residual_next_rmsnorm`、`rmsnorm_fp4quant`、`add_rmsnorm_fp4quant`、`fused_dit_residual_layernorm_scale_shift`、`fused_dit_gate_residual_layernorm_scale_shift` | 归一化与残差加 / 量化 / 门控 / DiT 调制融合（基础 `rmsnorm`、`gemma_rmsnorm`、`layernorm` 已有） | BF16 / FP16 / FP32 / FP8 / NVFP4 |
| Activation | `silu_and_mul_nvfp4_quantize`、`silu_and_mul_mxfp8_experts_quantize`、`silu_and_mul_scaled_nvfp4_experts_quantize`、`ActivationType`（`SiTU`、`ReLU2`、`PowLU`、`ClampedReLU2` 等） | 门控激活后的量化融合（FP8/NVFP4，按 expert 缩放）与扩展激活枚举 | BF16 / FP16 / FP8 / NVFP4 |
| RoPE / QK-Norm | `apply_rope`（偏移/位置 ID 动态取表）、`apply_rope_pos_ids`、`apply_llama31_rope`、`apply_rope_with_cos_sin_cache_inplace`、`rope_quantize_fp8`、`mla_rope_quantize_fp8`、`rope_quantize_fp8_append_paged_kv_cache`、`fused_qk_norm_rope`、`fused_qk_rmsnorm_rope`、`cake_fused_qk_rmsnorm_rope_append_paged_kv_cache`、`cake_fused_qk_rmsnorm_rope_quantize_fp8_append_paged_kv_cache` | 动态位置 RoPE（Llama3.1 频率缩放）、RoPE+FP8 量化、QK-Norm+RoPE+量化+paged KV 写入融合 | BF16 / FP16 / FP32 / FP8 |
| Quantization | `mxfp8_quantize`、`mxfp8_grouped_quantize`、`per_token_group_quant_8bit`、`nvfp4_quantize`、`nvfp4_batched_quantize`、`fp4_quantize`、`mxfp4_quantize`、`nvfp4_kv_quantize` / `nvfp4_kv_dequantize`、`nvfp4_quantize_paged_kv_cache`、`block_scale_interleave`、`e2m1_and_ufp8sf_scale_to_float`、`packbits` / `segment_packbits` | FP8 / MXFP8 / NVFP4 / MXFP4 量化（per-token/group/block-scale）、KV 量化、scale 交错与位打包 | FP8 / FP4 |
| GEMM | `mm_bf16`、`mm_tf32`、`mm_fp8`、`mm_mxfp8`、`mm_fp4`、`mm_bf16_fp8`、`mm_bf16_fp4`、`mm_fp4_gelu_quantize`、`mm_mxfp8_mxfp4`、`bmm_bf16`、`bmm_fp8`、`bmm_mxfp8`、`masked_bmm`、`ragged_bmm`、`SegmentGEMMWrapper`、`fp8_blockscale_gemm`、`gemm_fp8_nt_groupwise`、`mm_fp8_lora` / `mm_nvfp4_lora` | 稠密/批量/分段/块缩放 GEMM、量化 GEMM、LoRA 融合 GEMM（`linear` 已覆盖 bf16/fp16/fp32 基础 GEMM） | BF16 / FP16 / FP32 / FP8 / FP4 |
| Grouped GEMM / MoE | `group_gemm_fp8_nt_groupwise`、`group_gemm_nvfp4_nt_groupwise`、`grouped_mm_bf16` / `grouped_mm_fp8` / `grouped_mm_mxfp8` / `grouped_mm_fp4`、`trtllm_bf16_moe`、`trtllm_fp8_block_scale_moe`、`trtllm_fp4_block_scale_moe`、`cutlass_fused_moe`、`cute_dsl_fused_moe`、`trtllm_gen_routing`、`fused_topk_deepseek`、`hash_topk`、`mega_gate.prepare_mega_gate`、`bgmv_moe`、`megamoe.nvfp4_mega_moe` | 专家分组 GEMM、融合 MoE（routing + gate_up + 激活量化 + down + 归约）、路由/哈希 top-k、MegaMoE | BF16 / FP16 / FP8 / NVFP4 / MXFP4 / W4A16 |
| Sampling / Logits | `softmax`、`log_softmax`、`log_probs`、`sampling_from_logits`、`sampling_from_probs`、`top_k_sampling_from_probs`、`top_p_sampling_from_probs`、`min_p_sampling_from_probs`、`top_k_top_p_sampling_from_probs`、`top_k_top_p_sampling_from_logits`、`top_k_renorm_probs`、`top_p_renorm_probs`、`top_k_mask_logits`、`chain_speculative_sampling`、`softcap_sampling_from_logits`、`top_k`、`top_k_varlen`、`TopKTieBreak` | 采样（Gumbel/逆 CDF）、top-k/top-p/min-p 重归一化、top-k（含变长/聚类）、投机采样验证、soft-cap | FP32 / BF16 / FP16 |
| Linear Attention / SSM | `chunk_gated_delta_rule`、`chunk_gated_delta_rule2`、`gated_delta_rule_decode`、`gated_delta_rule_decode_pretranspose`、`gated_delta_rule_mtp`、`chunk_gated_delta_rule_paged`、`chunk_gated_delta_product`、`recurrent_kda`、`fused_kda_decode`、`chunk_kda`、`selective_state_update`、`checkpointing_ssu`、`causal_conv1d_fn`、`causal_conv1d_update`、`ssd_combined_fwd` | GDN / GDP / KDA / Mamba（SSD、SSU、causal_conv1d）的 chunked prefill、recurrent decode 与 MTP 变体（`attention_gdn` / `causal_conv` 已覆盖基础 recurrent/prefill 版） | BF16 / FP16 / FP32 |
| KV Cache / Page | `append_paged_kv_cache`、`append_paged_mla_kv_cache`、`nvfp4_quantize_append_paged_kv_cache`、`nvfp4_quantize_append_paged_mla_kv_cache`、`get_seq_lens`、`get_batch_indices_positions`、`concat_mla_k`、`concat_mla_kv_quant_fp8` | KV / MLA KV 写入 paged cache、量化写入、页表索引、MLA KV 拼接量化 | BF16 / FP16 / FP8 / NVFP4 |
| Hyper-Connection / 扩散 / 其他 | `mhc_pre`、`mhc_post`、`mhc_pre_big_fuse`、`mhc_fused_post_pre`、`hc_apply_sum`、`minimax_h3_*`（`minimax_h3_bf16_pre_attention`、`minimax_h3_fc1_swiglu`、`minimax_h3_out_proj` 等）、`fused_dit_*`、`green_ctx.split_device_green_ctx`、`locality_domain.*` | DeepSeek mHC / 低秩 HyperConnection、扩散/DiT 融合算子、SM 切分与局部性域工具 | BF16 / FP16 / FP32 |

> 另有大量 Blackwell 专用内核（`cake_fmha_*`、`cake_vsa*`、`cake_sdsa_nvfp4`、`nvfp4_attention_sm120_*`、`sparse_mla_sm120`、`deepseek_v41_*`、`kimi_k3_*`、`qwen_3_5/3_8_block_*`、`msa_*`、`sdsa.*` 等），主要面向 SM100/103/120 的 FP4/稀疏注意力与整块融合，列为远期参考。

## 规划算子（参考 `D:/work2027/sglang`）

以下算子清单来自上层目录的本地 SGLang 仓库 `D:/work2027/sglang`（`python/sglang/kernels/` 的统一 `KernelRegistry` 20 个 op 组 + `srt/layers/` 层内自定义算子；AOT `sgl_kernel` / JIT / Triton / CuTeDSL / DeepGEMM / FlashInfer 多后端，面向服务化推理，覆盖量化、MoE、投机解码、LoRA 与 KV cache 管理）。基础归一化、激活、RoPE、attention、GDN 等与 [README](../README.md#已实现算子) 重叠，下表列出尚未实现的主要算子：

| 类别 | 算子 / 入口（sglang） | 说明 | 精度 |
|---|---|---|---|
| Normalization | `rmsnorm_quant`、`fused_add_rmsnorm`、`fused_add_rmsnorm_quant`、`gemma_fused_add_rmsnorm`、`fused_dual_residual_rmsnorm`、`fused_qk_rmsnorm_from_qkv`、`fused_qk_rmsnorm_rope_kv_from_qkv`、`fused_inplace_qknorm`、`rmsnorm_mxfp8`、`rmsnorm_fp8_e8m0_quant`、`fused_layernorm_fp8_quant_ue8m0`、`grouped_gemma_rmsnorm`、`gemma_qkv_rmsnorm`、`rmsnorm_fanout` | 归一化与残差加 / QK 融合 / 量化融合（基础 `rmsnorm`、`gemma_rmsnorm`、`layernorm` 已有） | BF16 / FP16 / FP32 / FP8 / MXFP8 |
| Activation | `gelu_and_mul`、`gelu_tanh_and_mul`、`gelu_quick`、`situ_and_mul`、`silu_and_mul_clamp`、`silu_and_mul_with_fp32_gate`、`silu_and_mul_post_quant_mxfp4`、`silu_and_mul_post_per_token_quant_fp8`、`silu_and_mul_post_per_token_quant_int8`、`silu_and_mul_masked_post_quant_mxfp4`、`situ_and_mul_masked`、`softcap_inplace_logits`、`softcap_to_float32_logits` | 门控激活（GELU/SiTU/clamp；`silu_and_mul` 已有）、masked 变体及激活后量化融合、logits softcap | BF16 / FP16 / FP8 / MXFP4 / INT8 |
| RoPE / QK-Norm | `rotary_embedding`、`rotary_embedding_with_key`、`apply_rope_inplace`、`apply_rope_inplace_with_kvcache`、`apply_rope_with_cos_sin_cache_inplace`、`fused_qk_rope_with_cos_sin_cache_inplace`、`multimodal_rotary_embedding`、`fused_qk_norm_rope`、`table_qk_norm_rope_fp8_kv`、`fused_qk_gemma_rmsnorm`、`fused_qk_gemma_rmsnorm_rope_gate`、`fused_qk_rope_reshape_and_cache`、`triton_mrope_fused`、`apply_interleaved_rope_triton`、`apply_page2d_rope`、`vision_rope` | RoPE / M-RoPE / 视觉 2D RoPE、QK-Norm+RoPE、RoPE+KV cache 写入、Gemma QK-Norm 门控融合 | BF16 / FP16 / FP32 / FP8 |
| Attention | `decode_attention_fwd`、`extend_attention_fwd`、`context_attention_fwd`、`dense_prefill_attention_fwd`、`merge_state_triton`、`verify_splitkv_fwd`、`flash_attn_with_kvcache`、`flash_attn_varlen_func`、`flash_mla_with_kvcache`、`flash_mla_sparse_fwd`、`triton_sparse_mla_fwd`、`fused_dsa_*`、`minimax_sparse`、`dcp_lse_combine_triton`、`correct_attn_out`、`attn_res_fused_tma` | paged decode/extend/prefill、split-KV 合并、FlashMLA 稀疏、DSA/稀疏注意力、投机验证、DCP 合并、注意力残差（基础 prefill/decode 已有） | BF16 / FP16 / FP8 |
| Quantization | `sgl_per_token_quant_fp8`、`sgl_per_token_group_quant_8bit`、`scaled_fp8_quant`、`static_quant_fp8`、`block_quant_fp8`、`per_token_quant_int8`、`per_token_group_quant_int8`、`dequant_group_fp8_to_bf16`、`mxfp8_quantize_swizzled`、`mxfp8_group_quant`、`downcast_to_mxfp4`、`mxfp4_quant_rows`、`quantize_fp4_indexer_tensor`、`awq_dequantize`、`awq_marlin_repack`、`gptq_marlin_repack`、`hadamard_transform` | per-token/group/block FP8/INT8 量化、MXFP8/MXFP4 格式转换、AWQ/GPTQ 权重反量化与重排、Hadamard 变换 | FP8 / INT8 / MXFP8 / MXFP4 |
| GEMM / Linear | `fp8_scaled_mm`、`int8_scaled_mm`、`w8a8_block_fp8_matmul_triton`、`w8a8_block_fp8_matmul_deepgemm`、`w8a8_mxfp8_matmul_deepgemm`、`bmm_fp8`、`dual_gemm_swiglu`、`dual_gemm_swiglu_fp8`、`gptq_marlin_gemm`、`apply_gptq_marlin_linear`、`apply_awq_marlin_linear`、`apply_fp8_marlin_linear`、`tiny_gemm`、`router_gemv`、`router_gemm_tuned`、`fused_hc_mix`、`chunked_sgmv_lora_shrink_forward`、`chunked_sgmv_lora_expand_forward`、`sgemm_lora_a_fwd`、`fused_moe_lora` | 量化 GEMM（FP8/INT8/Marlin）、gate/up 双投影 + SwiGLU 融合 GEMM、小 M GEMV、router GEMV、LoRA SGMV / MoE-LoRA（`linear` 已覆盖基础 GEMM） | BF16 / FP16 / FP8 / INT8 / W4A16 |
| MoE | `topk_softmax`、`topk_sigmoid`、`moe_fused_gate`、`biased_topk`、`grouped_topk`、`biased_grouped_topk`、`fused_moe_router_cudacore` / `_tensorcore`、`moe_align_block_size`、`moe_permute_prepare`、`moe_sort_quant`、`moe_route_quant_fused`、`shuffle_rows_with_scales`、`fused_experts`、`cutlass_fused_experts_fp8`、`cutlass_w4a8_moe_mm`、`moe_fused_mul_sum`、`moe_topk_sum`、`moe_sum_reduce`、`ep_scatter_sail`、`ep_gather` | 路由 top-k / 分组 top-k、token 对齐/重排/排序量化、融合专家、加权归约、EP scatter/gather、DeepEP 预处理 | BF16 / FP16 / FP8 / MXFP4 |
| Sampling / Logits | `softmax`、`argmax`、`top_k_renorm_probs`、`top_p_renorm_probs`、`min_p_renorm_prob`、`top_k_top_p_sampling_from_probs`、`top_p_sampling_from_probs`、`apply_token_bitmask_inplace`、`set_token_filter_triton`、`gather_logit_bias`、`add_logit_bias`、`row_logsumexp`、`row_logsumexp_topk`、`verify_penalties` | 采样、重归一化、受限解码 bitmask/词表过滤、logit bias、行 logsumexp、验证期惩罚 | FP32 / BF16 / FP16 / INT32 |
| Embedding / LoRA | `VocabParallelEmbedding`、`ParallelLMHead`、`get_masked_input_and_mask`、`engram_gather`、`engram_hash_ids`、`fused_engram_gate`、`fused_qwen4_ngram_hash`、`embedding_lora_a_fwd`、`chunked_embedding_lora_a_forward`、`embedding_lora_a_tokens_fwd` | 词表并行 embedding（TP 分片 + mask）、Engram / N-gram 哈希嵌入、LoRA embedding | BF16 / FP16 / FP32 |
| Mamba / Linear Attention | `causal_conv1d_fwd`、`causal_conv1d_update`、`mamba_chunk_scan_combined`、`selective_state_update`、`fused_qkv_gating_gdn_prefill`、`chunk_gated_delta_rule`、`fused_recurrent_gated_delta_rule`、`fused_recurrent_kda_fwd`、`chunk_kda`、`fused_kda_decode`、`lightning_attention`、`seg_la_fwd` | Mamba2 扫描 / SSU / causal_conv1d、GDN chunk/recurrent、KDA prefill/decode、线性注意力（`attention_gdn`、`causal_conv` 已覆盖基础版） | BF16 / FP16 / FP32 |
| KV Cache / Memory | `reshape_and_cache_flash`、`transfer_kv_per_layer`、`transfer_kv_all_layer`、`transfer_kv_per_layer_mla`、`alloc_extend_kernel`、`alloc_decode_kernel`、`write_req_to_token_pool_triton`、`set_mla_kv_buffer_triton`、`store_nvfp4_kv_cache`、`store_cache_fp8`、`copy_pages`、`zero_pages`、`mxfp8_quant_store_kv` | paged KV 写入/迁移/分配、MLA buffer、NVFP4/FP8 cache、页拷贝与清零 | BF16 / FP16 / FP8 / NVFP4 |
| 投机解码 | `build_tree_kernel_efficient`、`verify_tree_greedy`、`tree_speculative_sampling_target_only`、`chain_speculative_sampling`、`assign_draft_cache_locs_contiguous_func`、`generate_draft_decode_kv_indices`、`dflash_*`（`compute_dflash_correct_drafts_and_bonus`、`dflash_commit_block` 等）、`dspark.*`、`dmtp.*`、`reconstruct_indices_from_tree_mask` | 投机树构建/验证/采样、草稿 cache 位置分配、DFlash/DSpark/DMTP 变体、树索引重建 | BF16 / FP16 / FP32 |
| Hyper-Connection / 其他 | `hc_combine_gate`、`hc_combine_apply`、`hc_combine_norm`、`hc_combine_norm_mxfp8`、`mhc_post_split_h`、`fused_hc_head`、`mhc_post_combine_norm_decode`、`mhc_mix_sinkhorn_sm103`、`mova_router_topk`、`routed_linear`、`multi_gate_kernel`、`pool_hidden_states`、`pool_at_positions`、`sparse_pooler`、`resize_rgb`、`lplb.solve_ipm`、`eplb_map_and_record` | mHC / HyperConnection 组合/混合/归一化、Mova 路由、MultiGate、池化/检索头、多模态图像预处理、EPLB/LPLB 负载均衡 | BF16 / FP16 / FP32 |

## 参考库补齐优先级建议（结合当前 Qwen3 / Qwen3.5 / pi0.5 路线）

按对现有模型主线与推理服务能力的增益排序，建议分阶段补齐（括号内为参考来源）：

1. **归一化与激活融合**：`fused_add_rmsnorm`、`gemma_fused_add_rmsnorm`、`fused_rmsnorm_silu`、`rmsnorm_sigmoid_gate`、`gated_residual_rmsnorm`、`gelu_and_mul` / `gelu_tanh_and_mul`（`silu_and_mul` 已有，flashinfer、sglang）——主干每层热路径，收益直接。✅ 已实现 `fused_add_rmsnorm`、`fused_qk_norm_rope`、`fused_rmsnorm_silu`、`rmsnorm_sigmoid_gate`、`gated_residual_rmsnorm`（[docs/fused_norm](fused_norm/README.md)）、`gelu_and_mul` / `gelu_tanh_and_mul`（[docs/gated_activation](gated_activation/README.md)）；Gemma fused add+RMSNorm 由 `add_gemma_rmsnorm` 覆盖（[docs/add_gemma_rmsnorm](add_gemma_rmsnorm/README.md)）。
2. **QK-Norm + RoPE + KV cache 写入融合**：`fused_qk_norm_rope`、`fused_qk_rmsnorm_rope_append_paged_kv_cache`、`apply_rope_inplace_with_kvcache`、`fused_qk_rope_reshape_and_cache`（flashinfer、sglang）——与 `rmsnorm_silu_mul`、`causal_conv` 同属层内融合。✅ 全部已实现：`fused_qk_norm_rope`（NeoX / GPT-J，支持 partial rotary，[docs/fused_norm](fused_norm/README.md)）；`fused_qk_norm_rope_append_paged_kv_cache`（单 kernel Q/K RMSNorm + RoPE + paged KV 追加写入，flashinfer 槽位语义 + NHD/HND，[docs/fused_qk_rope_kv](fused_qk_rope_kv/README.md)）；`apply_rope_inplace_with_kvcache`（q/k 原地 RoPE + 扁平 KV cache 写入，[docs/rope_kvcache](rope_kvcache/README.md)）；`fused_qk_rope_reshape_and_cache`（QK RoPE + slot_mapping 写入，flash NHD 与 vLLM 非 flash / shuffle 布局、compact/full cos_sin、offs、k_scale/v_scale 与 fp8 cache，[docs/fused_qk_rope_cache](fused_qk_rope_cache/README.md)）。
3. **采样 / logits 管线**：`softmax`、`sampling_from_logits` / `sampling_from_probs`、`top_k/top_p/min_p` 采样与重归一化、`top_k`、`row_logsumexp`、`chain_speculative_sampling`（flashinfer、sglang）——生成路径必需。✅ 已实现 `softmax`、`log_softmax`、`argmax`、`top_k`、`top_k_renorm_probs`、`top_p_renorm_probs`、`min_p_renorm_prob`、`sampling_from_probs`、`sampling_from_logits`、`row_logsumexp`、`chain_speculative_sampling`（[docs/sampling](sampling/README.md)）；CUDA 已补 split-V softmax/log_softmax 与 radix-select top_k，`top_k` 小 batch 仍慢于 `torch.topk`，可继续做 multi-block radix。
4. **MoE 全链路**：`topk_softmax` / `biased_grouped_topk`、`moe_align_block_size`、`moe_permute_prepare`、`moe_sort_quant`、grouped GEMM、`fused_experts` / `cutlass_fused_moe`、`moe_topk_sum`（flashinfer、sglang）——Qwen3 MoE 变体与 roadmap P2 的 MoE 项。
5. **KV cache 与注意力归并**：`append_paged_kv_cache` / `reshape_and_cache_flash`、`merge_state`、`BatchAttention`（单 launch 融合 prefill+decode）、attention sink、`BlockSparseAttentionWrapper`（flashinfer、sglang）。✅ `merge_state` / `merge_state_in_place` / `merge_states` 已实现（flashinfer base-2 LSE 语义，mask 与 K 路归并，[docs/merge_state](merge_state/README.md)）；✅ `append_paged_kv_cache`（flashinfer NHD/HND）与 `reshape_and_cache_flash`（sglang/vLLM slot 映射、SWA、fp8 cache）已实现（[docs/paged_kv_cache](paged_kv_cache/README.md)），与 `paged_kv_write` / `rope_norm_store_kv` 互补；✅ attention sink 已支持于 `attention_decode` 与 `attention_prefill`（可选 `sink` fp32 `(Hq,)`，decode 在 split-K reduce 阶段、prefill 在 epilogue 统一合并，[docs/attention_decode](attention_decode/README.md)、[docs/attention_prefill](attention_prefill/README.md)）；`BatchAttention`、块稀疏注意力待补。
6. **量化与量化 GEMM**：`sgl_per_token_quant_fp8` / `sgl_per_token_group_quant_8bit`、`mxfp8_quantize`、`nvfp4_quantize`、`fp8_scaled_mm`、`w8a8_block_fp8_matmul`（flashinfer、sglang）——为后续 FP8/FP4 推理做准备。✅ **W8A8 int8 已完成**：`quantize_per_token` / `quantize_per_channel` / `dequantize` / `silu_and_mul_quant` + `linear_w8a8`（小 M 手写 int8 Tensor Core + 中大 M CUTLASS int8 Tensor Core，均融合反量化/bias，见 [docs/linear_w8a8](linear_w8a8/README.md)、[docs/quantize](quantize/README.md)）；✅ **AWQ W4A16 / W4A8 已完成**：`pack_int4` / `unpack_int4` / `quantize_awq_weight` / `awq_dequantize` / `quantize_per_token_group_int8`（[docs/awq](awq/README.md)）+ `linear_w4a16`（手写 `mma.m16n8k16` + 实时反量化，decode 3 缓冲流水线 + split-K，[docs/linear_w4a16](linear_w4a16/README.md)）+ `linear_w4a8`（AWQ int4 → int8 解包 + `mma.m16n8k32` int8 Tensor Core + 每组 fp32 反量化，支持 per-token / per-group `x_scale` 与 split-K，[docs/linear_w4a8](linear_w4a8/README.md)）；GPTQ/Marlin 重排与 W4A8 MoE（`cutlass_w4a8_moe_mm`）、FP8 / FP4（block/group-wise）待补。
7. **GDN / KDA / Mamba 扩展**：`chunk_gated_delta_rule`、`gated_delta_rule_decode`、`recurrent_kda`、`chunk_kda`、`causal_conv1d_update`、`selective_state_update`、`ssd_combined_fwd`（flashinfer、sglang）——`attention_gdn` 的 chunked prefill 已作为 opt-in SIMT 实现补齐（[docs/attention_gdn](attention_gdn/README.md)），KDA/Mamba 与 chunked Tensor Core 优化待补。
8. **MLA / 稀疏注意力**：`BatchMLAPagedAttentionWrapper`、`flash_mla_with_kvcache`、`fp8_paged_mqa_logits`、`sparse_mla_decode`（flashinfer、sglang）——DeepSeek 类模型推理路线。
9. **投机解码 / LoRA / HyperConnection / Engram**：`build_tree_kernel_efficient`、`verify_tree_greedy`、`chunked_sgmv_lora_shrink_forward`、`fused_moe_lora`、`hc_combine_norm`、`mhc_pre` / `mhc_post`、`engram_gather`（sglang、flashinfer）——服务化与扩展模型特性，按需实现；✅ `chain_speculative_sampling` 已实现（[docs/sampling](sampling/README.md)）。
