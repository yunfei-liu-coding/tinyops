# 算子规划与 pi0.5 实现优先级

本文档汇总 pi0.5 的算子需求与实现优先级，以及参考仓库 `hpc-ops` / `phyai` 的算子规划清单。已实现算子的接口、公式与文档见 [README](../README.md#已实现算子)。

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
| Attention（causal GQA prefill/decode、视觉 varlen） | `attention_prefill` / `attention_decode` | ✅ prefill 已实现（padded/ragged，causal/non-causal，GQA，`head_dim ∈ {32,64,128,256}`；fp16/bf16 走 `mma.m16n8k16` Tensor Core 路径，fp32 走 SIMT）；decode 已实现（paged KV cache + GQA + split-K，兼容 CUDA Graph）；视觉 varlen 复用 prefill ragged 路径 |
| GatedRMSNorm | `rmsnorm_silu_mul` | ✅ 已实现：`rmsnorm(x, weight, eps) * silu(gate)`（fp32 归约/门控后 cast） |
| GDN q/k L2 normalize | `l2_norm` | ✅ 已实现（per-head 最后一维 L2 归一化，`eps=1e-6`，fp32 归约） |
| GDN 前置 causal conv | `causal_conv` / `causal_conv_decode` | ✅ 已实现（depthwise 因果 Conv1d，`kernel=4`，激活 + 3 路 split q/k/v；padded `(B,S,C)` + ragged `(T,C)` + `cu_seqlens`；decode 单 token 增量更新 `conv_state` 并支持 state pool / CUDA Graph） |
| Full attention 输出门控 | `sigmoid_gate_mul` | ✅ 已实现：`y = x * sigmoid(gate)`（fp32 计算后 cast） |
| Gated residual | `gated_residual` | ✅ 已实现：`residual + out * gate`（等价 `torch.addcmul`，支持广播） |
| GDN 核心 | `attention_gdn` | ✅ 已实现：融合 q/k L2 norm、gate/beta、scale 与 state pool/indices 的 recurrent kernel（prefill padded/ragged 与 decode 统一；chunked prefill 为后续优化） |
| Conv3d patch embed | `patch_embed` | ✅ 已实现：展平 patches（Conv3d 2×16×16）走 GEMM；2-D 图像（Conv2d 14×14 stride 14）走 im2col + GEMM |
| Bilinear pos embed | `bilinear_pos_embed` | ✅ 已实现：4 角索引 + 权重加权 gather（fp32 累加，单次舍入） |
| DeepStack 注入 | `deepstack_add` / `masked_scatter` | ✅ 已实现：按视觉 token 行掩码注入（scatter / add，支持 inplace） |
| MoE 路由与专家 GEMM | — | ❌ 需 `topk` / `count_and_gather` / grouped GEMM / `fused_moe` |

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
    - prefill：✅ 已实现 `attention_prefill`（padded `(B,Hq,Sq,D)` / ragged `(Tq,Hq,D)` + `cu_seqlens`，GQA，`is_causal` 右下角对齐，`head_dim ∈ {32,64,128,256}`，fp32/fp16/bf16，FlashAttention 风格 online-softmax，fp32 累加）。fp16/bf16 使用 `mma.sync.m16n8k16` Tensor Core 路径（P 寄存器直通 PV、O 寄存器 rescale、GQA 多 query head 共享 KV tile、8-warp CTA 自适应），达到 12–37 TFLOPS（torch SDPA 的 0.60–0.83x）；fp32 为 SIMT 路径（与 torch 持平/略优）。`ldmatrix`、`D = 256` 的 KV 共享等进一步优化留作后续。
    - decode：✅ 已实现 `attention_decode`（paged KV cache `(num_blocks, Hk, block_size, D)` + `block_table` / `seq_lens`，GQA，FlashDecoding 风格 split-K，fp32 累加，兼容 CUDA Graph；见 [docs/attention_decode](../attention_decode/README.md)）。
    - 视觉塔：varlen block-diagonal attention（`cu_seqlens` 分段，`causal=False`），可直接复用 `attention_prefill` 的 ragged 路径。
12. ✅ GDN 核心 `attention_gdn`（已实现）：
    - prefill：当前与 decode 共用融合 recurrent kernel（padded `(B,S,H,D)` / ragged `(T,H,D)` + `cu_seqlens`），融合 q/k L2 norm、`g = -exp(A_log) * softplus(a + dt_bias)`、`beta = sigmoid(b)`、`scale = 1/sqrt(head_dim)`，输出 `o` 与 final state；状态常驻寄存器，无全局中间缓冲。chunked gated delta rule（chunk=64）prefill kernel 留作后续性能优化。
    - decode：单 token recurrent 更新 `state(B, HV, D, D)`（fp32，value 维在前），支持 state pool / `state_indices` / `output_state_indices`、inactive 索引与 CUDA Graph。
13. ✅ 视觉相关：
    - `patch_embed`（Conv3d 2×16×16 展平 patches 走 GEMM；2-D 图像走 im2col + GEMM + bias）。
    - `bilinear_pos_embed`（四角索引 + 权重加权 gather）。
    - `deepstack_add` / `masked_scatter`（视觉 token 与 DeepStack 特征注入文本隐藏状态，支持 inplace）。
    - `mrope_cos_sin`（3-D interleaved M-RoPE cos/sin 生成，支持 2-D 位置与 partial rotary）。
14. ✅ P1 补充：
    - `causal_conv` 扩展 ragged `cu_seqlens` 路径（每段重置卷积历史，CUDA 端二分定位段、无 host 同步）与 `causal_conv_decode`（单 token 增量状态更新 + state pool，CUDA Graph 兼容）。
    - `masked_embedding_lookup`（融合 embedding 查表 + 视觉 token 注入，等价 `masked_scatter(embedding(...), mask, source)`，单趟完成）。
    - pi0.5 `sinusoidal_time_embed`（时间嵌入，配 `linear` + `silu` 构成 time MLP）与 `flow_update`（`y = x + dt * v`）。

**P2：MoE 变体与融合优化**

14. MoE：router softmax / top-k、`count_and_gather` token 重排、grouped GEMM / `fused_moe`（gate_up GEMM + `gated_activation` + down GEMM + 加权归约）。
15. 融合算子：`qk_rmsnorm_rope`（Q/K Norm + RoPE）、`fused_add_rmsnorm`、RoPE + KV cache 写入、attention epilogue 融合 sigmoid gate、`rmsnorm` + 量化等。
16. `lm_head` 大词表 logits GEMM + `fused_sampler`（若需要生成）。
17. FP8 低精度（可选，参考 `hpc-ops` 规划）。

### 最小可用算子集合（按模型）

- **Qwen3 文本（dense）**：`rmsnorm`、`apply_rope`、`gated_activation`（SwiGLU）、`embedding`、GEMM、Attention、`lm_head`。
- **Qwen3-VL 增量**：M-RoPE cos/sin、`patch_embed`、`bilinear_pos_embed`、`layernorm`、`gelu_tanh`、视觉 2D RoPE（复用 `apply_rope`）、varlen attention、merger、`masked_scatter`、`deepstack_add`。
- **Qwen3.5 增量**：`gemma_rmsnorm`、partial M-RoPE（扩展 `apply_rope`）、`sigmoid_gate_mul`、`rmsnorm_silu_mul`、`l2_norm`、`causal_conv`、GDN 核心（`attention_gdn`，已实现 recurrent 版）、`gated_residual`、原生 ViT 相关算子。
- **MoE 变体增量**：`topk` router、token 重排、grouped GEMM / `fused_moe`。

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
| Communication | `fuse_allreduce_rmsnorm_high_throughput`、`fuse_allreduce_rmsnorm_low_latency` | AllReduce + Residual Add + RMSNorm 融合（高吞吐 multicast / 低延迟 Lamport P2P） | BF16 |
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
