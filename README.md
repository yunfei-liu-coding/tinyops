# tinyops

一个小型算子库：手写 C++/CUDA kernel，通过 PyTorch 自定义算子接口（`TORCH_LIBRARY`）注册并暴露为 `tinyops.<op>` / `torch.ops.tinyops.<op>`，不依赖 tvm-ffi。

## 算子列表

### 已实现算子

| 算子 | 签名 | 公式 | 支持 dtype | 支持设备 | CUDA Graph | 文档 |
|---|---|---|---|---|---|---|
| `silu` | `silu(x) -> y` | `y = x / (1 + exp(-x))` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/silu](docs/silu/README.md) |
| `gelu` | `gelu(x) -> y` | `y = 0.5 * x * (1 + erf(x / sqrt(2)))` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/gelu](docs/gelu/README.md) |
| `gated_activation` | `gated_activation(x, activation="silu") -> y` | `gate, up = chunk(x, 2, -1); y = act(gate) * up`，`act ∈ {silu, gelu, gelu_tanh}` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/gated_activation](docs/gated_activation/README.md) |
| `rmsnorm` | `rmsnorm(x, weight, eps=1e-5) -> y` | `y = x * rsqrt(mean(x^2, dim=-1) + eps) * weight` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/rmsnorm](docs/rmsnorm/README.md) |
| `gemma_rmsnorm` | `gemma_rmsnorm(x, weight, eps=1e-6) -> y` | `y = x * rsqrt(mean(x^2, dim=-1) + eps) * (1 + weight)` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/gemma_rmsnorm](docs/gemma_rmsnorm/README.md) |
| `layernorm` | `layernorm(x, weight, bias, eps=1e-5) -> y` | `y = (x - mean(x)) * rsqrt(var(x) + eps) * weight + bias` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/layernorm](docs/layernorm/README.md) |
| `adarmsnorm` | `adarmsnorm(x, modulation, eps=1e-6) -> (out, gate)` | `scale, shift, gate = chunk(modulation, 3, -1); out = x * rsqrt(mean(x^2)+eps) * (1+scale) + shift; gate = gate` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/adarmsnorm](docs/adarmsnorm/README.md) |
| `apply_rope` | `apply_rope(q, k, cos, sin) -> (q_out, k_out)` | `out = x * cos + rotate_half(x) * sin`（NeoX rotate-half） | float32 / float16 / bfloat16（cos/sin 可为独立浮点 dtype） | CPU / CUDA | ✅ | [docs/apply_rope](docs/apply_rope/README.md) |

说明：

- 所有算子均支持非默认 CUDA stream 与 CUDA Graph capture/replay。
- 共享 kernel 辅助头文件：`csrc/include/tinyops/activation.h`（`SiluFloat` / `GeluFloat` / `GeluTanhFloat` 与门控激活枚举）、`csrc/include/tinyops/row_norm.h`（128-bit `RowVecTraits` 与 block 归约 `BlockReduceSum`）。
- `silu` / `gelu`：elementwise 算子，fp32 用 `float4`、fp16/bf16 用 `uint4`（8 元素）128-bit 向量化，尾部元素在 kernel 内标量处理。
- `gated_activation`：输入最后一维为 `2N`，按 `[gate, up]` 拆分；`act(gate)` 先舍入回输入 dtype 再与 `up` 相乘；一个 block 处理一行，block 大小随 `N` 自适应（32/64/128/256）。
- `rmsnorm` / `gemma_rmsnorm` / `layernorm`：对最后一维归一化，`x` 为 contiguous 张量 `(..., hidden)`，`weight`（`layernorm` 还有 `bias`）为 contiguous 1-D 张量 `(hidden,)`，与 `x` 同 dtype、同设备；归约与仿射在 fp32 下进行；一个 block 处理一行，block 大小随 `hidden` 自适应；`gemma_rmsnorm` 的缩放为 `(1 + weight)`；`layernorm` 采用 mean → var → affine 三趟算法。
- `adarmsnorm`：`modulation` 为 contiguous `(..., 3 * hidden)`，最后一维依次为 `[scale | shift | gate]`；调制行按连续分组广播到 `x` 的行（`rows / mod_rows`），`gate` 输出 shape 为 `modulation.shape[:-1] + (hidden,)`。
- `apply_rope`：`q` / `k` 为 contiguous `(..., Hq/Hk, D)`（`D` 为偶数，允许 GQA 不同 head 数），`cos` / `sin` 为 contiguous `q.shape[:-2] + (D,)` 且两半重复；旋转在 fp32 下计算，支持 fp32 cos/sin 配 bf16 q/k。

### pi0.5 算子需求与实现优先级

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
| P1 | Linear / GEMM | `qkv_proj`、`o_proj`、`gate_up_proj`、`down_proj`、`action_in_proj` / `action_out_proj`、`time_mlp`、`multi_modal_projector` | 待实现 |
| P1 | `embedding` | PaliGemma `embed_tokens`（查表后乘 `sqrt(hidden)`） | 待实现 |
| P1 | gated residual（`addcmul`） | action expert 每层两次 `torch.addcmul(residual, out, gate)` | 待实现 |
| P1 | 时间嵌入 / flow update | sinusoidal 时间嵌入、`x_t + dt * v_t` | 待实现 |
| P2 | Attention | PaliGemma prefix self-attn（paged KV cache/mask）+ expert joint attn | 待实现 |
| P2 | Conv2d patch embedding | SigLIP 14×14 stride 14 patch embed + position embedding | 待实现 |

P0 的 8 个逐元素 / 行归约算子已全部落地（本轮新增 6 个：`gelu`、`gated_activation`、`layernorm`、`gemma_rmsnorm`、`adarmsnorm`、`apply_rope`），覆盖了 pi0.5 除线性层、注意力、卷积与少量融合算子之外的全部归一化 / 激活 / RoPE 需求；P1、P2 作为后续实现重点。

### 规划算子（参考 `D:/work2027/hpc-ops`）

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

### 规划算子（参考 `D:/work2027/phyai`）

以下算子清单来自本地参考仓库 `D:/work2027/phyai`（`phyai/src/phyai/kernel/ops/` 的算子注册表与 `phyai-kernel/phyai_kernel/{triton,cuda,iluvatar}` 的 kernel 实现，面向 Physical AI 低延迟推理，支持 NVIDIA / AMD / MetaX / Iluvatar 等多后端）。其中 `rmsnorm`、`gemma_rmsnorm`、`layernorm`、`adarmsnorm`、`gated_activation`（`silu` / `gelu` / `gelu_tanh`）与 `apply_rope`（预计算 cos/sin 路径）已在上方「已实现算子」中落地，下表保留尚未实现的部分：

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

## 使用示例

```python
import torch
import tinyops

# SiLU / GELU
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
y = tinyops.silu(x)
y = tinyops.gelu(x)

# 门控激活（GeGLU，pi0.5 的 gate_up_proj 输出布局 [gate, up]）
fused = torch.randn(1024, 16384, device="cuda", dtype=torch.bfloat16)
y = tinyops.gated_activation(fused, activation="gelu")   # -> (1024, 8192)

# RMSNorm / Gemma RMSNorm / LayerNorm
w = torch.ones(1024, device="cuda", dtype=torch.bfloat16)
y = tinyops.rmsnorm(x, w, eps=1e-5)
y = tinyops.gemma_rmsnorm(x, w, eps=1e-6)
b = torch.zeros(1024, device="cuda", dtype=torch.bfloat16)
y = tinyops.layernorm(x, w, b, eps=1e-5)

# AdaRMSNorm（modulation 最后一维为 3 * hidden：[scale | shift | gate]）
modulation = torch.randn(1, 3 * 1024, device="cuda", dtype=torch.bfloat16)
out, gate = tinyops.adarmsnorm(x, modulation, eps=1e-6)  # gate: (1, 1024)

# RoPE（NeoX rotate-half，q/k 为 (..., heads, head_dim)，cos/sin 为 (..., head_dim)）
q = torch.randn(128, 8, 64, device="cuda", dtype=torch.bfloat16)
k = torch.randn(128, 2, 64, device="cuda", dtype=torch.bfloat16)
cos = torch.ones(128, 64, device="cuda", dtype=torch.float32)
sin = torch.zeros(128, 64, device="cuda", dtype=torch.float32)
q_out, k_out = tinyops.apply_rope(q, k, cos, sin)

# 也可以直接走 PyTorch 算子命名空间
y = torch.ops.tinyops.silu(x)
```

首次调用会自动编译扩展模块（增量构建，产物在 `build/` 目录），之后直接加载。

## 编译与运行

无需 `pip install -e .`：在仓库根目录运行 Python 即可导入 `tinyops`，首次调用算子（或运行测试）时会自动用 `torch.utils.cpp_extension.load` + ninja 编译扩展，产物放在 `build/`，后续为增量构建。修改 C++/CUDA 源码后会自动重编；切换编译器或 CUDA 版本后若报错，删除 `build/` 重新编译即可。

通用要求：

- PyTorch（**CUDA 版**，用于编译 CUDA kernel）
- CUDA Toolkit（`nvcc` 版本需与 PyTorch 的 CUDA 版本匹配）
- `ninja`（`pip install ninja`）
- 支持 C++17 及以上的编译器（Windows 用 MSVC，Ubuntu 用 `g++`）
- 可选：`pytest`（跑测试）、`matplotlib`（跑 docs 里的 benchmark 脚本）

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

当前共 647 个用例（silu 78 + rmsnorm 73 + gelu 78 + gated_activation 133 + layernorm 71 + gemma_rmsnorm 75 + adarmsnorm 67 + apply_rope 72），覆盖：

- 3 种 dtype × CPU / CUDA × 多种 shape（含标量、非对齐/尾部路径、大尺寸）
- 极值/空张量/非法输入校验
- CUDA Graph capture/replay、非默认 stream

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
└── docs/                  # 每个算子一个目录：设计思路、benchmark 脚本/图表/结果
    ├── _bench_common.py   # benchmark 共享工具（计时/峰值带宽/绘图/结果表）
    ├── silu/
    ├── rmsnorm/
    ├── gelu/
    ├── gated_activation/
    ├── layernorm/
    ├── gemma_rmsnorm/
    ├── adarmsnorm/
    └── apply_rope/
```

## 新增算子

1. 在 `csrc/ops/` 下新增 `<op>.cu`，实现 kernel 与入口函数，并在 `csrc/include/tinyops/ops.h` 中声明；
2. 在 `csrc/tinyops.cpp` 中注册 schema 与 CPU/CUDA 实现；
3. 在 `tinyops/ops/<op>.py` 添加 Python 封装并在 `tinyops/ops/__init__.py`、`tinyops/__init__.py` 导出；
4. 在 `tests/` 添加测试，在 `docs/<op>/` 添加 README 与 benchmark。
