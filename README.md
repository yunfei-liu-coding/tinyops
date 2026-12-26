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
| `causal_conv` | `causal_conv(x, weight, split_sizes, activation="silu") -> (q, k, v)` | `out[b,t,c] = act(sum_l weight[c,0,K-1-l] * x[b,t-l,c])`（depthwise 因果 Conv1d + 3 路切分） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/causal_conv](docs/causal_conv/README.md) |
| `attention_gdn` | `attention_gdn(q, k, v, a, b, a_log, dt_bias, *, scale=None, use_qk_l2norm=True, l2norm_eps=1e-6, initial_state=None, output_state=None, cu_seqlens=None, state_indices=None, output_state_indices=None) -> (out, state)` | Gated DeltaNet 核心：`g = -exp(a_log)*softplus(a+dt_bias); S = exp(g)*S + sigmoid(b)*(v - S@k)@k^T; o = scale*(S@q)`（支持 padded/ragged、state pool） | float32 / float16 / bfloat16（状态 fp32） | CPU / CUDA | ✅ | [docs/attention_gdn](docs/attention_gdn/README.md) |
| `layernorm` | `layernorm(x, weight, bias, eps=1e-5) -> y` | `y = (x - mean(x)) * rsqrt(var(x) + eps) * weight + bias` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/layernorm](docs/layernorm/README.md) |
| `adarmsnorm` | `adarmsnorm(x, modulation, eps=1e-6) -> (out, gate)` | `scale, shift, gate = chunk(modulation, 3, -1); out = x * rsqrt(mean(x^2)+eps) * (1+scale) + shift; gate = gate` | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/adarmsnorm](docs/adarmsnorm/README.md) |
| `apply_rope` | `apply_rope(q, k, cos, sin) -> (q_out, k_out)` | `out = x * cos + rotate_half(x) * sin`（NeoX rotate-half，支持 `rotary_dim <= head_dim` partial rotary） | float32 / float16 / bfloat16（cos/sin 可为独立浮点 dtype） | CPU / CUDA | ✅ | [docs/apply_rope](docs/apply_rope/README.md) |
| `embedding` | `embedding(weight, indices) -> y` | `y[..., :] = weight[indices[..., :], :]`（indices 为 int32 / int64） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/embedding](docs/embedding/README.md) |
| `linear` | `linear(x, weight, bias=None) -> y` | `y = x @ weight^T + bias`（CUTLASS GEMM：f16/bf16 Tensor Core + fp32 累加，f32 SIMT） | float32 / float16 / bfloat16 | CPU / CUDA | ✅ | [docs/linear](docs/linear/README.md) |

说明：

- 所有算子均支持非默认 CUDA stream 与 CUDA Graph capture/replay。
- 共享 kernel 辅助头文件：`csrc/include/tinyops/activation.h`（`SiluFloat` / `GeluFloat` / `GeluTanhFloat` 与门控激活枚举）、`csrc/include/tinyops/row_norm.h`（128-bit `RowVecTraits` 与 block 归约 `BlockReduceSum`）。
- `silu` / `gelu` / `gelu_tanh`：elementwise 算子，fp32 用 `float4`、fp16/bf16 用 `uint4`（8 元素）128-bit 向量化，尾部元素在 kernel 内标量处理；`gelu_tanh` 对应 `F.gelu(..., approximate="tanh")`。
- `gated_activation`：输入最后一维为 `2N`，按 `[gate, up]` 拆分；`act(gate)` 先舍入回输入 dtype 再与 `up` 相乘；一个 block 处理一行，block 大小随 `N` 自适应（32/64/128/256）。
- `silu_and_mul`：分离输入版 SwiGLU（Qwen3 / Qwen3.5 的 `gate_proj` / `up_proj` 输出），`gate` / `up` 需同 shape、同 dtype、同设备；elementwise 128-bit 向量化，舍入边界与 `gated_activation` 一致。
- `sigmoid_gate_mul`：Sigmoid 输出门控（Qwen3.5 full attention），`y = x * sigmoid(gate)`，`x` / `gate` 需同 shape、同 dtype、同设备；elementwise 128-bit 向量化，fp32 计算后一次性舍入回输入 dtype。
- `gated_residual`：门控残差 `y = residual + out * gate`（等价 `torch.addcmul`，pi0.5 / Qwen3.5 残差门控），支持广播（如 `gate=(B, 1, H)` 对 `(B, S, H)`）；同 shape 走 128-bit 向量化直接路径，`gate` 仅前导维广播时走向量化行广播快速路径，其余广播走向量化的通用 strided 路径（均不物化广播输入）。
- `rmsnorm` / `gemma_rmsnorm` / `layernorm`：对最后一维归一化，`x` 为 contiguous 张量 `(..., hidden)`，`weight`（`layernorm` 还有 `bias`）为 contiguous 1-D 张量 `(hidden,)`，与 `x` 同 dtype、同设备；归约与仿射在 fp32 下进行；一个 block 处理一行，block 大小随 `hidden` 自适应；`gemma_rmsnorm` 的缩放为 `(1 + weight)`；`layernorm` 采用 mean → var → affine 三趟算法。
- `rmsnorm_silu_mul`：GatedRMSNorm（Qwen3.5 GDN 输出），`x` / `gate` 同 shape、`weight` 为 `(hidden,)`；两趟算法（sum_sq → `x * inv_rms * weight * silu(gate)`），fp32 计算后一次性舍入回输入 dtype。
- `l2_norm`：对最后一维做 L2 归一化（Qwen3.5 GDN per-head q/k），两趟算法（`sum(x^2)` → `x * rsqrt(sum + eps)`），fp32 计算后一次性舍入回输入 dtype。
- `causal_conv`：token-major `(B, S, C)` depthwise 因果 Conv1d + 激活 + 3 路切分（Qwen3.5 GDN 前置 conv），权重 `(C, 1, K)`，`split_sizes` 为 3 个非负宽度（和为 `C`），输出 3 个 contiguous 张量；左 padding `K-1` 实现因果性，激活支持 `silu` / `gelu` / `gelu_tanh`。
- `attention_gdn`：Qwen3.5 GDN 核心（gated delta rule），状态 `(B, HV, D, D)` fp32（value 维在前、key 维在后），支持 GVA（`HV % H == 0`）、padded `(B, S, H, D)` / ragged `(T, H, D)` + `cu_seqlens`、decode state pool（`state_indices` / `output_state_indices`，负索引为 inactive 输出 0）；融合 fp32 q/k L2 norm、`g = -exp(a_log) * softplus(a + dt_bias)`、`beta = sigmoid(b)` 与 `scale = 1/sqrt(D)`；省略 `output_state` 时原地更新 `initial_state`，两者都省略则 `final_state = None`；prefill 与 decode 共用寄存器常驻状态的 recurrent kernel（chunked prefill 为后续优化）。
- `adarmsnorm`：`modulation` 为 contiguous `(..., 3 * hidden)`，最后一维依次为 `[scale | shift | gate]`；调制行按连续分组广播到 `x` 的行（`rows / mod_rows`），`gate` 输出 shape 为 `modulation.shape[:-1] + (hidden,)`。
- `apply_rope`：`q` / `k` 为 contiguous `(..., Hq/Hk, D)`（`D` 为偶数，允许 GQA 不同 head 数），`cos` / `sin` 为 contiguous `q.shape[:-2] + (R,)` 且两半重复；`R == D` 为全量旋转，`R < D` 为 partial rotary（仅旋转前 `R` 通道、尾部原样透传，如 Qwen3.5 `rotary_dim=64 / head_dim=256`）；旋转在 fp32 下计算，支持 fp32 cos/sin 配 bf16 q/k 及 3-D M-RoPE 预计算 cos/sin。
- `embedding`：`weight` 为 contiguous `(vocab, hidden)`，`indices` 为 contiguous int32/int64 任意 shape，输出 `indices.shape + (hidden,)`；按行原始字节拷贝（CUDA 用 `uint4` 128-bit 向量拷贝），要求索引在 `[0, vocab)` 内（不做逐元素越界检查以保证 CUDA Graph 兼容）。
- `linear`：`x` 为 contiguous `(..., K)`，`weight` 为 contiguous `(N, K)`，`bias` 可选 `(N,)`，输出 `x.shape[:-1] + (N,)`；CUDA 路径按 `M = prod(x.shape[:-1])` 与 dtype 分派：极小 M（f16/bf16 `M <= 4`、f32 `M <= 8`）用专用向量化 GEMV kernel；小 M（f16/bf16 `M <= 64`、f32 `M <= 128`）用 CUTLASS `GemmSplitKParallel` 沿 K 切分提升占用率；f16/bf16 中/大 M 用 CUTLASS Tensor Core（`M <= 128` 用 `32x128x32`，更大用 `128x128x32`，fp32 累加，128-bit 对齐要求 `K % 8 == 0`、`N % 8 == 0` 且指针 16B 对齐），fp32 大 M 用 SIMT `128x128x8`；bias 通过输出预填充 + epilogue/reduction `beta=1` 在 fp32 下相加（仅一次输出舍入）；奇数/非对齐 shape 或缺少 CUTLASS 时回退到 fp32 累加的 naive kernel。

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
- 可选：CUTLASS（`linear` 的 CUDA GEMM 后端需要 `3rdparty/cutlass/include`，缺失时自动回退到 naive kernel）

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

当前共 1754 个用例（silu 78 + rmsnorm 73 + gelu 78 + gelu_tanh 78 + gated_activation 133 + gated_residual 118 + silu_and_mul 79 + sigmoid_gate_mul 79 + layernorm 71 + gemma_rmsnorm 75 + rmsnorm_silu_mul 76 + l2_norm 70 + causal_conv 148 + attention_gdn 104 + linear 169 + adarmsnorm 67 + apply_rope 126 + embedding 132），覆盖：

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
├── benchmark/             # 性能测试脚本、结果表与图表（每算子一个子目录）
│   ├── _bench_common.py   # benchmark 共享工具（计时/峰值带宽/绘图/结果表）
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
│   ├── attention_gdn/
│   ├── linear/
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
    ├── attention_gdn/
    ├── linear/
    ├── adarmsnorm/
    ├── apply_rope/
    └── embedding/
```

## 新增算子

1. 在 `csrc/ops/` 下新增 `<op>.cu`，实现 kernel 与入口函数，并在 `csrc/include/tinyops/ops.h` 中声明；
2. 在 `csrc/tinyops.cpp` 中注册 schema 与 CPU/CUDA 实现；
3. 在 `tinyops/ops/<op>.py` 添加 Python 封装并在 `tinyops/ops/__init__.py`、`tinyops/__init__.py` 导出；
4. 在 `tests/` 添加测试，在 `docs/<op>/` 添加 README，在 `benchmark/<op>/` 添加 benchmark 脚本与结果。
