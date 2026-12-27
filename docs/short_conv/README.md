# short_conv 算子

## 算子定义

Qwen4 PLE 的 short-conv 系列算子（dilated depthwise causal conv + sliding state pool），语义对齐 sglang `kernels/ops/mamba/qwen4_short_conv.py` 的 `fused_qwen4_short_conv_state`、`fused_qwen4_varlen_conv`、`fused_qwen4_verify_conv`（激活在 tinyops 中融合，对应 sglang 卷积后外部 `F.silu`）。模型配置：`ple_conv_kernel_size=4`、`dilation = ngram_size = 3`（`state_len = (K - 1) * dilation = 9`）、`channels = hidden_size * hc_count = 2560 * 4 = 10240`。

三个算子共享 state pool 约定：

- `state`：contiguous `(num_slots, channels, state_len)`，按时间顺序存储（最旧在前）
- `state_indices`：`(requests,)` int32/int64 槽位索引；**slot 0 为 CUDA Graph padding 保留槽，只读不写**（`slot != 0` 时才回写 state）
- `state_len` 上限 16（与 sglang 的寄存器窗口一致）
- 低精度舍入边界与 sglang 对齐：从 state 读取历史值时先 round 到 `x` 的 dtype；卷积累加在 fp32 中完成，结果先 round 到 `x` dtype 再做激活，激活结果再 round 后写入输出；state 写回值属于拷贝/cast，逐位精确

### short_conv_state

decode 快速路径的状态准备：把选中槽位的 state 与当前 token 拼成卷积输入，并原地推进真实槽位。

```
conv_input[b, c, :state_len] = state[state_indices[b], c, :]
conv_input[b, c, state_len]  = x[b, c]
state[slot, c, 0..state_len-2] = state[slot, c, 1..state_len-1]   # slot != 0
state[slot, c, state_len-1]    = x[b, c]                          # slot != 0
```

- `x`：contiguous `(batch, channels)`，`state` 同 dtype、同设备（`1 <= state_len <= 16`）
- 输出：新分配的 contiguous `(batch, channels, state_len + 1)`，`state` 原地更新（slot 0 不变）
- `batch == 0` 返回空 `(0, channels, state_len + 1)` 张量

### short_conv_varlen

packed varlen 深度可分离因果卷积（带 dilation）+ 激活 + 主/跟踪 state 写回，用于 prefill / chunked prefill：

```
out[t, c] = act( sum_{j=0}^{K-1} weight[c, 0, j] * history(req, off - (K - 1 - j) * dilation, c) )
history(req, col, c) = state[state_indices[req], c, state_len + col]   # col < 0
                     = x[query_start_loc[req] + col, c]                # col >= 0
```

其中 `t` 为 packed token 下标，`req = req_indices[t]`，`off = token_offsets[t]`，`state_len == (K - 1) * dilation ∈ [1, 16]`。

卷积完成后，对每个非空 request（`length = query_start_loc[r+1] - query_start_loc[r] > 0`）：

```
state[slot, c, :] = 该 request 的 [旧 state, x[seq]] 中最后 state_len 个输入   # slot != 0
```

- 可选 `track_indices` / `track_offsets`（必须成对提供）：对每个 request，把同一窗口（`offset = track_offsets[r]`，越界部分仍取主槽旧 state）写入 `track_indices[r]` 槽位（`!= 0` 时），用于 radix / 多分支 state 缓存
- `state` dtype 可等于 `x` dtype 或 `float32`（读取时 round 到 `x` dtype，写回时 cast 到 `state` dtype）
- `query_start_loc`：contiguous `(requests + 1,)` int32/int64，`query_start_loc[0] == 0`、非递减、末项等于 `tokens`；`req_indices` / `token_offsets`：contiguous `(tokens,)` int32/int64
- 索引取值范围的 host 校验仅在 CPU 路径进行（CUDA 路径保持无 host 同步，由调用方保证）
- `activation`：`silu`（默认）/ `gelu` / `gelu_tanh`
- 输出：新分配的 contiguous `(tokens, channels)`；`state` 原地更新（主槽 + 跟踪槽）

### short_conv_verify

MTP 草稿验证卷积：对 `requests` 个 request × `width` 个草稿步做 dilated 因果卷积、激活、残差相加与 valid 掩码，并可选写出每步的 state 窗口到 intermediate cache（用于后续 rollback / commit）。主 state 不被修改。

```
conv[r, c, s] = sum_{j=0}^{K-1} weight[c, 0, j] * history(r, s + j * dilation, c)
history(r, col, c) = state[state_indices[r], c, col]          # col < state_len
                   = x[r * width + (col - state_len), c]       # col >= state_len
conv_r      = round_x(conv)
activated   = round_x(act(conv_r))
out[r * width + s, c] = valid[r * width + s] ? cast(activated + residual[r * width + s, c]) : 0
```

其中 `state_len == (K - 1) * dilation ∈ [0, 16]`，`1 <= width <= 32`，`x` / `residual` 为 `(requests * width, channels)`，`valid` 为 bool `(requests * width,)`。

提供 `intermediate`（contiguous 4-D `(rows, cache_width, channels, state_len)`，`rows >= requests`、`cache_width >= width`，dtype 为 `x` dtype 或 `float32`）时，对每个 request `r`（cache 行 `cache_row = intermediate_state_indices[r]` 或默认 `r`）和 step `s < width` 写入消费完第 `s` 步后的 state 窗口：

```
intermediate[cache_row, s, c, k] = history(r, s + 1 + k, c)     # k ∈ [0, state_len)
```

invalid step 写入全 0；未写区域保持原值。`intermediate_state_indices` 需要同时提供 `intermediate`。`state_len == 0` 时不写 intermediate。

- `activation`：`silu`（默认）/ `gelu` / `gelu_tanh`
- 输出：新分配的 contiguous `(requests * width, channels)`

## 接口

- C++/CUDA 实现：[csrc/ops/short_conv.cu](../../csrc/ops/short_conv.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.short_conv_state(Tensor state, Tensor state_indices, Tensor x) -> Tensor`
  - `torch.ops.tinyops.short_conv_varlen(Tensor x, Tensor weight, Tensor state, Tensor state_indices, Tensor query_start_loc, Tensor req_indices, Tensor token_offsets, int dilation, str activation, Tensor? track_indices=None, Tensor? track_offsets=None) -> Tensor`
  - `torch.ops.tinyops.short_conv_verify(Tensor x, Tensor residual, Tensor weight, Tensor state, Tensor state_indices, Tensor valid, int width, int dilation, str activation, Tensor? intermediate=None, Tensor? intermediate_state_indices=None) -> Tensor`
- Python 封装：[tinyops/ops/short_conv.py](../../tinyops/ops/short_conv.py)
  - `tinyops.short_conv_state(state, state_indices, x, *, stream=None) -> conv_input`
  - `tinyops.short_conv_varlen(x, weight, state, state_indices, query_start_loc, req_indices, token_offsets, dilation, *, activation="silu", track_indices=None, track_offsets=None, stream=None) -> out`
  - `tinyops.short_conv_verify(x, residual, weight, state, state_indices, valid, width, dilation, *, activation="silu", intermediate=None, intermediate_state_indices=None, stream=None) -> out`
- 相关算子：`causal_conv` / `causal_conv_decode`（dilation 扩展，[docs/causal_conv](../causal_conv/README.md)、[docs/causal_conv_decode](../causal_conv_decode/README.md)）、`qwen4_gate_*`（[docs/qwen4_gate](../qwen4_gate/README.md)）、`ngram_embedding_gather`（[docs/ngram_embedding_gather](../ngram_embedding_gather/README.md)）

## 设计思路

- **校验**：三者统一检查 dtype（f32/f16/bf16）、contiguous、设备一致、索引张量 int32/int64、state 形状与 dtype 规则、激活名；`short_conv_state` 要求 `1 <= state_len <= 16`；`short_conv_varlen` 要求 `(K - 1) * dilation ∈ [1, 16]`、`dilation >= 1`、`track_indices` / `track_offsets` 成对；`short_conv_verify` 要求 `(K - 1) * dilation ∈ [0, 16]`、`1 <= width <= 32`、`tokens == requests * width`、`valid` 为 bool、`intermediate` 4-D 且 `rows >= requests`、`cache_width >= width`、尾维等于 `state_len`；CPU 路径额外校验 `state_indices` / `req_indices` / `token_offsets` / `query_start_loc` 值范围，CUDA 路径不检查（无 host 同步）。
- **CUDA Kernel**：
  - `short_conv_state`：2D grid `(min(batch, 65535), CeilDiv(channels, 256))`，每线程负责一个 channel，顺序拷贝 state 行 → `conv_input`、写入 `x`、`slot != 0` 时用 `conv_input` 中的旧值原地左移更新 state（同线程先读后写，无跨线程依赖）。
  - `short_conv_varlen`：conv kernel 2D grid `(min(tokens, 65535), CeilDiv(channels, 256))`，grid-stride 覆盖超长 token；每线程对每个 token 读取 `req_indices` / `token_offsets`，沿 `K` 个 tap 从 state 或 `x` 取历史值（fp32 累加），round 后激活再 round 写出。写回 kernel 2D grid `(min(requests, 65535), CeilDiv(channels, 256))`：每线程先把主槽旧 state（round 到 `x` dtype）缓存到本地 `scalar_t old[16]`，再按窗口公式写主槽与跟踪槽（槽位为 0 时跳过）。
  - `short_conv_verify`：conv kernel 2D grid `(min(tokens, 65535), CeilDiv(channels, 256))`，每线程计算 `(request, step, channel)` 的卷积 + 激活 + 残差 + valid 掩码；intermediate kernel 1D grid-stride 覆盖 `requests * width * channels * state_len` 个元素，按 `((cache_row * cache_width + step) * C + c) * state_len + state_col` 分解索引，从 state 或 `x` 取窗口值并按 `x` dtype → intermediate dtype 逐级 cast，invalid step 写 0。
  - 全部 kernel 使用 `CUDAGuard` + 当前 stream，`TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError())`，无 host 同步，兼容 CUDA Graph。
- **CPU 路径**：标量循环实现相同语义（含值范围校验），fp32 累加与相同的舍入边界。

## 测试

[tests/test_short_conv.py](../../tests/test_short_conv.py)（共 333 个用例）覆盖：

- `short_conv_state`：`2 device × 3 dtype × 4 组 (batch, channels, state_len, slots, num_slots)`（含空 batch、`state_len ∈ {1,9,16}`、slot 0 只读、重复/乱序槽位）；与参考逐位一致（`torch.equal`），校验 `conv_input` 与原地更新的 `state`、slot 0 保持全 0
- `short_conv_varlen`：
  - `2 device × 3 dtype × 2 state dtype（同 dtype / f32）× 4 组 (channels, kernel, dilation, lengths)（含空段、单 request、多 request、空 request）× 2 track（无 / 有）`，验证输出与主/跟踪 state 写回、track 复用主槽旧 state
  - 激活 `silu` / `gelu` / `gelu_tanh`、索引 dtype int32 / int64、非法输入校验（dtype、维度、state_len 范围、`query_start_loc` 首项/递减/末项、索引越界、track 不成对、activation）
- `short_conv_verify`：
  - `2 device × 3 dtype × 2 state dtype × 5 组 (requests, width, channels, kernel, dilation)` 基本路径（含 `state_len=0`、valid 掩码）
  - intermediate：`2 device × 3 dtype × 2 inter dtype（同 dtype / f32）× 2 cache row 模式（默认 r / intermediate_state_indices）× 2 组形状`，校验写回窗口、invalid 行置 0、未写区域保持原值
  - 组合 f32 state + f32 intermediate、4 种 valid 掩码（全 true / 全 false / 交替 / 仅最后一个）、`state_len == 0`、3 种激活、非法输入校验（width 范围、valid dtype、intermediate 维度 / rows / width / 尾维、intermediate_state_indices 缺少 intermediate 等）
- `torch.ops.tinyops.short_conv_state` / `short_conv_varlen` / `short_conv_verify` 命名空间直调
- CUDA Graph capture / 多次 replay（3 个算子各 1 个用例，含 state 快照对比）、非默认 CUDA stream（3 个算子）、超过 65535-block 的 grid-stride（`tokens=70,000` varlen）、`tests/test_stream_arg.py` 显式 `stream=` 用例（3 个算子）

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，912.1 GB/s）
- 形状：`channels=10240`，`kernel=4`，`dilation=3`（`state_len=9`），`activation="silu"`，dtype `float32` / `float16` / `bfloat16`
  - `short_conv_state`：`batch ∈ {1, 4, 16, 64, 256}`，state pool 槽位 `batch + 2`（含 slot 0）
  - `short_conv_varlen`：`tokens ∈ {1, 16, 64, 256, 1024, 4096}`（`tokens <= 4` 单 request，其余 4 个 request 均匀切分，含一个 slot 0 request）
  - `short_conv_verify`：`width=4`，`tokens ∈ {4, 16, 64, 256, 1024, 4096}`（`requests = tokens / 4`），valid 掩码约 1/3 无效
- 对比：PyTorch 组合实现（向量化 `F.conv1d` depthwise，fp32 累加 + `F.silu` + 残差/掩码；varlen 逐 request 构造 `[state, x]` 并写回；state 用 cat + 原地槽位更新）
- 指标：按读写量计算带宽，FLOPs 按 `2*K + 4 = 12 FLOPs/elem` 估算

![short_conv benchmark](../../benchmark/short_conv/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/short_conv/benchmark_results.md)。

关键尺寸：

| 算子 | 尺寸 | float32 ours / torch（speedup） | float16 ours / torch（speedup） | bfloat16 ours / torch（speedup） |
|---|---|---:|---:|---:|
| `short_conv_state` | batch=256 | 1.0081 ms / 1.6027 ms（1.59x） | 0.8906 ms / 1.6452 ms（1.85x） | 0.8775 ms / 1.6095 ms（1.83x） |
| `short_conv_varlen` | tokens=4,096 | 0.7509 ms / 5.3796 ms（7.16x） | 1.0307 ms / 5.5063 ms（5.34x） | 0.8681 ms / 5.5717 ms（6.42x） |
| `short_conv_verify` | tokens=4,096（width=4） | 0.9697 ms / 12.5734 ms（12.97x） | 0.7855 ms / 16.2255 ms（20.66x） | 0.7941 ms / 16.2250 ms（20.43x） |

- `short_conv_verify` 大尺寸达到 908–940 GB/s（fp32，约 99–103% 理论带宽，L2 命中使表观带宽略高于 HBM 峰值）、555–646 GB/s（fp16/bf16），全尺寸比 torch 逐 request `F.conv1d` 组合快 9.3–27.8x（fp32 9–15x，fp16/bf16 20–28x）。
- `short_conv_varlen` 比 torch 逐 request 组合快 5.3–108x；大尺寸 fp32 达 451 GB/s，fp16/bf16 为 164–195 GB/s（当前为标量 channel 路径 + 独立 state 写回 kernel，低精度带宽有进一步向量化空间）。
- `short_conv_state` 比 torch cat/索引赋值组合快 1.6–65x；大尺寸 fp32 达 302 GB/s、fp16/bf16 约 171–173 GB/s（同样为标量 channel 拷贝路径）。
- 小尺寸（batch/tokens <= 16）由 launch 与 state 写回固定开销主导（约 7–18 µs），torch 参考的多次索引/拷贝/conv 调用约 0.11–1.5 ms。

### 复现

```bash
python benchmark/short_conv/benchmark.py
```

## 示例

```python
import torch
import tinyops

T, C, K, d = 16, 10240, 4, 3
L = (K - 1) * d  # 9
x = torch.randn(T, C, device="cuda", dtype=torch.bfloat16)
weight = torch.randn(C, 1, K, device="cuda", dtype=torch.bfloat16)
state = torch.zeros(4, C, L, device="cuda", dtype=torch.bfloat16)
state_indices = torch.tensor([1], dtype=torch.int64, device="cuda")
cu = torch.tensor([0, T], dtype=torch.int64, device="cuda")
req = torch.zeros(T, dtype=torch.int64, device="cuda")
off = torch.arange(T, dtype=torch.int64, device="cuda")

out = tinyops.short_conv_varlen(x, weight, state, state_indices, cu, req, off, d)
# state[1] 已被写回为最后 L 个输入

conv_input = tinyops.short_conv_state(state, state_indices, x[0])
# decode 路径：conv_input (1, C, L+1)，state[1] 左移推进

residual = torch.randn(8 * 4, C, device="cuda", dtype=torch.bfloat16)
xv = torch.randn(8 * 4, C, device="cuda", dtype=torch.bfloat16)
valid = torch.ones(8 * 4, dtype=torch.bool, device="cuda")
si = torch.arange(1, 9, dtype=torch.int64, device="cuda")
inter = torch.zeros(10, 5, C, L, device="cuda", dtype=torch.bfloat16)
verify_out = tinyops.short_conv_verify(
    xv, residual, weight, state, si, valid, width=4, dilation=d, intermediate=inter
)
```
