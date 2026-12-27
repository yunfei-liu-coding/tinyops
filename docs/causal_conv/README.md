# Causal Conv 算子

## 算子定义

token-major 布局下的 depthwise 因果 Conv1d + 激活 + 3 路切分（Qwen3.5 GDN 前置 conv；`dilation > 1` 用于 Qwen4 PLE short conv）：

```
out[b, t, c] = act( sum_{l=0}^{K-1} weight[c, 0, K-1-l] * x[b, t-l*d, c] )
```

其中 `d = dilation`（默认 `1`），`t - l*d < 0` 的位置按 0 处理（左 padding `(K - 1) * d`，输出截断到 `seq`），等价于：

```python
y = F.conv1d(x.transpose(1, 2), weight, padding=(K - 1) * d, dilation=d, groups=C)[:, :, :S].transpose(1, 2)
y = act(y)
q, k, v = torch.split(y, split_sizes, dim=-1)
```

支持两种 prefill 布局（decode 增量路径见 [causal_conv_decode](../causal_conv_decode/README.md)）：

- **padded**（默认）：`x` 为 contiguous `(batch, seq, channels)`，输出 3 个 `(batch, seq, split_sizes[i])`
- **ragged**（传入 `cu_seqlens`）：`x` 为 contiguous `(total_tokens, channels)`，`cu_seqlens` 为 `(batch + 1,)` 的 int32/int64 累积 token 偏移；每段序列在边界处重置卷积历史（等价于对每段单独做 padded conv），输出 3 个 `(total_tokens, split_sizes[i])`。要求 `cu_seqlens[0] == 0`、非递减、`cu_seqlens[-1] == total_tokens`（CPU 路径逐项校验；CUDA 路径由调用方保证，避免 host 同步）

其他约定：

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `weight`：contiguous depthwise 权重 `(channels, 1, kernel)`（与 `nn.Conv1d(groups=channels, bias=False)` 布局一致）
- 输入 `split_sizes`：长度为 3 的非负整数 `(key_dim, key_dim, value_dim)`，和为 `channels`
- 输入 `activation`：`silu`（默认）/ `gelu` / `gelu_tanh`
- 输入 `dilation`：正整数（默认 `1`；Qwen4 PLE short conv 使用 `kernel=4, dilation=3`）
- 输出：3 个新分配的 contiguous 张量，dtype / device 与 `x` 相同
- 精度：卷积累加与激活在 fp32 下计算，最后一次性舍入回输入 dtype

## 接口

- C++/CUDA 实现：[csrc/ops/causal_conv.cu](../../csrc/ops/causal_conv.cu)（padded / ragged / decode 共用同一文件）
- 共享激活函数头文件：[csrc/include/tinyops/activation.h](../../csrc/include/tinyops/activation.h)（`ActFloat<kAct>`）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.causal_conv(Tensor x, Tensor weight, int[] split_sizes, str activation, Tensor? cu_seqlens=None, int dilation=1) -> Tensor[]`
- Python 封装：[tinyops/ops/causal_conv.py](../../tinyops/ops/causal_conv.py)，对外暴露 `tinyops.causal_conv(x, weight, split_sizes, activation="silu", *, cu_seqlens=None, dilation=1, stream=None) -> (q, k, v)`

## 设计思路

- **校验**：`x` 为 3-D `(B, S, C)`（padded）或 2-D `(T, C)`（ragged）且 `C > 0`；`weight` 为 3-D `(C, 1, K)`、`K > 0`、通道数与 `x` 一致、groups 维为 1；`x` / `weight` 同设备、同 dtype、均 contiguous；`split_sizes` 长度为 3、非负且和为 `C`；`activation ∈ {silu, gelu, gelu_tanh}`；`dilation > 0`；ragged 时 `cu_seqlens` 为同设备 contiguous int32/int64 1-D 且长度 ≥ 2；`rows == 0` 时直接返回空输出。
- **CUDA Kernel**：一个 block 处理一个 token 行（grid-stride 覆盖全部行，上限 65535），线程在 channel 维上 stride：
  - 每个 `(row, c)` 沿时间维累加 `K` 个 tap（`x_row[c - l * dilation * C]`，`t - l * dilation < 0` 时按 0 处理，连续 channel 线程合并访存），在 fp32 下累加后应用激活；
  - 根据 channel 所属 split 区间直接写入对应输出张量的连续位置（3 个输出均为 contiguous，下游可直接 reshape/GEMM）；
  - ragged 路径每个 block 对 `cu_seqlens` 做一次设备端二分查找定位所属序列 `b`（`cu[b] <= row < cu[b+1]`）并得到段内偏移 `t = row - cu[b]`，无需 host 同步；
  - block 大小按 `channels` 自适应 `{32, 64, 128, 256}`；使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步，兼容 CUDA Graph。
  - 当前为标量 channel 路径（权重布局 `(C, 1, K)` 使相邻 channel 的权重间隔为 `K`），后续可按 channel 向量化优化。
- **CPU 路径**：padded 按 `(b, t, c, l)` 标量累加；ragged 先校验 `cu_seqlens`（首项为 0、非递减、末项等于 `T`）再按段累加，fp32 计算激活后写回对应输出 split。

## 测试

[tests/test_causal_conv.py](../../tests/test_causal_conv.py) 覆盖 padded 路径（共 148 个用例）：

- `2 device × 3 dtype × 3 activation × 5 组 (x_shape, split_sizes, kernel)`，与 `F.conv1d + act + split` 的 fp32 参考实现对比，校验 3 个输出均 contiguous 且输入未被修改
- 默认 activation 为 `silu`、`kernel ∈ {1, 2, 3, 4, 7}` 各尺寸
- 因果性验证：扰动未来 token 不影响历史位置输出
- 空 batch / 空 seq、零宽 split、非连续 `x` / `weight`、各类非法输入（维度、通道数、groups、kernel=0、split 长度/负值/求和不匹配、非法 activation、dtype/device 不一致）
- `torch.ops.tinyops.causal_conv` 命名空间直调
- CUDA Graph capture / 多次 replay、非默认 CUDA stream

[tests/test_causal_conv_dilation.py](../../tests/test_causal_conv_dilation.py) 覆盖 dilation 扩展（padded / ragged / decode 一致性）：

- `2 device × 3 dtype × 6 组 (x_shape, split_sizes, kernel, dilation)`（含 `(4,3)`、`(3,2)`、`(2,4)`、`(4,1)`）padded 路径与 `F.conv1d(dilation=d, padding=(K-1)*d)` 参考对比
- `2 device × 3 dtype × 3 activation` 组合
- `2 device × 3 dtype × 5 组 (kernel, dilation)`（`(4,3)`、`(3,2)`、`(4,1)`、`(2,4)`、`(5,3)`）逐 token `causal_conv_decode(dilation=d)` 与 `causal_conv(dilation=d)` prefill 输出一致
- `2 device × 3 dtype × 2 组` ragged 分段（段边界重置历史、dilation 跨段不串扰）
- `2 device × 3 dtype × 3 组` decode `state_indices` state pool（未使用槽位不变、state 原地左移）
- 校验（`dilation <= 0`、decode state 长度不等于 `(K-1)*dilation`）、CUDA Graph capture/replay（padded 与 decode）、非默认 stream、`tests/test_stream_arg.py` 显式 `stream=` 用例

[tests/test_causal_conv_ragged_decode.py](../../tests/test_causal_conv_ragged_decode.py) 覆盖 ragged 路径（decode 部分见 `causal_conv_decode` 文档）：

- `2 device × 3 dtype × 3 activation × 7 组 (lengths, split_sizes, kernel)`（含空段、单段、长 kernel），与分段 padded 参考对比
- int64 `cu_seqlens`、单段结果等价 padded、段边界处卷积历史重置、`torch.ops` 直调
- 校验（维度、cu_seqlens dtype/device/contiguous/形状/首项非零/递减/末项不等于 T）
- CUDA Graph capture / 多次 replay、非默认 stream 与显式 `stream=` 参数

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- dtype：`float32` / `float16` / `bfloat16`
- 形状：`x=(1, seq, 8192)`，`weight=(8192, 1, 4)`，`split=(2048, 2048, 4096)`，`seq ∈ {1, 16, 64, 256, 1024, 4096}`，与 PyTorch `conv1d + silu + split` 组合实现对比
- 指标：访存量 `2 * numel * elem_size + channels * kernel * elem_size`（读 x/weight、写 out），算力按 `2*K + 4 = 12 FLOPs/elem` 估算

![Causal Conv benchmark](../../benchmark/causal_conv/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/causal_conv/benchmark_results.md)，关键尺寸（`seq=4,096, channels=8192`）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 0.3514 | 764.3 | 1.4674 | 183.0 | 4.18x |
| float16 | 0.2917 | 460.4 | 0.5924 | 226.7 | 2.03x |
| bfloat16 | 0.2931 | 458.1 | 1.1238 | 119.5 | 3.83x |

结论：融合后 fp32 达到 ~764 GB/s，比 PyTorch `conv1d + silu + split` 组合实现快 4.2x；fp16/bf16 快 2.0–3.8x（当前为标量 channel 路径，后续可按 channel 向量化提升低精度带宽）。

### 复现

```bash
python benchmark/causal_conv/benchmark.py
```
