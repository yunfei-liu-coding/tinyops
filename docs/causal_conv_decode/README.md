# causal_conv_decode 算子

## 算子定义

`causal_conv` 的单 token 增量 decode 路径（Qwen3.5 GDN prefill 后的逐 token 推理；`dilation > 1` 用于 Qwen4 PLE short conv）：维护每通道最近 `(K - 1) * dilation` 步输入的 conv state，做一次因果卷积 + 激活 + 3 路切分，并原地左移更新 state：

```
state_len = (K - 1) * d,  d = dilation
out[b, c] = act( sum_{j=0}^{K-2} weight[c, 0, j] * conv_state[s, c, j * d]
               + weight[c, 0, K-1] * x[b, c] )
conv_state[s, c, 0..state_len-2] = conv_state[s, c, 1..state_len-1]
conv_state[s, c, state_len-1]    = x[b, c]
```

其中 `s = state_indices[b]`（未提供 `state_indices` 时为 `b`），state 按时间顺序存储（最旧在前），所以从零 state 开始逐 token 喂入与整段 `causal_conv` prefill 的结果一致（fp32 累加）。

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `x`：contiguous `(batch, channels)` 或 `(batch, 1, channels)`
- 输入 `conv_state`：contiguous `(num_slots, channels, (kernel - 1) * dilation)`，同 dtype / 同设备，**原地更新**
- 输入 `weight`：contiguous depthwise 权重 `(channels, 1, kernel)`
- 输入 `split_sizes`：长度为 3 的非负整数，和为 `channels`
- 输入 `activation`：`silu`（默认）/ `gelu` / `gelu_tanh`
- 输入 `dilation`：正整数（默认 `1`）
- 输入 `state_indices`（可选）：`(batch,)` 的 int32/int64 槽位索引，取值 `[0, num_slots)`
- 输出：3 个新分配的 contiguous 张量，shape 分别为 `(batch, split_sizes[i])`（输入 3-D 时为 `(batch, 1, split_sizes[i])`）
- `kernel == 1` 时 state 长度为 0，无历史、无更新

## 接口

- C++/CUDA 实现：[csrc/ops/causal_conv.cu](../../csrc/ops/causal_conv.cu)（与 padded / ragged `causal_conv` 共用）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.causal_conv_decode(Tensor x, Tensor conv_state, Tensor weight, int[] split_sizes, str activation, Tensor? state_indices=None, int dilation=1) -> Tensor[]`
- Python 封装：[tinyops/ops/causal_conv.py](../../tinyops/ops/causal_conv.py)，对外暴露 `tinyops.causal_conv_decode(x, conv_state, weight, split_sizes, activation="silu", *, state_indices=None, dilation=1, stream=None) -> (q, k, v)`

## 设计思路

- **校验**：`x` 为 2-D `(B, C)` 或 3-D `(B, 1, C)`、contiguous；`weight` 规则同 `causal_conv`；`dilation > 0`；`conv_state` 为 3-D `(num_slots, C, (K - 1) * dilation)`、同 dtype / 设备 / contiguous；`state_indices` 为同设备 contiguous int32/int64 1-D `(batch,)`；无 `state_indices` 时要求 `num_slots >= batch`；`batch == 0` 直接返回空输出。
- **CUDA Kernel（`CausalConvDecodeKernel<T, kAct, kThreads>`）**：一个 block 处理一个 batch 行（grid-stride，上限 65535），线程在 channel 维 stride：
  - 每个 `(b, c)` 从 `state[slot, c, j * dilation]` 读 `K - 1` 个历史值并与 `x[b, c]` 一起在 fp32 下累加，应用激活后按 split 区间写入对应输出；
  - 同线程内先读后写原地左移 state（`st[j] = st[j+1]`，`st[state_len-1] = x`），无跨线程依赖；
  - `state_indices` 在设备端读取（`LoadDeviceIndex`），因此槽位映射变化时同一 CUDA Graph 可直接 replay；
  - block 大小按 `channels` 自适应 `{32, 64, 128, 256}`；`CUDAGuard` + 当前 stream，无 host 同步。
  - CUDA 路径不检查 `state_indices` 取值范围（保持无 host 同步），由调用方保证；CPU 路径会检查并报错。
- **CPU 路径**：逐 `(b, c)` 标量累加并更新 state。

## 测试

[tests/test_causal_conv_ragged_decode.py](../../tests/test_causal_conv_ragged_decode.py)（与 ragged `causal_conv` 合计 266 个用例），decode 部分覆盖：

- `2 device × 3 dtype × 3 activation × 多组 (batch, channels, split_sizes, kernel)`，逐 token decode 与 `causal_conv` prefill 输出一致
- 3-D `(B, 1, C)` 输入、state 期望值逐元素核对、`kernel == 1` 无状态
- state pool + `state_indices`（int32/int64、未使用槽位保持不变）、`state_indices` 槽位轮换
- prefill 后接 decode（从 prefill 末尾构造初始 state 继续 decode 与整段 prefill 一致）、空 batch
- 校验（x 维度 / contiguous、conv_state 维度 / 通道 / state 长度、state_indices 形状 / dtype / 槽位越界）
- `torch.ops.tinyops.causal_conv_decode` 直调
- CUDA Graph capture 后每步更换 `state_indices` 多次 replay（用逐 step 状态机参考核对输出与最终 state）、非默认 stream 与显式 `stream=` 参数
- dilation 扩展见 [docs/causal_conv](../causal_conv/README.md)：`tests/test_causal_conv_dilation.py` 覆盖 `dilation ∈ {1,2,3,4}` 的逐 token decode 与 prefill 一致性、state pool、`dilation <= 0` 与 state 长度 `(K-1)*dilation` 校验

## Benchmark

脚本：[benchmark/benchmark.py](../../benchmark/causal_conv_decode/benchmark.py)，结果：[benchmark_results.md](../../benchmark/causal_conv_decode/benchmark_results.md)、[benchmark.png](../../benchmark/causal_conv_decode/benchmark.png)。

配置：`channels=8192`，`split=(2048, 2048, 4096)`，`kernel=4`，`batch ∈ {1, 8, 32, 128}`，RTX 3080 Ti，对比 PyTorch 参考实现（读 state 拼接卷积 + silu + split + state 左移拷贝）：

| batch | f32 ours / torch | f16 ours / torch | bf16 ours / torch |
|---:|---|---|---|
| 1 | 0.0239 ms (1.48x) / 0.0353 ms | 0.0239 ms (1.66x) / 0.0397 ms | 0.0197 ms (1.85x) / 0.0366 ms |
| 8 | 0.0239 ms (1.38x) / 0.0330 ms | 0.0241 ms (2.89x) / 0.0697 ms | 0.0200 ms (1.93x) / 0.0385 ms |
| 32 | 0.0241 ms (2.84x) / 0.0687 ms | 0.0285 ms (6.85x) / 0.1956 ms | 0.0202 ms (2.56x) / 0.0517 ms |
| 128 | 0.0602 ms (2.09x) / 0.1257 ms | 0.0473 ms (16.30x) / 0.7720 ms | 0.0414 ms (2.00x) / 0.0830 ms |

小 batch 受 launch 延迟主导（~0.02–0.024 ms）；大 batch 下 fp32 达 ~560 GB/s，较 torch 组合实现快 1.4–16.3x。

### 复现

```bash
python benchmark/causal_conv_decode/benchmark.py
```
