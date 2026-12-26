# masked_embedding_lookup 算子

## 算子定义

融合 `masked_scatter(embedding(weight, ids), mask, visual)` 为单次查表（Qwen3-VL / Qwen3.5 视觉 token 注入文本 embedding）。对 `indices` 按行主序展平后的每个 token 位置 `r`：

```
out[r, :] = source[k, :]           if mask[r]
          = weight[indices[r], :]  otherwise
```

其中 `k` 为 `mask` 中位于 `r` 之前的 `True` 个数（mask 为 True 的行依次取 `source` 的连续行）。

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `weight`：contiguous 2-D `(vocab, hidden)`
- 输入 `indices`：contiguous int32/int64，任意 shape（含 0-d）；`mask == False` 位置的索引须在 `[0, vocab)`
- 输入 `mask`：contiguous bool，形状与 `indices` 相同
- 输入 `source`：contiguous 2-D `(num_selected, hidden)`，同 dtype / 同设备；行数不少于 `mask` 中 `True` 的个数（允许富余行）
- 输出：新分配 contiguous 张量，shape 为 `indices.shape + (hidden,)`，dtype / device 同 `weight`

与两步实现 `masked_scatter(embedding(weight, ids), mask, visual)` 完全等价（逐位一致），但省去中间 embedding 张量的全量写回与再读取。

## 接口

- C++/CUDA 实现：[csrc/ops/masked_embedding_lookup.cu](../../csrc/ops/masked_embedding_lookup.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.masked_embedding_lookup(Tensor weight, Tensor indices, Tensor mask, Tensor source) -> Tensor`
- Python 封装：[tinyops/ops/masked_embedding_lookup.py](../../tinyops/ops/masked_embedding_lookup.py)，对外暴露 `tinyops.masked_embedding_lookup(weight, indices, mask, source, *, stream=None)`

## 设计思路

- **校验**：`weight` 为 2-D、浮点 dtype、contiguous；`indices` 为 int32/int64、contiguous；`mask` 为 bool 且形状与 `indices` 相同；`source` 为 2-D、同 dtype / 同设备 / contiguous、`hidden` 与 `weight` 一致；`indices` / `mask` 与 `weight` 同设备。CUDA 路径不检查 `source` 行数与索引范围（避免 host 同步，保证 CUDA Graph 兼容），由调用方保证；CPU 路径逐项检查并报错。`numel == 0` 或 `hidden == 0` 直接返回空输出。
- **CUDA 两阶段**：
  1. `ComputeLookupRowIndexKernel`：单 block 对展平后的 `mask` 做前缀和，写出每行的源行号 `row_idx[r]`（`mask[r]` 为 True 时为 `k`，否则为 `-1`）；
  2. `MaskedEmbeddingLookupKernel<index_t, kThreads>`：每行一个 block（grid-stride，上限 65535），`row_idx[r] >= 0` 时从 `source[row_idx[r]]` 拷贝、否则从 `weight[indices[r]]` 拷贝；行字节数为 16 的倍数且 16B 对齐时使用 `uint4` 128-bit 向量拷贝，否则字节拷贝。
- **CPU 路径**：逐行顺序拷贝（`memcpy`）。
- **CUDA 调度**：`CUDAGuard` + 当前 stream，无 host 同步，兼容 CUDA Graph。

## 测试

[tests/test_masked_embedding_lookup.py](../../tests/test_masked_embedding_lookup.py) 覆盖（共 91 个用例）：

- `2 device × 3 dtype × 7 组 (indices_shape, hidden)`（含 1-D / 2-D / 3-D / 0-d、非 16B 对齐 `hidden=17`、向量化 `hidden=128`、`hidden=1`），与 `masked_scatter(embedding(...))` 参考逐位一致
- `mask` 全 False / 全 True / 50%，`indices` int32 / int64
- 空 token（`(0, 5)`、`(2, 0)`）、`hidden == 0`、输入未被修改且输出不别名 `weight` / `source`
- 校验（contiguous、维度、dtype、mask 形状、source 行数不足、索引越界、设备不一致）
- `torch.ops.tinyops.masked_embedding_lookup`、CUDA Graph capture / 多次 replay、非默认 stream 与显式 `stream=`

## Benchmark

脚本：[benchmark/benchmark.py](../../benchmark/masked_embedding_lookup/benchmark.py)，结果：[benchmark_results.md](../../benchmark/masked_embedding_lookup/benchmark_results.md)、[benchmark.png](../../benchmark/masked_embedding_lookup/benchmark.png)。

配置：`seq_len ∈ {512, 2048, 8192}`，`hidden=2048`，`vocab=151936`，25% 视觉 token，RTX 3080 Ti，对比 `masked_scatter(embedding(weight, ids), mask, visual)`：

| seq_len | f32 ours / torch | f16 ours / torch | bf16 ours / torch |
|---:|---|---|---|
| 512 | 0.0201 ms (4.41x) / 0.0886 ms | 0.0119 ms (5.74x) / 0.0685 ms | 0.0200 ms (3.45x) / 0.0689 ms |
| 2048 | 0.0570 ms (4.61x) / 0.2630 ms | 0.0366 ms (5.42x) / 0.1982 ms | 0.0366 ms (5.41x) / 0.1983 ms |
| 8192 | 0.1995 ms (4.77x) / 0.9516 ms | 0.1181 ms (5.91x) / 0.6975 ms | 0.1179 ms (5.92x) / 0.6978 ms |

大尺寸 fp32 达 ~757 GB/s（~83% HBM 峰值），较两步组合实现快 3.5–5.9x。

### 复现

```bash
python benchmark/masked_embedding_lookup/benchmark.py
```
