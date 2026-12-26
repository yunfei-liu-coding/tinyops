# Embedding 算子

## 算子定义

词表查表（Qwen3 / Qwen3.5 的 `embed_tokens`）：

```
out[i, :] = weight[indices[i], :]
```

- 支持 dtype：`weight` 为 `float32` / `float16` / `bfloat16`；`indices` 为 `int32` / `int64`
- 支持设备：CPU、CUDA（`weight` 与 `indices` 同设备）
- 输入 `weight`：contiguous 2-D 张量 `(vocab, hidden)`
- 输入 `indices`：contiguous 任意 shape 整数张量，取值需在 `[0, vocab)` 内
- 输出：新分配张量，shape 为 `indices.shape + (hidden,)`，dtype / device 与 `weight` 相同

## 接口

- C++/CUDA 实现：[csrc/ops/embedding.cu](../../csrc/ops/embedding.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.embedding(Tensor weight, Tensor indices) -> Tensor`
- Python 封装：[tinyops/ops/embedding.py](../../tinyops/ops/embedding.py)，对外暴露 `tinyops.embedding(weight, indices)`

## 设计思路

- **校验**：`weight` 为 CPU/CUDA、dtype 为 `float32/float16/bfloat16`、2-D 且 contiguous；`indices` 同设备、dtype 为 `int32/int64`、contiguous；`rows == 0` 或 `hidden == 0` 时直接返回空张量。索引值不做逐元素越界检查（避免 host 同步，保证 CUDA Graph 兼容），要求调用方保证 `0 <= indices < vocab`。
- **按字节复制**：`weight` 与输出 dtype 相同，直接按行复制原始字节，无需类型转换：
  - CUDA：一个 block 处理一个 token 行，行字节数为 16 的倍数且指针 16 字节对齐时用 `uint4` 128-bit 向量拷贝，否则按字节拷贝；block 大小按行工作量自适应 `{32, 64, 128, 256}`。
  - CPU：逐行 `std::memcpy`。
- **CUDA 调度**：grid-stride 覆盖 `rows`（上限 65535），`CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步，兼容 CUDA Graph。

## 测试

[tests/test_embedding.py](../../tests/test_embedding.py) 覆盖（共 132 个用例）：

- `2 device × 3 dtype × 2 index_dtype × 6 shape`（含 0-d 索引、`(2, 3, 5)` 多维索引），与 `F.embedding` 逐位一致
- `2 device × 3 dtype × 6 hidden`（`1 / 7 / 8 / 16 / 33 / 1024`，覆盖向量化与尾部路径）
- 空索引、`hidden == 0`、非连续 `weight` / `indices`、不支持的 `weight` / `indices` dtype、非法维度、设备不一致
- `torch.ops.tinyops.embedding` 命名空间直调
- CUDA Graph capture / 多次 replay（3 dtype × 2 index_dtype）、非默认 CUDA stream

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- 词表配置：`vocab=151936, hidden=4096`（Qwen3 / Qwen3.5 规模）
- dtype：`float32` / `float16` / `bfloat16`
- 扫描：token 数 `n ∈ {1, 16, 64, 256, 1024, 4096, 16384}`，与 `F.embedding` 对比
- 指标：访存量 `2 * tokens * hidden * elem_size`（读行 + 写行），纯 gather 无算术

![Embedding benchmark](../../benchmark/embedding/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/embedding/benchmark_results.md)，关键尺寸（`tokens=16,384`）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 0.6565 | 817.8 | 0.6700 | 801.3 | 1.02x |
| float16 | 0.3321 | 808.3 | 0.3329 | 806.3 | 1.00x |
| bfloat16 | 0.3320 | 808.4 | 0.3329 | 806.3 | 1.00x |

结论：大 token 数下达到 ~808–818 GB/s（约 89% 理论带宽），与 PyTorch 原生 `F.embedding` 持平；小 token 数（`<= 64`）主要受 launch 开销影响，与 PyTorch 互有胜负。

### 复现

```bash
python benchmark/embedding/benchmark.py
```
