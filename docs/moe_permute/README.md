# moe_permute 算子

## 算子定义

按 expert 重排 token 行（配合 `moe_align_block_size` 的 `sorted_token_ids`）：

```
moe_permute(x, sorted_token_ids, topk):
  num_assignments = x.shape[0] * topk
  out[p] = x[sorted_token_ids[p] // topk]    若 0 <= sorted_token_ids[p] < num_assignments
  out[p] = 0                                 若 sentinel（>= num_assignments）或负 id
```

- `x`：contiguous `(T, ...)`，任意 dtype（按行原始字节拷贝，支持 f32/f16/bf16/int 等），CPU / CUDA
- `sorted_token_ids`：contiguous int32 / int64 1-D `(P,)`，与 `x` 同设备（通常来自 `moe_align_block_size`，长度 `max_blocks * block_size`）
- `topk >= 1`
- 返回新分配的 `(P, ...)`（尾部形状与 dtype 同 `x`）；padding / 负 id 行置零；输入不被修改

## 接口

- C++/CUDA 实现：[csrc/ops/moe.cu](../../csrc/ops/moe.cu)（`MoePermute`）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.moe_permute(Tensor x, Tensor sorted_token_ids, int topk) -> Tensor`
- Python 封装：[tinyops/ops/moe.py](../../tinyops/ops/moe.py)
  - `tinyops.moe_permute(x, sorted_token_ids, topk, *, stream=None) -> permuted`

## 设计思路

- **CPU**：逐行 `std::memcpy`（有效 id）或 `std::memset`（padding / 负 id），行字节数 `row_bytes = prod(x.shape[1:]) * element_size`。
- **CUDA**：每 padded 行一个 block（256 线程，grid-stride 覆盖行）；`row_bytes % 16 == 0` 且 `x` / `y` 指针 16 字节对齐时走 `uint4` 128-bit 向量拷贝（padding 行写 0），否则逐字节回退。无 host 同步、兼容 CUDA Graph。
- **校验**：设备一致、`x.dim() >= 1`、contiguous、`topk >= 1`、`sorted_token_ids` 为 1-D int32/int64 且 contiguous；不校验 id 范围（越界按 padding 处理，负 id 亦置零）。

## 测试

[tests/test_moe.py](../../tests/test_moe.py) 中 `moe_permute` 部分共 31 个用例：

- CPU / CUDA × f32/f16/bf16 × 3 种尾部形状 `()`、`(2,)`、`(2, 3)`，输入混合有效 id、sentinel、负 id，与 torch 参考逐位相等，输入不被修改
- int32 / int64 索引；任意 dtype 字节拷贝（int16）；空行 `x (0, H)`
- 非法输入：非 contiguous、`sorted_token_ids` 非 1-D、float 索引、`topk=0`、0-D 输入
- `tests/test_stream_arg.py` 显式 `stream=` 用例

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- 配置：`hidden=2560`、`sorted_token_ids` 由 `moe_align_block_size(topk_ids, 64, 64)` 生成（`topk=8`），`tokens ∈ {1, 8, 32, 128, 512}`，对比 torch eager 参考（`index_select + masked scatter`）；脚本 [benchmark/moe_permute/benchmark.py](../../benchmark/moe_permute/benchmark.py)

| dtype | tokens=1 ours (ms) | tokens=128 ours (ms) | tokens=512 ours (ms) | tokens=512 GB/s | speedup 范围 |
|---|---:|---:|---:|---:|---:|
| float32 | 0.0533 | 0.0736 | 0.1391 | 899.7 | 4.95–8.85x |
| float16 | 0.0285 | 0.0370 | 0.0667 | 938.5 | 9.34–16.21x |
| bfloat16 | 0.0288 | 0.0373 | 0.1183 | 529.1 | 6.02–18.00x |

说明：fp16/fp32 在大 tokens 下达到 900+ GB/s（接近 HBM 峰值）；bf16 tokens=512 有一次抖动（0.118 ms），其余点约 730–840 GB/s。完整数据见 [benchmark/moe_permute/benchmark_results.md](../../benchmark/moe_permute/benchmark_results.md)。

### 复现

```bash
python benchmark/moe_permute/benchmark.py
```
