# pack_rows / unpad 算子

## 算子定义

变长打包工具（Qwen3-VL 文本侧 ragged prefill，对齐 phyai `pack_rows(valid, *tensors)` 与 `new_zeros(...).index_copy_(0, index, packed)`）：

```
pack_rows(x, mask):
  mask 为 (B, S) bool；按行主序取所有 True 的 (b, s)
  index[k]    = b * S + s                                  (第 k 个有效行的扁平行号, int64)
  cu_seqlens  = [0, len_0, len_0 + len_1, ...]             (int32, 每个 batch 行的有效行数前缀和)
  packed[k]   = x.reshape(B * S, ...)[index[k]]            (N_kept, ...)

unpad(packed, index, padded_shape):
  padded 为全零张量，形状 padded_shape + packed.shape[1:]
  padded.reshape(prod(padded_shape), ...)[index[k]] = packed[k]
```

- `x`：contiguous `(B, S, ...)`，任意 dtype（按行原始字节拷贝，支持 f32/f16/bf16/bool/int 等），CPU / CUDA
- `mask`：contiguous bool `(B, S)`，与 `x` 同设备
- 返回 `(packed, index, cu_seqlens)`：`packed (N_kept, ...)` 与 `x` 尾部形状/dtype/设备一致；`index` int64 `(N_kept,)`；`cu_seqlens` int32 `(B+1,)`，可直接喂给 `attention_prefill` 的 ragged 路径
- `unpad` 输入 `packed (N, ...)`、`index (N,)` int64、`padded_shape`（如 `(B, S)`），输出新分配的全零 padded 张量，未选中行保持 0
- 注意：`N_kept` 依赖 mask 数据，CUDA 输入需要一次 host 同步（与 `torch.nonzero` 相同），因此 `pack_rows` 不支持 CUDA Graph 捕获；`unpad` 形状固定、兼容 CUDA Graph

## 接口

- C++/CUDA 实现：[csrc/ops/pack_rows.cu](../../csrc/ops/pack_rows.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.pack_rows(Tensor x, Tensor mask) -> (Tensor, Tensor, Tensor)`
  - `torch.ops.tinyops.unpad(Tensor packed, Tensor index, int[] padded_shape) -> Tensor`
- Python 封装：[tinyops/ops/pack_rows.py](../../tinyops/ops/pack_rows.py)
  - `tinyops.pack_rows(x, mask, *, stream=None) -> (packed, index, cu_seqlens)`
  - `tinyops.unpad(packed, index, padded_shape, *, stream=None) -> padded`

## 设计思路

- **校验**：`x` 为 CPU/CUDA 上至少 2 维的 contiguous 张量；`mask` 为同设备 contiguous bool `(B, S)`；`unpad` 要求 `index` 为同设备 contiguous int64 `(N,)` 且 `N == packed.size(0)`，`padded_shape` 非空且非负；CPU 路径检查 `index` 范围，CUDA 不做越界检查（避免 host 同步）。
- **CUDA `pack_rows`**：先读取 `N_kept = mask.sum()` 分配输出；单 block 前缀扫描 kernel 按 batch 行分块扫描 `(B, S)`（每块 256 线程），写 `index[k] = b*S + s` 与 `cu_seqlens[b+1]`；随后每行一个 block（grid-stride）按 `index[k]` gather 拷贝，行字节数 16 字节对齐时走 `uint4` 128-bit 向量拷贝，否则逐字节。
- **CUDA `unpad`**：`torch::zeros` 分配输出（图捕获安全），随后每行一个 block 把 `packed[k]` scatter 到 `index[k]`（同样 `uint4` 向量化 + 字节回退）。
- **CPU**：逐行 `std::memcpy`（`unpad` 先 `zeros` 再 scatter 并校验 index 范围）。
- **CUDA 调度**：`CUDAGuard` + 当前 stream，kernel 后检查 `cudaGetLastError()`。

## 测试

[tests/test_pack_rows.py](../../tests/test_pack_rows.py) 覆盖（共 62 个用例）：

- CPU / CUDA × f32/f16/bf16 × 5 组 `(B, S, lengths)` 左 padding mask（含全 False、单行、`S=300 > 256` 跨 chunk 扫描），与 torch `nonzero + index_select + cumsum` 参考逐位对比，并校验输入未被修改
- 2-D `(B, S)`、3-D `(B, S, H)`、4-D `(B, S, 2, 3)` 尾部形状；int32/int64/bool 非浮点 dtype
- 零宽度尾部（`H=0`）、`B=0`、`S=0` 空输入
- `unpad` 与 torch `zeros + index_copy_` 参考对比、未选中行全零、与 `pack_rows` 往返一致、空 packed
- 输入校验（维度、dtype、contiguous、mask 形状、index 长度/dtype、padded_shape 空/负值、CPU index 越界、设备一致）
- `torch.ops.tinyops.pack_rows / unpad`、`unpad` CUDA Graph capture/replay、非默认 stream；`tests/test_stream_arg.py` 增加 `pack_rows` / `unpad` 用例

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- 配置：`B=1, hidden=4096, 75% valid`，`seq ∈ {512, 2048, 8192}`，对比 torch `nonzero + index_select + cumsum`（pack_rows）与 `zeros + index_copy_`（unpad）

`pack_rows`（脚本 [benchmark/pack_rows/benchmark.py](../../benchmark/pack_rows/benchmark.py)）：

| dtype | seq=512 ours (ms) | seq=8192 ours (ms) | speedup 范围 |
|---|---:|---:|---:|
| float32 | 0.1798 | 0.4253 | 1.30–1.54x |
| float16 | 0.1521 | 0.3230 | 1.37–1.83x |
| bfloat16 | 0.1480 | 0.2943 | 1.22–1.74x |

`unpad`（脚本 [benchmark/unpad/benchmark.py](../../benchmark/unpad/benchmark.py)）：

| dtype | seq=512 ours (ms) | seq=8192 ours (ms) | speedup 范围 |
|---|---:|---:|---:|
| float32 | 0.0330 | 0.4072 | 1.00–1.06x |
| float16 | 0.0165 | 0.2090 | 1.11–1.38x |
| bfloat16 | 0.0162 | 0.2091 | 1.11–1.38x |

完整数据见 [pack_rows benchmark_results.md](../../benchmark/pack_rows/benchmark_results.md)、[unpad benchmark_results.md](../../benchmark/unpad/benchmark_results.md)。

### 复现

```bash
python benchmark/pack_rows/benchmark.py
python benchmark/unpad/benchmark.py
```
