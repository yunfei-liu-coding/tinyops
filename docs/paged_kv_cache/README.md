# Paged KV cache 写入（`append_paged_kv_cache` / `reshape_and_cache_flash`）

## 算子定义

两个 paged KV cache 写入算子，分别对齐 flashinfer 与 sglang / vLLM 的接口语义；与已有 `paged_kv_write`（多层单 kernel 批量写入，layout `(layers, blocks, H, block_size, D)`）互补。

### `append_paged_kv_cache`（flashinfer 语义）

按 ragged 追加 token 的 `(batch_indices, positions)` 定位物理页与页内槽位：

```
对每个 token i ∈ [0, nnz)：
    b        = batch_indices[i]
    pos      = positions[i]
    page_it  = kv_indptr[b] + pos // page_size
    entry    = pos % page_size
    phys     = kv_indices[page_it]
    NHD: k_cache[phys, entry, h, :] = append_key[i, h, :]
         v_cache[phys, entry, h, :] = append_value[i, h, :]
    HND: k_cache[phys, h, entry, :] = append_key[i, h, :]
         v_cache[phys, h, entry, :] = append_value[i, h, :]
```

- `append_key` / `append_value`：contiguous `(nnz, H, D)`，`float32 / float16 / bfloat16`，与 cache 同 dtype / device
- `k_cache` / `v_cache`：4-D，`NHD` 为 `(num_pages, page_size, H, D)`，`HND` 为 `(num_pages, H, page_size, D)`；最后一维连续，其余维支持任意 stride（可直接传 5-D 张量的 `select(1, 0/1)` 视图）
- `kv_indices` `(num_used_pages,)`、`kv_indptr` `(batch + 1,)`、`kv_last_page_len` `(batch,)`、`batch_indices` / `positions` `(nnz,)`：contiguous `int32 / int64`；`kv_last_page_len` 仅校验长度
- Python 封装支持 `paged_kv_cache` 为 `(k_cache, v_cache)` 元组或单个 5-D 张量 `(num_pages, 2, ...)`；`kv_layout` 支持 `"NHD"` / `"HND"` 或 `0` / `1`
- `nnz == 0` 为 no-op；CUDA 不逐元素检查索引范围（保持 CUDA Graph 兼容），CPU 检查并报错

### `reshape_and_cache_flash`（sglang / vLLM 语义）

按 per-token 扁平 slot 写入：

```
对每个 token t：
    slot = slot_mapping[t]
    若提供 swa_slot_mapping：slot < 0 跳过，否则 slot = swa_slot_mapping[slot]
    slot < 0 跳过
    block = slot // block_size, entry = slot % block_size
    key_cache[block, entry, h, :] = cast(cache_dtype, float(key[t, h, :]) / k_scale)
    value_cache[block, entry, h, :] = cast(cache_dtype, float(value[t, h, :]) / v_scale)
```

- `key` / `value`：contiguous `(T, H, D)`，`float32 / float16 / bfloat16`
- `key_cache` / `value_cache`：`(num_blocks, block_size, H, D)`，最后一维连续，其余维支持任意 stride（如 `transpose(1, 2)` 的视图）；cache dtype 可与 `key` 一致，或为 `float8_e4m3fn`
- `slot_mapping`：contiguous `int32 / int64` `(T,)`，负值跳过（padding token）
- `swa_slot_mapping`（可选）：contiguous `int32 / int64` `(num_slots,)`，先重映射再判负（SWA / 滑窗 cache 映射）
- `k_scale` / `v_scale`（可选，默认 1.0）：float 或单元素张量；不等于 1 时在写入前做 `value / scale` 除法（fp8 cache 量化路径）
- `T == 0` 为 no-op；CUDA 不逐元素检查 slot 范围，CPU 检查并报错

## 接口

- C++/CUDA 实现：[csrc/ops/paged_kv_cache.cu](../../csrc/ops/paged_kv_cache.cu)
- 注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.append_paged_kv_cache(Tensor append_key, Tensor append_value, Tensor batch_indices, Tensor positions, Tensor k_cache, Tensor v_cache, Tensor kv_indices, Tensor kv_indptr, Tensor kv_last_page_len, int kv_layout=0) -> ()`
  - `torch.ops.tinyops.reshape_and_cache_flash(Tensor key, Tensor value, Tensor key_cache, Tensor value_cache, Tensor slot_mapping, Tensor? swa_slot_mapping=None, float k_scale=1.0, float v_scale=1.0) -> ()`
- Python 封装：[tinyops/ops/paged_kv_cache.py](../../tinyops/ops/paged_kv_cache.py)
  - `tinyops.append_paged_kv_cache(append_key, append_value, batch_indices, positions, paged_kv_cache, kv_indices, kv_indptr, kv_last_page_len, kv_layout="NHD", *, stream=None) -> None`
  - `tinyops.reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping, swa_slot_mapping=None, k_scale=None, v_scale=None, *, stream=None) -> None`

## 设计思路

- **统一 stride 表达**：两个 kernel 都用显式 `page/block_stride`、`token_stride`、`head_stride` 计算目标地址（最后一维固定连续），因此天然支持 NHD / HND、5-D 交错张量的切片视图、`transpose(1, 2)` 等非连续 cache。
- **CUDA kernel**：所有 `(token, head, vec)` 展平为一维 16B 向量索引（`kVec = 16 / sizeof(T)`，fp32 为 4、fp16/bf16 为 8），每线程同时拷贝 K 和 V 各一个 `uint4`；`head_dim % kVec != 0`、cache stride 未按向量对齐、指针未 16B 对齐时退化为标量路径；`reshape_and_cache_flash` 的 fp8 cache 走逐元素 `float / scale → Float8_e4m3fn` 转换。
- **索引类型**：`int32 / int64` 通过模板参数/位宽标志在 kernel 内分支读取，无 host 同步；`swa_slot_mapping` 在读取 slot 后即时重映射并跳过负值。
- **CPU 路径**：逐 token 逐 head 用 `std::memcpy` 按行拷贝（位精确），并校验 batch / position / page_iter / physical page / slot / swa slot 范围。
- 支持非默认 stream 与 CUDA Graph capture/replay（无 host 同步、无临时分配）。

## 测试

[tests/test_paged_kv_cache.py](../../tests/test_paged_kv_cache.py) 共 128 个用例：

- `append_paged_kv_cache`：`2 device × 3 dtype × 2 layout × 2 cache 形式`（元组 / 5-D 张量）；`int` layout；`int32 / int64` 索引组合；非 16B 对齐 `head_dim`（标量路径）；空 `nnz`；完整非法输入校验与 CPU 越界报错；
- `reshape_and_cache_flash`：`2 device × 3 dtype`（含负 slot 跳过）；`int32 / int64` slot；SWA 重映射（含 `-1` 跳过）；`k_scale / v_scale`（浮点与单元素张量）；fp8 cache；非对齐 `head_dim`；非连续（转置）cache；空 `T`；完整非法输入校验与 CPU 越界报错；
- CUDA Graph capture/replay（两个算子同时入图）、非默认 stream；
- [tests/test_stream_arg.py](../../tests/test_stream_arg.py) 增加两个显式 `stream=` 用例（默认流与 side stream 输出逐位一致）。

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，理论带宽 912 GB/s）
- 配置：`heads=2, head_dim=128, page_size/block_size=16`，`tokens ∈ {4, 16, 64, 256, 1024}`（`append_paged_kv_cache` 取 `batch=4`）
- 基线：PyTorch 高级索引赋值（`cache[phys, entry] = ...`，含索引构造的多次 kernel 启动）
- 结果文件：[benchmark_append_paged_kv_cache_results.md](../../benchmark/paged_kv_cache/benchmark_append_paged_kv_cache_results.md)、[benchmark_reshape_and_cache_flash_results.md](../../benchmark/paged_kv_cache/benchmark_reshape_and_cache_flash_results.md)

| tokens | append bf16 (ours / torch) | 加速 | flash bf16 (ours / torch) | 加速 |
|---:|---:|---:|---:|---:|
| 4 | 0.0057 / 0.0935 ms | 16.5x | 0.0050 / 0.0498 ms | 9.9x |
| 16 | 0.0067 / 0.0975 ms | 14.5x | 0.0054 / 0.0476 ms | 8.9x |
| 64 | 0.0084 / 0.0977 ms | 11.7x | 0.0056 / 0.0455 ms | 8.2x |
| 256 | 0.0059 / 0.0951 ms | 16.2x | 0.0056 / 0.0507 ms | 9.0x |
| 1024 | 0.0061 / 0.0935 ms | 15.3x | 0.0057 / 0.0469 ms | 8.2x |

- 小 tokens 时受 kernel launch 开销主导（约 5 µs）；`tokens=1024` 时达到 330–647 GB/s（理论峰值的 36%–71%）。
- 相比 PyTorch 高级索引（索引计算 + 两次 scatter kernel），单 kernel 实现获得 7x–16.5x 加速。
