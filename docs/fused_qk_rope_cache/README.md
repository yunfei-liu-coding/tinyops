# Fused QK RoPE + Reshape-and-Cache（`fused_qk_rope_reshape_and_cache`）

## 算子定义

对齐 SGLang `fused_qk_rope_reshape_and_cache` 的单 kernel 融合算子：对 `q` / `k` 施加 RoPE 输出 `q_out` / `k_out`，同时把旋转后的 `k`（可选除以 `k_scale`）与原始 `v`（可选除以 `v_scale`）按 `slot_mapping` 写入 paged KV cache。

```
pos = positions[t] (+ offs[t] if offs is not None)
q_out[t, hq, :R] = RoPE(q[t, hq, :R], cos_sin[pos])      # 尾部 [R, D) 透传
k_out[t, hk, :R] = RoPE(k[t, hk, :R], cos_sin[pos])      # 尾部 [R, D) 透传
slot = slot_mapping[t]
if slot >= 0:
    block = slot // block_size, entry = slot % block_size
    key_cache[slot]   = cast_T(k_out[t, :, :] / k_scale)
    value_cache[slot] = cast_T(v[t, :, :] / v_scale)
```

RoPE 旋转：

```
out[i1] = cast_T(x1 * c1 - x2 * s1)
out[i2] = cast_T(x2 * c2 + x1 * s2)
```

- `is_neox=True`（默认）：配对 `(p, p + R/2)`，`p ∈ [0, R/2)`
- `is_neox=False`：GPT-J / interleaved，配对 `(2p, 2p + 1)`
- `cos_sin` 两种布局（fp32）：
  - compact：`(cap, R)`，行内容 `[cos(R/2) | sin(R/2)]`，此时 `c1 = c2 = cos[p]`、`s1 = s2 = sin[p]`
  - full：`(cap, 2R)`，行内容 `[cos(R) | sin(R)]`，按元素索引取 `c1 = cos[i1]`、`s1 = sin[i1]`、`c2 = cos[i2]`、`s2 = sin[i2]`（对标准重复半区表与 compact 等价）
- `rotary_dim`：偶数且 `0 < rotary_dim <= D`，省略时默认 `D`；`[R, D)` 透传并在写入 cache 时同样除以 scale
- `slot_mapping[t] < 0`：跳过该 token 的 cache 写入（`q_out` / `k_out` 仍正常输出）
- `offs`：可选 `(T,)` 位置偏移（chunked prefill / sliding-window decode），与 `positions` 相加后查 `cos_sin`

### Cache 布局

- **flash 布局**（`flash_layout=True`，默认）：`key_cache` / `value_cache` 均为 4-D NHD `(num_blocks, block_size, Hk, D)`，两 cache shape / stride 相同，最后一维连续；`slot = block * block_size + entry`
- **非 flash 布局**（`flash_layout=False`，vLLM 风格）：
  - `key_cache` 5-D `(num_blocks, Hk, D / x, block_size, x)`，最后一维（`x`）连续
  - `value_cache` 4-D `(num_blocks, Hk, D, block_size)`（最后一维连续）或 5-D shuffle `(num_blocks, Hk, block_size / x, D, x)`（最后一维连续）
  - 元素偏移：key 为 `block*s0 + head*s1 + (d // x)*s2 + entry*s3 + (d % x)*s4`；value 4-D 为 `block*s0 + head*s1 + d*s2 + entry*s3`；value 5-D 为 `block*s0 + head*s1 + (entry // x)*s2 + d*s3 + (entry % x)*s4`
- **cache dtype**：与 `q` 相同，或 `float8_e4m3fn`；写入时按 `src / scale`（fp32）再舍入到 cache dtype

### 支持范围

- dtype：`q / k / v` 为 `float32 / float16 / bfloat16`（CPU 另支持 `float64`），需一致；
- 设备：CPU、CUDA（同一设备）；`Hq` 与 `Hk` 可不同（GQA / MQA）；`T == 0` 时返回空 `q_out / k_out` 且不改动 cache；
- `slot_mapping` / `positions` / `offs`：contiguous 1-D `(T,)`，`int32` 或 `int64`；
- CPU 路径对 `positions (+ offs)`（`[0, cap)`）与 `slot`（`[0, num_blocks * block_size)`）做越界检查；CUDA 端不做越界检查以保持 CUDA Graph 兼容；
- `k_scale` / `v_scale` 必须为正。

## 接口

- C++/CUDA 实现：[csrc/ops/fused_qk_rope_cache.cu](../../csrc/ops/fused_qk_rope_cache.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.fused_qk_rope_reshape_and_cache(Tensor q, Tensor k, Tensor v, Tensor key_cache, Tensor value_cache, Tensor slot_mapping, Tensor positions, Tensor cos_sin, float k_scale=1.0, float v_scale=1.0, bool is_neox=True, bool flash_layout=True, int rotary_dim=0, Tensor? offs=None) -> (Tensor, Tensor)`
- Python 封装：[tinyops/ops/fused_qk_rope_cache.py](../../tinyops/ops/fused_qk_rope_cache.py)，对外暴露
  - `tinyops.fused_qk_rope_reshape_and_cache(q, k, v, key_cache, value_cache, slot_mapping, positions, cos_sin, k_scale=1.0, v_scale=1.0, is_neox=True, flash_layout=True, rotary_dim=None, offs=None, *, stream=None) -> (q_out, k_out)`

## 设计思路

- **校验**：设备 / dtype 一致（CPU 另支持 fp64，CUDA 拒绝 fp64）、contiguous、3-D shape、`k` / `v` shape 匹配、`D` 匹配、`cos_sin` 为 fp32 2-D 且列数为 `R` 或 `2R`、`rotary_dim` 偶数且 `<= D`、索引张量 1-D 且为 int32/int64、`k_scale / v_scale > 0`、cache dtype 为 `q` dtype 或 `float8_e4m3fn`、flash / 非 flash 布局的维数与 stride 校验。
- **CUDA kernel**（`FusedQkRopeReshapeCacheKernel<T, TCache>`）：
  - grid `(T, Hq + 2 * Hk)`，每 block 128 threads：`q` head 旋转写 `q_out`；`k` head 旋转写 `k_out` 并按 `KeyCacheOffset` 写 `key_cache`；`v` head 直接按 `ValueCacheOffset` 写 `value_cache`；
  - 偏移计算统一由 `RopeCacheParams` 的 stride 字段描述，flash 与两种非 flash 布局共用同一 kernel；
  - `positions` / `offs` / `slot_mapping` 在 kernel 内直接按 int32/int64 分支读取，无 host 同步；`CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，兼容 CUDA Graph；
  - `TCache` 为 `c10::Float8_e4m3fn` 时缓存写入走 fp8 转换（`src / scale`），否则按存储类型舍入。
- **CPU 路径**：逐 token 校验 position 与 slot 范围，逐 head 旋转并写入 cache；负 slot 仅输出 `q_out / k_out`。
- **典型收益**：相比「RoPE（多次读写 Q/K）+ reshape_and_cache（再次读写 K/V + cache 写入）」，单 kernel 省去中间 `k_out` 读写与 kernel launch；同时支持 fp8 cache 缩放写入，prefill 大批量接近带宽上限，decode 小批量显著降低 launch 开销。

## 测试

[tests/test_fused_qk_rope_cache.py](../../tests/test_fused_qk_rope_cache.py) 共 162 个用例：

- flash 基础正确性：`2 device × 3 dtype × 2 RoPE 风格 × 2 token 数（1 / 8）`；
- 非 flash 布局：value 4-D `2 × 3 × 2`、value 5-D shuffle `2 × 3 × 2`；
- partial rotary `2 × 3 × 2`（R=16 / 24 < D=32）；full `cos_sin` 布局（`cols = 2R`）`2 × 3 × 2`；
- `k_scale / v_scale` 组合 `2 × 3 × 2`；fp8 cache（flash / 非 flash）`2 × 3 × 2`；
- 负 slot 跳过 `2 × 3`；`offs` 偏移 `2 × 3`；索引 dtype int32/int64（含 `offs`）`2 × 3 × 2`；
- GQA / MQA head 配置 `(8, 1)` / `(4, 4)` `2 × 3 × 2`；非对齐 head_dim `(6, 6)` / `(10, 4)` `2 × 3 × 2`；默认 `rotary_dim` `2 × 3`；空输入 `2 × 3`；
- CPU `float64` 1 个；非法输入校验 1 个（dtype、contiguous、shape、cos_sin、rotary_dim、scale、索引、cache 布局/stride 等）；CPU 越界检查 1 个（position / slot）；设备不一致与 CUDA fp64 拒绝 1 个（仅 CUDA）；
- CUDA Graph capture/replay 1 个；非默认 CUDA stream 1 个；
- [tests/test_stream_arg.py](../../tests/test_stream_arg.py) 增加 1 个显式 `stream=` 用例（默认流与 side stream 输出逐位一致）。

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，理论带宽 912 GB/s）
- 配置：GQA `Hq=16, Hk=4, head_dim=128, rope_dim=128`，flash 布局 `block_size=16`，`tokens ∈ {4, 16, 64, 256, 1024}`，dtype `float32 / float16 / bfloat16`
- 对比基线：PyTorch 组合实现（fp32 RoPE 生成 `q_out / k_out` + 高级索引写入 paged KV cache）
- 指标：访存 `2 * tokens * (Hq + Hk) * D * elem + 3 * tokens * Hk * D * elem + tokens * R * 4`（读 q/k/v、写 q_out/k_out、写 k/v cache 行与 cos/sin 行），`6 FLOPs/elem`

![fused_qk_rope_reshape_and_cache benchmark](../../benchmark/fused_qk_rope_cache/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/fused_qk_rope_cache/benchmark_results.md)。关键尺寸 `tokens=1024`：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | speedup |
|---|---:|---:|---:|---:|
| float32 | 0.0405 | 686.8 | 0.2677 | 6.62x |
| float16 | 0.0387 | 366.1 | 0.3430 | 8.87x |
| bfloat16 | 0.0378 | 374.7 | 0.4476 | 11.85x |

- 满旋转（`rotary_dim == head_dim`）且 compact cos/sin 时走 warp 级快路径：每个 warp 处理一个 `(token, head)` 项，pair group 128-bit 向量化读取旋转输入并写回 `q_out`/`k_out`；key cache 写入保持按 layout 计算偏移。`tokens=1024` 相比标量实现 fp32 623→687 GB/s、fp16 289→366 GB/s、bf16 272→375 GB/s。
- decode 小批量（`tokens=4/16`）相对 PyTorch 组合实现提速 21–29x（主要消除多次 kernel launch 与中间张量）。

### 复现

```bash
python benchmark/fused_qk_rope_cache/benchmark.py
```
