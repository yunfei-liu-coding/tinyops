# RoPE + KV Cache 融合（`apply_rope_inplace_with_kvcache`）

## 算子定义

对齐 SGLang `apply_rope_inplace_with_kvcache`（`FusedRopeKernel::run_fused`）的单 kernel 融合算子：对 `q` / `k` 原地施加 RoPE，同时把旋转后的 `k` 与原始 `v` 写入扁平 KV cache。

```
for t in [0, T):
    pos = positions[t], loc = out_loc[t]
    q[t, hq, :R] = RoPE(q[t, hq, :R], cos_sin_cache[pos])     # 原地更新，尾部 [R, D) 不变
    k[t, hk, :R] = RoPE(k[t, hk, :R], cos_sin_cache[pos])     # 原地更新，尾部 [R, D) 不变
    k_cache[loc, hk * D : (hk + 1) * D] = k_rot[t, hk, :]
    v_cache[loc, hk * D : (hk + 1) * D] = v[t, hk, :]
```

RoPE 旋转公式（NeoX rotate-half 与 GPT-J interleaved 相同）：

```
out[i1] = cast_T(x1 * c - x2 * s)
out[i2] = cast_T(x2 * c + x1 * s)
```

其中 `c = cos_sin_cache[pos, p]`、`s = cos_sin_cache[pos, R/2 + p]`（fp32），`x1 / x2` 在 fp32 中计算后一次性舍入回输入 dtype；`q` / `k` 的尾部 `[R, D)` 透传（原地不变，写入 cache 时原样拷贝）。`v` 不做任何数值变换。

- `is_neox=True`（默认）：rotate-half，配对 `(p, p + R/2)`，`p ∈ [0, R/2)`
- `is_neox=False`：GPT-J / interleaved，配对 `(2p, 2p + 1)`
- `rope_dim`：偶数且 `0 < rope_dim <= D`，Python wrapper 省略时默认 `D`

### 支持范围

- dtype：`q / k / v / k_cache / v_cache` 为 `float32 / float16 / bfloat16`（CPU 另支持 `float64`），需一致；
- 设备：CPU、CUDA（同一设备）；
- `q`：contiguous `(T, Hq, D)`；`k` / `v`：contiguous `(T, Hk, D)`，`T / D` 与 `q` 一致；
- `cos_sin_cache`：contiguous float32 `(cap, rope_dim)`，行布局 `[cos(R/2) | sin(R/2)]`；
- `positions` / `out_loc`：contiguous 1-D `(T,)`，`int32` 或 `int64`；
- `k_cache` / `v_cache`：contiguous 2-D `(cache_size, Hk * D)`，dtype 与 `q` 一致，同 shape；
- `T == 0` 时直接返回且不改动 cache；`Hq` 与 `Hk` 可不同（GQA / MQA）；
- CPU 路径对 `positions`（`[0, cap)`）与 `out_loc`（`[0, cache_size)`）做越界检查；CUDA 端不做越界检查以保持 CUDA Graph 兼容。

## 接口

- C++/CUDA 实现：[csrc/ops/rope_kvcache.cu](../../csrc/ops/rope_kvcache.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.apply_rope_inplace_with_kvcache(Tensor q, Tensor k, Tensor v, Tensor k_cache, Tensor v_cache, Tensor cos_sin_cache, Tensor positions, Tensor out_loc, bool is_neox=True, int rope_dim=0) -> ()`
- Python 封装：[tinyops/ops/rope_kvcache.py](../../tinyops/ops/rope_kvcache.py)，对外暴露
  - `tinyops.apply_rope_inplace_with_kvcache(q, k, v, k_cache, v_cache, cos_sin_cache, positions, out_loc, is_neox=True, rope_dim=None, *, stream=None) -> None`

## 设计思路

- **校验**：设备一致（CPU / CUDA）、dtype 一致（CPU 另支持 fp64，CUDA 拒绝 fp64）、contiguous、3-D shape、`k` / `v` shape 匹配、`D` 匹配、`cos_sin_cache` 为 fp32 2-D 且第二维等于 `rope_dim`、`rope_dim` 偶数且 `<= D`、`positions` / `out_loc` 1-D 且长度 `T`、索引类型 int32/int64、cache 2-D 且第二维 `Hk * D`、`k_cache` / `v_cache` 同 shape 且 dtype 一致；Python wrapper 负责 `rope_dim` 默认值。
- **CUDA kernel**（`ApplyRopeInplaceWithKvcacheKernel`）：
  - grid `(T, Hq + 2 * Hk)`，每 block 128 threads：`slot < Hq` 处理 `q` head（原地旋转），`slot < Hq + Hk` 处理 `k` head（原地旋转并同步写入 `k_cache` 行与尾部透传拷贝），其余处理 `v` head（直接拷贝进 `v_cache` 行）；
  - 每对旋转元素在 fp32 中计算后一次性舍入回存储类型（`ScalarConv<T>`），无 block 归约、无 shared 内存；
  - `positions` / `out_loc` 在 kernel 内直接按 int32/int64 分支读取，无 host 同步；使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，兼容 CUDA Graph。
- **CPU 路径**：逐 token 校验 `positions` / `out_loc` 范围，逐 head 原地旋转（pair 内先读后写），`k` 尾部与 `v` 用 `memcpy` 写入 cache 行。
- **典型收益**：相比「单独 RoPE（多次读写 Q/K）+ 单独 scatter 写入 KV cache」，单 kernel 完成 Q/K 原地旋转与 K/V cache 写入，省去中间张量读写与 kernel launch；decode 小 batch 下 launch 开销显著下降，prefill 大批量接近带宽上限。

## 测试

[tests/test_rope_kvcache.py](../../tests/test_rope_kvcache.py) 共 90 个用例：

- 基础正确性：`2 device × 3 dtype × 2 RoPE 风格（NeoX / GPT-J）× 2 token 数（1 / 8）`，校验 `q` / `k` 原地结果、`k_cache`（容差内）与 `v_cache`（逐位一致）；
- partial rotary：`2 device × 3 dtype × 2 rope_dim（16、24 < D=32）`；
- GQA / MQA head 配置 `(Hq=8, Hk=1)` / `(4, 4)` `2 × 3 × 2`；索引 dtype int32/int64 `2 × 3 × 2`；
- 非对齐 head_dim `(D=6, R=6)` / `(D=10, R=4)` `2 × 3 × 2`；默认 `rope_dim` `2 × 3`；空输入（`T=0`）`2 × 3`；
- CPU `float64` 1 个；非法输入校验 1 个（dtype、contiguous、shape、cos_sin_cache、rope_dim、索引、cache shape/dtype 等）；CPU 越界检查 1 个（position / out_loc）；设备不一致与 CUDA fp64 拒绝 1 个（仅 CUDA）；
- CUDA Graph capture/replay 1 个；非默认 CUDA stream 1 个；
- [tests/test_stream_arg.py](../../tests/test_stream_arg.py) 增加 1 个显式 `stream=` 用例（默认流与 side stream 输出逐位一致）。

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，理论带宽 912 GB/s）
- 配置：GQA `Hq=16, Hk=4, head_dim=128, rope_dim=128`，`cache_size=4096`，`tokens ∈ {4, 16, 64, 256, 1024}`，dtype `float32 / float16 / bfloat16`
- 对比基线：PyTorch 组合实现（fp32 RoPE + 原地 copy + 高级索引写入扁平 KV cache）
- 指标：访存 `tokens * (2*Hq + 5*Hk) * head_dim * elem + tokens * rope_dim * 4`（读 q/k/v、写旋转后 q/k、写 k/v cache 行与 cos/sin 行），`6 FLOPs/elem`

![apply_rope_inplace_with_kvcache benchmark](../../benchmark/rope_kvcache/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/rope_kvcache/benchmark_results.md)。关键尺寸 `tokens=1024`：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | speedup |
|---|---:|---:|---:|---:|
| float32 | 0.0392 | 709.4 | 0.2811 | 7.18x |
| float16 | 0.0216 | 654.3 | 0.3289 | 15.20x |
| bfloat16 | 0.0366 | 387.2 | 0.4648 | 12.71x |

- 满旋转（`rotary_dim == head_dim`）快路径：每个 warp 处理一个 `(token, head)` 项，pair group 128-bit 向量化旋转（原地 q/k 与 k cache 同步写出），V 拷贝使用 128-bit 向量搬移。`tokens=1024` 相比标量实现 fp16 500→654 GB/s、bf16 368→387 GB/s，fp32 持平。
- decode 小批量（`tokens=4/16`）相对 PyTorch 组合实现提速 37–52x。

### 复现

```bash
python benchmark/rope_kvcache/benchmark.py
```
