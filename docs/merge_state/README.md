# Attention 状态归并（`merge_state` / `merge_state_in_place` / `merge_states`）

## 算子定义

三个 cascade / split-KV 注意力归并算子，语义对齐 flashinfer（`flashinfer.cascade`）：

### `merge_state`

合并两路注意力输出 `(V, S)`，其中 `S` 为 **base-2 logsumexp**（float32）：

```
m          = max(s_a, s_b)
e_a        = 2^(s_a - m)
e_b        = 2^(s_b - m)
denom      = e_a + e_b
v_merged   = (v_a * e_a + v_b * e_b) / denom
s_merged   = m + log2(denom)
```

- 支持 dtype：`v_a / v_b` 为 `float32` / `float16` / `bfloat16`（两者一致，输出同 dtype）；`s_a / s_b` 必须为 `float32`
- 支持设备：CPU、CUDA
- `v_a / v_b`：contiguous `(S, H, D)`；`s_a / s_b`：contiguous fp32 `(S, H)`
- 边界：双方均为 `-inf` 时输出 `v_merged = 0`、`s_merged = -inf`（避免 `-inf - (-inf)` 产生 NaN）；单侧为 `-inf` 时直接返回另一侧
- `S == 0` 返回空张量

### `merge_state_in_place`

原地将 `(v_other, s_other)` 合并进 `(v, s)`：

```
若 mask 存在且 mask[row] == 0：该行保持不变
否则按 merge_state 公式原地更新 v[row]、s[row]
```

- `mask`（可选）：contiguous 1-D `(S,)`，`bool` / `int32` / `int64`，与 `v` 同设备；非 0 视为需要合并
- 其余校验与 `merge_state` 相同；返回 `None`

### `merge_states`

沿 dim 1 合并 `K` 路注意力状态（`K = 0` 时输出全 0 `v` 与 `-inf` `s`）：

```
v: (S, K, H, D)   s: (S, K, H) fp32
对每个 (s, h) 依次做在线合并（等价于 K-1 次 merge_state）
输出 v_merged (S, H, D)（dtype 同 v）与 s_merged fp32 (S, H)
```

## 接口

- C++/CUDA 实现：[csrc/ops/merge_state.cu](../../csrc/ops/merge_state.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.merge_state(Tensor v_a, Tensor s_a, Tensor v_b, Tensor s_b) -> (Tensor, Tensor)`
  - `torch.ops.tinyops.merge_state_in_place(Tensor v, Tensor s, Tensor v_other, Tensor s_other, Tensor? mask=None) -> ()`
  - `torch.ops.tinyops.merge_states(Tensor v, Tensor s) -> (Tensor, Tensor)`
- Python 封装：[tinyops/ops/merge_state.py](../../tinyops/ops/merge_state.py)，对外暴露
  - `tinyops.merge_state(v_a, s_a, v_b, s_b, *, stream=None) -> (v_merged, s_merged)`
  - `tinyops.merge_state_in_place(v, s, v_other, s_other, mask=None, *, stream=None) -> None`
  - `tinyops.merge_states(v, s, *, stream=None) -> (v_merged, s_merged)`

## 设计思路

- **校验**：设备（CPU/CUDA）、dtype（v 为 fp32/fp16/bf16，s 为 fp32）、contiguous、维度与 shape 匹配、`H > 0 && D > 0`；`merge_state_in_place` 额外校验 `mask` 的 1-D / 长度 / dtype（bool/int32/int64）/ contiguous / 同设备。
- **CUDA kernel**：每个 `(row, head)` 一个 block（256 threads），线程 0 计算 `e_a / e_b / s_merged`，所有线程跨步处理 `D` 维的加权合并；所有中间计算在 fp32，最后一次舍入回 `v` 的 dtype；`s_merged` 由线程 0 写回。
- **`merge_state_in_place`**：按 block 索引映射回 `row = sh / heads`，在读取 `v/s` 前检查 `mask[row]`，为 0 直接返回；`mask` 支持 bool（按 `uint8_t`）、int32、int64 三种位宽，kernel 内分支读取，无 host 同步。
- **`merge_states`**：每个 `(row, head)` 一个 block，每线程负责一个 `d` 并在寄存器中维护 `(acc, m, denom)` 对 `K` 路在线合并（初始 `m = -inf, denom = 0, acc = 0`），`s_out` 在 `d == tid == 0` 时写出；`K = 0` 时输出 `v = 0, s = -inf`。
- **CPU 路径**：按相同公式逐行标量实现；`merge_states` 的累加与分母使用 double 以减小长 `K` 链式误差。
- **无 host 同步、兼容 CUDA Graph**：`CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`。

## 测试

[tests/test_merge_state.py](../../tests/test_merge_state.py) 共 106 个用例：

- `merge_state`：`2 device × 3 dtype × 3 shape`；`-inf` 边界（双方 `-inf` / 单侧 `-inf`）与极端尺度（`±120`、相等 / 微小差）`2 device × 3 dtype`；空 rows `2 device × 3 dtype`；
- `merge_state_in_place`：`2 device × 3 dtype × 4 mask 类型`（`None` / `bool` / `int32` / `int64`，含 0 跳过与多值非零）；双方 `-inf` 行（`2 device × 3 dtype`）；空 rows；
- `merge_states`：`2 device × 3 dtype × K ∈ {0, 1, 2, 4}` 对照迭代在线合并参考；`-inf` 与极端尺度；`K = 2` 与 `merge_state` 一致；空 rows；
- 完整非法输入校验（dtype、shape、维度、contiguous、device、mask 形状/dtype/contiguous）；
- CUDA Graph capture/replay（三个算子同时入图）、非默认 CUDA stream；
- [tests/test_stream_arg.py](../../tests/test_stream_arg.py) 增加三个显式 `stream=` 用例（默认流与 side stream 输出逐位一致）。

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，理论带宽 912 GB/s）
- dtype：`float32` / `float16` / `bfloat16`
- 配置：`heads=32, head_dim=128`，`seq_len ∈ {1, 4, 16, 64, 256}`；`merge_states` 取 `K=4`
- 结果文件：[benchmark_merge_state_results.md](../../benchmark/merge_state/benchmark_merge_state_results.md)、[benchmark_merge_state_in_place_results.md](../../benchmark/merge_state/benchmark_merge_state_in_place_results.md)、[benchmark_merge_states_results.md](../../benchmark/merge_state/benchmark_merge_states_results.md)

主要观察（对比 PyTorch 组合实现）：

| 算子 | dtype | seq_len=1 | seq_len=16 | seq_len=64 | seq_len=256 |
|---|---|---:|---:|---:|---:|
| `merge_state` | fp32 | 0.0075 ms (10.5x) | 0.0083 ms (9.3x) | 0.0078 ms (11.7x) | 0.0209 ms (4.7x) |
| `merge_state` | bf16 | 0.0107 ms (9.5x) | 0.0103 ms (10.8x) | 0.0080 ms (11.7x) | 0.0116 ms (9.9x) |
| `merge_state_in_place` | fp32 | 0.0054 ms (16.6x) | 0.0052 ms (17.7x) | 0.0068 ms (13.0x) | 0.0210 ms (5.2x) |
| `merge_state_in_place` | bf16 | 0.0051 ms (21.9x) | 0.0063 ms (18.6x) | 0.0069 ms (16.6x) | 0.0117 ms (10.9x) |
| `merge_states` | fp32 | 0.0073 ms (38.0x) | 0.0094 ms (30.8x) | 0.0088 ms (32.9x) | 0.0313 ms (9.4x) |
| `merge_states` | bf16 | 0.0070 ms (48.2x) | 0.0075 ms (48.8x) | 0.0085 ms (41.3x) | 0.0213 ms (17.7x) |

- 小 `seq_len` 时受 kernel launch 开销主导（约 5–10 µs）；`seq_len=256` 时达到 500–819 GB/s（理论峰值的 55%–90%），其中 `merge_state_in_place` 采用原地写回，fp32/bf16 分别达到 806/819 GB/s。
- 相比 PyTorch 组合实现（多次逐元素 kernel + 中间张量），单 kernel 实现获得 4.7x–22x（两路归并）与 9.4x–49x（K=4 归并）加速。
- 优化要点：`dim` 方向使用 128-bit 向量化读写（`float4`/`uint4` 并对齐校验）；`merge_states` 将每个状态的 softmax 权重 `exp2(s_k - max)` 预计算到共享内存，避免按元素重复做 `exp2f`。
