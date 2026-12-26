# Gated Residual 算子

## 算子定义

门控残差融合（等价于 `torch.addcmul(residual, out, gate)`，`value=1`）：

```
y = residual + out * gate
```

用于 pi0.5 action expert 每层的两次 gated residual，以及 Qwen3.5 的残差门控；支持 NumPy/PyTorch 风格广播（例如 `gate` 为 `(B, 1, H)` 或 `(B, H)` 时广播到 `(B, S, H)`）。

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `residual` / `out` / `gate`：均为 contiguous 张量，同设备、同 dtype，shape 可广播（输出 rank ≤ 8）
- 输出：新分配张量，shape 为三者的广播 shape，dtype / device 与 `residual` 相同
- 精度：乘加在 fp32 下计算，最后一次性舍入回输入 dtype

## 接口

- C++/CUDA 实现：[csrc/ops/gated_residual.cu](../../csrc/ops/gated_residual.cu)
- 共享头文件：[csrc/include/tinyops/row_norm.h](../../csrc/include/tinyops/row_norm.h)（`RowVecTraits`）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.gated_residual(Tensor residual, Tensor out, Tensor gate) -> Tensor`
- Python 封装：[tinyops/ops/gated_residual.py](../../tinyops/ops/gated_residual.py)，对外暴露 `tinyops.gated_residual(residual, out, gate)`

## 设计思路

- **校验**：三者设备一致、dtype 支持且一致、均 contiguous；通过 `at::infer_size` 计算广播 shape 并校验可广播性；输出 rank 上限 8；`numel == 0` 时直接返回空张量。
- **直接路径（三者同 shape）**：elementwise 128-bit 向量化（`float4` / 8× fp16 / 8× bf16），三路向量读取后在 fp32 下计算 `r + o * g` 再 `Pack`；尾部元素在同一 kernel 内标量处理；指针未对齐或元素不足一个向量时走标量 kernel。
- **行广播快速路径**：`residual` / `out` 与输出同 shape 且 `gate` 与输出共享最后一维 `D`（仅前导维广播，例如 `gate=(B, 1, H)` 或 `(B, H)` 对 `(B, S, H)`）时，不物化广播输入：host 侧计算 `gate` 前导维的行 stride（广播维为 0），一个 block 处理一行（grid-stride 覆盖行数），行内沿 `D` 做 128-bit 向量化（三路 `Unpack` → fp32 `r + o * g` → `Pack`），达到与直接路径相同的带宽。
- **通用广播路径**：其余广播组合（如 `residual` / `out` 也被广播、`gate` 最后一维为 1）同样不物化输入，host 侧按右对齐规则计算每个输入在各输出维度上的 stride（广播维为 0），kernel 按输出线性下标分解坐标后按 stride 读取；`residual` / `out` 与输出同 shape 时直接以 `idx` 索引。
- **CUDA 调度**：grid-stride 循环 + `NumBlocks`（上限 65535）；`CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步，兼容 CUDA Graph。
- **CPU 路径**：直接路径逐元素标量循环；广播路径逐元素分解坐标后按 stride 读取。

## 测试

[tests/test_gated_residual.py](../../tests/test_gated_residual.py) 覆盖（共 118 个用例）：

- `2 device × 3 dtype × 7 shape`（0-d 标量、`(1,)`、`(7,)`、`(1024, 33)`、`(1<<20,)`、`((1<<20)+3,)` 等向量化与尾部路径），与 fp32 参考实现对比，并校验输入未被修改
- `2 device × 3 dtype × 8 组广播形状`（gate 按 seq 广播 `(2, 1, 8)`、1-D gate、三者各自不同广播、4-D 混合广播、0-d 标量 gate 等）
- 极值、空张量、非连续 `residual` / `out` / `gate`、不支持的 dtype、不可广播 shape、dtype/device 不一致、rank > 8
- `torch.ops.tinyops.gated_residual` 命名空间直调
- CUDA Graph capture / 多次 replay（同 shape 与广播 gate 各一组）、非默认 CUDA stream（同 shape 与广播各一组）

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- dtype：`float32` / `float16` / `bfloat16`
- 两种模式，均与 `torch.addcmul` 对比：
  - same-shape：一维 `n ∈ {4K, 64K, 256K, 1M, 4M, 16M, 64M}`，访存量 `4 * n * elem_size`
  - broadcast：`residual/out=(1, seq, 4096)`、`gate=(1, 1, 4096)`，`seq ∈ {16, 64, 256, 1024, 4096, 16384}`，访存量 `(3 * numel + hidden) * elem_size`
- 算力按 `2 FLOPs/elem` 估算

![Gated Residual benchmark](../../benchmark/gated_residual/benchmark.png)

same-shape 完整数据见 [benchmark_results.md](../../benchmark/gated_residual/benchmark_results.md)，关键尺寸（`n=67,108,864`）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 1.2677 | 847.0 | 1.2670 | 847.5 | 1.00x |
| float16 | 0.6356 | 844.6 | 0.6364 | 843.7 | 1.00x |
| bfloat16 | 0.6357 | 844.5 | 0.6363 | 843.7 | 1.00x |

![Gated Residual broadcast benchmark](../../benchmark/gated_residual/benchmark_broadcast.png)

broadcast 完整数据见 [benchmark_broadcast_results.md](../../benchmark/gated_residual/benchmark_broadcast_results.md)，关键尺寸（`seq=16,384, hidden=4096`）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 0.9761 | 825.1 | 0.9680 | 832.0 | 0.99x |
| float16 | 0.4892 | 823.2 | 0.4830 | 833.6 | 0.99x |
| bfloat16 | 0.4898 | 822.1 | 0.4835 | 832.7 | 0.99x |

结论：大尺寸下同 shape 与广播 gate 两种模式均达到 ~822–847 GB/s（约 90% 理论带宽），与 PyTorch 原生 `torch.addcmul` 持平（0.99–1.00x）；小尺寸受 launch 开销影响，互有胜负。

### 复现

```bash
python benchmark/gated_residual/benchmark.py
```
