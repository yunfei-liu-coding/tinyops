# AdaRMSNorm 算子

## 算子定义

带 `(scale, shift, gate)` 调制的自适应 RMSNorm（pi0.5 action expert 的 `PiGemmaRMSNorm`）：

```
normed = x * rsqrt(mean(x^2, dim=-1) + eps)
scale, shift, gate = chunk(modulation, 3, dim=-1)
out  = (normed * (1 + scale) + shift).to(x.dtype)
gate = gate.to(x.dtype)
```

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `x`：contiguous 张量，shape `(..., hidden)`
- 输入 `modulation`：contiguous 张量，shape `(..., 3 * hidden)`，dtype / device 与 `x` 相同；最后一维依次为 `[scale | shift | gate]`
- 广播规则：`modulation` 的行数 `mod_rows` 必须整除 `x` 的行数 `rows`，每个调制行作用于连续 `group = rows / mod_rows` 行 `x`。典型用法：
  - `x=(B, S, D)`，`modulation=(B, 3D)`（按 batch 广播，group = S）
  - `x=(B, S, D)` 或 `(N, D)`，`modulation=(1, 3D)`（单行广播到所有行）
  - `x=(N, D)`，`modulation=(N, 3D)`（逐行一一对应）
- 输出：二元组 `(out, gate)`；`out` 与 `x` 同 shape / dtype / device，`gate` 的 shape 为 `modulation.shape[:-1] + (hidden,)`，dtype / device 与 `x` 相同

## 接口

- C++/CUDA 实现：[csrc/ops/adarmsnorm.cu](../../csrc/ops/adarmsnorm.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.adarmsnorm(Tensor x, Tensor modulation, float eps) -> (Tensor, Tensor)`
- Python 封装：[tinyops/ops/adarmsnorm.py](../../tinyops/ops/adarmsnorm.py)，对外暴露 `tinyops.adarmsnorm(x, modulation, eps=1e-6)`

## 设计思路

- **校验**：设备、dtype、contiguous、`x.dim() >= 1`、`modulation.dim() >= 1`、`modulation.size(-1) == 3 * hidden`、`mod_rows > 0`、`rows % mod_rows == 0`、`hidden > 0`、`eps >= 0`。
- **数值实现**：平方和归约、`(1 + scale)` 与 `shift` 仿射均在 `float32` 下计算；`gate` 与输入同 dtype，直接按位拷贝。
- **CUDA Kernel**：
  - 一个 block 处理一行（grid-stride 覆盖 `rows`，上限 65535）；`mod_row = row / group`，每行读取对应的 `scale/shift/gate` 三段。
  - 只有 `row % group == 0` 的行负责把该调制行的 `gate` 写入输出，因此 `gate` 的 shape 与 `modulation.shape[:-1] + (D,)` 一致，且每个 `gate` 只写一次。
  - 128-bit 向量化（`RowVecTraits`）覆盖 `x`、`modulation`、`out`、`gate`；`hidden` 不是 4/8 的倍数或指针未对齐时走标量路径；block 大小按每行工作量在 `{32, 64, 128, 256}` 中自适应。
  - 使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步，兼容 CUDA Graph。
- **CPU 路径**：逐行计算并写入 `out`，在每组第一行拷贝 `gate`。

## 测试

[tests/test_adarmsnorm.py](../../tests/test_adarmsnorm.py) 覆盖（共 67 个用例）：

- `2 device × 3 dtype × 7 组 (x_shape, modulation_shape)`：`(B,S,D)` 配 `(B,3D)` / `(1,3D)`、`(N,D)` 配 `(N,3D)` / `(1,3D)`、4-D 逐行、奇数 `hidden`（标量路径），与 PyTorch 参考实现对比 `out` 与 `gate`（`gate` 精确相等）
- 多组 `eps` 与默认 `eps=1e-6`
- 空行张量（`gate` 清零）、非连续 `x` / `modulation`、形状错误（`3*hidden` 不匹配、行数不能整除、无调制行）、0-d 输入、`hidden == 0`、`eps < 0`、dtype/device 不匹配、不支持的 dtype
- `torch.ops.tinyops.adarmsnorm` 命名空间直调
- CUDA Graph capture / 多次 replay（3 dtype × 2 种调制广播模式，同时校验 `out` 与 `gate`）、非默认 CUDA stream

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- dtype：`float32` / `float16` / `bfloat16`
- 形状：`x=(rows, 1024)`，`modulation=(1, 3072)`（pi0.5 预计算调制表的单行广播用法），`rows ∈ {1, 16, 128, 256, 1024, 4096, 16384}`，与 PyTorch eager 参考对比
- 指标：访存量 `(2 * numel + 4 * hidden) * elem_size`（x 读写、modulation 读、gate 写），算力按 `6 FLOPs/elem` 估算

![AdaRMSNorm benchmark](../../benchmark/adarmsnorm/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/adarmsnorm/benchmark_results.md)，关键尺寸（`rows=16,384, hidden=1024`）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 0.1688 | 795.2 | 0.7726 | 173.7 | 4.58x |
| float16 | 0.0870 | 771.1 | 1.0269 | 65.4 | 11.80x |
| bfloat16 | 0.0869 | 772.5 | 1.0253 | 65.5 | 11.80x |

结论：达到 ~771–795 GB/s（`hidden=1024` 下单行较短，归约开销占比更高）；单次全局读取 `x`（fp32 寄存器缓存）使 fp16/bf16 提升约 5%。相比 PyTorch eager 组合实现快 4.6x（fp32）到 11.8x（fp16/bf16），小 batch 下也保持 8–14x 加速（省去多次 kernel 启动与中间张量）。

### 复现

```bash
python benchmark/adarmsnorm/benchmark.py
```
