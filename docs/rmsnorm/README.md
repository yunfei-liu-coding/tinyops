# RMSNorm 算子

## 算子定义

对输入 `x` 的最后一维做 RMSNorm：

```
y = x * rsqrt(mean(x^2, dim=-1) + eps) * weight
```

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `x`：contiguous 张量，shape `(..., hidden)`，`hidden = x.size(-1)`
- 输入 `weight`：contiguous 1-D 张量，shape `(hidden,)`，dtype / device 与 `x` 相同
- 输出：新分配的同 shape / dtype / device 张量

## 接口

- C++/CUDA 实现：[csrc/ops/rmsnorm.cu](../../csrc/ops/rmsnorm.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.rmsnorm(Tensor x, Tensor weight, float eps) -> Tensor`，CPU / CUDA dispatch key 均绑定 `tinyops::RmsNorm`
- Python 封装：[tinyops/ops/rmsnorm.py](../../tinyops/ops/rmsnorm.py)，对外暴露 `tinyops.rmsnorm(x, weight, eps=1e-5)`
- 构建加载：复用 [tinyops/_ext.py](../../tinyops/_ext.py)，`csrc/ops/*.cu` 会被自动收集进扩展模块

## 设计思路

### 1. 接口与校验

- 入口用 `TORCH_CHECK` 完成校验：设备为 CPU/CUDA、dtype 为 `float32/float16/bfloat16`、`x`/`weight` 均 contiguous、`x.dim() >= 1`、`weight` 为 1-D 且长度等于 `hidden`、`weight` 与 `x` 的 dtype / device 一致、`hidden > 0`、`eps >= 0`。
- 输出用 `torch::empty_like(x)` 分配，复用 PyTorch caching allocator；`rows == 0` 时直接返回空张量。

### 2. 数值实现

- 平方和归约与归一化统一在 `float32` 下进行：`float16/bfloat16` 输入先提升为 `float32`，最后按 round-to-nearest 转回低精度。
- CUDA 端归约完成后用 `rsqrtf(sum_sq / hidden + eps)`；CPU 端平方和使用 `double` 累加（`std::sqrt` 后转 float）以保证大 `hidden` 下的精度。
- 通过 `AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, ...)` 做模板分派。

### 3. CUDA Kernel

- **并行划分**：一个 block 负责一行（`rows` 维度用 grid-stride 循环覆盖，grid 上限 65535），避免跨 block 归约。
- **自适应 block 大小**：按每行工作量（向量化后每行 128-bit 块数，或标量元素数）在 `{32, 64, 128, 256}` 中选择最小够用的线程数，短行（如 `hidden=512` 的 fp16 只有 64 个向量块）不会出现大量线程空转。
- **128-bit 向量化**：
  - `float32`：`float4`（一次处理 4 个元素）
  - `float16` / `bfloat16`：`uint4` + `__half2` / `__nv_bfloat162` 解包为 `float2`（一次处理 8 个元素）
  - 条件：`hidden % kElems == 0` 且 `x`、`weight`、`y` 指针均 16 字节对齐；不满足时走标量路径
- **两趟（two-pass）算法**：
  1. Pass 1：各线程遍历本行元素，累加 `x^2` 到寄存器，然后 block 内归约：先 warp 内 `__shfl_down_sync`，再通过 shared memory 汇总各 warp 并广播总和到所有线程。
  2. Pass 2：计算 `inv_rms = rsqrtf(sum_sq / hidden + eps)`，各线程再次遍历本行，计算 `y = x * inv_rms * weight` 并写回。
  - 两趟之间数据通常仍在该行对应的 L1/L2 缓存中，第二趟读取基本命中缓存。
- 使用 `at::cuda::getCurrentCUDAStream()` 与 `c10::cuda::CUDAGuard`，launch 后检查 `cudaGetLastError()`；不做任何 host-device 同步，兼容外部 stream 与 CUDA Graph capture/replay。

### 4. CPU 路径

- 逐行处理：第一遍用 `double` 累加平方和，计算 `inv_rms`，第二遍归一化并乘 `weight`。优先保证正确性与可读性，后续可加 OpenMP / SIMD。

### 5. 边界情况

- `rows == 0`（如 shape `(0, hidden)`）：不启动 kernel，直接返回空张量。
- `hidden` 不是 4/8 的倍数或指针未 16 字节对齐：自动走标量 kernel，结果一致。
- 非法输入（非连续、权重形状/dtype/device 不匹配、`hidden == 0`、`eps < 0`、不支持的 dtype）抛出明确的 `RuntimeError`。

## 测试

[tests/test_rmsnorm.py](../../tests/test_rmsnorm.py) 覆盖（共 73 个用例）：

- `2 device × 3 dtype × 8 shape`（`(1,1)`、`(3,7)`、`(5,127)`、`(3,1023)` 等标量/尾部路径，`(4,64)`、`(2,3,1024)`、`(7,4096)`、`(1024,4096)` 等向量化路径），与 `torch.nn.functional.rms_norm` 对比
- 多组 `eps`（`1e-6`、`1e-5`、`1e-3`）
- 空行张量 `(0, 512)`、非连续 `x` / `weight`、权重形状/dtype/device 不匹配、0-d 输入、`hidden == 0`、`eps < 0`、不支持的 dtype
- `torch.ops.tinyops.rmsnorm` 命名空间直调
- CUDA Graph：3 种 dtype × 2 种 shape（`(256, 4096)` 向量化路径、`(5, 1023)` 标量路径）的 capture / 多次 replay（同时更新 `x` 与 `weight`）校验
- 非默认 CUDA stream 上执行正确性

## Benchmark

### 测试方法

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，L2 6 MB）
- dtype：`float32` / `float16` / `bfloat16`
- 两组扫描：
  1. **主扫描**：固定 `hidden=4096`，`rows ∈ {1, 16, 128, 256, 1024, 4096, 16384}`（总元素 4K ~ 64M）
  2. **hidden 扫描**：固定 `rows=4096`，`hidden ∈ {512, 1024, 2048, 4096, 8192, 16384}`
- 计时：预热 10 次后，每个尺寸做 5 轮连续调用（每轮 20~2000 次，按元素数自适应），用 `torch.cuda.Event` 计时取中位数
- 指标定义：
  - 访存量 `bytes = (2 * numel + hidden) * elem_size`（读 `x`、写 `y`、读一次 `weight`）
  - 有效带宽 `GB/s = bytes / latency`
  - 算力按 `4 FLOPs/elem`（`x*x`、累加、`*inv_rms`、`*weight`）估算：`TFLOPS = 4 * numel / latency`
  - 理论峰值：带宽 912.1 GB/s；FP32 FMA 峰值 34.71 TFLOPS

### 结果图

主扫描（`hidden=4096`，随总元素数变化）：

![RMSNorm benchmark](../../benchmark/rmsnorm/benchmark.png)

hidden 扫描（`rows=4096`，随 hidden 大小变化）：

![RMSNorm hidden sweep](../../benchmark/rmsnorm/benchmark_hidden.png)

完整数据见 [benchmark_results.md](../../benchmark/rmsnorm/benchmark_results.md)，关键尺寸数据（主扫描，`hidden=4096`）：

| dtype | rows | numel | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| float32 | 1,024 | 4,194,304 | 0.0539 | 622.6 | 0.31 | 0.0653 | 514.3 | 1.21x |
| float32 | 4,096 | 16,777,216 | 0.2175 | 617.2 | 0.31 | 0.2469 | 543.6 | 1.14x |
| float32 | 16,384 | 67,108,864 | 0.8684 | 618.2 | 0.31 | 0.9735 | 551.5 | 1.12x |
| float16 | 1,024 | 4,194,304 | 0.0265 | 634.1 | 0.63 | 0.0323 | 520.2 | 1.22x |
| float16 | 4,096 | 16,777,216 | 0.0975 | 688.5 | 0.69 | 0.1203 | 557.8 | 1.23x |
| float16 | 16,384 | 67,108,864 | 0.4005 | 670.3 | 0.67 | 0.4874 | 550.8 | 1.22x |
| bfloat16 | 1,024 | 4,194,304 | 0.0265 | 633.1 | 0.63 | 0.0322 | 520.9 | 1.22x |
| bfloat16 | 4,096 | 16,777,216 | 0.0974 | 689.2 | 0.69 | 0.1209 | 555.2 | 1.24x |
| bfloat16 | 16,384 | 67,108,864 | 0.4012 | 669.2 | 0.67 | 0.4874 | 550.8 | 1.21x |

hidden 扫描（`rows=4096`，带宽 GB/s）：

| hidden | float32 tinyops / torch | float16 tinyops / torch | bfloat16 tinyops / torch |
|---:|---:|---:|---:|
| 512 | 653.0 / 641.9 (1.02x) | 626.2 / 615.8 (1.02x) | 621.7 / 610.5 (1.02x) |
| 1,024 | 728.6 / 631.3 (1.15x) | 656.6 / 647.7 (1.01x) | 656.0 / 646.1 (1.02x) |
| 2,048 | 690.3 / 588.2 (1.17x) | 723.4 / 629.2 (1.15x) | 722.0 / 628.7 (1.15x) |
| 4,096 | 618.0 / 544.0 (1.14x) | 688.1 / 557.3 (1.23x) | 689.2 / 556.6 (1.24x) |
| 8,192 | 549.6 / 546.7 (1.01x) | 578.9 / 533.1 (1.09x) | 579.5 / 533.3 (1.09x) |
| 16,384 | 550.9 / 548.2 (1.00x) | 548.3 / 539.3 (1.02x) | 548.6 / 539.1 (1.02x) |

### 结论与分析

- **性能**：在常见 transformer 尺寸（`hidden=4096`）上，三种精度均稳定在 **~620–690 GB/s**，比 PyTorch 原生 `F.rms_norm` 快 **12%~24%**；小批量场景优势更明显（如 1 行时 1.4~1.7x，主要来自更低的分派与 kernel 启动开销）。
- **hidden 尺寸影响**：`hidden=1024~4096` 时带宽最高（~620–730 GB/s）；`hidden=512` 通过自适应 block 大小避免了线程空转，仍保持 ~620–650 GB/s；`hidden >= 8192` 时回落到 ~550 GB/s（与 PyTorch 持平）。
- **与带宽上限的差距**：纯拷贝基线约 820 GB/s，RMSNorm 最高 ~730 GB/s，差距主要来自：
  1. 两趟读取 `x`（第二趟虽多命中 L1/L2，但仍有额外指令与缓存压力）；
  2. 每行需要一次 block 内归约与同步（`__syncthreads`），在 `hidden` 较大时每行归约成本更明显；
  3. `hidden >= 8192` 时单行 working set（fp32 为 32–64 KB）超过 L1 有效容量，第二趟需要从 L2 重新读取，带宽进一步下降。
- **后续优化方向**：
  - 单趟方案：把 `x` 缓存在寄存器（每线程固定元素数）或 shared memory 中，归约后直接用缓存值归一化，省掉第二趟全局读；
  - `hidden` 较大时使用 shared memory 动态缓存（需 `cudaFuncSetAttribute` 申请更大 shared memory）或分块归约；
  - 极小 `hidden`（如 < 256）时改为一个 warp 处理一行、一个 block 处理多行，提高占用率。

### 复现

```bash
python benchmark/rmsnorm/benchmark.py
# 可选：--device cuda:0
```
