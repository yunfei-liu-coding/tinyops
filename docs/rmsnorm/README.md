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
| float32 | 1,024 | 4,194,304 | 0.0446 | 752.7 | 0.38 | 0.0653 | 514.0 | 1.46x |
| float32 | 4,096 | 16,777,216 | 0.1669 | 804.2 | 0.40 | 0.2468 | 543.9 | 1.48x |
| float32 | 16,384 | 67,108,864 | 0.6550 | 819.7 | 0.41 | 0.9739 | 551.3 | 1.49x |
| float16 | 1,024 | 4,194,304 | 0.0242 | 692.8 | 0.69 | 0.0322 | 520.9 | 1.33x |
| float16 | 4,096 | 16,777,216 | 0.0854 | 785.9 | 0.79 | 0.1204 | 557.3 | 1.41x |
| float16 | 16,384 | 67,108,864 | 0.3289 | 816.2 | 0.82 | 0.4872 | 551.0 | 1.48x |
| bfloat16 | 1,024 | 4,194,304 | 0.0242 | 692.2 | 0.69 | 0.0321 | 522.3 | 1.33x |
| bfloat16 | 4,096 | 16,777,216 | 0.0856 | 784.5 | 0.78 | 0.1205 | 557.1 | 1.41x |
| bfloat16 | 16,384 | 67,108,864 | 0.3291 | 815.7 | 0.82 | 0.4872 | 551.0 | 1.48x |

hidden 扫描（`rows=4096`，带宽 GB/s）：

| hidden | float32 tinyops / torch | float16 tinyops / torch | bfloat16 tinyops / torch |
|---:|---:|---:|---:|
| 512 | 669.8 / 641.9 (1.04x) | 644.3 / 612.9 (1.05x) | 641.7 / 607.6 (1.06x) |
| 1,024 | 740.2 / 630.5 (1.17x) | 676.2 / 645.0 (1.05x) | 672.6 / 645.6 (1.04x) |
| 2,048 | 786.4 / 588.6 (1.34x) | 737.5 / 633.9 (1.16x) | 737.5 / 631.3 (1.17x) |
| 4,096 | 804.0 / 543.7 (1.48x) | 785.9 / 557.3 (1.41x) | 784.5 / 558.1 (1.41x) |
| 8,192 | 815.0 / 546.5 (1.49x) | 806.0 / 533.1 (1.51x) | 805.7 / 533.0 (1.51x) |
| 16,384 | 815.5 / 548.3 (1.49x) | 813.1 / 539.0 (1.51x) | 812.6 / 539.0 (1.51x) |

### 结论与分析

- **性能**：单趟寄存器缓存方案（fp32 值缓存在寄存器，归约后直接归一化，`x` 仅从全局内存读一次）使 `hidden=4096` 时三种精度达到 **~752–820 GB/s**（约 90% 峰值带宽），比 PyTorch 原生 `F.rms_norm` 快 **33%~49%**；小批量场景优势更明显（如 1 行时 1.4~2.2x，主要来自更低的分派与 kernel 启动开销）。
- **hidden 尺寸影响**：`hidden=1024~16384` 时达到 ~740–820 GB/s；`hidden=512` 通过自适应 block 大小避免了线程空转，仍保持 ~642–670 GB/s；`hidden=16384` 的 fp32 单行使用新增的 `kVecs=16` 寄存器缓存路径（仅 fp32 实例化，避免 16-bit 缓存翻倍导致寄存器溢出），从两趟的 ~551 GB/s 提升到 ~815 GB/s。
- **单趟实现**：按 `hidden / kElems` 选择自适应 block（32/64/128/256）与每线程矢量数 `kVecs ∈ {1,2,4,8}`（fp32 额外支持 `kVecs=16`），`kVecs` 超出上限时回退两趟；归约顺序与两趟版本一致，数值逐位一致。
- **后续优化方向**：
  - `hidden > 16384`（fp32）或极大行宽时使用 shared memory 动态缓存（需 `cudaFuncSetAttribute` 申请更大 shared memory）避免回退两趟；
  - 极小 `hidden`（如 < 256）时改为一个 warp 处理一行、一个 block 处理多行，提高占用率。

### 复现

```bash
python benchmark/rmsnorm/benchmark.py
# 可选：--device cuda:0
```
