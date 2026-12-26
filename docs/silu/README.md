# SiLU 算子

## 算子定义

SiLU（swish）激活函数的逐元素计算：

```
y = x * sigmoid(x) = x / (1 + exp(-x))
```

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 要求输入 `x` 为 contiguous 张量，输出为新分配的同 shape / dtype / device 张量

## 接口

- C++/CUDA 实现：[csrc/ops/silu.cu](../../csrc/ops/silu.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册到 `torch.ops.tinyops` 命名空间，CPU / CUDA dispatch key 均绑定 `tinyops::Silu`
- Python 封装：[tinyops/ops/silu.py](../../tinyops/ops/silu.py)，对外暴露 `tinyops.silu(x)`
- 构建加载：[tinyops/_ext.py](../../tinyops/_ext.py)，使用 `torch.utils.cpp_extension.load` + ninja 增量编译到 `build/`，首次调用时自动构建

## 设计思路

### 1. 接口与校验

- 通过 `TORCH_CHECK` 在入口完成校验：设备必须是 CPU/CUDA、dtype 必须是 `float32/float16/bfloat16`、输入必须 contiguous（不做隐式拷贝，避免调用方误以为零开销）。
- 输出用 `torch::empty_like(x)` 分配，复用 PyTorch caching allocator，无额外内存清零/拷贝；`numel == 0` 直接返回空张量。
- 统一在 `tinyops::Silu` 中根据 `x.is_cuda()` 分派 CPU / CUDA 路径，注册时同时绑定 CPU 与 CUDA dispatch key。

### 2. 数值实现

- 计算统一在 `float32` 下进行：`float16/bfloat16` 输入先提升为 `float32`，用 `x / (1 + expf(-x))` 计算后再按 round-to-nearest 转回低精度，避免半精度下 `exp` 精度不足与中间溢出。
- CUDA 端使用快速指数 `__expf`（误差约 2 ulp，满足 fp32 `1e-5` 与 fp16/bf16 精度要求），CPU 端使用 `std::exp`。
- 通过 `AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, ...)` 做模板分派，kernel 以 `scalar_t` 为模板参数复用同一份代码。

### 3. CUDA Kernel

- 线程配置：`256` threads/block，grid 上限 `65535`，采用 grid-stride loop，可覆盖任意 `numel`（使用 `int64_t` 索引，支持超过 `2^31` 元素）。
- `float32`：输入输出 16 字节对齐时走 `float4` 128-bit 向量化主循环（一次访存处理 4 个元素），剩余 `numel % 4` 个尾部元素在同一 kernel 内用标量循环处理，不再因为尾数不整除 4 而整块退化为标量 kernel。
- `float16` / `bfloat16`：输入输出 16 字节对齐时走 `uint4` 128-bit 向量化主循环，每个 32-bit word 通过 `__half2` / `__nv_bfloat162` 解包为 2 个 `float` 计算后重新打包，单线程一次处理 8 个元素；尾部元素同样在 kernel 内标量处理。
- 指针非 16 字节对齐或 `numel` 过小（fp32 < 4、fp16/bf16 < 8）时回退到标量模板 kernel。
- 使用 `at::cuda::getCurrentCUDAStream()` 获取当前 stream、`c10::cuda::CUDAGuard` 切换设备，兼容多卡与外部 stream；launch 后检查 `cudaGetLastError()`。
- 纯 elementwise 访存模式：1 次读 + 1 次写，理论最小访存量为 `2 * numel * elem_size` 字节。

### 4. CPU 路径

- 标量循环 + `std::exp`，优先保证正确性与可读性；后续如需优化可加 OpenMP / SIMD 向量化。

### 5. 精度与 CUDA Graph 支持

- 支持 `float32` / `float16` / `bfloat16` 三种精度，CPU 与 CUDA 均可用；三者共用 `SiluFloat` 计算函数与标量模板 kernel，fp32 与 fp16/bf16 各有 128-bit 向量化快路径。
- CUDA Graph 兼容性设计：
  - kernel 始终启动在 `at::cuda::getCurrentCUDAStream()` 上，capture 期间 PyTorch 会把当前 stream 切到 capture stream，因此算子会被正确录制进 graph。
  - 不做任何 host-device 同步（无 `cudaDeviceSynchronize`、无 `.item()` 等），不在 host 侧读取设备数据。
  - 输出通过 `torch::empty_like` 分配，走 PyTorch caching allocator；capture 期间的分配落在 graph 私有内存池，replay 时复用同一块地址，`static_y` 可直接读取最新结果。
  - 不直接调用 `cudaMalloc/cudaFree`，launch 后的 `cudaGetLastError()` 在 capture 期间也合法。
- 使用方式（与普通算子一致，只需保证输入地址固定）：

```python
static_x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
# 预热（建议在 side stream 上，避免把懒加载录进 graph）
for _ in range(3):
    tinyops.silu(static_x)
torch.cuda.synchronize()

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    static_y = tinyops.silu(static_x)

static_x.copy_(new_data)  # 原地更新输入
g.replay()                # static_y 即为新输入的结果
```

### 6. 边界情况

- `numel == 0`：不启动 kernel，直接返回空张量。
- 非连续输入、不支持的 dtype、非 CPU/CUDA 设备：抛出明确的 `RuntimeError`。

## 测试

[tests/test_silu.py](../../tests/test_silu.py) 覆盖（共 78 个用例）：

- `2 device × 3 dtype × 9 shape`（含 0-d 标量、`7`/`9`/`1023`/`2^20+3` 等向量化尾部路径、`2^20`），与 `torch.nn.functional.silu` 对比
- 极值输入（`±100`、`±20`、`±1`、`0`）
- 空张量、非连续输入、不支持的 dtype
- `torch.ops.tinyops.silu` 命名空间直调
- CUDA Graph：3 种 dtype × 2 种 shape（`1024×1024` 与 `2^20 + 3`，覆盖 128-bit 向量化主循环与尾部标量处理）的 capture / 多次 replay 校验
- 非默认 CUDA stream 上执行正确性

## Benchmark

### 测试方法

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，L2 6 MB）
- dtype：`float32` / `float16` / `bfloat16`；size 从 `2^10` 到 `2^26`（1K ~ 64M 元素）
- 计时：预热 10 次后，每个尺寸做 5 轮连续调用（每轮按尺寸取 20~2000 次，使单轮耗时在毫秒级），用 `torch.cuda.Event` 计时并取中位数
- 指标定义：
  - 访存量 `bytes = 2 * numel * elem_size`（读一次、写一次）
  - 有效带宽 `GB/s = bytes / latency`
  - 算力按 `4 FLOPs/elem`（neg / exp / add / div，`exp` 记 1 次）估算：`TFLOPS = 4 * numel / latency`
  - 理论峰值：带宽 `2 * memory_clock_rate * memory_bus_width / 8`；FP32 FMA 峰值 `SM 数 × 128 × 2 × clock`

### 结果图

![SiLU benchmark](../../benchmark/silu/benchmark.png)

完整数据（含 1K~64M 全部尺寸）见 [benchmark_results.md](../../benchmark/silu/benchmark_results.md)，关键尺寸数据（大尺寸结果稳定，小尺寸受 ~5 µs launch 开销与系统噪声影响）：

| dtype | numel | bytes (MB) | tinyops (ms) | tinyops GB/s | tinyops TFLOPS | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| float32 | 1,048,576 | 8.389 | 0.0126 | 667.4 | 0.33 | 0.0121 | 691.2 | 0.97x |
| float32 | 4,194,304 | 33.554 | 0.0457 | 734.4 | 0.37 | 0.0452 | 742.6 | 0.99x |
| float32 | 16,777,216 | 134.218 | 0.1677 | 800.4 | 0.40 | 0.1674 | 801.9 | 1.00x |
| float32 | 67,108,864 | 536.871 | 0.6550 | 819.7 | 0.41 | 0.6542 | 820.6 | 1.00x |
| float16 | 1,048,576 | 4.194 | 0.0061 | 688.1 | 0.69 | 0.0072 | 579.0 | 1.19x |
| float16 | 4,194,304 | 16.777 | 0.0250 | 670.8 | 0.67 | 0.0251 | 669.6 | 1.00x |
| float16 | 16,777,216 | 67.109 | 0.0864 | 776.5 | 0.78 | 0.0869 | 771.9 | 1.01x |
| float16 | 67,108,864 | 268.435 | 0.3296 | 814.4 | 0.81 | 0.3308 | 811.6 | 1.00x |
| bfloat16 | 1,048,576 | 4.194 | 0.0065 | 646.4 | 0.65 | 0.0063 | 667.4 | 0.97x |
| bfloat16 | 4,194,304 | 16.777 | 0.0250 | 671.9 | 0.67 | 0.0249 | 672.5 | 1.00x |
| bfloat16 | 16,777,216 | 67.109 | 0.0864 | 777.0 | 0.78 | 0.0871 | 770.6 | 1.01x |
| bfloat16 | 67,108,864 | 268.435 | 0.3303 | 812.7 | 0.81 | 0.3309 | 811.3 | 1.00x |

### 结论与分析

- **小尺寸（≤ 2^18 元素）**：耗时约 5 µs，主要由 kernel launch 与调度开销决定，属于延迟受限区间，kernel 本身没有优化空间；需要更低延迟时可用 CUDA Graph 将多次调用合并录制/重放。
- **中等尺寸（2^18 ~ 2^22）**：working set 逐渐超过 6 MB L2 并转向 HBM，带宽快速爬升。
- **大尺寸（2^24 ~ 2^26）**：三种精度均达到 **~800–820 GB/s**，约为理论峰值 912 GB/s 的 **90%**，与 PyTorch 原生 `F.silu` 持平（差距 < 1%）。
- **算力**：fp32 最高约 0.41 TFLOPS、fp16/bf16 约 0.81 TFLOPS，远低于 FP32 FMA 峰值 34.7 TFLOPS，说明 SiLU 是典型的访存受限（memory-bound）算子。

### 优化空间分析（实测对比）

以 64M 元素为例，先测纯拷贝基线：`y.copy_(x)` / `x.clone()` 为 **820 GB/s**，与 fp32 SiLU 的 819.7 GB/s 完全一致——**fp32 已经达到这张卡实际可达的拷贝带宽上限**（理论峰值的 90%），继续调 kernel 没有意义。

针对 fp16/bf16 做了 128-bit 向量化前后对比（其余实验均在同一设备实测）：

| 方案 | 1M 元素 | 16M 元素 | 64M 元素 | 结论 |
|---|---:|---:|---:|---|
| fp16/bf16 标量 kernel（优化前） | ~540–560 GB/s | ~681–687 GB/s | ~750 GB/s | 16-bit 标量访存，指令数多、每线程 MLP 低 |
| fp16/bf16 `uint4` 8 元素向量化（已采用） | ~646–688 GB/s | ~777 GB/s | ~813–814 GB/s | 大尺寸 **+9%~14%**，中尺寸 **+15%~30%**，与 PyTorch 持平/略优 |
| fp32 `__fdividef` 近似除法 | 677 vs 686 GB/s | 803 vs 802 GB/s | 820 vs 820 GB/s | 无收益（访存受限，除法不在关键路径），未采用 |
| fp32 2× `float4` unroll | 670 vs 686 GB/s | 803 vs 802 GB/s | 820 vs 820 GB/s | 无收益，未采用 |
| fp32 `__ldcs`/`__stcs` 流式读写 | 745 vs 686 GB/s | 804 vs 802 GB/s | 819 vs 820 GB/s | 大尺寸无差异、小尺寸波动大且放弃输出 L2 复用，未采用 |

**剩余可选方向**（收益有限或属于功能扩展）：

- 为 `float16/bfloat16` 提供 in-place 版本（`silu_`）：带宽不变，但省一次输出显存分配与显存占用。
- CPU 路径目前是标量循环，可加 OpenMP / SIMD 向量化（当前未做，CUDA 为主要目标）。
- 小尺寸场景建议使用 CUDA Graph 或把多个算子融合，减少 launch 开销，而不是继续优化单 kernel。

### 复现

```bash
python benchmark/silu/benchmark.py
# 可选：--device cuda:0
```
