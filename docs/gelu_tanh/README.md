# Tanh GELU 算子

## 算子定义

逐元素 tanh 近似 GELU：

```
y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
```

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `x`：contiguous 张量，任意 shape（0-d 标量到高维）
- 输出：新分配的同 shape / dtype / device 张量

## 接口

- C++/CUDA 实现：[csrc/ops/gelu_tanh.cu](../../csrc/ops/gelu_tanh.cu)
- 共享激活函数头文件：[csrc/include/tinyops/activation.h](../../csrc/include/tinyops/activation.h)（`GeluTanhFloat`）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.gelu_tanh(Tensor x) -> Tensor`
- Python 封装：[tinyops/ops/gelu_tanh.py](../../tinyops/ops/gelu_tanh.py)，对外暴露 `tinyops.gelu_tanh(x)`

## 设计思路

- **校验**：设备为 CPU/CUDA、dtype 为 `float32/float16/bfloat16`、`x` contiguous；`numel == 0` 时直接返回空张量。
- **数值实现**：`float16/bfloat16` 输入先提升为 `float32`，用 `0.5 * x * (1 + tanh(0.7978845608 * (x + 0.044715 * x^3)))` 计算后按 round-to-nearest 转回低精度；与 `torch.nn.functional.gelu(x, approximate="tanh")` 对齐。
- **128-bit 向量化**：复用 [csrc/include/tinyops/row_norm.h](../../csrc/include/tinyops/row_norm.h) 的 `RowVecTraits`：`float32` 一次处理 4 个元素（`float4`），`float16/bfloat16` 一次处理 8 个元素（`uint4` + `__half2` / `__nv_bfloat162`）；向量主体与尾部标量在同一 kernel 内完成。指针未 16 字节对齐或元素数不足一个向量时自动走标量 kernel。
- **CUDA 调度**：grid-stride 循环 + `NumBlocks`（上限 65535），`kThreadsPerBlock = 256`；使用 `CUDAGuard` 与当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步，兼容 CUDA Graph。
- **CPU 路径**：逐元素标量循环，优先正确性与可读性。

## 测试

[tests/test_gelu_tanh.py](../../tests/test_gelu_tanh.py) 覆盖（共 78 个用例）：

- `2 device × 3 dtype × 9 shape`（0-d 标量、`(1,)`、`(7,)`、`(9,)`、`(1023,)`、`(1024, 33)`、`(1<<20,)`、`((1<<20)+3,)` 等向量化与尾部路径），与 `torch.nn.functional.gelu(x, approximate="tanh")` 对比
- 极值（`-100 ~ 100`）、空张量、非连续输入、不支持的 dtype
- `torch.ops.tinyops.gelu_tanh` 命名空间直调
- CUDA Graph capture / 多次 replay、非默认 CUDA stream

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- dtype：`float32` / `float16` / `bfloat16`
- 扫描：一维张量 `n ∈ {4K, 64K, 256K, 1M, 4M, 16M, 64M}`，与 `F.gelu(x, approximate="tanh")` 对比
- 指标：访存量 `2 * numel * elem_size`，算力按 `10 FLOPs/elem` 估算

![Tanh GELU benchmark](../../benchmark/gelu_tanh/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/gelu_tanh/benchmark_results.md)，关键尺寸（`n=67,108,864`）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 0.6543 | 820.5 | 0.6537 | 821.3 | 1.00x |
| float16 | 0.3294 | 815.0 | 0.3306 | 811.8 | 1.00x |
| bfloat16 | 0.3295 | 814.6 | 0.3307 | 811.7 | 1.00x |

结论：大尺寸下达到 ~815–820 GB/s（约 90% 理论带宽），与 PyTorch 原生 tanh 近似 `F.gelu` 持平；小尺寸（≤ 256K 元素）主要受 launch 开销影响，与 PyTorch 互有胜负。

### 复现

```bash
python benchmark/gelu_tanh/benchmark.py
```
