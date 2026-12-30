# LayerNorm 算子

## 算子定义

对输入最后一维做 LayerNorm（含 weight 与 bias）：

```
mean = mean(x, dim=-1)
var  = mean((x - mean)^2, dim=-1)
y    = (x - mean) * rsqrt(var + eps) * weight + bias
```

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `x`：contiguous 张量，shape `(..., hidden)`
- 输入 `weight` / `bias`：contiguous 1-D 张量，shape `(hidden,)`，dtype / device 与 `x` 相同
- 输出：新分配的同 shape / dtype / device 张量
- 用途：pi0.5 中 SigLIP 视觉编码器的 `layer_norm1` / `layer_norm2` / `post_layernorm`

## 接口

- C++/CUDA 实现：[csrc/ops/layernorm.cu](../../csrc/ops/layernorm.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.layernorm(Tensor x, Tensor weight, Tensor bias, float eps) -> Tensor`
- Python 封装：[tinyops/ops/layernorm.py](../../tinyops/ops/layernorm.py)，对外暴露 `tinyops.layernorm(x, weight, bias, eps=1e-5)`

## 设计思路

- **校验**：设备、dtype、contiguous、`x.dim() >= 1`、`weight` / `bias` 为 1-D 且长度等于 `hidden`、与 `x` 同 dtype / device、`hidden > 0`、`eps >= 0`。
- **数值实现**：mean / variance / affine 全部在 `float32` 下计算；CPU 端 mean / variance 用 `double` 累加。
- **CUDA Kernel**：
  - 一个 block 负责一行（grid-stride 覆盖 `rows`，上限 65535），三趟：求均值 → 求中心化方差 → 归一化并乘 weight 加 bias；两趟归约复用 [csrc/include/tinyops/row_norm.h](../../csrc/include/tinyops/row_norm.h) 的 `BlockReduceSum`（warp shuffle + shared memory，末尾屏障保证 shared 复用安全）。
  - 128-bit 向量化：`float32` 用 `float4`（4 元素），`float16/bfloat16` 用 `uint4`（8 元素）；`hidden` 不是 4/8 的倍数或指针未对齐时走标量路径。
  - block 大小按每行工作量自适应选择 `{32, 64, 128, 256}`。
  - 使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步，兼容 CUDA Graph。
- **CPU 路径**：逐行三趟标量计算，优先正确性与可读性。

## 测试

[tests/test_layernorm.py](../../tests/test_layernorm.py) 覆盖（共 71 个用例）：

- `2 device × 3 dtype × 8 shape`（`(1,1)`、`(3,7)`、`(5,127)`、`(3,1023)` 标量/尾部路径，`(4,64)`、`(2,3,1024)`、`(7,4096)`、`(1024,4096)` 向量化路径），与 `F.layer_norm` 对比
- 多组 `eps`（`1e-6`、`1e-5`、`1e-3`）
- 空行张量 `(0, 512)`、非连续 `x` / `weight` / `bias`、weight/bias 形状不匹配、dtype/device 不匹配、0-d 输入、`hidden == 0`、`eps < 0`、不支持的 dtype
- `torch.ops.tinyops.layernorm` 命名空间直调
- CUDA Graph capture / 多次 replay（同时更新 `x`、`weight`、`bias`）、非默认 CUDA stream

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- dtype：`float32` / `float16` / `bfloat16`
- 扫描：`hidden=4096`，`rows ∈ {1, 16, 128, 256, 1024, 4096, 16384}`，与 `F.layer_norm` 对比
- 指标：逻辑访存量 `(2 * numel + 2 * hidden) * elem_size`，算力按 `6 FLOPs/elem` 估算

![LayerNorm benchmark](../../benchmark/layernorm/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/layernorm/benchmark_results.md)，关键尺寸（`rows=16,384, hidden=4096`）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 0.6569 | 817.3 | 0.9775 | 549.3 | 1.49x |
| float16 | 0.3301 | 813.3 | 0.4856 | 552.8 | 1.47x |
| bfloat16 | 0.3298 | 813.9 | 0.4856 | 552.8 | 1.47x |

结论：三种精度均达到 ~813–817 GB/s（约 90% 峰值带宽），比 PyTorch `F.layer_norm` 快 47%–49%；`x` 的 fp32 值缓存于寄存器，均值 / 方差 / 仿射三阶段只从全局内存读取一次 `x`。

### 复现

```bash
python benchmark/layernorm/benchmark.py
```
