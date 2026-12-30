# L2 Norm 算子

## 算子定义

对最后一维做 L2 归一化（Qwen3.5 GDN 的 per-head Q/K 归一化）：

```
y = x * rsqrt(sum(x^2, dim=-1) + eps)
```

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `x`：contiguous 张量，任意 shape `(..., D)`（例如 per-head 布局 `(B, S, H, D)`）
- 输出：新分配的同 shape / dtype / device 张量
- 精度：平方和归约与缩放都在 fp32 下计算，最后一次性舍入回输入 dtype（`eps` 默认 `1e-6`，与 FLA / phyai 约定一致）

## 接口

- C++/CUDA 实现：[csrc/ops/l2_norm.cu](../../csrc/ops/l2_norm.cu)
- 共享头文件：[csrc/include/tinyops/row_norm.h](../../csrc/include/tinyops/row_norm.h)（`RowVecTraits`、`BlockReduceSum`）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.l2_norm(Tensor x, float eps) -> Tensor`
- Python 封装：[tinyops/ops/l2_norm.py](../../tinyops/ops/l2_norm.py)，对外暴露 `tinyops.l2_norm(x, eps=1e-6)`

## 设计思路

- **校验**：`x` 为 CPU/CUDA、dtype 为 `float32/float16/bfloat16`、contiguous、`dim >= 1`、`D > 0`、`eps >= 0`；`rows == 0` 时直接返回空张量。
- **CUDA Kernel**：一个 block 处理一行（grid-stride 覆盖 `rows`，上限 65535），两趟计算：
  - 第一趟在 fp32 下累加 `sum(x^2)`，`BlockReduceSum` 归约后计算 `rsqrt(sum + eps)`；
  - 第二趟用 128-bit 向量（`RowVecTraits`）读取 `x` 并乘以 `inv_norm` 后写回；`D` 不是 4/8 的倍数或指针未对齐时走标量路径。
  - block 大小按每行工作量在 `{32, 64, 128, 256}` 中自适应；使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步，兼容 CUDA Graph。
- **CPU 路径**：`double` 累加平方和，fp32 计算 `inv_norm` 后逐元素缩放。

## 测试

[tests/test_l2_norm.py](../../tests/test_l2_norm.py) 覆盖（共 70 个用例）：

- `2 device × 3 dtype × 8 shape`（`(1,1)`、`(3,7)`、`(4,64)`、`(5,127)`、`(3,1023)`、`(2,3,1024)`、`(7,4096)`、`(2,3,4,128)` per-head 布局，覆盖向量化、尾部与标量路径），与 fp32 参考实现对比
- 默认 `eps=1e-6`、`eps ∈ {1e-6, 1e-5, 1e-3}`、零行、非连续输入、非法输入、不支持的 dtype
- `torch.ops.tinyops.l2_norm` 命名空间直调
- CUDA Graph capture / 多次 replay、非默认 CUDA stream

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- dtype：`float32` / `float16` / `bfloat16`
- 形状：`hidden=128`（GDN head_dim），`rows ∈ {64, 256, 1024, 4096, 16384}`，与 PyTorch 组合实现（fp32 平方和 + rsqrt + 缩放）对比
- 指标：访存量 `2 * numel * elem_size`（读 x、写 y），算力按 `4 FLOPs/elem` 估算

![L2 Norm benchmark](../../benchmark/l2_norm/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/l2_norm/benchmark_results.md)，关键尺寸（`rows=16,384, hidden=128`）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 0.0253 | 662.9 | 0.0726 | 231.2 | 2.87x |
| float16 | 0.0166 | 504.0 | 0.1100 | 76.2 | 6.61x |
| bfloat16 | 0.0167 | 502.7 | 0.1117 | 75.1 | 6.70x |

结论：单次全局读取 `x`（fp32 寄存器缓存）后 fp32 达到 ~663 GB/s，比 PyTorch 组合实现快 2.9x；fp16/bf16 达到 ~503 GB/s，快 6.6–6.7x（小行宽 `D=128` 下每行数据量小，带宽受 launch/归约开销限制）。

### 复现

```bash
python benchmark/l2_norm/benchmark.py
```
