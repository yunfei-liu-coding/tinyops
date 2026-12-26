# masked_scatter 算子

## 算子定义

按行掩码将视觉 token 注入文本 embedding（等价 `Tensor.masked_scatter` 的逐行版本）：

- mask 为 true 的行按行主序（跨所有前导维）依次接收 `source` 的连续行；其余行复制 `input`。
- 支持 dtype：`float32` / `float16` / `bfloat16`
- 支持设备：CPU、CUDA
- 输入 `input`：contiguous `(..., H)`；`mask`：contiguous bool，形状为 `input.shape[:-1]`（逐行 mask）或 `input.shape`（行内常量 mask，取每行首元素，匹配 `mask.expand_as(input)` 的用法）；`source`：contiguous `(num_selected, H)`，同 dtype、同设备
- 输出：新分配张量，shape / dtype / device 同 `input`

## 接口

- C++/CUDA 实现：[csrc/ops/masked_scatter.cu](../../csrc/ops/masked_scatter.cu)（与 `deepstack_add` 共用）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.masked_scatter(Tensor input, Tensor mask, Tensor source) -> Tensor`
- Python 封装：[tinyops/ops/masked_scatter.py](../../tinyops/ops/masked_scatter.py)，对外暴露 `tinyops.masked_scatter(input, mask, source)`

## 设计思路

- **校验**：`input` 浮点 dtype / contiguous；`mask` 为 bool 且形状匹配；`source` 为 2-D `(M, H)`、同 dtype / 设备；`rows == 0` 或 `H == 0` 直接返回空张量。CUDA 上不检查 `M` 是否足够（避免 host 同步，保证 CUDA Graph 兼容），要求调用方保证 `M >= 选中行数`；CPU 路径会检查并报错。
- **CUDA 两阶段**：
  1. `ComputeRowIndexKernel`：单 block 256 线程按 256 行分块做共享内存前缀和，写出每行的源行号 `row_idx[r]`（未选中为 -1）；
  2. `ApplyRowsKernel`：每行一个 block（grid-stride，上限 65535），选中的行从 `source[row_idx[r]]` 拷贝、其余行从 `input` 拷贝；行字节数为 16 的倍数且指针 16B 对齐时使用 `uint4` 128-bit 向量拷贝。
- **CPU**：逐行顺序拷贝。
- **CUDA 调度**：`CUDAGuard` + 当前 stream，无 host 同步，兼容 CUDA Graph。

## 测试

[tests/test_masked_scatter.py](../../tests/test_masked_scatter.py) 覆盖（共 106 个用例）：

- 3 dtype × CPU / CUDA × 逐行 / 全量 mask × 6 种 `(leading, 选中行数)`（含 0、全选、多维前导、1-D）
- hidden `{1, 7, 256, 4096}`（覆盖向量化与尾部路径）、空张量
- 输入校验（mask dtype / 形状、source 形状 / dtype / 设备 / 行数不足、contiguous）
- `torch.ops.tinyops.masked_scatter`、CUDA Graph、非默认 stream

## Benchmark

脚本：[benchmark/benchmark.py](../../benchmark/masked_scatter/benchmark.py)，结果：[benchmark_results.md](../../benchmark/masked_scatter/benchmark_results.md)、[benchmark.png](../../benchmark/masked_scatter/benchmark.png)。

配置：`B=1, hidden=2048`，25% 视觉 token，RTX 3080 Ti，对比 `Tensor.masked_scatter`（全量 mask）：

| seq_len | f32 ours / torch | f16 ours / torch | bf16 ours / torch |
|---:|---|---|---|
| 512 | 0.0193 ms (3.80x) / 0.0735 ms | 0.0107 ms (5.63x) / 0.0602 ms | 0.0106 ms (5.65x) / 0.0600 ms |
| 2048 | 0.0569 ms (3.84x) / 0.2185 ms | 0.0359 ms (4.86x) / 0.1747 ms | 0.0361 ms (4.85x) / 0.1750 ms |
| 8192 | 0.1996 ms (3.92x) / 0.7835 ms | 0.1185 ms (5.16x) / 0.6112 ms | 0.1183 ms (5.17x) / 0.6116 ms |

大尺寸达到 ~640–760 GB/s（~70–83% HBM 峰值），较 torch 通用 masked_scatter 快 3.8–5.7x。

### 复现

```bash
python benchmark/masked_scatter/benchmark.py
```
