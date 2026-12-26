# flow_update 算子

## 算子定义

pi0.5 action expert 去噪步之间的 flow-matching Euler 更新：

```
y = x + dt * v
```

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `x`：contiguous 任意 shape（含 0-d）
- 输入 `v`：contiguous，shape / dtype / device 与 `x` 相同
- 输入 `dt`：标量步长（可正可负）
- 输出：新分配 contiguous 张量，shape / dtype / device 同 `x`
- 精度：fp32 下计算 `x + dt * v`，最后一次性舍入回 `x.dtype`

## 接口

- C++/CUDA 实现：[csrc/ops/flow_update.cu](../../csrc/ops/flow_update.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.flow_update(Tensor x, Tensor v, float dt) -> Tensor`
- Python 封装：[tinyops/ops/flow_update.py](../../tinyops/ops/flow_update.py)，对外暴露 `tinyops.flow_update(x, v, dt, *, stream=None)`

## 设计思路

- **校验**：`x` / `v` 为浮点 dtype、contiguous、同设备、同 shape、同 dtype。
- **CUDA Kernel**：标量 grid-stride kernel 处理全部元素；元素数 ≥ 向量宽度且满足对齐时走 `RowVecTraits` 的 128-bit 向量化路径（`FlowUpdateKernelVec`，尾部标量处理）。`numel == 0` 时直接返回空张量。
- **CPU 路径**：fp32 标量计算后写回。
- **CUDA 调度**：`CUDAGuard` + 当前 stream，无 host 同步，兼容 CUDA Graph。

## 测试

[tests/test_flow_update.py](../../tests/test_flow_update.py) 覆盖（共 192 个用例）：

- `2 device × 3 dtype × 6 shape (()/(0,)/(1,)/(2,3)/(4,257)/(2,3,4,33)) × 5 dt (0/1/-0.5/0.1/1/3)`，与 fp32 参考对比，校验输出 contiguous 且 `x` / `v` 未被修改
- `dt == 0` 返回与 `x` 逐位一致、`dt == 1` 等价 `x + v`
- 10 步 Euler 迭代与闭式 `x0 + sum(dt * v)` 一致
- 校验（contiguous、dtype、shape 不一致、设备不一致）
- `torch.ops.tinyops.flow_update`、CUDA Graph capture / replay、非默认 stream 与显式 `stream=`

## Benchmark

脚本：[benchmark/benchmark.py](../../benchmark/flow_update/benchmark.py)，结果：[benchmark_results.md](../../benchmark/flow_update/benchmark_results.md)、[benchmark.png](../../benchmark/flow_update/benchmark.png)。

配置：`numel ∈ {4096, 65536, 1048576, 16777216}`，RTX 3080 Ti，对比 `x + dt * v` eager 实现：

| numel | f32 ours / torch | f16 ours / torch | bf16 ours / torch |
|---:|---|---|---|
| 4,096 | 0.0055 ms (2.00x) / 0.0110 ms | 0.0053 ms (2.37x) / 0.0126 ms | 0.0054 ms (1.74x) / 0.0095 ms |
| 65,536 | 0.0053 ms (1.89x) / 0.0100 ms | 0.0085 ms (1.11x) / 0.0094 ms | 0.0049 ms (1.87x) / 0.0091 ms |
| 1,048,576 | 0.0188 ms (1.58x) / 0.0297 ms | 0.0073 ms (2.36x) / 0.0172 ms | 0.0070 ms (2.36x) / 0.0165 ms |
| 16,777,216 | 0.2471 ms (1.68x) / 0.4143 ms | 0.1261 ms (1.69x) / 0.2130 ms | 0.1258 ms (1.69x) / 0.2130 ms |

大尺寸 fp32 达 ~815 GB/s（~89% HBM 峰值），低精度达 ~800 GB/s，较 torch eager 快 1.1–2.4x。

### 复现

```bash
python benchmark/flow_update/benchmark.py
```
