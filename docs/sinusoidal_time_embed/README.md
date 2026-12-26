# sinusoidal_time_embed 算子

## 算子定义

pi0.5 flow-matching 调度器的 sinusoidal 时间嵌入。令 `half = dimension // 2`：

```
fraction[k] = k / (half - 1)        (half == 1 时取 0)
period[k]   = min_period * (max_period / min_period) ** fraction[k]
scaling[k]  = 2 * pi / period[k]
out[b, k]        = sin(scaling[k] * time[b])
out[b, half + k] = cos(scaling[k] * time[b])
```

等价 torch 实现：

```python
half = dimension // 2
fraction = torch.linspace(0.0, 1.0, half, dtype=torch.float32)
period = min_period * (max_period / min_period) ** fraction
scaling = 1.0 / period * 2.0 * math.pi
sin_input = scaling[None, :] * time[:, None].float()
out = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1).to(time.dtype)
```

- 支持 dtype：`float32`、`float16`、`bfloat16`（fp32 计算后一次性舍入回 `time.dtype`）
- 支持设备：CPU、CUDA
- 输入 `time`：contiguous 1-D `(B,)`
- 输入 `dimension`：正偶数
- 输入 `min_period` / `max_period`：有限且 `> 0`，默认 `4e-3` / `4.0`（pi0.5 默认）
- 输出：新分配 contiguous `(B, dimension)`，dtype / device 同 `time`
- 配合两次带 bias 的 `tinyops.linear` + `tinyops.silu` 即 pi0.5 的时间 MLP（`sinusoidal -> Linear -> SiLU -> Linear -> SiLU`）

## 接口

- C++/CUDA 实现：[csrc/ops/sinusoidal_time_embed.cu](../../csrc/ops/sinusoidal_time_embed.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.sinusoidal_time_embed(Tensor time, int dimension, float min_period, float max_period) -> Tensor`
- Python 封装：[tinyops/ops/sinusoidal_time_embed.py](../../tinyops/ops/sinusoidal_time_embed.py)，对外暴露 `tinyops.sinusoidal_time_embed(time, dimension, *, min_period=4e-3, max_period=4.0, stream=None)`

## 设计思路

- **校验**：`time` 为 1-D contiguous、dtype ∈ {f32, f16, bf16}；`dimension` 为正偶数；`min_period` / `max_period` 为有限正数。
- **CUDA Kernel**：2-D grid 覆盖 `(B, half)`，每个线程计算一个频率通道的 `period` / `scaling`（fp32，`powf`）并写出对应 `sin` 与 `cos` 两个输出；`B == 0` 时直接返回空输出。
- **CPU 路径**：逐 `(b, k)` 以 fp32 计算并写回。
- **CUDA 调度**：`CUDAGuard` + 当前 stream，无 host 同步，兼容 CUDA Graph。
- **精度**：与 torch eager fp32 链相比 `powf` 可能有 1–2 ulp 差异，大 `dimension`（`scaling` 达 ~1570）下经 `time` 放大约 ~2e-4，测试容差 f32 `rtol=2e-4, atol=3e-4`。

## 测试

[tests/test_sinusoidal_time_embed.py](../../tests/test_sinusoidal_time_embed.py) 覆盖（共 122 个用例）：

- `2 device × 3 dtype × 5 dimension (2/16/64/256/1024) × 3 batch (0/1/7)`，与 torch fp32 参考对比
- 自定义 `(min_period, max_period)`（含相等周期 `(1.0, 1.0)`）、`time == 0` 时 sin 部分为 0 / cos 部分为 1、负时间与大时间
- pi0.5 时间 MLP 链路（`sinusoidal -> linear -> silu -> linear -> silu`）
- 校验（time 维度 / contiguous / dtype、dimension 非正 / 奇数、min_period / max_period 非正 / NaN）
- `torch.ops.tinyops.sinusoidal_time_embed`、CUDA Graph capture / replay、非默认 stream 与显式 `stream=`

## Benchmark

脚本：[benchmark/benchmark.py](../../benchmark/sinusoidal_time_embed/benchmark.py)，结果：[benchmark_results.md](../../benchmark/sinusoidal_time_embed/benchmark_results.md)、[benchmark.png](../../benchmark/sinusoidal_time_embed/benchmark.png)。

配置：`dimension=1024`，`min_period=4e-3`，`max_period=4.0`，`batch ∈ {1, 4, 16, 64}`，RTX 3080 Ti，对比 torch eager 参考实现：

| batch | f32 ours / torch | f16 ours / torch | bf16 ours / torch |
|---:|---|---|---|
| 1 | 0.0053 ms (15.61x) / 0.0831 ms | 0.0054 ms (18.76x) / 0.1006 ms | 0.0055 ms (18.23x) / 0.0998 ms |
| 4 | 0.0054 ms (16.47x) / 0.0894 ms | 0.0056 ms (17.53x) / 0.0986 ms | 0.0054 ms (17.95x) / 0.0977 ms |
| 16 | 0.0054 ms (16.82x) / 0.0905 ms | 0.0054 ms (19.90x) / 0.1073 ms | 0.0054 ms (19.03x) / 0.1033 ms |
| 64 | 0.0060 ms (13.79x) / 0.0827 ms | 0.0058 ms (17.67x) / 0.1020 ms | 0.0058 ms (18.17x) / 0.1051 ms |

tinyops 稳定在 ~5.3–6.0 us（kernel launch 主导），较 torch eager 多 kernel 组合快 13.8–19.9x。

### 复现

```bash
python benchmark/sinusoidal_time_embed/benchmark.py
```
