# grouped_gemma_rmsnorm 算子

## 算子定义

对输入最后一维按 `group_size` 分组做 Gemma 风格的 RMSNorm：最后一维 `H` 被切成 `H / group_size` 个连续分组，**每个 (token, group) 块独立计算方差**，权重按 `1 + weight` 缩放（权重仍为整条 `(H,)`，各分组取对应的 `group_size` 切片）：

```
y[..., i] = x[..., i] * rsqrt(mean_{j in group(i)}(x[..., j]^2) + eps) * (1 + weight[i])
group(i)  = [ (i // group_size) * group_size, (i // group_size + 1) * group_size )
```

`group_size == H` 时退化为 `gemma_rmsnorm`。

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `x`：contiguous 张量，shape `(..., hidden)`，`hidden % group_size == 0`
- 输入 `weight`：contiguous 1-D 张量，shape `(hidden,)`，dtype / device 与 `x` 相同；零初始化时等价于恒等缩放
- `group_size`：每组元素数，必须 `> 0` 且整除 `hidden`（参考实现 sglang JIT kernel 额外要求 `group_size % 512 == 0`；tinyops 无此限制，任意 group_size 都支持，非向量化对齐时走标量路径）
- `eps`：加到均方上的小常数，默认 `1e-6`
- 输出：新分配的同 shape / dtype / device 张量；输入不被修改
- 用途：Qwen4-35B-A3B 的 mHC 超连接（`hc * hidden = 10240` 按 `group = hidden = 2560` 分 4 组）与 PLE 的 norm；mHC 的 `hc_norm` 与 PLE 的三个 norm 共用

## 接口

- C++/CUDA 实现：[csrc/ops/grouped_gemma_rmsnorm.cu](../../csrc/ops/grouped_gemma_rmsnorm.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.grouped_gemma_rmsnorm(Tensor x, Tensor weight, int group_size, float eps) -> Tensor`
- Python 封装：[tinyops/ops/grouped_gemma_rmsnorm.py](../../tinyops/ops/grouped_gemma_rmsnorm.py)
  - `tinyops.grouped_gemma_rmsnorm(x, weight, group_size, eps=1e-6, *, stream=None) -> y`
- 相关算子：`gemma_rmsnorm`（[docs/gemma_rmsnorm](../gemma_rmsnorm/README.md)）

## 设计思路

- **校验**：设备、dtype、contiguous、`x.dim() >= 1`、`weight` 为 1-D 且长度等于 `hidden`、与 `x` 同 dtype / device、`hidden > 0`、`group_size > 0`、`hidden % group_size == 0`、`eps >= 0`；`rows == 0` 返回空张量。
- **数值实现**：平方和归约与缩放均在 `float32` 下进行；仿射因子为 `1.0f + weight`，最后按 round-to-nearest 转回输入 dtype；CPU 端平方和用 `double` 累加（与 `gemma_rmsnorm` 一致）。
- **CUDA Kernel**：一个 block 处理一个 `(token, group)` 连续 chunk（共 `rows * num_groups` 个，`grid.x` 封顶 65535 并用 grid-stride 循环遍历），chunk 起始偏移 `chunk * group_size`，权重切片偏移 `(chunk % num_groups) * group_size`；两趟算法（平方和归约 → 归一化缩放），复用 [csrc/include/tinyops/row_norm.h](../../csrc/include/tinyops/row_norm.h) 的 `RowVecTraits`（fp32 `float4` / fp16、bf16 8 元素 `uint4`）与 `BlockReduceSum`；block 大小按每组向量/元素数在 `{32, 64, 128, 256}` 中自适应；`group_size % vec_width == 0` 且三指针 16B 对齐时走向量化路径，否则走标量路径。使用 `CUDAGuard` + 当前 stream，无 host 同步，兼容 CUDA Graph。

## 测试

[tests/test_grouped_gemma_rmsnorm.py](../../tests/test_grouped_gemma_rmsnorm.py)（共 91 个用例）覆盖：

- `2 device × 3 dtype × 10 组 (leading, hidden, group_size)`：1-D / 2-D / 3-D 输入、单组（`group_size == hidden`）、多组、奇数 `group_size = 127`、非向量宽度 `group_size = 11`、Qwen4 mHC 形状 `(32, 10240, 2560)` 与 `(2, 5, 10240, 2560)`、大量 chunk（256 行 × 1 组），与 PyTorch 参考实现对比
- 多组 `eps` 与默认 `eps = 1e-6`；`group_size == hidden` 时结果与 `gemma_rmsnorm` 一致
- 空行张量、非连续 `x` / `weight`、weight 形状不匹配、`group_size <= 0` / 不整除 `hidden`、dtype / device 不匹配、0-d 输入、`hidden == 0`、`eps < 0`、不支持的 dtype
- `torch.ops.tinyops.grouped_gemma_rmsnorm` 命名空间直调
- CUDA Graph capture / 多次 replay（mHC 形状与奇数 group_size）、非默认 CUDA stream、`tests/test_stream_arg.py` 显式 `stream=` 用例

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，912.1 GB/s）
- 形状：Qwen4 mHC `hc = 4, hidden = 2560` → `H = 10240, group_size = 2560`
- 扫描：`rows ∈ {1, 16, 128, 256, 1024, 4096, 16384}`，与 PyTorch eager 组合实现（reshape + `pow(2).mean` + `rsqrt` + `flatten` + `(1 + weight)`）对比
- 指标：访存量 `(2 * numel + hidden) * elem_size`，算力按 `4 FLOPs/elem` 估算

![Grouped Gemma RMSNorm benchmark](../../benchmark/grouped_gemma_rmsnorm/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/grouped_gemma_rmsnorm/benchmark_results.md)，关键尺寸（`rows = 16,384, H = 10240`）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 1.6323 | 822.3 | 5.6654 | 236.9 | 3.47x |
| float16 | 0.8196 | 818.9 | 8.1121 | 82.7 | 9.90x |
| bfloat16 | 0.8198 | 818.7 | 8.1122 | 82.7 | 9.90x |

- 单次全局读取 `x`（fp32 寄存器缓存）后大尺寸达到 ~819–822 GB/s（约 90% 峰值带宽），fp16/bf16 上比 PyTorch eager 组合实现快 ~9.9x，fp32 快 ~3.5x；小 `rows`（1–16，chunk 数少、launch 开销主导）也有 8.7–14.8x 加速。
- `rows = 1` 时仅 4 个 chunk（4 个 block），带宽利用率低属正常；`rows >= 128` 后进入带宽受限区。

### 复现

```bash
python benchmark/grouped_gemma_rmsnorm/benchmark.py
```

## 示例

```python
import torch
import tinyops

# Qwen4 mHC：4 条流拼接为 (T, hc * hidden)，按 hidden 分组做 GemmaRMSNorm
T, hc, hidden = 32, 4, 2560
x = torch.randn(T, hc * hidden, device="cuda", dtype=torch.bfloat16)
weight = torch.randn(hc * hidden, device="cuda", dtype=torch.bfloat16) * 0.1
y = tinyops.grouped_gemma_rmsnorm(x, weight, group_size=hidden, eps=1e-6)
```
