# moe_topk_sum 算子

## 算子定义

沿 top-k 维做加权求和（用于专家输出按 `(..., topk, H)` 组织时的归约）：

```
moe_topk_sum(x, weights):
  out[..., h] = sum_j weights[..., j] * x[..., j, h]
  fp32 累加、单次舍入到 x.dtype
```

- `x`：contiguous `(..., topk, H)`（至少 2 维），float32 / float16 / bfloat16，CPU / CUDA
- `weights`：contiguous float32，shape 为 `x.shape[:-1]`（即 `(..., topk)`），同设备（与 `topk_softmax` 输出一致）
- 返回新分配的 `(..., H)`，同 `x` dtype/设备；`topk == 0` 时输出全零；输入不被修改
- 说明：当 `x` 按 token 连续存放 `(T, topk, H)` 时可直接使用；若 `x` 已按 expert 重排为 padded 行（`moe_permute` 之后），应使用 `moe_sum_reduce`

## 接口

- C++/CUDA 实现：[csrc/ops/moe.cu](../../csrc/ops/moe.cu)（`MoeTopkSum`）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.moe_topk_sum(Tensor x, Tensor weights) -> Tensor`
- Python 封装：[tinyops/ops/moe.py](../../tinyops/ops/moe.py)
  - `tinyops.moe_topk_sum(x, weights, *, stream=None) -> out`

## 设计思路

- **CPU**：按 token 行循环 `H`，内层循环 top-k 做 fp32 加权累加后单次舍入。
- **CUDA**：每 token 一个 block（256 线程，grid-stride 覆盖 `rows = prod(x.shape[:-2])`），线程沿 `H` 分配，内层循环 `j < topk` 做 fp32 加权累加后写回 `x.dtype`；权重 `topk` 个小值经 L1 缓存读取。无 host 同步、兼容 CUDA Graph。
- **校验**：`x` 至少 2 维、浮点 dtype、contiguous、`weights` float32 且 shape 等于 `x.shape[:-1]`、设备一致。

## 测试

[tests/test_moe.py](../../tests/test_moe.py) 中 `moe_topk_sum` 部分共 25 个用例：

- CPU / CUDA × f32/f16/bf16 × 3 组 shape：`(5, 4, 16)`、`(3, 8, 127)`、`(2, 3, 8, 32)`（含非对齐 `H=127` 与 4-D 前导维），对比 `(x.float() * w.unsqueeze(-1)).sum(-2)` 参考，输入不被修改
- `topk=0` 输出全零、空输入 `rows=0`
- 非法输入：x 1-D、weights 非 float32、weights shape 不匹配、x 非 contiguous、不支持的 dtype
- `tests/test_stream_arg.py` 显式 `stream=` 用例；CUDA Graph capture/replay（MoE 链路中）

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- 配置：`topk=8, hidden=2560`，`tokens ∈ {1, 8, 32, 128, 512}`，对比 torch eager `(x.float() * w.unsqueeze(-1)).sum(dim=-2)`；脚本 [benchmark/moe_topk_sum/benchmark.py](../../benchmark/moe_topk_sum/benchmark.py)

| dtype | tokens=1 ours (ms) | tokens=128 ours (ms) | tokens=512 ours (ms) | tokens=512 GB/s | speedup 范围 |
|---|---:|---:|---:|---:|---:|
| float32 | 0.0070 | 0.0189 | 0.0624 | 756.3 | 2.23–3.32x |
| float16 | 0.0106 | 0.0070 | 0.0339 | 696.0 | 2.41–11.25x |
| bfloat16 | 0.0105 | 0.0073 | 0.0340 | 694.9 | 2.72–10.80x |

- 隐藏维使用 128-bit 向量化加权累加（按 `hidden` 自适应选择 block 大小），`tokens=512` 时 fp32 676→756 GB/s、fp16/bf16 564→696 GB/s（约 83% 峰值带宽）。

完整数据见 [benchmark/moe_topk_sum/benchmark_results.md](../../benchmark/moe_topk_sum/benchmark_results.md)。

### 复现

```bash
python benchmark/moe_topk_sum/benchmark.py
```
