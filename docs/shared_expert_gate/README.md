# shared_expert_gate 算子

## 算子定义

MoE 共享专家的 sigmoid 门控（Qwen2Moe / Qwen4-35B-A3B，对应 `F.sigmoid(shared_expert_gate(hidden_states)) * shared_expert_output`）：

```
shared_expert_gate(x, weight, out):
  y = out * sigmoid(x @ weight)
  dot 与 sigmoid 在 fp32 计算，乘 out 后单次舍入到 out.dtype
```

- `x`：contiguous `(..., H)`，float32 / float16 / bfloat16，CPU / CUDA
- `weight`：contiguous 1-D `(H,)`，与 `x` 同 dtype/设备
- `out`：contiguous 与 `x` 同 shape/dtype/设备（共享专家输出）
- 返回新分配的 `y`（同 `out` shape/dtype/设备）；输入不被修改

## 接口

- C++/CUDA 实现：[csrc/ops/moe.cu](../../csrc/ops/moe.cu)（`SharedExpertGate`）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.shared_expert_gate(Tensor x, Tensor weight, Tensor out) -> Tensor`
- Python 封装：[tinyops/ops/moe.py](../../tinyops/ops/moe.py)
  - `tinyops.shared_expert_gate(x, weight, out, *, stream=None) -> y`

## 设计思路

- **CPU**：每行 double 精度点积 `x @ weight`，转 fp32 求 `sigmoid`，再与 `out` 逐元素相乘并舍入一次。
- **CUDA**：每行一个 block（block 大小随 `hidden` 自适应 32/64/128/256，grid-stride 覆盖行），两趟处理：
  1. 读 `x` / `weight` 做 fp32 点积：`hidden % RowVecTraits::kElems == 0` 且指针 16 字节对齐时走 128-bit 向量化加载 + `Unpack` 转 fp32，否则标量路径；`BlockReduceSum` 归约得点积，计算 `gate = sigmoid(dot)`；
  2. 读 `out`（同样向量化）乘 gate 后写回 `y`（单次舍入到 `x.dtype`）。
- **校验**：设备一致、dtype 一致（x/weight/out）、contiguous、`x.dim() >= 1`、`hidden > 0`、`out.shape == x.shape`、`weight` 为 1-D 且长度等于 `hidden`。

## 测试

[tests/test_moe.py](../../tests/test_moe.py) 中 `shared_expert_gate` 部分共 39 个用例：

- CPU / CUDA × f32/f16/bf16 × 5 组 shape（`(1,1)`、`(4,127)`、`(3,2560)`、`(2,3,128)`、`(5,64)`，含非 128 对齐与 3-D 前导维）对比 `sigmoid(x @ w) * out` 参考，输入不被修改
- 空行 `(0, 64)`
- 非法输入：out shape 不匹配、weight 长度不匹配、x/weight/out dtype 不一致、x 非 contiguous、0-D 输入、不支持的 dtype
- `tests/test_stream_arg.py` 显式 `stream=` 用例

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- 配置：`hidden=2560`，`tokens ∈ {1, 8, 32, 128, 512}`，对比 torch eager `sigmoid(x.float() @ weight.float()) * out.float()`；脚本 [benchmark/shared_expert_gate/benchmark.py](../../benchmark/shared_expert_gate/benchmark.py)

| dtype | tokens=1 ours (ms) | tokens=128 ours (ms) | tokens=512 ours (ms) | tokens=512 GB/s | speedup 范围 |
|---|---:|---:|---:|---:|---:|
| float32 | 0.0059 | 0.0088 | 0.0240 | 654.5 | 1.48–5.06x |
| float16 | 0.0060 | 0.0071 | 0.0161 | 488.8 | 4.41–9.62x |
| bfloat16 | 0.0055 | 0.0113 | 0.0161 | 488.6 | 4.29–12.01x |

完整数据见 [benchmark/shared_expert_gate/benchmark_results.md](../../benchmark/shared_expert_gate/benchmark_results.md)。

### 复现

```bash
python benchmark/shared_expert_gate/benchmark.py
```
