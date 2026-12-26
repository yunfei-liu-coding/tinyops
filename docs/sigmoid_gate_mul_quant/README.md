# sigmoid_gate_mul_quant 算子

## 算子定义

Sigmoid 输出门控与 per-token 对称 int8 量化融合（attention `o_proj` 输入）：

```
y = round_dtype(x * sigmoid(gate))
q, scale = quantize_per_token(y)          # scale = max|y| / 127, q = clamp(rn(y / scale), -127, 127)
```

- `x` / `gate`：contiguous float32 / float16 / bfloat16，CPU 或 CUDA，同 shape / dtype / device（最后一维为量化宽度）
- 返回 `(q, scale)`：`q` 为 int8、形状同 `x`；`scale` 为 float32、形状 `x.shape[:-1]`；全零行 `scale = 0`、`q = 0`
- 与 `quantize_per_token(sigmoid_gate_mul(x, gate))` 逐位一致（门控结果先按输入 dtype 舍入再求 `max_abs`）

## 接口

- C++/CUDA 实现：[csrc/ops/quantize.cu](../../csrc/ops/quantize.cu)
- 注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，`torch.ops.tinyops.sigmoid_gate_mul_quant(Tensor x, Tensor gate) -> (Tensor, Tensor)`
- Python 封装：[tinyops/ops/sigmoid_gate_mul_quant.py](../../tinyops/ops/sigmoid_gate_mul_quant.py)，`tinyops.sigmoid_gate_mul_quant(x, gate, *, stream=None)`
- 相关算子：[sigmoid_gate_mul](../sigmoid_gate_mul/README.md)、[silu_and_mul_quant](../quantize/README.md)

## 设计思路

- **CUDA**：每 block 一行；`RowVecTraits` 128-bit 向量化（对齐且 `K % kElems == 0`）与标量两条路径。pass 1 计算 `round_dtype(x * sigmoid(gate))` 并归约 `max_abs`，pass 2 按 `scale = max_abs / 127` 量化（`__float2int_rn` + clamp ±127，4/8 元素向量写 int8）；`scale == 0` 时整行写 0。
- **CPU**：逐行计算门控值、`max_abs`，按 `std::nearbyint` 半偶舍入量化。
- 支持非默认 stream 与 CUDA Graph capture/replay；`rows == 0` 或 `K == 0` 正确处理（`K == 0` 时 `scale = 0`）。

## 测试

[tests/test_sigmoid_gate_mul.py](../../tests/test_sigmoid_gate_mul.py)（含本算子新增 38 个用例）：

- 5 种 shape × 3 dtype × CPU / CUDA，与 `quantize_per_token(sigmoid_gate_mul(x, gate))` 逐位一致
- 全零输入、空张量（`(0, 64)`、`(2, 0)`）、非法输入校验
- CUDA Graph capture/replay、非默认 stream
