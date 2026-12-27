# qwen4_gate 算子

## 算子定义

Qwen4 PLE 门控缩放算子，语义对齐 sglang `kernels/ops/elementwise/qwen4_gate.py` 的 `qwen4_gate_value` 与 `qwen4_gate_reduce`：对每个 `(token, stream)` 计算一个标量门控 `g`，经 `|g|^0.5 * sign(g) → sigmoid` 变换后广播乘到共享的 `value` 行上，输出 `(tokens, hc, hidden)`。sglang 以 bfloat16 为舍入精度；tinyops 泛化为输入 dtype 的舍入（round-trip，`float32` 时为恒等）。

**qwen4_gate_value**（门控已预计算为标量）：

```
g           = gate[t, c, 0]
magnitude   = max(|g|, 1e-6)                # 不舍入（与 sglang 一致）
root        = round(sqrt(magnitude))
transformed = round(root * sign(g))
activated   = round(sigmoid(transformed))
out[t, c, h] = cast(activated * value[t, h])
```

**qwen4_gate_reduce**（门控由 key/query 的 hidden 维点积得到）：

```
product     = round(key[t, c, h] * query[t, c, h])     # 逐元素舍入
gate        = round(sum_h product)                     # fp32 累加
gate        = round(gate * hidden^-0.5)
magnitude   = round(max(|gate|, 1e-6))                 # 此处会舍入（与 value 版不同）
root        = round(sqrt(magnitude))
transformed = round(root * sign(gate))
activated   = round(sigmoid(transformed))
out[t, c, h] = cast(activated * value[t, h])
```

其中 `round(x)` 为 `x → cast(x, dtype) → float32` 的一次舍入（round-to-nearest-even），`sign(0) = 0`。

其他约定：

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `gate`：contiguous `(tokens, hc, 1)`；输入 `key` / `query`：contiguous `(tokens, hc, hidden)`（两者同 shape）；输入 `value`：contiguous `(tokens, hidden)`；三者同 dtype、同设备
- 输出：新分配的 contiguous `(tokens, hc, hidden)` 张量，dtype / device 与输入一致；输入不被修改；`tokens == 0` 返回空张量
- 用途：Qwen4 PLE 每层在 `grouped_gemma_rmsnorm` 后的 key/query 上计算 4 流门控（`qwen4_gate_reduce`，即 sglang `fused_qwen4_gate_reduce` 的 key/query/value 单 kernel 融合版），或对已归约的标量门控（`qwen4_gate_value`）做 `|g|^0.5` 变换并缩放到 `value` 上；`hc = 4`，`hidden = 2560`。sglang 中没有额外的 norm+gate 融合 kernel，`qwen4_gate_reduce` 已覆盖 key/query/value 融合路径

## 接口

- C++/CUDA 实现：[csrc/ops/qwen4_gate.cu](../../csrc/ops/qwen4_gate.cu)
- 共享头文件：[csrc/include/tinyops/activation.h](../../csrc/include/tinyops/activation.h)（`RoundToDtype<scalar_t>`）、[csrc/include/tinyops/row_norm.h](../../csrc/include/tinyops/row_norm.h)（`BlockReduceSum<kThreads>`）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.qwen4_gate_value(Tensor gate, Tensor value) -> Tensor`
  - `torch.ops.tinyops.qwen4_gate_reduce(Tensor key, Tensor query, Tensor value) -> Tensor`
- Python 封装：[tinyops/ops/qwen4_gate.py](../../tinyops/ops/qwen4_gate.py)
  - `tinyops.qwen4_gate_value(gate, value, *, stream=None) -> out`
  - `tinyops.qwen4_gate_reduce(key, query, value, *, stream=None) -> out`
- 相关算子：`grouped_gemma_rmsnorm`（[docs/grouped_gemma_rmsnorm](../grouped_gemma_rmsnorm/README.md)）、`qwen4_ngram_hash`（[docs/qwen4_ngram_hash](../qwen4_ngram_hash/README.md)）、`ngram_embedding_gather`（[docs/ngram_embedding_gather](../ngram_embedding_gather/README.md)）

## 设计思路

- **校验**：输入为 CPU/CUDA、dtype ∈ {f32, f16, bf16}、contiguous、同设备同 dtype；shape 精确检查（`gate` 3-D 且末维为 1，`key`/`query` 3-D 且 shape 一致，`value` 2-D 且 `(tokens, hidden)` 匹配）；`hc > 0`、`hidden > 0`；`tokens == 0` 直接返回空输出。
- **CUDA Kernel**：一个 block 处理一个 `(token, stream)` 组（grid 大小为 `min(groups, 65535)`，grid-stride 覆盖超大 tokens）：
  - `qwen4_gate_value`：thread 0 计算标量激活放入 shared memory，`__syncthreads()` 后全部线程沿 `hidden` 维 stride 写出 `cast(act * value)`；
  - `qwen4_gate_reduce`：全部线程沿 `hidden` 维累加逐元素舍入后的 `key * query`，经 `BlockReduceSum<kThreads>` 得到 fp32 总和，thread 0 依次完成 `* hidden^-0.5`、`max(|g|,1e-6)`、`sqrt`、`sign`、`sigmoid` 的逐边界舍入并写入 shared memory，随后全部线程缩放 `value` 写出；
  - `hidden % kElems == 0` 且 16B 对齐时，`value` 缩放（以及 reduce 的 key/query 逐元素乘）走 `RowVecTraits<scalar_t>` 128-bit 向量化路径（f32 每次 4 元素、f16/bf16 每次 8 元素），否则标量路径；block 大小按 `hidden` 自适应 `{32, 64, 128, 256}`；`CUDAGuard` + 当前 stream，`TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError())`，无 host 同步，兼容 CUDA Graph。
- **CPU 路径**：标量循环，使用 `std::sqrt` / `std::exp` 的 host 版本逐边界舍入，与 CUDA 路径数值一致。
- **精度说明**：`RoundToDtype<scalar_t>` 对 f32 为恒等、对 f16/bf16 做 `static_cast<scalar_t>` 再转回 float；`inv_sqrt_hidden` 以 double 计算后转 float（`1/sqrt(hidden)`），与参考实现 `hidden ** -0.5` 在 fp32 下一致。

## 测试

[tests/test_qwen4_gate.py](../../tests/test_qwen4_gate.py)（共 73 个用例）覆盖：

- `2 device × 3 dtype × 5 shape`（`(1,4,8)`、`(5,4,16)`、`(16,1,32)`、`(32,4,2560)`、`(0,4,8)`）分别验证 `qwen4_gate_value` 与 `qwen4_gate_reduce`：shape/dtype/device/contiguous、与逐边界舍入 PyTorch 参考一致、输入不被修改
- 边界值：`g ∈ {0, ±1e-8, ±1e-6, ±1e-4, ±1e-2, ±0.5, ±1, ±10, 1e4}`（覆盖 `max(|g|,1e-6)` 截断、`sign(0)`、大幅值），`value` 含 0 / 正负 / 小值 / 大值
- 非法输入校验：dtype、shape、tokens 不匹配、`hc == 0`、`hidden == 0`、连续性、key/query/value dtype 不一致、设备不一致
- `torch.ops.tinyops.qwen4_gate_value` / `qwen4_gate_reduce` 命名空间直调
- CUDA Graph capture / 多次 replay（两个算子 × `tokens ∈ {1, 16}`）
- 非默认 CUDA stream、`tests/test_stream_arg.py` 显式 `stream=` 用例（两个算子）

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，912.1 GB/s）
- 形状：`hc=4`，`hidden=2560`，`tokens ∈ {1, 16, 64, 256, 1024, 4096}`，dtype `float32` / `float16` / `bfloat16`
- 对比：逐边界舍入的 PyTorch eager 参考实现（`sqrt`/`sigmoid`/逐元素乘法与 cast）

![qwen4_gate benchmark](../../benchmark/qwen4_gate/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/qwen4_gate/benchmark_results.md)。

关键尺寸：

| 算子 | dtype | tokens=1 (ms) | tokens=64 (ms) | tokens=1,024 (ms) | tokens=4,096 (ms) | tokens=4,096 GB/s | speedup（1 / 4,096） |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen4_gate_value` | float32 | 0.0058 | 0.0064 | 0.0691 | 0.2628 | 798.4 | 9.39x / 1.22x |
| `qwen4_gate_value` | float16 | 0.0055 | 0.0075 | 0.0368 | 0.1337 | 784.3 | 22.48x / 5.54x |
| `qwen4_gate_value` | bfloat16 | 0.0053 | 0.0050 | 0.0368 | 0.1336 | 784.9 | 21.95x / 5.53x |
| `qwen4_gate_reduce` | float32 | 0.0057 | 0.0135 | 0.1688 | 0.6680 | 816.3 | 14.84x / 1.71x |
| `qwen4_gate_reduce` | float16 | 0.0067 | 0.0063 | 0.0863 | 0.3339 | 816.4 | 29.96x / 8.45x |
| `qwen4_gate_reduce` | bfloat16 | 0.0076 | 0.0063 | 0.0861 | 0.3335 | 817.4 | 26.73x / 8.45x |

- 单 kernel 比 PyTorch eager 逐边界舍入参考快 1.2–30x；`tokens <= 16` 由 launch 开销主导（约 5–8 µs），torch 参考需启动十余个 elementwise/cast kernel（0.05–0.20 ms）。
- 大尺寸下两个算子均达到 785–817 GB/s（约 86–90% HBM 峰值）：`hidden=2560` 走 128-bit 向量化读写，`gate_reduce` 在 fp32 中逐元素舍入后经 `BlockReduceSum` 归约，带宽与纯 elementwise 的 `gate_value` 持平。

### 复现

```bash
python benchmark/qwen4_gate/benchmark.py
```

## 示例

```python
import torch
import tinyops

T, hc, hidden = 8, 4, 2560
key = torch.randn(T, hc, hidden, device="cuda", dtype=torch.bfloat16)
query = torch.randn(T, hc, hidden, device="cuda", dtype=torch.bfloat16)
value = torch.randn(T, hidden, device="cuda", dtype=torch.bfloat16)

out = tinyops.qwen4_gate_reduce(key, query, value)   # (T, hc, hidden)
gate = torch.randn(T, hc, 1, device="cuda", dtype=torch.bfloat16)
out2 = tinyops.qwen4_gate_value(gate, value)         # (T, hc, hidden)
```
