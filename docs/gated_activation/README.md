# Gated Activation 算子

## 算子定义

对输入最后一维做门控激活（pi0.5 的 GeGLU / SwiGLU MLP）：

```
gate, up = chunk(x, 2, dim=-1)
y = act(gate) * up
```

其中 `x` 的最后一维为 `2 * N`，布局为 `[gate, up]`（与 `gate_up_proj` 的融合输出一致），`act ∈ {silu, gelu, gelu_tanh}`；pi0.5 的 PaliGemma LLM 与 action expert 均使用 `gelu`（精确 GELU）。

- 支持 dtype：`float32`、`float16`、`bfloat16`
- 支持设备：CPU、CUDA
- 输入 `x`：contiguous 张量，shape `(..., 2 * N)`
- 输出：新分配张量，shape `(..., N)`，dtype / device 与 `x` 相同
- 舍入边界：与参考实现一致，`act(gate)` 先舍入回输入 dtype 再与 `up` 相乘
- 另提供固定激活的便捷算子（复用同一实现/kernel）：
  - `gelu_and_mul(x) -> gelu(x[..., :N]) * x[..., N:]`（精确 erf GELU）
  - `gelu_tanh_and_mul(x) -> gelu_tanh(x[..., :N]) * x[..., N:]`（tanh 近似）

## 接口

- C++/CUDA 实现：[csrc/ops/gated_activation.cu](../../csrc/ops/gated_activation.cu)
- 共享激活函数头文件：[csrc/include/tinyops/activation.h](../../csrc/include/tinyops/activation.h)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.gated_activation(Tensor x, str activation) -> Tensor`、`torch.ops.tinyops.gelu_and_mul(Tensor x) -> Tensor`、`torch.ops.tinyops.gelu_tanh_and_mul(Tensor x) -> Tensor`
- Python 封装：[tinyops/ops/gated_activation.py](../../tinyops/ops/gated_activation.py)，对外暴露 `tinyops.gated_activation(x, activation="silu")`、`tinyops.gelu_and_mul(x)`、`tinyops.gelu_tanh_and_mul(x)`

## 设计思路

- **校验**：设备、dtype、contiguous、`dim >= 1`、最后一维为偶数、`activation ∈ {"silu", "gelu", "gelu_tanh"}`；输出元素数为 0 时直接返回空张量。
- **模板化激活**：`ActKind`（`kActSilu` / `kActGelu` / `kActGeluTanh`）作为模板参数编译期分派，kernel 内无分支；入口按字符串解析后 switch 到对应模板实例。
- **CUDA Kernel**：
  - 一个 block 处理一行（grid-stride 覆盖 `rows`，上限 65535），每行把 `[gate, up]` 两半各按 128-bit 向量读取（`RowVecTraits`：fp32 `float4` / fp16、bf16 8 元素 `uint4`），在寄存器中计算后写入连续输出行；`half` 不是 4/8 的倍数或指针未对齐时自动走标量路径。
  - 按每行工作量（向量块数或标量元素数）自适应选择 block 大小 `{32, 64, 128, 256}`，短行不浪费线程。
  - 激活在 fp32 下计算，先 `static_cast<scalar_t>` 再转回 float 与 `up` 相乘，复现参考实现的低精度舍入。
  - 使用 `CUDAGuard` + 当前 stream，launch 后检查 `cudaGetLastError()`，无 host 同步，兼容 CUDA Graph。
- **CPU 路径**：逐行逐元素计算，保持同样的舍入边界。

## 测试

[tests/test_gated_activation.py](../../tests/test_gated_activation.py) 覆盖（共 185 个用例）：

- `2 device × 3 dtype × 3 activation × 6 shape`（含 `(7, 6)` 奇数 half、`(5, 130)` 尾部路径、`(2, 3, 1024)`、`(1024, 8192)` 等），与 `F.silu / F.gelu / F.gelu(approximate="tanh")` 组合参考对比
- `gelu_and_mul` / `gelu_tanh_and_mul`：`2 device × 3 dtype × 4 shape`，含非法输入与空张量、CUDA Graph 与非默认 stream
- 默认 activation 为 `silu`、空张量（最后一维为 0 / 前导维为 0）、非连续输入、不支持的 dtype
- 非法输入：0-d、奇数最后一维、不支持的 activation 名称
- `torch.ops.tinyops.gated_activation` 命名空间直调
- CUDA Graph capture / 多次 replay（3 dtype × 3 activation）、非默认 CUDA stream

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- dtype：`float32` / `float16` / `bfloat16`
- 形状：`x=(rows, 2*8192)`，`rows ∈ {1, 16, 128, 256, 1024, 4096, 16384}`，与 `chunk + F.gelu + mul` 组合实现对比
- 指标：访存量 `3 * rows * 8192 * elem_size`（读 gate/up、写 out），算力按 `9 FLOPs/输出元素` 估算

![Gated Activation benchmark](../../benchmark/gated_activation/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/gated_activation/benchmark_results.md)，关键尺寸（`rows=16,384, hidden=8192`）：

| dtype | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|
| float32 | 1.9545 | 824.1 | 3.2226 | 499.8 | 1.65x |
| float16 | 0.9809 | 821.0 | 1.7220 | 467.7 | 1.76x |
| bfloat16 | 0.9802 | 821.6 | 1.7212 | 467.9 | 1.76x |

结论：融合后达到 ~820 GB/s（约 90% 理论带宽），大尺寸比 PyTorch 组合实现快 1.65–1.76x；小 batch（`rows <= 16`）因省去多次 kernel 启动与中间张量，加速可达 ~2–2.7x。

### 复现

```bash
python benchmark/gated_activation/benchmark.py
```
