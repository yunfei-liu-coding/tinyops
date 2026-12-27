# fused_hc_head 算子

## 算子定义

mHC 末层头融合算子：把 `hc` 条超连接流做 RMSNorm + 线性打分 + sigmoid 门控后加权求和，合并为单条 hidden 状态。语义对齐 sglang `kernels/ops/layernorm/mhc_head.py::fused_hc_head` 与 `deepseek_v4.py::hc_head_torch`（DeepSeek V4 / Ernie 5.5 `hc_head`；`hc` 可为 4，MTP 时流数 +1 如 5）：

```
mean_sq  = mean(x^2)  over hc * hs                    # fp32
rsqrt    = rsqrt(mean_sq + norm_eps)                  # eps_outside_sqrt=True 时：
                                                      # 1 / (sqrt(mean_sq) + norm_eps)
pre[c]   = sigmoid((x . hc_fn[c]) * rsqrt * hc_scale + hc_base[c]) + hc_eps
y[..., d] = sum_c pre[c] * x[..., c, d]               # fp32，单次舍入到 x.dtype
```

- 支持 dtype：`x` 为 `float32`、`float16`、`bfloat16`；`hc_fn` / `hc_scale` / `hc_base` 为 `float32`（与 sglang 参考实现一致）
- 支持设备：CPU、CUDA
- 输入 `x`：contiguous 张量，shape `(..., hc, hs)`
- 输入 `hc_fn`：contiguous 2-D float32 张量，shape `(hc, hc * hs)`
- 输入 `hc_scale`：contiguous float32 张量，恰好 1 个元素
- 输入 `hc_base`：contiguous 1-D float32 张量，shape `(hc,)`
- `norm_eps`：加到均方上的小常数（默认 `1e-6`，`>= 0`）
- `hc_eps`：sigmoid 之后加上的常数（默认 `0.0`）
- `eps_outside_sqrt`：默认 `False`；为 `True` 时归一化因子为 `1 / (sqrt(mean_sq) + norm_eps)`
- 输出：新分配的 `(..., hs)` 张量，dtype / device 与 `x` 相同；输入不被修改
- 用途：mHC 模型末层把多条流合并为 hidden（一次 forward 只调用一次）

## 接口

- C++/CUDA 实现：[csrc/ops/fused_hc_head.cu](../../csrc/ops/fused_hc_head.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.fused_hc_head(Tensor x, Tensor hc_fn, Tensor hc_scale, Tensor hc_base, float norm_eps, float hc_eps, bool eps_outside_sqrt=False) -> Tensor`
- Python 封装：[tinyops/ops/fused_hc_head.py](../../tinyops/ops/fused_hc_head.py)
  - `tinyops.fused_hc_head(x, hc_fn, hc_scale, hc_base, norm_eps=1e-6, hc_eps=0.0, eps_outside_sqrt=False, *, stream=None) -> y`
- 相关算子：`hc_mix`（[docs/hc_mix](../hc_mix/README.md)）、`rmsnorm`（[docs/rmsnorm](../rmsnorm/README.md)）

## 设计思路

- **校验**：`x` 为 CPU/CUDA、f32/f16/bf16、contiguous、`dim >= 2`；`hc_fn` / `hc_scale` / `hc_base` 为 float32、contiguous、与 `x` 同设备；`hc_fn` 为 `(hc, hc * hs)`、`hc_scale.numel() == 1`、`hc_base` 为 `(hc,)`；`norm_eps >= 0`；`rows == 0` 返回空张量。
- **数值实现**：平方和、点积、sigmoid 与加权求和全部在 fp32 下进行，输出单次舍入到 `x` 的 dtype；CPU 端平方和与点积用 `double` 累加。
- **CUDA Kernel**：一个 block 处理一行（`grid.x` 封顶 65535 并 grid-stride 遍历行），block 大小按 `K = hc * hs` 在 `{32, 64, 128, 256}` 中自适应：
  - Pass 1a：`BlockReduceSum` 归约 `sum(x^2)` 得到 `rsqrt`；
  - Pass 1b：对每条流 `c` 计算 `x . hc_fn[c]`（`BlockReduceSum`），`sigmoid(total * rsqrt * scale + hc_base[c]) + hc_eps` 存入 shared memory；
  - Pass 2：`y[d] = sum_c pre[c] * x[c, d]` 写回输出。
  - `hs % vec_width == 0` 且 `x` / `y` / `hc_fn` 16B 对齐时走向量化路径（`RowVecTraits` 读 `x`、`float4` 读 `hc_fn`），否则走标量路径。使用 `CUDAGuard` + 当前 stream，无 host 同步，兼容 CUDA Graph。

## 测试

[tests/test_fused_hc_head.py](../../tests/test_fused_hc_head.py)（共 117 个用例）覆盖：

- `2 device × 3 dtype × 13 组 (leading, hc, hs)`：decode 单行、`hs` 非 8 的倍数（24/40/12）、`hc = 1 / 3 / 8`、`hc = 5`（MTP 流数 +1）、4-D 输入（`(2, 3, hc, hs)`）、多行块（`rows = 128 / (2, 256)`），与 PyTorch 参考实现对比并校验输入未被修改
- `eps_outside_sqrt`（`False` / `True`）× `(norm_eps, hc_eps)` 组合（`(1e-6, 0)`、`(1e-2, 1e-6)`）
- DeepSeek V4 / Ernie 5.5 风格形状（`(8, 4, 2560)` bf16 + fp32 `hc_fn`）、零行张量
- 非法输入校验：不支持的 `x` dtype、非连续、少于 2 维、`hc_fn` / `hc_scale` / `hc_base` 非 float32 或形状 / 连续性 / 设备不匹配、`norm_eps < 0`
- `torch.ops.tinyops.fused_hc_head` 命名空间直调
- CUDA Graph capture / 多次 replay（3 dtype × 2 形状）、非默认 CUDA stream、`tests/test_stream_arg.py` 显式 `stream=` 用例（默认流与侧流逐位一致）

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，912.1 GB/s）
- 形状：`hc = 4, hidden = 2560` → `K = 10240`（`hc_fn` 为 float32 `(4, 10240)`，`hc_scale = 0.5`，`norm_eps = 1e-6`，`hc_eps = 0`）
- 扫描：`rows ∈ {1, 4, 16, 64, 256, 1024, 4096}`，与 PyTorch eager 参考实现（`flatten + float + square.mean + rsqrt + F.linear + sigmoid + sum`）对比
- 指标：算力 `2 * K * (1 + hc)` FLOPs/row，访存量 `(rows * K + rows * hidden) * elem_size + hc * K * 4`

![fused_hc_head benchmark](../../benchmark/fused_hc_head/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/fused_hc_head/benchmark_results.md)，关键尺寸：

| dtype | rows | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---|---:|---:|---:|---:|---:|---:|
| float32 | 1 | 0.0142 | 15.2 | 0.1244 | 1.7 | 8.77x |
| float32 | 64 | 0.0146 | 235.0 | 0.1018 | 33.8 | 6.95x |
| float32 | 4,096 | 1.2093 | 173.5 | 1.5473 | 135.6 | 1.28x |
| float16 | 1 | 0.0110 | 17.2 | 0.1471 | 1.3 | 13.38x |
| float16 | 64 | 0.0133 | 135.2 | 0.1609 | 11.2 | 12.08x |
| float16 | 256 | 0.0200 | 336.0 | 0.1828 | 36.8 | 9.14x |
| float16 | 4,096 | 0.3731 | 281.5 | 1.9374 | 54.2 | 5.19x |
| bfloat16 | 1 | 0.0110 | 17.2 | 0.1296 | 1.5 | 11.74x |
| bfloat16 | 64 | 0.0135 | 133.8 | 0.1357 | 13.3 | 10.07x |
| bfloat16 | 4,096 | 0.3775 | 278.2 | 1.9391 | 54.2 | 5.14x |

- 单 kernel 融合后比 PyTorch eager 快 5.1–13.4x；`rows <= 64` 由 launch 开销主导，加速 7–13x；`rows >= 256` 时每行读取 fp32 `hc_fn`（160 KiB）为主带宽来源，fp16/bf16 约 280–336 GB/s、fp32 约 173–177 GB/s（1.3–9.1x）。

### 复现

```bash
python benchmark/fused_hc_head/benchmark.py
```

## 示例

```python
import torch
import tinyops

# mHC head：4 条流 (T, 4, 2560) 合并为 (T, 2560)；MTP 时把 4 换成 5
T, hc, hs = 32, 4, 2560
K = hc * hs
x = torch.randn(T, hc, hs, device="cuda", dtype=torch.bfloat16)
hc_fn = torch.randn(hc, K, device="cuda", dtype=torch.float32) * 0.01
hc_scale = torch.tensor([0.5], device="cuda", dtype=torch.float32)
hc_base = torch.zeros(hc, device="cuda", dtype=torch.float32)
y = tinyops.fused_hc_head(x, hc_fn, hc_scale, hc_base, norm_eps=1e-6, hc_eps=0.0)
```
