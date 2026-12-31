# FP4 压缩 KV 算子（`fake_quant_compressed_kv` / `quantize_compressed_kv_fp4` / `dequant_compressed_kv_fp4`）

Qwen4 checkpoint 的 KV FP4 量化格式（NVFP4：E2M1 数据 + 每 16 元素一个 E4M3FN scale），语义对齐 sglang `kernels/ops/quantization/fp4_fake_quant.py` 与 `fp4_compressed_kv.py`。

实现见 [csrc/ops/fp4_kv.cu](../../csrc/ops/fp4_kv.cu)，Python 封装见 [tinyops/ops/qsa.py](../../tinyops/ops/qsa.py)。

## 算子定义

对最后一维每 16 个元素一块（`D % 16 == 0`）：

```
amax  = max_i |x_i|
scale = e4m3fn(clamp(amax / 6.0, 2^-9, 448.0))          # 存为 uint8 E4M3FN 位模式
q_i   = round_fp4(clamp(x_i / scale, -6.0, 6.0))          # E2M1 可表示值 {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}
```

- **`fake_quant_compressed_kv(x)`**：`out_i = (q_i * scale)` 舍入回 `x.dtype`（round-trip 假量化）。
- **`quantize_compressed_kv_fp4(x)`**：返回 `(codes, scales)`：
  - `codes` 形状 `x.shape[:-1] + (D/2,)` uint8，每个字节打包 2 个 4-bit 码（低 nibble = 偶数下标，高 nibble = 奇数下标）；码值 bit3 为符号位，低 3 位为 `{0,1,2,3,4,5,6,7} ↔ {0, 0.5, 1, 1.5, 2, 3, 4, 6}`。
  - `scales` 形状 `x.shape[:-1] + (D/16,)` uint8，存 E4M3FN 位模式。
- **`dequant_compressed_kv_fp4(codes, scales, out_dtype=None)`**：按 `code -> ±mag`、`scale.view(e4m3fn).float()` 还原并转成 `out_dtype`（默认 `bfloat16`，可选 `float32/float16/bfloat16`）。

E2M1 舍入采用 half-to-even（`rintf/nearbyint`），码值阈值 `[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]`。

## 接口

```python
out = tinyops.fake_quant_compressed_kv(x, *, stream=None)
codes, scales = tinyops.quantize_compressed_kv_fp4(x, *, stream=None)
out = tinyops.dequant_compressed_kv_fp4(codes, scales, out_dtype=None, *, stream=None)
```

| 参数 | 说明 |
|---|---|
| `x` | 连续张量，任意前导维，最后一维为正且能被 16 整除；CPU/CUDA，float32/float16/bfloat16（也支持 double） |
| `codes` | 连续 uint8 `(..., D/2)` |
| `scales` | 连续 uint8 `(..., D/16)`，形状须与 `codes` 前导维一致 |
| `out_dtype` | `None`（bfloat16）、`torch.float32`、`torch.float16`、`torch.bfloat16` |
| `stream` | 可选 CUDA stream |

## 设计思路

- **CUDA**：`FakeQuantKernel` / `QuantizeKernel` / `DequantizeKernel` 均为每线程处理一个 16 元素块（线性展开 `idx*16`，无行/块除法），fp32 计算块 amax 与 scale；16 元素块一次 128-bit 向量化读入寄存器后复用（`fake_quant`/`quantize` 不再二次读取输入），输出按 dtype 用 128-bit 向量写出，量化码用 8 字节 `uint2` 写出，非 16B/8B 对齐时自动回退标量路径；scale 经 `c10::Float8_e4m3fn` 转换得到 e4m3 舍入后的值再参与量化（与 sglang 的 `e4m3` scale 语义一致）；`round_fp4` 用 `rintf`（half-to-even）并 clamp 到 `[-6, 6]`；`dequant` 读取 scale 位模式转 float 后乘码值，写出指定 `out_dtype`。
- **CPU**：逐块相同公式实现，空张量（`numel == 0`）直接返回正确形状/类型的空结果。
- **无 host 同步**，兼容 CUDA Graph 与非默认 stream；`numel == 0` 提前返回。

## 测试

[tests/test_fp4_kv.py](../../tests/test_fp4_kv.py) 共 33 个用例：

- `fake_quant_compressed_kv`：3 dtype × CPU/CUDA × 4 种 shape（含 3-D 与空张量），与 torch 参考逐元素精确对比；
- `quantize` + `dequant`：3 dtype，codes / scales 精确对比；`dequant` 覆盖 3 种 `out_dtype`；`fake_quant == dequant(quantize(x))` round-trip 精确一致；
- 非法输入校验（最后一维非 16 倍数、非连续、codes/scales dtype 与形状错误、非法 `out_dtype`）；
- CUDA Graph capture/replay、非默认 stream。

## Benchmark

脚本：[benchmark/fp4_kv/benchmark.py](../../benchmark/fp4_kv/benchmark.py)（RTX 3080 Ti，`D=512`，rows=64/256/1024；基线为 torch 参考组合；结果见 [benchmark_results.md](../../benchmark/fp4_kv/benchmark_results.md) 与 [benchmark.png](../../benchmark/fp4_kv/benchmark.png)）。

| dtype | rows=64 | rows=256 | rows=1024 |
|---|---:|---:|---:|
| float32 | 44.6x | 45.1x | 45.9x |
| float16 | 45.3x | 48.2x | 52.9x |
| bfloat16 | 46.0x | 46.9x | 53.2x |

quantize + dequantize 两次 kernel 合计：rows=1024 时 0.016–0.020 ms（291–445 GB/s），rows=256 时约 0.014–0.015 ms（受启动开销限制）；基线 torch 逐元素实现约 0.65–0.93 ms。

复现：

```bash
python benchmark/fp4_kv/benchmark.py
```

## 示例

```python
import torch
import tinyops

x = torch.randn(4, 256, 512, device="cuda", dtype=torch.bfloat16)
codes, scales = tinyops.quantize_compressed_kv_fp4(x)
# codes: (4, 256, 256) uint8, scales: (4, 256, 32) uint8
y = tinyops.dequant_compressed_kv_fp4(codes, scales, torch.bfloat16)
fake = tinyops.fake_quant_compressed_kv(x)
assert torch.equal(y, fake)
```
