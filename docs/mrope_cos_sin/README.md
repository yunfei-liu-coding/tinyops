# mrope_cos_sin 算子

## 算子定义

3-D interleaved M-RoPE 的 cos/sin 表生成（Qwen3-VL / Qwen3.5，对齐 phyai `compute_qwen3vl_mrope_cos_sin_from_inv_freq`）：

```
freqs[axis, b, s, j] = position_ids[axis, b, s] * inv_freq[j]      (axis = t / h / w)
freqs_t = freqs[0]                                                  (temporal 填满所有槽位)
freqs_t[..., slice(1, section[1]*3, 3)] = freqs[1, ..., same]       (height 覆盖 stride-3 槽位)
freqs_t[..., slice(2, section[2]*3, 3)] = freqs[2, ..., same]       (width 覆盖 stride-3 槽位)
emb = cat([freqs_t, freqs_t], dim=-1)                               (rotate-half 半重复)
cos = cos(emb) * attention_scaling, sin = sin(emb) * attention_scaling
```

- 输入 `position_ids`：contiguous `int32` / `int64`，形状 `(3, B, S)`（temporal / height / width）或 `(B, S)`（三轴广播，退化为普通 1-D RoPE）
- 输入 `inv_freq`：contiguous 1-D 浮点 `(rotary_dim/2,)`（内部转 fp32），与 `position_ids` 同设备
- `mrope_section`：3 个非负整数 `(t, h, w)`，和为 `inv_freq.numel()`；`attention_scaling`：默认 `1.0`
- 输出：`(cos, sin)`，各为 `(B, S, 2 * len(inv_freq))` **float32**，设备同 `position_ids`；可直接送入 `tinyops.apply_rope`（支持 `rotary_dim <= head_dim` 的 partial rotary）

## 接口

- C++/CUDA 实现：[csrc/ops/mrope_cos_sin.cu](../../csrc/ops/mrope_cos_sin.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.mrope_cos_sin(Tensor position_ids, Tensor inv_freq, int[] mrope_section, float attention_scaling) -> (Tensor, Tensor)`
- Python 封装：[tinyops/ops/mrope_cos_sin.py](../../tinyops/ops/mrope_cos_sin.py)，对外暴露 `tinyops.mrope_cos_sin(position_ids, inv_freq, mrope_section, attention_scaling=1.0)`

## 设计思路

- **校验**：`position_ids` 为 int32/int64、形状 `(3, B, S)` 或 `(B, S)`、contiguous；`inv_freq` 非空 1-D 浮点、contiguous；`mrope_section` 长度为 3、非负且和等于 `inv_freq.numel()`；`attention_scaling` 有限。
- **轴选择**：每个频率槽 `j` 默认取 temporal 轴；若 `j >= 1 && (j - 1) % 3 == 0 && (j - 1) / 3 < section[1]` 取 height；否则若 `j >= 2 && (j - 2) % 3 == 0 && (j - 2) / 3 < section[2]` 取 width。2-D `position_ids` 直接取 `[row]`（三轴相同）。
- **CUDA**：一个线程计算一个 `(row, j)`，grid-stride 覆盖 `B*S*(rotary_dim/2)`；`cosf`/`sinf` 计算后同时写入 `j` 与 `j + half_dim` 两个位置（半重复布局）。
- **CPU**：同样逻辑逐元素计算。
- **CUDA 调度**：`CUDAGuard` + 当前 stream，无 host 同步，兼容 CUDA Graph。

## 测试

[tests/test_mrope_cos_sin.py](../../tests/test_mrope_cos_sin.py) 覆盖（共 58 个用例）：

- CPU / CUDA × `int32` / `int64` × 5 种 `mrope_section`（含 `(24,20,20)`、零 section）× `(3, B, S)` / `(B, S)`，与 torch 参考逐元素对比
- `attention_scaling`（0.5 / 2.0）与 `inv_freq` 的 f32/f16/bf16 dtype
- 空 batch / 空序列、输入校验（dtype、维度、section 和与负值、inv_freq、contiguous、scaling）
- `torch.ops.tinyops.mrope_cos_sin`、CUDA Graph、非默认 stream

## Benchmark

脚本：[benchmark/benchmark.py](../../benchmark/mrope_cos_sin/benchmark.py)，结果：[benchmark_results.md](../../benchmark/mrope_cos_sin/benchmark_results.md)、[benchmark.png](../../benchmark/mrope_cos_sin/benchmark.png)。

配置：`B=1, rotary_dim=128, section=(24,20,20)`，RTX 3080 Ti，对比 torch eager 参考实现：

| seq_len | ours (ms) | torch eager (ms) | speedup |
|---:|---:|---:|---:|
| 256 | 0.0075 | 0.0994 | 13.19x |
| 1024 | 0.0080 | 0.0968 | 12.04x |
| 4096 | 0.0088 | 0.0981 | 11.10x |

### 复现

```bash
python benchmark/mrope_cos_sin/benchmark.py
```
