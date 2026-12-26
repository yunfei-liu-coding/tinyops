# vision_rope_cos_sin 算子

## 算子定义

视觉塔轴向 2-D RoPE 的 cos/sin 表生成（Qwen3-VL 视觉塔，对齐 phyai `Qwen3VLVisionRotaryEmbedding` + `emb = cat((rotary_pos_emb, rotary_pos_emb), dim=-1)`）：

```
freqs[n, axis, j] = position_ids[n, axis] * inv_freq[j]          (axis = row / col)
flat[n]           = [freqs[n, 0, :], freqs[n, 1, :]]             (长度 head_dim / 2)
emb[n]            = cat([flat[n], flat[n]])                      (长度 head_dim)
cos = cos(emb) * attention_scaling, sin = sin(emb) * attention_scaling
```

其中 `head_dim = 4 * len(inv_freq)`（Qwen3-VL 视觉塔 `head_dim = 72` → `inv_freq` 长度 18，即 `dim = head_dim // 2 = 36` 的标准 RoPE 频率 `1 / theta ** (arange(0, dim, 2) / dim)`）。

- 输入 `position_ids`：contiguous `int32` / `int64`，形状 `(N, 2)`，第 0 列 row（height）位置、第 1 列 col（width）位置，`N` 为 patch 数
- 输入 `inv_freq`：contiguous 1-D 浮点 `(head_dim/4,)`（内部转 fp32），与 `position_ids` 同设备；两个轴共享同一组频率
- `attention_scaling`：标量，同时乘到 cos/sin（默认 `1.0`）
- 输出：`(cos, sin)`，各为 `(N, head_dim)` **float32**，设备同 `position_ids`；rotate-half 半重复布局，可直接送入 `tinyops.apply_rope`（`q` / `k` 形状 `(N, H, head_dim)`，旋转在 fp32 计算后 cast 回原 dtype）

## 接口

- C++/CUDA 实现：[csrc/ops/vision_rope_cos_sin.cu](../../csrc/ops/vision_rope_cos_sin.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.vision_rope_cos_sin(Tensor position_ids, Tensor inv_freq, float attention_scaling) -> (Tensor, Tensor)`
- Python 封装：[tinyops/ops/vision_rope_cos_sin.py](../../tinyops/ops/vision_rope_cos_sin.py)，对外暴露 `tinyops.vision_rope_cos_sin(position_ids, inv_freq, attention_scaling=1.0, *, stream=None)`

## 设计思路

- **校验**：`position_ids` 为 CPU/CUDA 上的 int32/int64 `(N, 2)` 且 contiguous；`inv_freq` 非空 1-D 浮点（f32/f16/bf16）、contiguous、同设备；`attention_scaling` 有限；`N == 0` 返回空 `(0, head_dim)`。
- **布局**：前 `head_dim/2` 个槽位依次为 `row` 轴（`[0, half_axis)`）和 `col` 轴（`[half_axis, 2*half_axis)`）频率；后 `head_dim/2` 为前一半的复制（rotate-half 半重复）。
- **CUDA**：一个线程计算一个 `(row, slot)`（`slot ∈ [0, 2*half_axis)`），grid-stride 覆盖 `N * 2 * half_axis`；`cosf`/`sinf` 后同时写入 `slot` 与 `slot + 2*half_axis` 两个位置。`CUDAGuard` + 当前 stream，无 host 同步，兼容 CUDA Graph。
- **CPU**：按 `(row, axis, j)` 逐元素计算同样结果。

## 测试

[tests/test_vision_rope_cos_sin.py](../../tests/test_vision_rope_cos_sin.py) 覆盖（共 48 个用例）：

- CPU / CUDA × `int32` / `int64` × `head_dim ∈ {32, 72, 128}` × `N ∈ {1, 37}`，与 torch 参考逐元素对比
- `attention_scaling`（0.5 / 2.0）与 `inv_freq` 的 f32/f16/bf16 dtype
- 与 `tinyops.apply_rope` 端到端联调（f32/f16/bf16，`head_dim=72`，对比 torch rotate-half 参考）
- 空 `N=0`、输入校验（dtype、形状、contiguous、inv_freq 维度/dtype/连续性、scaling 有限、设备一致）
- `torch.ops.tinyops.vision_rope_cos_sin`、CUDA Graph、非默认 stream；`tests/test_stream_arg.py` 增加显式 `stream=` 用例

## Benchmark

脚本：[benchmark/benchmark.py](../../benchmark/vision_rope_cos_sin/benchmark.py)，结果：[benchmark_results.md](../../benchmark/vision_rope_cos_sin/benchmark_results.md)、[benchmark.png](../../benchmark/vision_rope_cos_sin/benchmark.png)。

配置：`head_dim=72`（Qwen3-VL 视觉塔），`N ∈ {256, 1024, 4096}` patches，RTX 3080 Ti，对比 torch eager 轴向公式：

| num_patches | ours (ms) | torch eager (ms) | speedup |
|---:|---:|---:|---:|
| 256 | 0.0068 | 0.0417 | 6.15x |
| 1,024 | 0.0068 | 0.0575 | 8.45x |
| 4,096 | 0.0065 | 0.0370 | 5.65x |

（三种 dtype 行结果一致，因为输入为整型位置、输出恒为 fp32；其余 dtype 行见完整结果文件。）

### 复现

```bash
python benchmark/vision_rope_cos_sin/benchmark.py
```
