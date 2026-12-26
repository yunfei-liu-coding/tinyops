# bilinear_pos_embed 算子

## 算子定义

视觉塔双线性位置编码 gather（Qwen3-VL / Qwen3.5 ViT）：

```
out[n, :] = sum_{c=0..3} weights[c, n] * pos_weight[indices[c, n], :]
```

- 支持 dtype：`pos_weight` 为 `float32` / `float16` / `bfloat16`；`weights` 为任意浮点（内部转 fp32）；`indices` 为 `int32` / `int64`
- 支持设备：CPU、CUDA
- 输入 `pos_weight`：contiguous `(num_pos, hidden)`；`indices` / `weights`：contiguous `(4, N)`，同设备
- 输出：新分配 `(N, hidden)`，dtype / device 同 `pos_weight`
- 索引不做逐元素越界检查（保证 CUDA Graph 兼容），要求取值在 `[0, num_pos)` 内

## 接口

- C++/CUDA 实现：[csrc/ops/bilinear_pos_embed.cu](../../csrc/ops/bilinear_pos_embed.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.bilinear_pos_embed(Tensor pos_weight, Tensor indices, Tensor weights) -> Tensor`
- Python 封装：[tinyops/ops/bilinear_pos_embed.py](../../tinyops/ops/bilinear_pos_embed.py)，对外暴露 `tinyops.bilinear_pos_embed(pos_weight, indices, weights)`

## 设计思路

- **校验**：`pos_weight` 2-D、浮点 dtype、contiguous；`indices` / `weights` 为 `(4, N)` 且同设备；`weights` 为浮点；`N == 0` 或 `hidden == 0` 直接返回空张量。
- **CUDA**：一个 block 处理一个 token 行（block 大小随 `hidden` 自适应 `{64,128,256}`），grid-stride 覆盖 `N`（上限 65535）；每线程在 fp32 下累加四个角点的加权和，输出时一次性舍入回 `pos_weight` dtype；`weights` 非 fp32 时先 `.to(float32).contiguous()`。
- **CPU**：逐行逐元素 fp32 累加。
- **CUDA 调度**：`CUDAGuard` + 当前 stream，无 host 同步，兼容 CUDA Graph。

## 测试

[tests/test_bilinear_pos_embed.py](../../tests/test_bilinear_pos_embed.py) 覆盖（共 62 个用例）：

- `2 device × 3 dtype × 2 index_dtype × 4 (N, hidden)`（含 `N=0`、非对齐 hidden）
- `weights` 3 种浮点 dtype
- 输入校验（维度、`(4, N)` 形状、dtype、设备、contiguous）
- `torch.ops.tinyops.bilinear_pos_embed`、CUDA Graph（更新索引/权重后 replay）、非默认 stream

## Benchmark

脚本：[benchmark/benchmark.py](../../benchmark/bilinear_pos_embed/benchmark.py)，结果：[benchmark_results.md](../../benchmark/bilinear_pos_embed/benchmark_results.md)、[benchmark.png](../../benchmark/bilinear_pos_embed/benchmark.png)。

配置：`num_pos = 256, hidden = 1152`，RTX 3080 Ti，对比 torch eager `(pos[idx] * w).sum(0)`：

| patches | f32 ours / torch | f16 ours / torch | bf16 ours / torch |
|---:|---|---|---|
| 256 | 0.0072 ms (5.25x) / 0.0379 ms | 0.0070 ms (7.16x) / 0.0500 ms | 0.0072 ms (7.57x) / 0.0544 ms |
| 1024 | 0.0139 ms (8.58x) / 0.1197 ms | 0.0100 ms (7.79x) / 0.0780 ms | 0.0102 ms (6.56x) / 0.0671 ms |
| 4096 | 0.0383 ms (10.96x) / 0.4195 ms | 0.0254 ms (8.65x) / 0.2196 ms | 0.0251 ms (8.75x) / 0.2196 ms |

位置编码表较小（`256 × 1152`），重复访问命中 L2，有效带宽超过 HBM 峰值。

### 复现

```bash
python benchmark/bilinear_pos_embed/benchmark.py
```
