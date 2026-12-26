# cu_seqlens_from_grid 算子

## 算子定义

由视觉 patch 网格 `grid_thw` 生成每帧的 `cu_seqlens`（Qwen3-VL 视觉塔 block-diagonal attention，对齐 phyai `get_vision_cu_seqlens`）：

```
grid_thw: (num_images, 3) 每行 (t, h, w)（patch 单位）
对每张图 i：追加 t 帧，每帧长度 h * w
cu_seqlens = [0, len_0, len_0 + len_1, ...]   (int32, 长度 sum(t) + 1)
```

示例：`grid_thw = [[1, 2, 2], [2, 2, 3]]` → 每帧长度 `[4, 6, 6]` → `cu_seqlens = [0, 4, 10, 16]`；输出可直接作为 `attention_prefill(..., is_causal=False, cu_seqlens_q=cu, cu_seqlens_k=cu)` 的分段边界（每帧独立窗口）。

- 输入 `grid_thw`：contiguous `int32` / `int64` `(num_images, 3)`，CPU / CUDA；各项非负
- 输出：新分配 `int32` `(sum(t) + 1,)`，设备同 `grid_thw`
- 空输入 `(0, 3)` → `[0]`；`t = 0` 的图不产生帧；`h * w = 0` 的帧产生重复偏移
- 注意：输出长度依赖 `grid_thw` 数据，因此需要把极小的 grid 读回 host 计算帧数（CUDA 输入一次 host 同步）；这是控制路径辅助算子，不是带宽型 kernel

## 接口

- C++/CUDA 实现：[csrc/ops/cu_seqlens_from_grid.cu](../../csrc/ops/cu_seqlens_from_grid.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.cu_seqlens_from_grid(Tensor grid_thw) -> Tensor`
- Python 封装：[tinyops/ops/cu_seqlens_from_grid.py](../../tinyops/ops/cu_seqlens_from_grid.py)，对外暴露 `tinyops.cu_seqlens_from_grid(grid_thw, *, stream=None) -> cu_seqlens`

## 设计思路

- **校验**：`grid_thw` 为 CPU/CUDA 上的 int32/int64 `(num_images, 3)` 且 contiguous；逐项校验 `t, h, w >= 0`；累计 patch 数校验不超过 int32 上限。
- **实现**：将 `grid_thw` 读回 host（CPU 输入零拷贝；CUDA 输入一次同步），按 `(t, h, w)` 逐帧累加生成 `cu_seqlens`；CPU 直接返回，CUDA 结果从 host 拷贝回原设备（在 `CUDAGuard` + 当前 stream 下，Python 侧支持 `stream=` 参数）。

## 测试

[tests/test_cu_seqlens_from_grid.py](../../tests/test_cu_seqlens_from_grid.py) 覆盖（共 21 个用例）：

- CPU / CUDA × `int32` / `int64` × 4 组网格（单图、图 + 视频、多图混合、`t=1` 与 `t=4`），与 torch `repeat_interleave + cumsum` 参考对比
- 边界：空网格 `(0, 3)` → `[0]`、`t=0`、`h*w=0` 的重复偏移
- 输入校验（dtype、形状、contiguous、负值，含 CUDA 张量负值）
- `torch.ops.tinyops.cu_seqlens_from_grid`、非默认 stream；`tests/test_stream_arg.py` 增加 `cu_seqlens_from_grid` 用例

## Benchmark

脚本：[benchmark/cu_seqlens_from_grid/benchmark.py](../../benchmark/cu_seqlens_from_grid/benchmark.py)，结果：[benchmark_results.md](../../benchmark/cu_seqlens_from_grid/benchmark_results.md)、[benchmark.png](../../benchmark/cu_seqlens_from_grid/benchmark.png)。

配置：`num_images ∈ {1, 4, 16}`（`t ∈ [1,4]`、`h,w ∈ [4,32]` 随机网格），RTX 3080 Ti，对比 torch eager `repeat_interleave + cumsum`：

| num_images | ours (ms) | torch (ms) | speedup |
|---:|---:|---:|---:|
| 1 | 0.0844 | 0.3361 | 3.98x |
| 4 | 0.1148 | 0.3349 | 2.92x |
| 16 | 0.1042 | 0.3214 | 3.09x |

（三种 dtype 行结果一致，因为输入为整型网格、输出恒为 int32；其余行见完整结果文件。）

### 复现

```bash
python benchmark/cu_seqlens_from_grid/benchmark.py
```
