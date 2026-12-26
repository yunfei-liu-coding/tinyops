# deepstack_add 算子

## 算子定义

DeepStack 特征按视觉 token 位置注入文本隐藏状态（Qwen3-VL / Qwen3.5）：

```
out[row] = hidden_states[row] + visual_embeds[k]   (mask[row] == True，k 按行主序递增)
out[row] = hidden_states[row]                     (mask[row] == False)
```

- 支持 dtype：`float32` / `float16` / `bfloat16`（fp32 相加后一次性舍入）
- 支持设备：CPU、CUDA
- 输入 `hidden_states`：contiguous `(..., H)`；`mask`：contiguous bool，形状为 `hidden_states.shape[:-1]` 或 `hidden_states.shape`（行内常量）；`visual_embeds`：contiguous `(num_selected, H)`，同 dtype、同设备
- `inplace=True` 时原地更新 `hidden_states` 并返回它；默认 `False` 返回新张量（不修改输入）

## 接口

- C++/CUDA 实现：[csrc/ops/masked_scatter.cu](../../csrc/ops/masked_scatter.cu)（与 `masked_scatter` 共用 kernel）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.deepstack_add(Tensor hidden_states, Tensor mask, Tensor visual_embeds, bool inplace=False) -> Tensor`
- Python 封装：[tinyops/ops/deepstack_add.py](../../tinyops/ops/deepstack_add.py)，对外暴露 `tinyops.deepstack_add(hidden_states, mask, visual_embeds, *, inplace=False)`

## 设计思路

- **校验**：同 `masked_scatter`；CUDA 上不检查 `visual_embeds` 行数（避免 host 同步，保证 CUDA Graph 兼容），CPU 路径会检查并报错。
- **CUDA 两阶段**：单 block 前缀和计算 `row_idx[r]`（选中行的源行号，否则 -1），再由多 block 行 kernel 处理：
  - `inplace=True`：只对选中行做 `hidden += visual`；
  - `inplace=False`：选中行计算 `hidden + visual`，未选中行拷贝 `hidden`，一次写出到新张量。
  - 加法在 fp32 下进行，输出时一次性舍入回输入 dtype。
- **CPU**：逐行顺序处理。
- **CUDA 调度**：`CUDAGuard` + 当前 stream，无 host 同步，兼容 CUDA Graph。

## 测试

[tests/test_deepstack_add.py](../../tests/test_deepstack_add.py) 覆盖（共 106 个用例）：

- 3 dtype × CPU / CUDA × 逐行 / 全量 mask × 6 种 `(leading, 选中行数)`，同时验证 `inplace=False` 不修改输入、`inplace=True` 返回同一存储
- hidden `{1, 7, 256, 4096}`、空张量
- 输入校验（mask / source 形状、dtype、设备、行数不足、contiguous）
- `torch.ops.tinyops.deepstack_add`、CUDA Graph、非默认 stream

## Benchmark

脚本：[benchmark/benchmark.py](../../benchmark/deepstack_add/benchmark.py)，结果：[benchmark_results.md](../../benchmark/deepstack_add/benchmark_results.md)、[benchmark.png](../../benchmark/deepstack_add/benchmark.png)。

配置：`B=1, hidden=2048`，25% 视觉 token，RTX 3080 Ti，对比 torch eager `out = hidden.clone(); out[mask] += visual`：

| seq_len | f32 ours / torch | f16 ours / torch | bf16 ours / torch |
|---:|---|---|---|
| 512 | 0.0217 ms (14.31x) / 0.3110 ms | 0.0118 ms (24.40x) / 0.2873 ms | 0.0117 ms (23.78x) / 0.2782 ms |
| 2048 | 0.0633 ms (6.01x) / 0.3801 ms | 0.0387 ms (8.44x) / 0.3264 ms | 0.0383 ms (8.84x) / 0.3385 ms |
| 8192 | 0.2241 ms (2.96x) / 0.6637 ms | 0.1278 ms (3.83x) / 0.4894 ms | 0.1278 ms (4.14x) / 0.5291 ms |

大尺寸达到 ~590–670 GB/s，较 torch eager（clone + 索引加）快 3–24x。

### 复现

```bash
python benchmark/deepstack_add/benchmark.py
```
