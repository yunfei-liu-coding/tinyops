# topk_softmax 算子

## 算子定义

MoE router 打分（Qwen4-35B-A3B / Qwen2Moe / Qwen3-MoE，对应 `F.softmax(router_logits) → topk → / sum`）：

```
topk_softmax(logits, k, normalize=True):
  w = softmax(fp32(logits)) over the last dim（E 个 expert）
  (topk_weights, topk_ids) = w 中最大的 k 项（并列取 expert 下标较小者）
  normalize=True 时再除以所选 k 项之和（norm_topk_prob）；和为 0 时保持 0
  -> weights fp32 (..., k), ids int32 (..., k)
```

- `logits`：contiguous `(..., E)`，float32 / float16 / bfloat16，CPU / CUDA
- `k`：`1 <= k <= E`；输出形状为 `logits.shape[:-1] + (k,)`，与输入同设备
- 输入不被修改；不产生 NaN（全 `-inf` logits 时 softmax 概率为 0，按小下标选前 k 项，权重为 0）

## 接口

- C++/CUDA 实现：[csrc/ops/moe.cu](../../csrc/ops/moe.cu)（`TopkSoftmax`）
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.topk_softmax(Tensor logits, int k, bool normalize=True) -> (Tensor, Tensor)`
- Python 封装：[tinyops/ops/moe.py](../../tinyops/ops/moe.py)
  - `tinyops.topk_softmax(logits, k, *, normalize=True, stream=None) -> (weights, ids)`

## 设计思路

- **CPU**：每行 double 精度 softmax（减去行最大值后 exp 求和），随后 O(E·k) 逐轮选择最大值（`best < 0 || w > best_val` 保证并列取小下标），最后按 `top_sum` 归一化。
- **CUDA**：
  - **warp 快速路径**（`E <= 256 && k <= 8`）：每 warp 处理一行，lane 跨步读取 logits 到寄存器；warp shuffle 求 max 与 exp 和，k 轮 shuffle argmax（值大优先、并列取小下标）选出 top-k 并就地置 `-inf` 排除，最后归一化写出 `weights`（fp32）/ `ids`（int32）。一次 kernel 完成、无 host 同步。
  - **通用路径**（更大 `E` 或 `k`）：每行一个 block（256 线程，grid-stride 覆盖行；dynamic shared 缓存该行 fp32 概率，要求 `E <= 12272`）：`BlockReduceMax` 求行最大值 → 写 shared 概率并 `BlockReduceSum` 求 softmax 分母 → 归一化到 shared → k 轮 `BlockReduceArgMax` 选出 top-k → thread 0 重归一化并写出。
  - 兼容 CUDA Graph，输出 `weights` fp32、`ids` int32。
- **校验**：设备、dtype、contiguous、`dim >= 1`、`E > 0`、`1 <= k <= E`、CUDA shared 容量（`E <= 12272`）。

## 测试

[tests/test_moe.py](../../tests/test_moe.py) 中 `topk_softmax` 部分共 52 个用例：

- CPU / CUDA × f32/f16/bf16 × 6 组 `(rows, experts, k)`（含 `k=1`、`k=E`、`E=256`、非 2 次幂 `E=33`）对比 `softmax + stable descending sort` 参考（权重容差 1e-4/1e-5，id 精确匹配，权重和为 1，输入不被修改）
- `normalize=False`、多维前导维 `(2, 3, 16)`、全等 logits 并列取小下标、`k == E`、空行 `(0, 8)`
- 非法输入：标量输入、`k=0`、`k>E`、非 contiguous、int32 dtype
- `torch.ops.tinyops.topk_softmax` 命名空间；`tests/test_stream_arg.py` 显式 `stream=` 用例

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB）
- 配置：`experts=64, k=8, normalize=True`，`tokens ∈ {1, 16, 128, 1024, 8192}`，对比 torch eager `softmax(fp32) + topk + renorm`；脚本 [benchmark/topk_softmax/benchmark.py](../../benchmark/topk_softmax/benchmark.py)

| dtype | tokens=1 ours (ms) | tokens=128 ours (ms) | tokens=1024 ours (ms) | tokens=8192 ours (ms) | speedup 范围 |
|---|---:|---:|---:|---:|---:|
| float32 | 0.0081 | 0.0095 | 0.0108 | 0.0331 | 2.76–4.52x |
| float16 | 0.0083 | 0.0086 | 0.0092 | 0.0282 | 3.29–5.35x |
| bfloat16 | 0.0074 | 0.0088 | 0.0094 | 0.0284 | 3.27–6.04x |

说明：warp 快速路径在小批量（`tokens <= 1024`）受启动开销限制约 7–10 µs（比 torch 多 kernel 路径快 4–6x）；`tokens=8192` 时仍快于 torch（0.028–0.033 ms vs 0.091–0.093 ms，约 2.8–3.3x）。完整数据见 [benchmark/topk_softmax/benchmark_results.md](../../benchmark/topk_softmax/benchmark_results.md)。

### 复现

```bash
python benchmark/topk_softmax/benchmark.py
```
