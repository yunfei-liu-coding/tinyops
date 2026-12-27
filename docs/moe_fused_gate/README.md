# moe_fused_gate

融合 MoE router 门控：打分（softmax / sigmoid / sqrtsoftplus）+ 可选 correction bias（仅参与排序）+ 分组路由（grouped top-k）+ top-k + 可选重归一化与 `routed_scaling_factor`，对应 sglang `moe_fused_gate` 的核心子集。

## 算子定义

对 `scores (..., E)` 的每一行（前导维展平为 `M`）：

```
activated = softmax(fp32(scores))          # scoring_func="softmax"
          | sigmoid(fp32(scores))          # scoring_func="sigmoid"
          | sqrt(softplus(fp32(scores)))   # scoring_func="sqrtsoftplus"

rank = activated + bias                    # bias 只用于排序，不进入选中权重

# 分组路由（num_expert_group > 1）：
# 每组得分 = 组内 rank 最大的 2 个值之和（组内只有 1 个 expert 时第二项为 -inf）
# 保留 topk_group 个得分最高的组（并列取较小 group id），其余组 expert 的 rank 置 -inf

(weights, ids) = top-k(rank)               # 并列取较小 expert id
weights = activated[ids]
if normalize:  weights /= sum(weights)     # sum <= 0 时保持 0
weights *= routed_scaling_factor
```

`bias` 在三种打分函数下都只影响排序，不改变 `activated`（与 torch 原生 `fused_topk` 参考一致）。`softmax` 模式下不传 `bias`、`num_expert_group=1`、`routed_scaling_factor=1` 即与 `topk_softmax` 等价；`sigmoid` + `bias` + 分组对应 DeepSeek-V3 风格路由。

## 接口

```python
weights, ids = tinyops.moe_fused_gate(
    scores, topk, *, bias=None, scoring_func="softmax", normalize=True,
    routed_scaling_factor=1.0, num_expert_group=1, topk_group=1, stream=None,
)
```

| 参数 | 说明 |
|---|---|
| `scores` | 连续 `(..., E)`，CPU/CUDA，float32 / float16 / bfloat16（内部升 fp32 计算） |
| `topk` | `1 <= topk <= E` |
| `bias` | 可选连续 `(E,)`，float32 / float16 / bfloat16，与 `scores` 同设备；只影响排序 |
| `scoring_func` | `"softmax"`（默认）/ `"sigmoid"` / `"sqrtsoftplus"` |
| `normalize` | 选中权重是否除以权重和（默认 `True`） |
| `routed_scaling_factor` | 输出权重乘数（默认 `1.0`） |
| `num_expert_group` / `topk_group` | 分组路由参数；`E % num_expert_group == 0`，`1 <= topk_group <= num_expert_group` |
| `stream` | 可选 CUDA stream |

返回 `(weights, ids)`：形状均为 `scores.shape[:-1] + (topk,)`，`weights` 为 float32，`ids` 为 int32，与输入同设备。

## 设计思路

- **CPU**（[moe_fused_gate.cu](../../csrc/ops/moe_fused_gate.cu)）：逐行计算 `activated` / `rank`（softmax 用 double 累加提升精度），分组路由与 top-k 采用严格大于比较扫描，保证并列时取较小下标；再按需归一化、缩放。
- **CUDA**：一个 256 线程 block 处理一行（grid-stride 覆盖 `M`），动态 shared 只保存每个 expert 的 `rank`（`E` 个 float；分组时另加 `2 * num_expert_group` 个 float，上限 12288 个 float 即 48 KB）。softmax 的行 max / sum 通过 `BlockReduceMax` + `BlockReduceSum` 完成；分组路由由 `tid == 0` 计算每组 top-2 之和并选出保留组（E 通常较小）；top-k 用 `BlockReduceArgMax`（并列取较小 expert id）迭代 `topk` 轮。选中 expert 的 `activated` 由原始 logits 重新计算，避免额外存储一份激活。行内 `normalize` 与 `routed_scaling_factor` 在 `tid == 0` 完成。
- 全程无 host 同步，支持 CUDA Graph capture/replay 与任意 stream；非法 `scoring_func`、shape / dtype / 分组参数错误均抛出 `RuntimeError`（前缀 `tinyops.moe_fused_gate:`）。
- 与 sglang 参考的差异：`bias` 统一作为排序项（sglang Triton softmax 路径会把 bias 加进 logits 后再 softmax）；未实现 `num_fused_shared_experts`、softcap 与 padding 输出，Qwen4 / Qwen2Moe 路由不需要这些选项。

## 测试

[tests/test_moe_fused_gate.py](../../tests/test_moe_fused_gate.py) 共 63 个用例：

- 3 种 dtype × CPU/CUDA × 3 种 `scoring_func` 与 torch 参考对比（weights / ids）；
- `normalize` / `routed_scaling_factor` / `bias` 组合、分组路由 `(4,1)/(4,2)/(2,1)/(8,3)`；
- 前导维（3-D / 1-D）、空行、并列（等分数、全 `-inf`、等 bias、等 group score）确定性；
- 非法输入校验、`torch.ops.tinyops.moe_fused_gate` 命名空间、CUDA Graph capture/replay、非默认 stream。

## Benchmark

脚本：[benchmark/moe_fused_gate/benchmark.py](../../benchmark/moe_fused_gate/benchmark.py)（RTX 3080 Ti，`experts=128`，`topk=8`，`routed_scaling_factor=1.5`，基线为 torch eager 实现，结果见 [benchmark_results.md](../../benchmark/moe_fused_gate/benchmark_results.md) 与 [benchmark.png](../../benchmark/moe_fused_gate/benchmark.png)）。

| 模式 / dtype | tokens=1 | tokens=64 | tokens=256 | tokens=1024 |
|---|---:|---:|---:|---:|
| softmax bf16 | 13.02x | 11.86x | 9.17x | 3.57x |
| softmax fp16 | 13.04x | 12.28x | 9.18x | 3.04x |
| softmax fp32 | 9.96x | 11.37x | 9.51x | 3.29x |
| sigmoid+bias+group bf16 | 10.20x | 8.26x | 9.90x | 2.57x |
| sigmoid+bias+group fp16 | 10.23x | 8.12x | 8.47x | 3.18x |
| sigmoid+bias+group fp32 | 9.45x | 7.76x | 9.07x | 2.24x |

decode（tokens=1）时 tinyops 约 10–30 µs（kernel launch 主导），torch eager 约 0.12–0.28 ms；大 tokens 时单 kernel 单 block/行仍保持 2.2–3.6x 加速。

复现：

```bash
python benchmark/moe_fused_gate/benchmark.py
```

## 示例

```python
import torch
import tinyops

scores = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
bias = torch.randn(128, device="cuda", dtype=torch.float32) * 0.1
weights, ids = tinyops.moe_fused_gate(
    scores, 8, bias=bias, scoring_func="sigmoid",
    num_expert_group=8, topk_group=4, routed_scaling_factor=1.5,
)
# weights: (64, 8) float32, ids: (64, 8) int32
```
