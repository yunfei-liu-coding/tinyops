# moe_permute_quant

融合 expert token 重排（`moe_permute`）与对称 int8 激活量化（per-token 或 per-token per-group），单 kernel 完成 gather + 量化，省去中间 permuted 张量的写出与重读，供 `grouped_gemm_w8a8` / `grouped_gemm_w4a8` 直接消费。

## 算子定义

对 `moe_align_block_size` 产生的 `sorted_token_ids (P,)`：

```
id    = sorted_token_ids[p]
token = id // topk                       # id < 0 或 id >= T * topk -> padding 行

xp[p] = x[token]                         # padding 行视为全 0

# per-token（group_size == 0）：
scale[p] = max_abs(xp[p]) / 127
q[p]     = clamp(round_half_to_even(xp[p] / scale[p]), -127, 127)

# per-token per-group（group_size > 0，H % group_size == 0）：
scale[p, g] = max_abs(xp[p, g*G:(g+1)*G]) / 127
q[p, g]     = clamp(round_half_to_even(xp[p, g] / scale[p, g]), -127, 127)
```

全零行 / 全零组与 padding 行输出 `q = 0`、`scale = 0`；量化语义与 `quantize_per_token` / `quantize_per_token_group_int8` 完全一致（`scale = max_abs / 127`，除法后 `round_half_to_even`，再 clamp 到 `[-127, 127]`）。

## 接口

```python
q, scale = tinyops.moe_permute_quant(x, sorted_token_ids, topk, *, group_size=0, stream=None)
```

| 参数 | 说明 |
|---|---|
| `x` | 连续 2-D `(T, H)`，CPU/CUDA，float32 / float16 / bfloat16 |
| `sorted_token_ids` | 连续 1-D `(P,)`，int32 / int64，与 `x` 同设备 |
| `topk` | 每 token 的 top-k 数（`>= 1`） |
| `group_size` | `0` 表示 per-token；`> 0` 必须整除 `H` |
| `stream` | 可选 CUDA stream |

返回 `(q, scale)`：`q` 为 int8 `(P, H)`；`scale` 为 float32 `(P,)`（`group_size == 0`）或 `(P, H / group_size)`。

## 设计思路

实现见 [moe_permute_quant.cu](../../csrc/ops/moe_permute_quant.cu)：

- **per-token CUDA**：每 padded 行一个 256 线程 block（grid-stride），直接从 `x[id // topk]` 读取源行（不物化 `xp`）；对齐且 `H % kElems == 0` 时使用 128-bit 向量加载（`RowVecTraits`）与 4/8 字节打包写 int8（`StoreInt8Chunk`），否则标量路径；两趟（`BlockReduceMax` 求 max_abs → 量化写回），padding 行直接清零并写 `scale = 0`。
- **per-token-group CUDA**：每 padded 行一个 256 线程 block（8 warp），每个 warp 负责一个 group（`g = warp; g < groups; g += 8`）：warp 内 32 线程按步长 32 读取 group 元素，`__shfl_down_sync` 归约 max，`__shfl_sync` 广播后直接量化写回；避免按 `(row, group)` 启大量小 block 的 launch 开销。
- **CPU**：直接 gather + 量化（`std::nearbyint` 对应 round-half-to-even），语义与 CUDA 一致。
- 兼容 CUDA Graph 与任意 stream；无 host 同步；非法 shape / dtype / 设备 / `group_size` 抛出 `RuntimeError`（前缀 `tinyops.moe_permute_quant:`）。

## 测试

[tests/test_moe_permute_quant.py](../../tests/test_moe_permute_quant.py) 共 74 个用例：

- 3 种 dtype × CPU/CUDA × `group_size ∈ {0, 16, 32, 64}`，输入含重复 id、负 id、越界 id、padding sentinel，与独立 torch 参考逐元素比对 `q`（精确）与 `scale`；
- 奇数/小尺寸（`H=1/100`、`group_size=128`）、全零行与全零组、int64 ids；
- 与 `moe_permute` + `quantize_per_token*` 组合结果逐元素一致；
- 空张量、非法输入校验、`torch.ops.tinyops.moe_permute_quant`、CUDA Graph capture/replay、非默认 stream。

## Benchmark

脚本：[benchmark/moe_permute_quant/benchmark.py](../../benchmark/moe_permute_quant/benchmark.py)（RTX 3080 Ti，`hidden=2560`、`experts=64`、`topk=8`、`block_m=64`，结果见 [benchmark_results.md](../../benchmark/moe_permute_quant/benchmark_results.md) 与 [benchmark.png](../../benchmark/moe_permute_quant/benchmark.png)）。基线：`moe_permute` + `quantize_per_token` / `quantize_per_token_group_int8`。

| 模式 / dtype | tokens=1 | tokens=32 | tokens=128 | tokens=512 |
|---|---:|---:|---:|---:|
| per-token bf16 | 3.62x | 3.49x | 3.45x | 2.97x |
| per-token fp16 | 3.60x | 3.52x | 3.46x | 2.99x |
| per-token fp32 | 5.71x | 6.11x | 6.12x | 5.01x |
| group=128 bf16 | 2.78x | 3.29x | 3.04x | 2.45x |
| group=128 fp16 | 2.77x | 2.77x | 3.04x | 2.46x |
| group=128 fp32 | 5.77x | 5.71x | 5.15x | 4.19x |

per-token 模式有效带宽 1.2–2.6 TB/s（融合后外部流量最小），group=128 模式约 1.0–2.5 TB/s；相对两段式基线 2.4–6.1x 加速。

复现：

```bash
python benchmark/moe_permute_quant/benchmark.py
```

## 示例

```python
import torch
import tinyops

hidden = torch.randn(64, 2560, device="cuda", dtype=torch.bfloat16)
weights, ids = tinyops.topk_softmax(torch.randn(64, 128, device="cuda"), 8)
sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(ids, 128, 64)

q, scale = tinyops.moe_permute_quant(hidden, sorted_ids, 8, group_size=128)
# q: (P, 2560) int8, scale: (P, 20) float32 -> grouped_gemm_w4a8
```
