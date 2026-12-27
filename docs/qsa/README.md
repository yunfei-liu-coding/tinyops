# QSA（Qwen Sparse Attention）算子族

Qwen4-35B-A3B 的稀疏注意力链路：indexer Q/K 预处理（GemmaRMSNorm + M-RoPE + 缓存写入）→ 压缩 K 写入 → MQA 打分（varlen / 相对列 / paged decode）→ block top-k → block 索引展开为 token 索引 → 压缩 KV gather / prefill KV 打包 → 稀疏 GQA attention（prefill / decode / MTP verify）。语义对齐 sglang `python/sglang/srt/layers/attention/qsa/` 与 `kernels/ops/attention/qsa_indexer.py`。

共 11 个算子，实现见 [csrc/ops/qsa_indexer.cu](../../csrc/ops/qsa_indexer.cu)、[csrc/ops/qsa_mqa.cu](../../csrc/ops/qsa_mqa.cu)、[csrc/ops/qsa_sparse_attn.cu](../../csrc/ops/qsa_sparse_attn.cu)，Python 封装见 [tinyops/ops/qsa.py](../../tinyops/ops/qsa.py)。

## 算子定义

### 1. Indexer 预处理

- **`qsa_index_q_norm_rope_store`**：`qk` 形状 `(T, (nq + 1) * D)`，前 `nq` 个 head 做 GemmaRMSNorm（`x * rsqrt(mean(x^2) + eps) * (1 + weight)`）与按轴 M-RoPE（`axis_map[j] ∈ {0,1,2}` 选 `positions[axis]` 的 cos/sin；NeoX rotate-half 或 GPT-J 交错配对），写出 `q_out (T, q_heads_padded, D)`（padding head 填 0，可选 `float8_e4m3fn` 输出）；最后一个 head 行原样拷贝到 `key_state_buffer[cache_loc[t]]`，同时把 3 轴位置写入 `rope_position_buffer[cache_loc[t]]`。中间结果在每个边界按 sglang 语义 eager 舍入回输入 dtype（cos/sin 亦舍入到输入 dtype，乘积先舍入再加减，最后舍入到输出 dtype）。
- **`qsa_index_k_compress_store`**：对每组 `compress_ratio` 个槽位（`group_locs (G, ratio)`）取 fp32 均值并舍入回状态 dtype，做 GemmaRMSNorm，再以组起始槽位保存的 3 轴位置做 M-RoPE，写入 `compressed_k_buffer[write_locs[g]]`（支持 fp8 输出）。

### 2. Indexer 打分与 top-k

- **`qsa_mqa_logits`**：`logits[r, n] = sum_h relu(q[r,h] · k[n,0]) * scale`（`score_scale <= 0` 时 `scale = 1/sqrt(D)`），仅对 `row_starts[r] <= n < row_ends[r]` 有效，其余为 `-inf`；输入 `q/k` 支持 f32/f16/bf16/fp8，输出 fp32 `(rows, keys)`。
- **`qsa_mqa_logits_relative`**：请求相对列输出 `(rows, width)`，列 `j` 对应 key `row_starts[r] + j`（超出行长则为 `-inf`），避免每行写满整个 packed key 维度。
- **`qsa_mqa_logits_decode`**：paged KV cache 版本，`k_cache (num_pages, page_size, 1, D)`、`page_table (B, max_pages)`、`context_lens (B,)`，输出 `(B, max_model_len)`，超出上下文长度的位置为 `-inf`。
- **`qsa_topk`**：对每行 `[row_starts[r], row_ends[r])` 范围做降序 top-k（并列取较小索引），返回 int32 `(rows, topk)` 的请求相对索引，不足补 `-1`。
- **`expand_qsa_block_indices`**：把压缩 block 索引展开为逻辑 token 索引：每个有效 block 展开 `block * ratio + [0, ratio)`，过滤 `[0, seq_len)` 后紧凑排列，再追加未完成尾块 `[floor((qpos + 1) / ratio) * ratio, qpos]`（裁剪到 `seq_len`），输出 `(rows, token_topk + ratio - 1)`，不足补 `-1`。

### 3. 压缩 KV 整理

- **`gather_qsa_compressed_keys`**：按 `cu_blocks (seqs + 1,)` 与 `token_slot_table (seqs, max_tokens)`，把 `compressed[token_slot_table[s, j * ratio] / ratio]` 按原始 dtype 字节拷贝到输出 `(total_blocks, H, D)` 第 `cu_blocks[s] + j` 行。
- **`pack_qsa_prefill_kv`**：按 `req_to_token[req_indices[b], t]` 从 token pool 收集 prefill KV 到连续 scratch `(total_k, H, D)`（`cu_k` 给出每请求输出偏移，可选输出 dtype 转换）。

### 4. 稀疏 GQA attention

- **`sparse_gqa_prefill`**：packed 变长 prefill（`cu_seqlens` 同时偏移 Q 与 KV），`indices` 为请求相对 token 位置（`-1` 无效），形状 `(Tq, topk)` 或 `(Tq, Hk, topk)`；query 行 `i` 的因果有效条目数为 `min(topk, i + 1)`，无效/越界条目跳过；无有效条目输出 0。
- **`sparse_gqa_decode`**：decode / MTP verify 稀疏 attention，`q (rows, Hq, D)`，`k_cache/v_cache (slots, Hkv, D)` 为 KV pool，`req_to_token (max_reqs, max_tokens)`，每行通过 `row_req_indices[row]` 找到请求页表，`indices[row]` 为逻辑位置（`-1` 或 `>= seq_lens[row]` 无效）；split-K（`num_splits <= 0` 自动按目标 ~512 program 选择，输出 fp32 partial + LSE 后 combine），无有效条目输出 0。MTP verify 语义由 `rows = B * W`、`row_req_indices` 重复请求号、逐行 `seq_lens` 覆盖。

## 接口

```python
# Indexer 预处理
q_out = tinyops.qsa_index_q_norm_rope_store(
    qk, positions, cos_sin_cache, axis_map, weight, cache_loc,
    key_state_buffer, rope_position_buffer, num_q_heads, rotary_dim,
    eps=1e-6, is_neox_style=True, q_heads_padded=None, out_dtype=None, *, stream=None,
)
tinyops.qsa_index_k_compress_store(
    key_state_buffer, group_locs, rope_position_buffer, cos_sin_cache, axis_map,
    weight, write_locs, compressed_k_buffer, compress_ratio, rotary_dim,
    eps=1e-6, is_neox_style=True, *, stream=None,
)

# 打分 / top-k / 展开
logits = tinyops.qsa_mqa_logits(q, k, row_starts, row_ends, score_scale=-1.0, *, stream=None)
logits = tinyops.qsa_mqa_logits_relative(q, k, row_starts, row_ends, width, score_scale=-1.0, *, stream=None)
logits = tinyops.qsa_mqa_logits_decode(q, k_cache, page_table, context_lens, max_model_len, score_scale=-1.0, *, stream=None)
idx = tinyops.qsa_topk(logits, row_starts, row_ends, topk, *, stream=None)
tok_idx = tinyops.expand_qsa_block_indices(
    block_indices, query_positions, sequence_lengths, compress_ratio, token_topk, *, stream=None,
)

# KV 整理
packed = tinyops.gather_qsa_compressed_keys(
    compressed, token_slot_table, cu_blocks, total_blocks, max_blocks, compress_ratio, *, stream=None,
)
pk, pv = tinyops.pack_qsa_prefill_kv(
    k, v, req_to_token, req_indices, cu_k, total_k, max_k, out_dtype=None, *, stream=None,
)

# 稀疏 attention
out = tinyops.sparse_gqa_prefill(q, k, v, indices, cu_seqlens, scale=-1.0, *, stream=None)
out = tinyops.sparse_gqa_decode(
    q, k_cache, v_cache, req_to_token, row_req_indices, indices, seq_lens,
    scale=-1.0, num_splits=0, *, stream=None,
)
```

| 参数 | 说明 |
|---|---|
| `qk` / `weight` / `key_state_buffer` | 连续 `(T, (nq+1)*D)` / `(D,)` / `(slots, D)`，CPU/CUDA，f32/f16/bf16 |
| `positions` | int32/int64 `(T,)` 或 `(3, T)`；2-D 时 `axis_map` 选择轴 |
| `cos_sin_cache` | 连续 fp32 `(cap, rotary_dim)`，布局 `[cos(rot/2) \| sin(rot/2)]` |
| `axis_map` | int32/int64 `(rot/2,)`，取值 `0..2` |
| `cache_loc` / `write_locs` / `group_locs` | int32/int64 索引，CPU 路径校验范围，CUDA 路径不做越界检查（避免 host 同步） |
| `out_dtype` | `None`（同输入）或 `torch.float8_e4m3fn`（indexer 输出 / 压缩 K） |
| `row_starts` / `row_ends` | int32/int64 `(rows,)`，请求相对索引边界 |
| `score_scale` | `> 0` 直接作为乘子，`<= 0` 用 `1/sqrt(head_dim)` |
| `indices`（sparse） | int32/int64，prefill `(Tq, topk)` 或 `(Tq, Hk, topk)`，decode `(rows, topk)` |
| `num_splits` | `<= 0` 自动选择；否则为 decode 的 split-K 路数 |

## 设计思路

- **对齐 sglang 舍入语义**：indexer Q/K 的 GemmaRMSNorm 输出、cos/sin、RoPE 乘积分量与最终结果都按输入 dtype 逐边界 eager 舍入（`EagerRound<T>`），fp8 输出在舍入到输入 dtype 后再转换为 `c10::Float8_e4m3fn`，与 sglang `qsa_indexer.py` 的 `DTypeTrait<T>::from` + `qsa_storage_cast` 一致。
- **`qsa_index_q_norm_rope_store` CUDA**：grid = tokens，128 线程（4 warps），每个 warp 负责一个 head（按 `q_heads_padded` 步进）；RMSNorm 平方和用 warp shuffle 归约，normed 行缓存到动态 shared memory（`4 * D * sizeof(T)`），随后做 RoPE 与写回；padding head 直接写 0；warp 0 顺带写 raw K 与 3 轴位置。支持 f32/f16/bf16 输入与 `out_dtype ∈ {同 dtype, fp8_e4m3fn}`。
- **`qsa_index_k_compress_store` CUDA**：每 block 处理 4 个 group，warp 负责一个 group；fp32 累加均值后先舍入回状态 dtype，再做 GemmaRMSNorm、M-RoPE（位置取组首槽位的 3 轴位置）并写入压缩缓冲。
- **MQA 打分**：`qsa_mqa.cu` 用运行时 dtype code（f32/f16/bf16/fp8）统一加载，warp 负责 `(row, key)`，对每个 head 求点积、relu 后累加，再乘 scale；范围外直接写 `-inf`。`qsa_mqa_logits_decode` 通过 `page_table` 解析页内偏移；fp8 输入在软件中反量化为 fp32 计算（sm_86 无 FP8 Tensor Core）。
- **`qsa_topk`**：每行一个 block，动态 shared 存位图（选中标记）与候选分数，多轮 block 归约选出最大值（并列取小索引），位图避免重复选择；shared 字数向上对齐偶数保证 int64 对齐；输出按分数降序、补 `-1`。
- **`expand_qsa_block_indices`**：每行由 thread 0 顺序完成展开、过滤、紧凑、追加尾块与 padding，语义与 sglang Python 参考一致。
- **稀疏 attention prefill**：grid `(Tq, Hk)`，4 warps × 4 query heads 覆盖 GQA group（`kMaxHeadIters = 8`，支持 `D <= 256`）；每行对 `cu_seqlens` 二分查找所属序列（无 host 同步），有效条目 `min(topk, qi + 1)` 因果截断，越界/`-1` 跳过，online softmax fp32 累加。
- **稀疏 attention decode**：split-K（`block_n = 64`），按目标 ~512 programs 自动选择 split 数，partial 输出 fp32 `out` + `lse`，再由 combine kernel 合并；`rows = B * W` + 重复 `row_req_indices` 即 MTP verify；无有效条目返回 0；全程无 host 同步、兼容 CUDA Graph。
- **CPU 路径**：全部算子均提供逐元素/逐行参考实现，与 CUDA 共享相同的舍入与边界语义；索引越界仅在 CPU 路径校验。

## 测试

共 197 个用例：

- [tests/test_qsa_indexer.py](../../tests/test_qsa_indexer.py)（75）：`qsa_index_q_norm_rope_store`（f32/f16/bf16 × NeoX/GPT-J × 1-D/2-D 位置 × fp8/非 fp8 输出，含 padding head 置零与 raw K/position 写入校验）、`qsa_index_k_compress_store`（3 dtype × NeoX/GPT-J × fp8/非 fp8，未写槽位保持不变）、非法输入校验、CUDA Graph、非默认 stream。
- [tests/test_qsa_mqa.py](../../tests/test_qsa_mqa.py)（51）：`qsa_mqa_logits`（3 dtype + fp8 × 默认/显式 scale，`-inf` 掩码）、`qsa_mqa_logits_relative`、`qsa_mqa_logits_decode`（paged cache、context_lens 截断）、`qsa_topk`（并列取小索引、`-1` padding）、`expand_qsa_block_indices`（多组 ratio/token_topk/边界）、`gather_qsa_compressed_keys`、`pack_qsa_prefill_kv`（out_dtype）、非法输入、CUDA Graph、非默认 stream。
- [tests/test_sparse_gqa.py](../../tests/test_sparse_gqa.py)（71）：`sparse_gqa_prefill`（3 dtype × 3 组 head 配置 × 2-D/3-D 索引，含空序列与越界/`-1` 过滤，因果截断）、`sparse_gqa_decode`（3 dtype × 自动/1/2/3 split，含重复请求与空序列）、MTP verify（`rows = B * W`、重复 `row_req_indices`、逐行 `seq_lens`）、非法输入、CUDA Graph、非默认 stream。

## Benchmark

- [benchmark/qsa_indexer/benchmark.py](../../benchmark/qsa_indexer/benchmark.py)：`qsa_index_q_norm_rope_store`（nq=16, D=128, rot=64, M-RoPE, 3×T 位置），对比 unfused torch 基线（结果见 [benchmark_results.md](../../benchmark/qsa_indexer/benchmark_results.md)、[benchmark.png](../../benchmark/qsa_indexer/benchmark.png)）。tokens=1024 时 tinyops 0.027–0.037 ms（500–621 GB/s），相对 torch 基线加速 55–88x；小 tokens 下 kernel 启动开销占主导（0.010–0.012 ms），加速 162–203x。
- [benchmark/qsa_mqa/benchmark.py](../../benchmark/qsa_mqa/benchmark.py)：`qsa_mqa_logits`（heads=4, D=128, keys=8192, window=512），对比逐行 torch matmul/relu/sum 基线（[benchmark_results.md](../../benchmark/qsa_mqa/benchmark_results.md)、[benchmark.png](../../benchmark/qsa_mqa/benchmark.png)）。rows=16 时 0.037–0.044 ms，加速 83–92x；rows=1 时 0.010–0.013 ms，加速 19–28x。
- [benchmark/sparse_gqa/benchmark.py](../../benchmark/sparse_gqa/benchmark.py)：`sparse_gqa_decode`（Hq=16, Hkv=2, D=128, topk=64, 8 请求 × 512 token），对比 torch gather + repeat_interleave + einsum 基线（[benchmark_results.md](../../benchmark/sparse_gqa/benchmark_results.md)、[benchmark.png](../../benchmark/sparse_gqa/benchmark.png)）。rows=128（宽 MTP verify）时 0.11–0.15 ms，加速 7.2–9.3x；rows=8 时 0.11–0.12 ms，加速 3.7–4.6x。

复现：

```bash
python benchmark/qsa_indexer/benchmark.py
python benchmark/qsa_mqa/benchmark.py
python benchmark/sparse_gqa/benchmark.py
```

## 示例

```python
import torch
import tinyops

T, nq, D, rot = 128, 16, 128, 64
qk = torch.randn(T, (nq + 1) * D, device="cuda", dtype=torch.bfloat16)
positions = torch.randint(0, 4096, (3, T), device="cuda")
cs = torch.randn(4096, rot, device="cuda")          # [cos(rot/2) | sin(rot/2)]
axis_map = torch.arange(rot // 2, device="cuda", dtype=torch.int32) % 3
weight = torch.randn(D, device="cuda", dtype=torch.bfloat16)
cache_loc = torch.arange(T, device="cuda")
key_state = torch.empty(T, D, device="cuda", dtype=torch.bfloat16)
rope_pos = torch.empty(T, 3, device="cuda", dtype=torch.int64)

q_idx = tinyops.qsa_index_q_norm_rope_store(
    qk, positions, cs, axis_map, weight, cache_loc, key_state, rope_pos,
    nq, rot, out_dtype=torch.float8_e4m3fn,
)

# MQA logits -> block top-k -> token indices
k_idx = key_state.view(T, 1, D)
row_starts = torch.tensor([0], device="cuda", dtype=torch.int32)
row_ends = torch.tensor([T], device="cuda", dtype=torch.int32)
logits = tinyops.qsa_mqa_logits(q_idx[:1, :4], k_idx, row_starts, row_ends)
topk_blocks = tinyops.qsa_topk(logits, row_starts, row_ends, 8)
```
