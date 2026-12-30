# attention_decode 算子

## 算子定义

Paged KV cache 的 GQA decode attention（FlashDecoding 风格 split-K）：

```
out[b, hq] = softmax(sm_scale * q[b, hq] @ K^T) @ V
```

- 序列 `b` 的有效 KV 长度由 `seq_lens[b]` 给出（包含当前 decode token）；token `j` 位于物理块 `block_table[b, j // block_size]` 的槽位 `j % block_size`。
- 可选 `k_new` / `v_new`（`(B, Hk, D)`，须成对给出）：此时 cache 只保存 token `[0, seq_len - 1)`，最后一个 token `seq_len - 1` 直接从 `k_new` / `v_new` 读取（要求 `seq_len >= 1`）；用于把当前 token 的 KV 写入延迟到步末（见 [paged_kv_write](../paged_kv_write/README.md)）。
- GQA：`Hq % Hk == 0`，`kv_head = hq // (Hq / Hk)`。
- 支持 dtype：`float32` / `float16` / `bfloat16`（fp32 累加）
- 支持设备：CPU、CUDA；`head_dim ∈ {32, 64, 128, 256}`
- 输入：`q (B, Hq, D)`、`k_cache/v_cache (num_blocks, Hk, block_size, D)`、`block_table (B, max_blocks)` int32/int64、`seq_lens (B,)` int32/int64，全部 contiguous 且同设备
- 输出：新分配 `(B, Hq, D)`，dtype / device 同 `q`
- `seq_len == 0` 的序列输出全 0
- 可选 `sink`（contiguous fp32 `(Hq,)`）：注意力 sink logit（自然对数尺度），作为无 value 的虚拟 key 参与 softmax 分母：

  ```
  out[b, hq] = sum_j exp(s_j) v_j / (sum_j exp(s_j) + exp(sink[hq]))
  ```

  在行内所有 key 合并完成后统一应用一次（split-K 在 reduce kernel 中应用），`sink = -inf` 等价于不传；`seq_len == 0` 时输出仍为 0

## 接口

- C++/CUDA 实现：[csrc/ops/attention_decode.cu](../../csrc/ops/attention_decode.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.attention_decode(Tensor q, Tensor k_cache, Tensor v_cache, Tensor block_table, Tensor seq_lens, float sm_scale, Tensor? k_new=None, Tensor? v_new=None, Tensor? sink=None) -> Tensor`
- Python 封装：[tinyops/ops/attention_decode.py](../../tinyops/ops/attention_decode.py)，对外暴露 `tinyops.attention_decode(q, k_cache, v_cache, block_table, seq_lens, *, sm_scale=None, k_new=None, v_new=None, sink=None)`（默认 `sm_scale = 1 / sqrt(D)`）

## 设计思路

### CUDA kernel（`AttentionDecodeKernel<T, kD, kWarps>`）

- **grid**：`(num_splits, Hq, B)`，每个 CTA 4 warps（128 线程）处理一个 `(split, q head, batch)`。
- **warp-per-stream**：每个 warp 独立流式处理 split 内的一部分 token（`j = start + warp; j += 4`），在线 softmax（`m` / `l` / `o` 均在寄存器）；每个 lane 负责 `D/32` 个维度（`d = i*32 + lane`，warp 内 32 lane 连续访问，天然合并）。
- **QK 点积**：`q` 预乘 `sm_scale` 放入 fp32 寄存器；每 token 读取 `k_row`（lane 连续访问），warp 内 5 次 `__shfl_xor` 归约得到 score。
- **block 查表**：按 logical block 缓存 `block_table` 查询结果，连续 token 不重复读取表项。
- **当前 token 直读**（`has_new`）：`j == seq_len - 1` 时 `k_row` / `v_row` 指向 `k_new` / `v_new` 的 `(b, hkv)` 行，跳过 block 查表；其余 token 仍从 cache 读取。
- **warp 合并**：各 warp 的 `(m, l, o)` 写入共享内存（`sM` / `sL` / `sO[kWarps*kD]`，≤ 4 KB），warp 0 用数值稳定的 `exp(m_w - M)` 合并并归一化；`num_splits == 1` 时直接写回输出，否则写 fp32 partial。
- **split-K**：host 按静态容量 `max_blocks * block_size` 与 `B*Hq` 选择 `num_splits`（目标 ~`4 × SM` 个 CTA，上限 32，每 split 至少 ~128 token）；每个 CTA 的 token 范围由**设备端** `seq_lens` 计算（`chunk = ceil(seq_len / num_splits)`），因此 `seq_lens` / `block_table` 变化时同一 CUDA Graph 可直接 replay。
- **reduce kernel**：`num_splits > 1` 时，`AttentionDecodeReduceKernel<T, kD>` 每 `(b, hq)` 一个 block 合并 partial（fp32，`M = max(m_s)`，`L = sum(l_s * exp(m_s - M))`），输出时一次性舍入回输入 dtype。
- **attention sink**：`sink` 非空时，在单 split 的 warp 0 归并后（或 reduce kernel 合并全部 partial 后）执行一次 sink 合并：`M2 = max(M, sink[hq])`、`key_scale = exp(M - M2)`、`sink_w = exp(sink - M2)`、`L_final = L * key_scale + sink_w`，输出 `acc * key_scale / L_final`（`M` 与 `sink` 均为 `-inf` 或 `L_final == 0` 时输出 0，无 NaN）；partial 缓冲不携带 sink，多 split 路径无需额外写回。
- **内存**：split-K partial 张量（`partial_o (S,B,Hq,D)`、`partial_m/l (S,B,Hq)` fp32）在 op 内部分配，PyTorch caching allocator 在 CUDA Graph capture 下可复用。
- **CUDA 调度**：`CUDAGuard` + 当前 stream，无 host 同步；`block_table` / `seq_lens` 的取值合法性由调用方保证（不逐元素检查以保持 CUDA Graph 兼容），CPU 路径会检查 `seq_len` 范围。

### CPU 实现

逐 `(b, hq)` 按 `seq_lens[b]` 经 `block_table` 取 K/V，fp32 计算完整 softmax 与加权和。

## 测试

[tests/test_attention_decode.py](../../tests/test_attention_decode.py) 覆盖（共 213 个用例）：

- `2 device × 3 dtype × 4 head_dim (32/64/128/256) × 3 配置`：
  - GQA（`Hq=8, Hk=2`，含 `seq_len=0`）、MHA + 非 2 的幂 `block_size=7`、split-K（`seq_len=500`，容量 512 触发 4 splits）
- `k_new` / `v_new` 路径：`2 device × 3 dtype × 2 head_dim × 3 配置`（含 `seq_len=1` 只有新 token、split-K），以及与“先把新 token 写入 cache 再读 cache”结果一致的交叉验证
- `block_table` / `seq_lens` 的 int32/int64 组合、`sm_scale` 覆盖、全空序列、乱序物理块映射
- CPU `seq_len` 越界 / `seq_len=0` 配 `k_new` 报错、输入校验（维度、head_dim、GQA、dtype、设备、形状、contiguous、sm_scale、`k_new/v_new` 成对与形状）
- `torch.ops.tinyops.attention_decode`、CUDA Graph（capture 后修改 `seq_lens` / `block_table` / cache / `q` 多次 replay，含 `k_new/v_new` 与 `sink` 版本）、非默认 stream
- attention sink：`2 device × 3 dtype × 2 head_dim × 3 配置`（含 split-K 多 partial 路径与 `seq_len=0`）；`-inf` sink 等价无 sink、超大正 sink 输出趋零且无 NaN、逐 head 混合值；与 `k_new/v_new` 组合；`sink` 形状 / dtype / contiguous / 设备校验；`sink` CUDA Graph capture/replay；`tests/test_stream_arg.py` 新增 `attention_decode_sink` 显式 `stream=` 用例

## Benchmark

脚本：[benchmark/benchmark.py](../../benchmark/attention_decode/benchmark.py)，结果：[benchmark_results.md](../../benchmark/attention_decode/benchmark_results.md)、[benchmark.png](../../benchmark/attention_decode/benchmark.png)、[benchmark_tflops.png](../../benchmark/attention_decode/benchmark_tflops.png)。

配置：`B=1, Hq=8, Hk=2, D=128, block_size=16`，RTX 3080 Ti，对比 torch（paged gather 到连续 KV + `scaled_dot_product_attention`，含 gather 开销）。kernel 点积 / softmax / PV 在 fp32 SIMT 下计算（无 Tensor Core），计算屋顶按 FP32 FMA 峰值 34.71 TFLOPS 计：

| seq_len | f32 ours / torch | f16 ours / torch | bf16 ours / torch |
|---:|---|---|---|
| 512 | 0.0215 ms (21.6x) / 0.464 ms | 0.0196 ms (16.7x) / 0.328 ms | 0.0242 ms (13.6x) / 0.330 ms |
| 2048 | 0.0275 ms (33.0x) / 0.906 ms | 0.0295 ms (12.2x) / 0.361 ms | 0.0254 ms (16.9x) / 0.429 ms |
| 8192 | 0.0451 ms (59.4x) / 2.681 ms | 0.0431 ms (12.8x) / 0.554 ms | 0.0554 ms (13.0x) / 0.723 ms |

- 基于 `seq_len=8192`（f32）的 `2*Hq*S*D` 计，达到 ~372 GB/s（f16 ~195 GB/s、bf16 ~151 GB/s）。
- 每个 lane 连续负责 `kD/32` 个元素，使用 128-bit（f32 `float4` / f16 `uint2`/`uint4`）向量化 K/V 读取与输出写回；CTA 内 warp 数由 4 提升到 8 以提高 occupancy。优化后 `seq_len=8192` 时 f32 从 0.0673 ms 降到 0.0451 ms（+49%），f16 从 0.0656 ms 降到 0.0431 ms（+52%）。
- 算力仅 0.09–0.78 TFLOPS（远低于 FP32 屋顶），瓶颈在访存与固定开销而非算力；小 `seq_len`（≤ 2048）主要受 kernel launch + split-K reduce 固定开销支配（~0.02–0.03 ms）。
- **后续优化方向**：CTA 内按 KV head 共享 KV 加载（GQA 组内一次加载多 query head）、warp 数量与 split 数按 `seq_len` 动态调优、`__expf` → `exp2f` 预缩放。
