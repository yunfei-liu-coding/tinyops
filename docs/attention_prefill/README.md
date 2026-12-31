# attention_prefill

GQA scaled dot-product attention prefill（causal / non-causal），支持 padded 与 ragged 输入，FlashAttention 风格的 online-softmax tiled kernel，fp32 累加。

## 接口

```python
out = tinyops.attention_prefill(
    q, k, v,
    is_causal=True,
    sm_scale=None,          # 默认 1 / sqrt(D)
    cu_seqlens_q=None,      # ragged 3-D 输入必填，int32 / int64 (B + 1,)
    cu_seqlens_k=None,      # 可选，默认与 cu_seqlens_q 相同
    sink=None,              # 可选 attention sink logits，fp32 (Hq,)
    k_cache=None,           # 可选 paged KV 前缀缓存 (num_blocks, Hk, block_size, D)
    v_cache=None,
    block_tables=None,      # (B, max_blocks) int32/int64，每序列物理 block 表
    prefix_lens=None,       # (B,) int32/int64，每序列缓存前缀 token 数
    kv_splits=0,            # >1 开启 split-K：KV tiles 按 CTA 切分后归约（paged ragged 专用）
)
```

- **padded**：`q (B, Hq, Sq, D)`，`k/v (B, Hk, Sk, D)`，输出同 `q`。
- **ragged**：`q (Tq, Hq, D)`，`k/v (Tk, Hk, D)`，配 `cu_seqlens_q`（及可选 `cu_seqlens_k`）。
- **paged 前缀 KV**（ragged 专用，`cu_seqlens_k` 必须为 `None`）：`k/v` 只放本次新增的 suffix 行，且与 query 行一一对齐（`Tq` 行）；序列 `b` 的 key `j < prefix_lens[b]` 直接从 `k_cache/v_cache` 按 `block_tables[b, j // block_size]` + 偏移 `j % block_size` 读取（kernel 内零拷贝），`j >= prefix_lens[b]` 读取 suffix 行 `j - prefix_lens[b]`；causal 掩码仍按右下角对齐（前缀全可见）。
- **split-K**（`kv_splits > 1`，仅 paged ragged 且 `D != 72`）：KV tiles 均匀切分到 `gridDim.z` 个 CTA（通用 SIMT kernel，支持三 dtype），各自写出未归一化的 online-softmax 部分结果 `(m, l, o)`（单块 fp32 workspace），再由 `AttentionPrefillSplitKReduce` 合并并应用 `sink`；用于短 suffix 查询 + 长缓存前缀时把 CTA 数从 suffix tile 数提升到 `kv_splits × suffix tile 数`，空 split 输出中性部分结果。split 路径固定 32-key tile，query tile 在总 suffix 行数 ≤ 8 时取 8 行（否则 16 行）以减少 padding 行的 SIMT 计算量。
- **GQA**：`Hq % Hk == 0`，`kv_head = q_head // (Hq // Hk)`。
- **dtype / 设备**：float32 / float16 / bfloat16，CPU / CUDA，需 contiguous。
- **head_dim**：32 / 64 / 72 / 128 / 256（`D = 72` 对应 Qwen3-VL 视觉塔 `hidden 1152 / 16 heads`；Tensor Core 路径将 `D` 零填充到 `kDPad = ceil(D/16)*16 = 80`，fp32 SIMT 路径按 `kDPerLane = ceil(D/32) = 3` 做边界保护）。
- **causal**：key 位置 `j` 对 query 位置 `i` 可见当且仅当 `j <= i + (k_len - q_len)`（长度不等时按右下角对齐，与 FlashAttention varlen 一致）。
- **attention sink**：可选 `sink`（contiguous fp32 `(Hq,)`，自然对数尺度）作为无 value 的虚拟 key 加入 softmax 分母：`out = sum_j exp(s_j) v_j / (sum_j exp(s_j) + exp(sink[hq]))`；在 epilogue 归一化阶段应用一次（fp32 SIMT 路径用 `__expf`，Tensor Core 路径的 `m/l` 为 base-2 logit，将 `sink * log2(e)` 后合并）；`sink = -inf` 等价于不传。

## CUDA 实现（[attention_prefill.cu](file:///d:/work2027/tinyops/csrc/ops/attention_prefill.cu)）

### fp16 / bf16：Tensor Core 路径（`AttentionPrefillTcKernel`）

- `mma.sync.aligned.m16n8k16.row.col.f32.f16/bf16.f16/bf16.f32`（sm_80+），每个 warp 负责 16 个 query 行，固定 4-warp CTA（128 线程，CTA 共 64 个 query 行）；`kBK = 64`（`D = 256` 时为 32）。
- **GQA KV 共享**：同一 KV head 对应的多个 query head 被打包进同一个 CTA（`heads_per_cta = 2^min(v2(group), log2(kWarps))`，如 `Hq=8, Hk=2` 时 4 个 query head × 16 行），K/V tile 只加载一次并被所有 head 复用。
- **Q 常驻寄存器**：`D ≤ 128` 时 Q 的 A fragment 直接从全局内存按 `uint32` 读入寄存器（`qa[kKChunks][4]`），不再占用共享内存；`D = 256` 时保留 `sQ` staging。`D ≤ 128` 的共享内存仅 `2 * kBK * kPad * sizeof(T)`（`D = 128, kBK = 64` 时 34.8 KB），每个 SM 可驻留 2 个 CTA 以隐藏 softmax / mma 阶段延迟。
- 共享内存：`sK [BK][Dpad+8]`、`sV [BK][Dpad+8]`（均行主序，`kPad = Dpad + 8` 使行步长 16B 对齐并消除 bank 冲突；`Dpad = ceil(D/16)*16`，`D = 72` 时补 8 列零使 k-chunk 为 16 的倍数）；`D = 256` 额外有 `sQ`。
- **`ldmatrix` fragment 加载**：K 用 `ldmatrix.sync.aligned.m8n8.x4.shared.b16` 一次加载两个 n-tile，V 用 `ldmatrix...x4.trans` / `x2.trans`（作为 PV 的 B 操作数，无需预转置 V；`D = 72` 时 `kDTiles = 9` 为奇数，最后一个 d-tile 用 `x2.trans` 收尾）。
- FA2 寄存器流：QK 的 A fragment 常驻寄存器并复用于所有 n-tile；S 的 m16n8k16 accumulator 布局天然匹配 PV 的 A fragment（行 `group_id` / `group_id+8`，列 `2*tid_in_group`），**P 不落共享内存**，寄存器内 fp32→16-bit 打包后直接送入 PV mma；O accumulator 的按行 rescale（乘 `alpha`）与归一化写回同样直接操作寄存器。
- online softmax：每个 lane 持有 2 行 × `BK/4` 列的 score，行 max/sum 仅在 4 个同组 lane 内用 2 次 `shfl_xor` 归约；使用 base-2 指数（`sm_scale` 预乘 `log2(e)`，`ex2.approx.f32`）与无分支 rescale（`msafe = m_new > -inf ? m_new : 0`）；完整 tile（无 causal mask、无越界行）走免 mask 快速路径。
- **调度**：padded 路径按反序（`gridDim.x - 1 - blockIdx.x`）发射 tile，使 causal 下最重的 tile 优先调度，减少尾部延迟（fp32 SIMT 路径同样使用反序调度）。
- `D = 256` 时 O accumulator 为 32 个 m16n8k16 tile（每线程 128 个 fp32 寄存器）。

### fp32：SIMT 路径（`AttentionPrefillKernel`）

- `kBQ = 32`（`D = 256` 时为 16），`kBK = 64`（`D = 256` 时为 32）；每个 warp 负责 8 行，每个 lane 负责 2 个 key 列，score 为完整点积（无跨 lane 规约）；行内 max/sum 用 `shfl_xor` 归约；`P @ V` 按 `(rows × d-chunk)` 寄存器累加。
- 每 lane 持有 `kDPerLane = ceil(D / 32)` 个输出维度：`D ∈ {32,64,128,256}` 分别走 `1/2/4/8` 的向量化分支；`D = 72`（`kDPerLane = 3`，`72 = 24 × 3`）走带 `d < D` 边界保护的标量读写分支。

### 公共部分

- ragged 输入通过 `cu_seqlens` 在设备端定位 `(batch, tile)`，无需 host 同步；grid 上界为 `ceil(Tq / BQ) + B`，多余 CTA 直接退出。
- 大共享内存通过 `cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize)` 开启。

CPU 路径为逐 query 的 fp32 参考实现（padded / ragged 均支持）。

## 测试

```bash
python -m pytest tests/test_attention_prefill.py -q   # 669 passed
```

覆盖：padded / ragged × f32/f16/bf16 × `D ∈ {32,64,72,128,256}` × causal/non-causal、GQA、非对齐长度（1/17/33/96）、`cu_seqlens` int32/int64、q/k 长度不等（右下角 causal）、零长度序列、`sm_scale` 覆盖、Qwen3-VL 视觉塔 `D=72` 每帧 block-diagonal non-causal attention（16 heads、多帧 `cu_seqlens`）、`torch.ops.tinyops.attention_prefill`、输入校验、CUDA Graph、非默认 stream；attention sink：padded（`D ∈ {64,128}` × causal/non-causal）与 ragged（含零长度序列）参考对比、`-inf` sink 等价无 sink / 超大正 sink 输出趋零且无 NaN / 逐 head 混合值、`sink` 形状/dtype/contiguous/设备校验、`sink` CUDA Graph capture/replay、`tests/test_stream_arg.py` 新增 `attention_prefill_sink` 显式 `stream=` 用例；paged 前缀 KV：零前缀/整块/非整块前缀混合、`D ∈ {32,64,128,256}` × 三 dtype × `block_tables/prefix_lens` int32/int64，与 gather+cat 参考实现对比及参数校验；split-K：`kv_splits ∈ {2,4,8}` × `D ∈ {32,64,128,256}` × 三 dtype × 设备，与 gather 参考实现对比（含 sink、零前缀与空 split；多 query tile 及总行数 ≤ 8 的小 suffix 路径）及 `kv_splits` 参数校验。

## 性能

脚本：[benchmark_prefill.py](file:///d:/work2027/tinyops/benchmark/attention_prefill/benchmark_prefill.py)，结果：[prefill_results.md](file:///d:/work2027/tinyops/benchmark/attention_prefill/prefill_results.md)、[prefill.png](file:///d:/work2027/tinyops/benchmark/attention_prefill/prefill.png)。

配置：`B = 1, Hq = 8, Hk = 2, D = 128, is_causal = True`，RTX 3080 Ti，对比 `torch.nn.functional.scaled_dot_product_attention(enable_gqa=True)`。计算屋顶（名义时钟 1695 MHz）：fp32 为 FP32 SIMT FMA 峰值 34.71 TFLOPS；f16/bf16 为 Tensor Core（FP32 累加）峰值 69.42 TFLOPS。

| S | f32 ours / torch | f16 ours / torch | bf16 ours / torch |
|---:|---|---|---|
| 512 | 0.126 ms (1.19x) / 0.150 ms | 0.033 ms (1.07x) / 0.036 ms | 0.034 ms (1.07x) / 0.036 ms |
| 1024 | 0.364 ms (1.17x) / 0.426 ms | 0.081 ms (1.00x) / 0.081 ms | 0.080 ms (1.00x) / 0.081 ms |
| 2048 | 1.173 ms (1.09x) / 1.277 ms | 0.187 ms (1.00x) / 0.187 ms | 0.187 ms (1.00x) / 0.187 ms |
| 4096 | 3.787 ms (0.98x) / 3.712 ms | 0.554 ms (1.09x) / 0.604 ms | 0.554 ms (1.10x) / 0.611 ms |

计算吞吐（`prefill_results.md` 含 `%peak` 列）：

| S | f32 TFLOPS (% roof) | f16 TFLOPS (% roof) | bf16 TFLOPS (% roof) |
|---:|---:|---:|---:|
| 512 | 4.27 (12.3%) | 16.13 (23.2%) | 16.04 (23.1%) |
| 1024 | 5.90 (17.0%) | 26.68 (38.4%) | 26.76 (38.5%) |
| 2048 | 7.33 (21.1%) | 46.03 (66.3%) | 45.95 (66.2%) |
| 4096 | 9.08 (26.1%) | 62.08 (89.4%) | 62.04 (89.4%) |

- **fp32**：与 torch 的 memory-efficient SDPA 持平或略优（4.3–9.1 TFLOPS，为 FP32 屋顶的 12–26%）。
- **fp16 / bf16**：Tensor Core 路径达到 16–62 TFLOPS，为 Tensor Core 屋顶（69.42 TFLOPS）的 23–89%（`S = 4096` 已接近屋顶，比 torch FlashAttention 快 ~1.1x；`S = 512` 受小网格并行度限制）；相比优化前（`S = 4096` 0.932 ms / 36.9 TFLOPS / 53% 屋顶）提升约 1.7x。
- **后续优化方向**：`D = 256` 启用 GQA KV 共享、小 S（低并行度）场景的 split-K / 更小 tile 调优、fp32 路径进一步优化。

## TODO（后续优化，暂缓）

- [ ] **fp16/bf16 Tensor Core 路径**
  - [x] `ldmatrix.x4` 替代标量 `uint32_t` 共享读取（K/V fragment 加载）
  - [x] `D = 128` 降低共享内存占用（Q 常驻寄存器，4-warp CTA，`D = 128` 时 34.8 KB → 2 CTA/SM）
  - [ ] `D = 256` 启用 8-warp + GQA KV 共享（当前仅 4-warp，需保留 `sQ` staging）
  - [x] base-2 softmax（`sm_scale` 预乘 `log2(e)` + `ex2.approx.f32`）、完整 tile 免 mask 快速路径、无分支 rescale
  - [x] padded 路径反序 tile 调度（最重 tile 先发）
- [ ] **fp32 SIMT 路径**
  - [ ] 降低共享内存占用、提升 occupancy；向量化 P 写回与 V 读取
  - [ ] 小 S（低并行度）场景的 split-K / 更小 tile 调优
- [ ] **通用**
  - [ ] 视觉 varlen attention 的 block-diagonal 快速路径（跳过跨序列 tile）
  - [ ] `D = 256` 与 `S = 512` 等边界的 benchmark 回归检查
  - [x] 与 decode（paged KV cache）对应的 `attention_decode` 接口与 kernel（见 [docs/attention_decode](../attention_decode/README.md)）
