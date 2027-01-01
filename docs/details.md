# tinyops 详细说明

本文档收录 [README](../README.md) 中移出的详细内容：算子实现说明、完整使用示例、平台编译细节、测试用例分布与完整目录结构。

## 通用约定

- 所有算子均支持 CPU / CUDA 双实现、CUDA Graph capture/replay；所有 Python 封装均接受关键字参数 `stream=`（`torch.cuda.Stream | None`，默认 `None` 使用当前流），内部通过切换当前 stream 让 C++ kernel 在指定流上入队，不改变调用方的当前 stream。
- 除量化算子（输出 int8 / int32 / float32 等）外，浮点算子支持 float32 / float16 / bfloat16。
- 共享 kernel 辅助头文件：`csrc/include/tinyops/activation.h`（`SiluFloat` / `GeluFloat` / `GeluTanhFloat` 与门控激活枚举）、`csrc/include/tinyops/row_norm.h`（128-bit `RowVecTraits` 与 block 归约 `BlockReduceSum`）、`csrc/include/tinyops/convert.h`（float / fp16 / bf16 转换与 ATen scalar → CUDA 类型映射）、`csrc/include/tinyops/awq.h`（AWQ nibble 辅助、`MmaF16` / `MmaInt8` / `LdMatrixX4` / `LdMatrixX2` 与 epilogue 辅助）。

## 算子实现说明

- `silu` / `gelu` / `gelu_tanh`：elementwise 算子，fp32 用 `float4`、fp16/bf16 用 `uint4`（8 元素）128-bit 向量化，尾部元素在 kernel 内标量处理；`gelu_tanh` 对应 `F.gelu(..., approximate="tanh")`。
- `gated_activation` / `gelu_and_mul` / `gelu_tanh_and_mul`：输入最后一维为 `2N`，按 `[gate, up]` 拆分；`act(gate)` 先舍入回输入 dtype 再与 `up` 相乘；一个 block 处理一行，block 大小随 `N` 自适应（32/64/128/256）；后两者是固定 `gelu` / `gelu_tanh` 的便捷别名，复用同一实现与 kernel。
- `silu_and_mul`：分离输入版 SwiGLU（Qwen3 / Qwen3.5 的 `gate_proj` / `up_proj` 输出），`gate` / `up` 需同 shape、同 dtype、同设备；elementwise 128-bit 向量化，舍入边界与 `gated_activation` 一致。
- `sigmoid_gate_mul`：Sigmoid 输出门控（Qwen3.5 full attention），`y = x * sigmoid(gate)`，`x` / `gate` 需同 shape、同 dtype、同设备；elementwise 128-bit 向量化，fp32 计算后一次性舍入回输入 dtype。
- `gated_residual`：门控残差 `y = residual + out * gate`（等价 `torch.addcmul`，pi0.5 / Qwen3.5 残差门控），支持广播（如 `gate=(B, 1, H)` 对 `(B, S, H)`）；同 shape 走 128-bit 向量化直接路径，`gate` 仅前导维广播时走向量化行广播快速路径，其余广播走向量化的通用 strided 路径（均不物化广播输入）。
- `rmsnorm` / `gemma_rmsnorm` / `layernorm`：对最后一维归一化，`x` 为 contiguous 张量 `(..., hidden)`，`weight`（`layernorm` 还有 `bias`）为 contiguous 1-D 张量 `(hidden,)`，与 `x` 同 dtype、同设备；归约与仿射在 fp32 下进行；一个 block 处理一行，block 大小随 `hidden` 自适应；`gemma_rmsnorm` 的缩放为 `(1 + weight)`；`layernorm` 采用 mean → var → affine 三趟算法。
- `grouped_gemma_rmsnorm`：分组 Gemma RMSNorm（Qwen4 mHC / PLE），最后一维 `H` 按 `group_size` 切成 `H / group_size` 个连续分组，每个 (token, group) 块独立计算方差 `rsqrt(mean(x^2) + eps)` 再乘 `(1 + weight)`（`weight` 仍为 `(H,)`，各分组取对应切片）；`group_size == H` 时退化为 `gemma_rmsnorm`。CUDA 一个 block 处理一个 `(token, group)` chunk（`rows * num_groups` 个，grid-stride 封顶 65535），两趟算法复用 `RowVecTraits` / `BlockReduceSum`，block 大小 `{32, 64, 128, 256}` 自适应，`group_size` 非向量宽度时走标量路径。
- `hc_mix`：mHC 低秩 mix（Qwen4），`x (..., hc * hs)` + `w_down (lowrank, hc * hs)` + `w_up (hc * hs, lowrank)` → `(..., hs)`；`a = (x @ w_down^T) / hc` → `t = cast(silu(a))`（舍入到 x.dtype）→ `g = sigmoid(t @ w_up^T)` → `mean_hc(g * x.reshape(..., hc, hs))`（fp32，单次舍入）。CUDA fp16/bf16 手写 Tensor Core kernel（`MmaF16` / `LdMatrixX4` / `LdMatrixX2`，128 线程、`BN = 64, BK = 32`，stage 1 `BM = 16`（`M <= 16`）/ `64`（`M > 16`）），对齐时 `uint4` 向量化加载 + 双缓冲寄存器预取，否则带边界检查慢路径；stage 1 网格不足时按 K 维 split-K（最多 64 路、目标约 160 个 block，fp32 partial + `HcMixDownReduceKernel`）；stage 2 外层按 `hc` 组循环并在 fp32 累加 `sigmoid(acc) * x`，`blockIdx.x` 为 m-tile 提升权重 L2 复用，`M <= 64` 且 `hc > 1` 时拆分 `hc` 组到 `grid.z` 后归约（`M <= 16` 用 `BM = 16, BN = 32`，`17 <= M <= 64` 用 `BM = 64, BN = 32` 即 80 × hc CTA）；fp32 在 `M == 1` 对齐时走双阶段 `float4` GEMV fast path，`M > 16` 且 `K % 4 == 0` / `L % 4 == 0`、16B 对齐时两个 GEMM 走 cp.async 4 级流水 + `float4` shared 读取的 fast kernel（`BK = 32`、行步长 36 float、`BM = 32/64`，stage 1 `4 x kTN` 寄存器分块并支持 split-K，stage 2 在 block 内按 `hc` 组累加 `comb`（`BM=32` 用 `BN=64`/4 stages/`4 x 4` 分块，`BM=64` 用宽 `BN=128`/3 stages/`4 x 8` 分块）），否则回退 256 线程 `BK = 16` 标量 `BM x 64` SIMT tile（支持 stage 1 split-K 与 `M <= 16` stage 2 split-hc 归约）；CPU 为朴素参考实现。
- `hc_combine`：mHC 门控残差写回（Qwen4），`g = 2 * sigmoid(normed_residual @ inject_weight^T / hc)`，`out = residual + g * block_output`（fp32 累加，单次舍入到输入 dtype），`block_output (..., hs)`、`residual` / `normed_residual (..., hc * hs)`、`inject_weight (hc, hc * hs)`。CUDA 分两条路径：小 batch（`rows * hs * sizeof(T) < 640 KiB` 或 `hc > 8`）一个 block 处理一个 `(row, branch)`（`grid(rows, hc)`，保证小 batch 并行度），大 batch 一个 block 处理整行（`HcCombineRowKernel<scalar_t, kThreads, kFusedNorm, kMaxHc>`，`kMaxHc = 4 / 8`）：单次读 `normed_residual` 同时算 `hc` 路门控点积（`inject_weight` 命中 L2），按 `c` 展开写回全部流（`block_output` 只读一次），把 HBM 流量降到名义值（`rows = 4096` fp32 带宽 409 → 810 GB/s）；`hs` 为向量宽度倍数且 16B 对齐时走 128-bit 向量化路径（`RowVecTraits`），否则标量路径；CPU 用 `double` 累加点积。
- `hc_combine_norm`：`hc_combine` 与 per-branch `grouped_gemma_rmsnorm(group_size=hs)` 的单 kernel 融合（对应 sglang `hc_combine_norm` / decode `hc_combine_apply_norm`），返回 `(combined, normalized)`；RMSNorm 读取舍入到输入 dtype 后的 `combined`；大 batch 行 kernel 按流顺序完成 combine（平方和归约）与归一化，`2 * hs * sizeof(T) <= 44 KiB` 时把 `block_output` 行与当前流舍入后的 combined 行缓存到动态 shared memory，否则回退读 global；小 batch 路径的 combined 行缓存条件为 `hs * sizeof(T) <= 44 KiB`；其余同 `hc_combine`。
- `fused_hc_head`：mHC 末层头融合（DeepSeek V4 / Ernie 5.5），`x (..., hc, hs)` + fp32 `hc_fn (hc, hc * hs)` + `hc_scale (1,)` + `hc_base (hc,)` → `(..., hs)`；`rsqrt = rsqrt(mean(x^2) + norm_eps)`（`eps_outside_sqrt` 时为 `1 / (sqrt(mean_sq) + norm_eps)`），`pre = sigmoid((x @ hc_fn^T) * rsqrt * hc_scale + hc_base) + hc_eps`，`y = sum_c pre[c] * x[c]`（全 fp32，单次舍入）。CUDA 一个 block 处理一行：Pass 1a 归约平方和，Pass 1b 逐流 `BlockReduceSum` 点积（`float4` 读 fp32 `hc_fn`），Pass 2 加权求和；`hs` 为向量宽度倍数且 16B 对齐时走向量化路径；CPU 用 `double` 累加平方和与点积。
- `fused_add_rmsnorm` / `fused_qk_norm_rope`：层内归一化融合。`fused_add_rmsnorm` 对齐 sglang：`s = float(x) + float(residual)`，`residual_out = cast_T(s)`，`normed = cast_T(s * rsqrt(mean(s^2) + eps) * weight)`（RMSNorm 使用未舍入 fp32 `s`，无 `1+w`）；CUDA 一个 block（256 threads）处理一行，第一遍写 `residual_out` 并归约平方和，第二遍重新计算 `s` 写 `normed`。`fused_qk_norm_rope` 对齐 sglang：`q (T,Hq,D)` / `k (T,Hk,D)` 每 head RMSNorm（`x * rsqrt(mean(x^2)+eps) * weight`，结果先舍入回输入 dtype）后对前 `rotary_dim` 通道做 RoPE（NeoX rotate-half 或 GPT-J interleaved；`cos_sin_cache` 为 fp32 `(cap, rotary_dim)` 布局 `[cos(rot/2) | sin(rot/2)]`，`positions` 支持 int32/int64，尾部 `[R,D)` 直接写舍入后的 normed）；CUDA grid `(T, Hq+Hk)`，一个 block（256 threads）处理一个 head。另实现 flashinfer 语义的 `fused_rmsnorm_silu`（`cast_T(silu(x * rsqrt(mean(x^2)+eps) * weight))`）、`rmsnorm_sigmoid_gate`（`cast_T(x * rsqrt(mean(x^2)+eps) * sigmoid(gate))`）和 `gated_residual_rmsnorm`（`v = branch * (weight + gain_center)` 可选 weight，`out = alpha * residual + beta * (v * rsqrt(mean(v^2)+eps))`，输出 dtype 同 residual，支持 branch/residual 混合精度与 fp32 alpha/beta）；CUDA 两趟归约，前两者对齐时走 128-bit 向量路径，后者按 `(branch dtype, residual dtype)` 嵌套分派。
- 采样 / logits 管线：`softmax` / `log_softmax`（行归约，输出 fp32）、`argmax`（int32，并列取小索引）、`top_k`（fp32 values + int32 indices，降序、并列取小索引）、`top_k_renorm_probs` / `top_p_renorm_probs` / `min_p_renorm_prob`（负值按 0 处理，筛选后重归一化，输出同 dtype；`topk >= V` / `topp <= 0 或 >= 1` / `min_p <= 0` 返回拷贝）、`sampling_from_probs`（显式 fp32 `uniform_samples` 的逆 CDF 采样，`acc > u * total`，回退最后正值索引）、`sampling_from_logits`（temperature softmax + 逆 CDF，`temperature <= 0` 走 argmax）、`row_logsumexp`（返回 fp32 `(max, logsumexp - max)`，shape `x.shape[:-1]`，全 NaN 输出 NaN、全 `-inf` 输出 `(-inf, 0)`）、`chain_speculative_sampling`（显式 `uniform_samples` 的链式投机采样：`(B,S,V)` draft / `(B,S)` ids / `(B,S+1,V)` target → `(output_token_ids, accepted_token_num, emitted_draft_token_num)`，残差 `relu(target-draft)` 逆 CDF 采样，尾部 `-1`）。CUDA：通用 `RowScan` / `RowTransform` 辅助（16B 对齐走 128-bit 向量化 + 4 路展开预取，非对齐/尾部回退标量）；softmax/log_softmax 在 `V >= 16384` 时走 split-V 两阶段（partial block `(max,sum_exp)` + finalize 合并归一化，chunk=2048/4096），小词表仍单 block；`top_k` 用保序 uint32 位键的 4 轮 8-bit radix-select（warp `match_any` + `popc` 聚合后单次 shared atomic）找第 k 大阈值，再收集严格大于项与并列项（并列超过 k 时 per-tile warp ballot 按索引升序取前若干）并做 shared bitonic sort，`k==1` 走专用 argmax kernel、`k>1024` 回退位图迭代；`rows <= 32` 时走 multi-block split-V radix（每行切 `S = clamp(128/rows, 2, 16)` 个 block 写全局 partial histogram，merge kernel 更新设备端状态，gather kernel 收集排序，全程无 host 同步）；`top_k_renorm` 复用 radix 选择并以位图标记后归一化；`top_p_renorm` 用 per-thread 5-bit radix 直方图（256 线程 × 33 槽 padding 共享内存，6 轮 5-bit + 1 轮 2-bit）按非负 float 位序找满足 `sum_{p>=t} p >= topp*sum` 的最大阈值 `t`，并从直方图直接得到 `sum_{p>t}`，并列项经 warp 前缀计数向量化补齐或（全部/无需并列时）单次向量化读写输出，非对齐行回退标量 kernel；`min_p_renorm` 向量化三遍（max、筛选求和、归一化）；采样 kernel 向量化扫描求 total / max，再用 tile 级 warp 前缀和（BlockFindCrossing）按索引顺序定位交叉元素、BlockLastPositive 回退最后正值索引；V >= 16384 走 split-V 两阶段（probs partial 仅求和、logits partial 以 inv_t 缩放 (max, sum_exp) 并缓存寄存器单次读取），finalize 合并 partial 定位目标 chunk 后仅扫描该 chunk；temperature <= 0 走向量化 argmax；`row_logsumexp` 向量化两遍归约（16-bit 用在线单遍）；`chain_speculative_sampling` thread 0 串行接受/拒绝链后全 block 对残差或目标分布做逆 CDF 采样。
- `qwen4_ngram_hash`：Qwen4 PLE n-gram 哈希，`contexts (tokens, 3)` int64 + `multipliers (3,)` + `vocab_sizes (16,)` + `offsets (16,)` + `eos_token_id` → `(tokens, 16)` int64；3-token 窗口 `(t0, t1, t2)` 先做 eos 掩码（`t1 == eos` 时 2-gram 与 3-gram 历史位均置 eos，`t0 == eos` 时 3-gram 历史位置 eos），`mixed2 = (t2 * m0) ^ (p1 * m1)`（heads 0..7）、`mixed3 = mixed2 ^ (p2 * m2)`（heads 8..15），乘法与异或按 int64 回绕，`id[h] = torch.remainder(mixed, vocab_sizes[h]) + offsets[h]`（非负取模）。CUDA 每个输出 id 一个线程（连续 16 线程覆盖一个 token 的 16 个 head，写合并；3-token 上下文由同组 lane 广播读取），`multipliers` / `vocab_sizes` / `offsets` 每 block 缓存到 shared memory，grid-stride 封顶 65535 block，无 host 同步、兼容 CUDA Graph；`vocab_sizes > 0` 仅在 CPU 路径校验。
- `qwen4_gate_value` / `qwen4_gate_reduce`：Qwen4 PLE 门控缩放（对齐 sglang `qwen4_gate.py` 的逐边界舍入，舍入 dtype 泛化为输入 dtype），`gate_value(gate (T,hc,1), value (T,H)) -> (T,hc,H)`、`gate_reduce(key, query (T,hc,H), value (T,H)) -> (T,hc,H)`；标量门控 `g` 经 `magnitude = max(|g|,1e-6)`（value 版不舍入、reduce 版舍入）→ `root = round(sqrt(magnitude))` → `transformed = round(root * sign(g))` → `activated = round(sigmoid(transformed))` → `out = cast(activated * value)`；reduce 版先逐元素 `round(key*query)` 并 fp32 累加、`round(sum)`、`round(gate * hidden^-0.5)`。CUDA 一个 block 处理一个 `(token, stream)` 组（grid-stride），thread 0 算激活写 shared，全部线程沿 hidden 维缩放 value；reduce 用 `BlockReduceSum` 归约；block 大小 `{32,64,128,256}` 自适应，无 host 同步、兼容 CUDA Graph。
- `ngram_embedding_gather`：Qwen4 PLE n-gram 嵌入查表 + TP 分片掩码 + 缩放 + 16 head 展平，`weight (num_rows, head_dim)` + `ids`（int32/int64，末维为 heads）+ `[vocab_start, vocab_end)` + `weight_scale` → `ids.shape[:-1] + (heads*head_dim,)`；分片外 id 输出全 0 行，范围内读取 `weight[id - vocab_start]`，`float(weight) * weight_scale` 在 fp32 计算后一次舍入回输出 dtype；输出是 16 head 的拼接（`flatten(-2)`，sglang 中后续跨 rank 归约为 TP all-reduce 通信，非本算子）。支持 `float32/float16/bfloat16` 与 `float8_e4m3fn` 表（fp8 反量化为 `bfloat16`，对齐 sglang `output_dtype`，用 `c10::Float8_e4m3fn` 位运算转换、不依赖 sm_89+ 原生指令）。支持 host offload 表：pinned CPU 表 + CUDA ids 由 kernel 通过 UVA 直接零拷贝读取（单 kernel、兼容 CUDA Graph）；pageable / mmap 文件表 + CUDA ids 由 Python 封装在 host 侧只 gather 被引用的分片内行到 pinned 内存再搬到设备并重映射 ids（对应 sglang `_stage_rows`，含一次 host 同步、不适用于 Graph capture）；CPU ids 可直接读取任意 CPU / mmap 表。CUDA 每个 id 对应输出的一行（`rows = ids.numel()`），一个 block 处理一行（grid-stride 封顶 65535），`head_dim` 满足对齐时 f32/f16/bf16 走 `RowVecTraits` 128-bit 向量路径、fp8 走 8 字节读 + 8×bf16 128-bit 写向量路径，否则标量路径；设备表路径无 host 同步、兼容 CUDA Graph。
- `short_conv_state` / `short_conv_varlen` / `short_conv_verify`：Qwen4 PLE short conv 系列（对齐 sglang `qwen4_short_conv.py`，激活融合，舍入边界与 sglang 一致：state 读取先 round 到 x dtype、卷积结果 round 后激活、激活结果 round 后写输出），state pool 为 `(num_slots, C, state_len)`、`state_len <= 16`、slot 0 只读不写。`short_conv_state` 生成 `(B, C, state_len+1)` 的 `[state[slot], x]` 并原地左移推进真实槽位；`short_conv_varlen` 对 packed `(T, C)` 做扩张 depthwise 因果卷积（`state_len = (K-1)*dilation ∈ [1,16]`，`query_start_loc` / `req_indices` / `token_offsets` 定位 request 与偏移）并写回每个非空 request 最后 `state_len` 个输入，可选 `track_indices` / `track_offsets` 写跟踪槽（复用主槽旧 state）；`short_conv_verify` 对 `requests × width`（`width <= 32`，`state_len ∈ [0,16]`）做验证卷积 + 激活 + 残差 + valid 掩码（invalid 输出 0，主 state 不变），可选 `intermediate (rows, cache_width, C, state_len)` 写每步窗口（invalid 步写 0，未写区域保持）。CUDA：state kernel 每线程一个 channel；varlen/verify conv kernel 每 block 一行 token、每线程一个 channel（grid-stride 覆盖超长 token），varlen 写回 kernel 每线程缓存 `old[16]` 后写主槽与跟踪槽，verify intermediate kernel 1D grid-stride 覆盖 `requests*width*C*state_len`；索引值范围仅 CPU 路径校验，CUDA 无 host 同步、兼容 CUDA Graph。
- `rmsnorm_silu_mul`：GatedRMSNorm（Qwen3.5 GDN 输出），`x` / `gate` 同 shape、`weight` 为 `(hidden,)`；两趟算法（sum_sq → `x * inv_rms * weight * silu(gate)`），fp32 计算后一次性舍入回输入 dtype。
- `l2_norm`：对最后一维做 L2 归一化（Qwen3.5 GDN per-head q/k），两趟算法（`sum(x^2)` → `x * rsqrt(sum + eps)`），fp32 计算后一次性舍入回输入 dtype。
- `causal_conv`：token-major depthwise 因果 Conv1d + 激活 + 3 路切分（Qwen3.5 GDN 前置 conv；Qwen4 PLE short conv 用 `dilation=3`），权重 `(C, 1, K)`，`split_sizes` 为 3 个非负宽度（和为 `C`），输出 3 个 contiguous 张量；`out[b,t,c] = act(sum_{l=0}^{K-1} w[c,0,K-1-l] * x[b, t-l*d, c])`，左 padding `(K-1)*d` 实现因果性（`dilation=1` 为默认），激活支持 `silu` / `gelu` / `gelu_tanh`。padded 模式 `x (B, S, C) -> (B, S, s_i)`；ragged 模式传 `cu_seqlens (B+1,)`（int32/int64），`x (T, C) -> (T, s_i)`，每个序列段在边界处重置卷积历史（CUDA 端按行二分查找所属段，无 host 同步，兼容 CUDA Graph）。
- `causal_conv_decode`：单 token 增量解码（配合 `causal_conv` 的 padded/ragged prefill 使用），`x (B, C)` 或 `(B, 1, C)`，`conv_state (num_slots, C, (K-1)*dilation)` 同 dtype 原地更新（按时间顺序保存最近 `(K-1)*d` 个输入，最旧在前），每步计算 `act(sum_{j=0}^{K-2} weight[c,0,j] * state[s,c,j*d] + weight[c,0,K-1] * x[b,c])` 并左移写入新输入；`state_indices (B,)` 将 batch 行映射到 state pool 槽位（设备端读取，CUDA Graph 兼容）；从零状态逐 token 解码与整段 `causal_conv`（相同 dilation）输出一致。
- `masked_embedding_lookup`：融合 embedding 查表与视觉 token 注入，`weight (vocab, hidden)`、`indices`（int32/int64 任意 shape）、`mask`（同 shape bool）、`source (num_selected, hidden)`，输出 `indices.shape + (hidden,)`；按行优先顺序，`mask` 为 True 的行依次取 `source` 的连续行，其余行取 `weight[indices]`；CUDA 两阶段（单 block 前缀和算源行号 + 每行一个 block，对齐时 `uint4` 128-bit 拷贝）；等价于 `masked_scatter(embedding(weight, indices), mask, source)` 但省去中间张量的写回与读取；CUDA 上不检查 `source` 行数与索引越界（避免 host 同步），CPU 路径检查报错。
- `sinusoidal_time_embed`：pi0.5 flow-matching 时间嵌入，`time (B,)` → `(B, dimension)`（`dimension` 为正偶数），`fraction[k] = k/(dim/2-1)`（`dim/2 == 1` 时为 0）、`period[k] = min_period * (max_period/min_period)^fraction[k]`、`scaling[k] = 2π/period[k]`，输出前半 `sin(scaling[k] * time)`、后半 `cos(scaling[k] * time)`，fp32 计算后 cast 回 `time.dtype`；配合 `linear` + `silu` 即构成 pi0.5 的 time MLP。
- `flow_update`：pi0.5 flow-matching Euler 更新 `y = x + dt * v`，`x` / `v` 同 shape/dtype/device（任意 shape，含 0-d 标量），`dt` 为标量 float（可正可负），fp32 计算后一次性舍入回输入 dtype；CUDA 上对齐时走 128-bit 向量化 grid-stride kernel（尾部标量处理）。
- `attention_gdn`：Qwen3.5 GDN 核心（gated delta rule），状态 `(B, HV, D, D)` fp32（value 维在前、key 维在后），支持 GVA（`HV % H == 0`）、padded `(B, S, H, D)` / ragged `(T, H, D)` + `cu_seqlens`、decode state pool（`state_indices` / `output_state_indices`，负索引为 inactive 输出 0）；融合 fp32 q/k L2 norm、`g = -exp(a_log) * softplus(a + dt_bias)`、`beta = sigmoid(b)` 与 `scale = 1/sqrt(D)`；省略 `output_state` 时原地更新 `initial_state`，两者都省略则 `final_state = None`；decode 与短 prefill 走寄存器常驻状态的融合 recurrent kernel，长 prefill（`num_tokens >= 64`）先由两个轻量 kernel 预计算 `alpha / beta` 与归一化 fp32 q/k，主循环只做 delta-rule rank-1 更新（`D = 128` 走 `float4` 路径，长序列提速约 2.2x）；chunked Tensor Core prefill 为后续优化。
- `adarmsnorm`：`modulation` 为 contiguous `(..., 3 * hidden)`，最后一维依次为 `[scale | shift | gate]`；调制行按连续分组广播到 `x` 的行（`rows / mod_rows`），`gate` 输出 shape 为 `modulation.shape[:-1] + (hidden,)`。
- `apply_rope`：`q` / `k` 为 contiguous `(..., Hq/Hk, D)`（`D` 为偶数，允许 GQA 不同 head 数），`cos` / `sin` 为 contiguous `q.shape[:-2] + (R,)` 且两半重复；`R == D` 为全量旋转，`R < D` 为 partial rotary（仅旋转前 `R` 通道、尾部原样透传，如 Qwen3.5 `rotary_dim=64 / head_dim=256`）；旋转在 fp32 下计算，支持 fp32 cos/sin 配 bf16 q/k 及 3-D M-RoPE 预计算 cos/sin。
- `embedding`：`weight` 为 contiguous `(vocab, hidden)`，`indices` 为 contiguous int32/int64 任意 shape，输出 `indices.shape + (hidden,)`；按行原始字节拷贝（CUDA 用 `uint4` 128-bit 向量拷贝），要求索引在 `[0, vocab)` 内（不做逐元素越界检查以保证 CUDA Graph 兼容）。
- `linear`：`x` 为 contiguous `(..., K)`，`weight` 为 contiguous `(N, K)`，`bias` 可选 `(N,)`，输出 `x.shape[:-1] + (N,)`；CUDA 路径按 `M = prod(x.shape[:-1])` 与 dtype 分派：极小 M（f32 `M <= 4`、f16/bf16 `M <= 2`）用专用向量化 GEMV kernel；小 M 自研 tiled kernel（4 级 `cp.async` 环形流水线 + 行步长 36 的 padded smem + 128-bit 向量加载 + epilogue 直接以 fp32 加 bias）：fp32 `5 <= M <= 32` 或 `128 < M <= 256` 且 `large_blocks * 2 < sm_count`（`K % 4 == 0` 且 16B 对齐）走 `LinearSmallMF32Kernel<BM, BN>`（`16x32` / `32x64` / `64x64`，128 线程，`BK=32`，寄存器分块 `2x2/4x4/4x8`，`BM=64` 用 55 KiB 动态 smem），fp32 `M = 33..64`（如 decode M=64）或被 SIMT tile 拒绝的 `M <= 32` 用 `SplitKF32Mid`（`64x128x8` SIMT tile，warp `32x64x8`，2 stages，`split_k = ceil(160 / (ceil(M/64) * ceil(N/128)))` 限制 `<= 8`，如 `N=4096` 取 5 → 160 CTA），f16/bf16 `3 <= M <= 64`（`K % 8 == 0`、`N` 偶数且 `x/weight/y/bias` 16B 对齐）走 `LinearSmallMTCKernel<T, BM, BN>`（`16x32`/128 线程、`32x64`/128 线程、`64x64`/256 线程，`BK=64`，`ldmatrix` + `mma.sync.m16n8k16` fp32 累加）；f16/bf16 `M > 64` 用 CUTLASS Tensor Core（`M <= 128` 用 `32x128x32`，更大默认 `128x128x32`，fp32 累加，128-bit 对齐要求 `K % 8 == 0`、`N % 8 == 0` 且指针 16B 对齐），fp32 `M > 128` 用 CUTLASS SIMT `128x128x8`；当 128×128 tile 的 CTA 数不足（`large_blocks * 2 < sm_count`，如 patch_embed 小 batch）时回退到更小的 tile：f16/bf16 若 `small_blocks * 4 >= sm_count` 用 4-warp `64x64x32`（warp `32x32x32`，4 stages，每 SM warp 数翻倍，如 patch_embed `M=256, N=1152` → 72 CTA），否则用 `32x128x32`；fp32 的 `M <= 256` 小网格形状（如 patch_embed `M=256, N=1152`）改走手写 `LinearSmallMF32Kernel`（`64x64x4`、128 线程、cp.async 4 级流水）；fp32 `M = 65..128` 用 `SplitKF32Large`（`128x128x8` SIMT Large tile + split-K，如 `N=4096` 取 5 路 → 160 CTA）），其余小网格用 `64x64x8`（`small_blocks * 8 < sm_count * 16` 时用 8-warp warp `16x32x8`、3 stages 版本）tile 以填满 GPU；bias 在自研 kernel epilogue 中直接 fp32 相加（一次舍入），CUTLASS 常规 GEMM 路径把 bias 行作为 C 操作数（`RowMajor(0)`，leading dimension 0）由 epilogue 以 `beta = 1` 在 fp32 下相加（16-bit 需 bias 16B 对齐），仅 split-K 路径（不读 C）仍先用向量化 kernel 预填充 bias 广播值；奇数/非对齐 shape 或缺少 CUTLASS 时回退到 fp32 累加的 naive kernel。详见 [linear](linear/README.md)。
- `attention_decode`：paged KV cache decode attention（FlashDecoding 风格），`q (B, Hq, D)`，`k_cache / v_cache (num_blocks, Hk, block_size, D)`，`block_table (B, max_blocks)` 与 `seq_lens (B,)` 支持 int32/int64，GQA `kv_head = hq // (Hq / Hk)`，`head_dim ∈ {32, 64, 128, 256}`；可选 `sink`（contiguous fp32 `(Hq,)` 注意力 sink logit，作为无 value 的虚拟 key 加入 softmax 分母，在行内所有 key 合并后统一应用一次，split-K 在 reduce 阶段应用）；CUDA 每个 CTA 4 warps 各自流式处理 split 内 token 做在线 softmax（fp32 寄存器），warp 0 合并后归一化；split 数由静态缓存容量与 `B*Hq` 启发式选取（目标 ~4×SM 个 CTA，上限 32），token 范围由设备端 `seq_lens` 计算，`num_splits > 1` 时写 fp32 partial 并由 reduce kernel 合并，全程无 host 同步、兼容 CUDA Graph；`seq_len == 0` 输出 0。
- `merge_state` / `merge_state_in_place` / `merge_states`：cascade / split-KV 注意力状态归并（flashinfer base-2 logsumexp 语义），`s` 为 fp32 base-2 LSE，`v` 支持 fp32/fp16/bf16；`m = max(s_a, s_b)`，`v = (v_a * 2^(s_a-m) + v_b * 2^(s_b-m)) / denom`，`s = m + log2(denom)`，双方 `-inf` 输出 `v=0, s=-inf`；`merge_state_in_place` 支持 bool/int32/int64 `(S,)` mask（0 跳过该行）；`merge_states` 沿 `K` 维在线合并 `(S,K,H,D)` 与 `(S,K,H)`。CUDA 每个 `(row, head)` 一个 256 线程 block（线程 0 计算权重并写 `s_merged`，所有线程跨步合并 `D`），`merge_states` 每线程在寄存器中维护 `(acc, m, denom)`；CPU `merge_states` 用 double 累加；无 host 同步、兼容 CUDA Graph。详见 [merge_state](merge_state/README.md)。
- `append_paged_kv_cache` / `reshape_and_cache_flash`：paged KV cache 写入。`append_paged_kv_cache` 对齐 flashinfer：`b = batch_indices[i]`、`pos = positions[i]`，`page_iter = kv_indptr[b] + pos // page_size`、`entry = pos % page_size`、`phys = kv_indices[page_iter]`，按 `NHD`（`(pages, page_size, H, D)`）或 `HND`（`(pages, H, page_size, D)`）写入 `append_key/value[i]`；Python 封装支持 `(k_cache, v_cache)` 元组或 5-D `(pages, 2, ...)` 张量。`reshape_and_cache_flash` 对齐 sglang / vLLM：`slot = slot_mapping[t]`（可选先经 `swa_slot_mapping` 重映射，负值跳过），`block = slot // block_size`、`entry = slot % block_size`，写入 `key/value[t]`，可选 `k_scale/v_scale` 做 `value / scale` 除法，cache dtype 可为 fp32/fp16/bf16 或 `float8_e4m3fn`。两者 cache 均要求最后一维连续、其余维任意 stride（支持转置视图与 5-D 切片），CUDA 展平为 `(token, head, vec)` 16B 向量索引（`uint4` 同时拷 K/V，非对齐时标量回退），索引支持 int32/int64 无 host 同步；CPU 逐行 `memcpy` 并检查越界。详见 [paged_kv_cache](paged_kv_cache/README.md)。
- `patch_embed`：无重叠卷积（kernel = stride）等价为 patch 展平 + `linear`；支持展平 patches（`(N, K)` / `(N, C, kT, kH, kW)`，权重 2-D 或 5-D → `(N, out)`）与 2-D 图像（`(B, C, H, W)` + 权重 `(out, C, kh, kw)`，`H % kh == 0`、`W % kw == 0` → `(B, (H/kh)*(W/kw), out)`，CUDA 上先 `Im2Col2DKernel` 再 GEMM）；`K == 0` 时输出 bias 广播或 0。
- `bilinear_pos_embed`：`pos_weight (num_pos, hidden)` + `indices (4, N)`（int32/int64）+ `weights (4, N)` 浮点 → `(N, hidden)`；fp32 加权累加、单次舍入；每 block 处理一行（block 大小随 hidden 自适应），`weights` 非 fp32 时内部转 fp32；索引不做逐元素越界检查。
- `masked_scatter` / `deepstack_add`：按行掩码注入视觉 token / DeepStack 特征；`mask` 为 bool，支持逐行形状 `(...,)` 或行内常量全量形状 `(..., H)`（取每行首元素）；`source` / `visual_embeds` 为 `(num_selected, H)`；CUDA 两阶段（单 block 前缀和算源行号 + 每行一个 block 拷贝/加法，`masked_scatter` 对齐时用 `uint4` 128-bit 拷贝）；`deepstack_add` 默认 out-of-place（一次写出），`inplace=True` 原地更新并返回输入；CUDA 上不检查 source 行数是否足够（避免 host 同步），CPU 路径检查报错。
- `mrope_cos_sin`：`position_ids (3, B, S)` 或 `(B, S)`（int32/int64）、`inv_freq (rotary_dim/2,)`、`mrope_section (t, h, w)`（和为 `rotary_dim/2`）；temporal 填满槽位，height/width 按 stride 3 覆盖对应槽位，输出 `(cos, sin)` 各 `(B, S, rotary_dim)` fp32（半重复布局），可直接配 `apply_rope`（支持 partial rotary）；`attention_scaling` 同时乘入 cos/sin。
- `vision_rope_cos_sin`：Qwen3-VL 视觉塔轴向 2-D RoPE；`position_ids (N, 2)`（int32/int64，第 0 列 row、第 1 列 col）、`inv_freq (head_dim/4,)`（两轴共享），`freqs = cat([row_pos * inv_freq, col_pos * inv_freq])` 后 rotate-half 半重复到 `head_dim = 4 * len(inv_freq)`（`head_dim=72` 时 `inv_freq` 长 18），输出 `(cos, sin)` 各 `(N, head_dim)` fp32，可直接配 `apply_rope`；`attention_scaling` 同时乘入 cos/sin。
- `pack_rows` / `unpad`：变长打包与还原（对齐 phyai `pack_rows`）；`x (B, S, ...)` 任意 dtype 按行原始字节拷贝（CUDA 行 16 字节对齐时 `uint4` 128-bit 向量拷贝），`mask (B, S)` bool；输出 `packed (N_kept, ...)`、`index (N_kept,)` int64 扁平行号 `b*S+s`、`cu_seqlens (B+1,)` int32（可直接喂 `attention_prefill` ragged）；`unpad(packed, index, padded_shape)` 输出全零 padded 张量并 scatter 有效行；`N_kept` 依赖 mask 数据，`pack_rows` CUDA 需一次 host 同步（同 `nonzero`，不兼容 CUDA Graph），`unpad` 形状固定、兼容 CUDA Graph；CUDA `unpad` 不检查 index 越界，CPU 检查。
- `cu_seqlens_from_grid`：`grid_thw (num_images, 3)`（int32/int64，每行 `(t, h, w)`）→ int32 `(sum(t)+1,)` 每帧边界（`[0, h0*w0, ...]`，同 phyai `get_vision_cu_seqlens`）；输出长度依赖数据，CUDA 输入一次 host 同步（控制路径 helper）。
- `quantize_per_token` / `quantize_per_channel` / `dequantize` / `silu_and_mul_quant`（W8A8 int8）：对称 per-row 量化（`scale = max_abs / 127`，`q = clamp(round_half_to_even(x / scale), -127, 127)`，全零行 `scale = 0, q = 0`）；CUDA 每 block 256 线程处理一行、两趟算法（`BlockReduceMax` → 量化），对齐时 128-bit 向量化读取并打包 `uint32` / `uint2` 写回 int8；`silu_and_mul_quant` 保持 `silu_and_mul` 的舍入边界并避免物化浮点中间张量；`dequantize` 支持 per-row（`q.shape[:-1]`）与标量 per-tensor scale，`out_dtype` 默认 float32、可选 float16/bfloat16。`quantize_per_channel` 要求 2-D `(N, K)` 权重。
- `linear_w8a8`：W8A8 int8 线性层，`x_q (..., K)` int8 + `x_scale (...,)` fp32（per-token）+ `w_q (N, K)` int8 + `w_scale (N,)` fp32（per-channel）+ 可选 `bias (N,)`（fp32/fp16/bf16），int32 精确累加后 fp32 下乘 `x_scale[m] * w_scale[n]` 并加 bias，单次舍入到 `out_dtype`（默认 float32，可选 float16/bfloat16）；CUDA 分四条路径：`M == 1` 走 dp4a GEMV（每 warp 2 个输出通道，4 个 16B 向量预取）；`2 <= M <= 32`（且 `K % 16 == 0`、N 为偶数、16B 对齐）走手写 int8 Tensor Core kernel（`BM=16/32, BN=64, BK=128` 字节，`kStride=36` 字 padded smem，`cp.async` 16B 4/3 级环 + `ldmatrix` + `mma.sync.m16n8k32.s8` s32 累加，epilogue 寄存器内直接反量化 + bias + 单次舍入，无 workspace）；`M > 32`（`K % 16 == 0`、`N % 16 == 0`、16B 对齐）走 CUTLASS int8 Tensor Core（`128x128x64` Large / `64x128x64` Small tile）+ 自定义 epilogue visitor 融合反量化 + bias（单 kernel、无 int32 中间张量）；其余奇数/非对齐 shape 回退到朴素 int32 累加 kernel（单 kernel 融合）；`K == 0` 输出 bias 广播或 0。
- `pack_int4` / `unpack_int4` / `quantize_awq_weight` / `awq_dequantize` / `quantize_per_token_group_int8`（AWQ 格式层）：AWQ 打包顺序为每 8 个连续输出通道打包进一个 int32、输出列 `c` 位于 nibble `(c & 1) * 4 + (c >> 1)`（移位顺序 `[0,4,1,5,2,6,3,7]`）；`quantize_awq_weight` 非对称 `scale = max(max-min, 1e-5)/15, zp = clamp(rint(-min/scale), 0, 15)` / 对称 `scale = max(|min|,|max|, 1e-8)/7, zp = 8`，scale 先舍入到 `w.dtype` 再算 `zp` 与 `q`；`awq_dequantize` 输出 `(K, N)` dtype 同 scales；`quantize_per_token_group_int8` 为 W4A8 激活量化（per-token per-group 对称 int8，`scale = max_abs / 127`，全零组 `scale=0, q=0`）。公共头 `csrc/include/tinyops/awq.h` 提供 AWQ nibble 辅助、`MmaF16` / `MmaInt8` / `LdMatrixX4` / `LdMatrixX2` 与 epilogue 辅助。
- `linear_w4a16`：AWQ W4A16 线性层，`x (..., K)` fp16/bf16（fp32 走朴素参考 kernel）+ AWQ `qweight (K, N/8)` / `scales (K/G, N)`（dtype 同 x）/ `qzeros (K/G, N/8)` + 可选 `bias (N,)`；CUDA 手写 Tensor Core kernel（`BK=32`，行步长 20 字的 padded shared memory，`ldmatrix` 无 bank conflict + `mma.sync.m16n8k16` fp32 累加），int4 权重经 fp32 魔法数（`0x4B000000 | nibble` 减 `2^23 + z` 再乘 scale + 1 条 `cvt.rn.{f16,bf16}x2.f32`）反量化后与 `static_cast<T>(float(q - z) * float(scale))` 逐位一致，bias 在 epilogue 加、单次舍入到 `out_dtype`；decode（`M <= 16`）用 BM=16/BN=64、3 缓冲 smem + 2 tile 寄存器预取流水线；prefill（`M > 16`）用 BM=64/BN=64（4 warps）、BM=128/BN=64 中间 tile（512..1023 个 128×128 block 时把 block 数翻倍平滑尾部 wave）或 BM=128/BN=128（8 warps，`__launch_bounds__(256,2)` 限 128 寄存器保持 2 blocks/SM）2 级 smem 流水（`cp.async` A + 寄存器预取 B，每 tile 1 次 `__syncthreads()`，输出流式 `__stcs` 写回）；grid block 数不足 256 时 split-K（≤8 路，fp32 partial + reduce kernel）；`G % 32 != 0`、奇数 K 或 x 非 16B 对齐走通用路径。
- `linear_w4a8`：AWQ W4A8 线性层，`x_q (..., K)` int8 + `x_scale` fp32（per-token `(...,)` 或 per-token per-group `(..., K/G)`）+ AWQ `qweight (K, N/8)` / `w_scales (K/G, N)`（必须 fp32）/ `w_qzeros (K/G, N/8)` + 可选 `bias (N,)`；CUDA 手写 int8 Tensor Core kernel（`BN=64, BK=32`，`BM=16`/`BM=64`），每 k-tile 把 AWQ int4 解包为 int8 `q - zp` 直写 padded smem（行步长 12 字）后走 `mma.sync.m16n8k32`（组内 int32 精确累加），每组结束 flush 到 fp32：`facc += fp32(iacc) * (w_scale[g,n] * x_scale[m,g or token])`，bias 一次舍入到 `out_dtype`；`G % 32 == 0` 走 Tensor Core 路径（支持按整组 split-K），否则走朴素标量 kernel。
- `topk_softmax` / `shared_expert_gate` / `moe_align_block_size` / `moe_permute` / `grouped_gemm` / `moe_sum_reduce` / `moe_topk_sum`（MoE 算子族，Qwen4-35B-A3B / Qwen2Moe）：`topk_softmax` 单 kernel 完成 fp32 softmax + k 轮 `BlockReduceArgMax` top-k（并列取小 expert 下标）+ 可选重归一化，输出 fp32 weights / int32 ids；`shared_expert_gate` 两趟向量化计算 `out * sigmoid(x @ weight)`；`moe_align_block_size` 单 block kernel（shared atomic 直方图 + 串行前缀和 + atomic scatter，`E <= 4095`）输出按 expert 分组且按 `block_size` 补齐的 `sorted_token_ids`（padding 为 sentinel `numel`）、每 block 的 `expert_ids`（未使用为 `-1`）与 `num_tokens_post_pad`，无 host 同步；`moe_permute` 按 `sorted_token_ids // topk` 行拷贝（16B 对齐走 `uint4`），padding/负 id 置零，任意 dtype；`grouped_gemm` 对 `block_m ∈ {8,16,32,64}` 走共享内存 tiled kernel：fp16/bf16 且 `block_m ∈ {16,32,64}` 走 `mma.sync.m16n8k16` Tensor Core 路径（`block_m=64` 为宽 tile kernel：`BN=128`/256 threads 或 `BN=256`/512 threads（当 `num_blocks * ceil(N/256) >= 64`），每 warp 16×64 tile、寄存器预取下一个 K tile 与 MMA 重叠，`K % 32 == 0` 且 16B 对齐时 16B 向量化加载、否则逐字加载回退；`block_m=16/32` 为 128-thread `BN=64` kernel），fp32 且 `block_m=64` 走宽 tile SIMT kernel（`BN=128`、256 threads、4×8 寄存器 tile、线程列交错消除 bank conflict、`float4` 寄存器预取），其余 fp32/`block_m=8` 走 4×4 寄存器分块 SIMT kernel（`BN=64, BK=32`，行步长 `BK+1`，fp32 累加），其它 `block_m` 走 per-row kernel，`expert_ids < 0 / >= E` 或 block 起始行 `>= num_rows` 时置零，`num_rows`（如 `num_tokens_post_pad`）设备端读取以在 decode 跳过 padding block；`moe_sum_reduce` 在 `num_tokens > 8` 且 `padded_rows <= INT32_MAX` 时走按 token 归并路径（单 block setup 统计并前缀和 `offsets/cursor` → scatter 生成紧凑 `row_list/w_list` → 每 token 一个 block 按 128-bit 向量读取、fp32 累加并单次舍入写回），小 tokens 或超大规模 padded_rows 保留 `zeros + atomicAdd + cast` 路径（均跳过 sentinel/负 id）；`moe_topk_sum` 每 token 一个 block 沿 `H` 做 fp32 加权累加。详见各算子文档：[topk_softmax](topk_softmax/README.md)、[shared_expert_gate](shared_expert_gate/README.md)、[moe_align_block_size](moe_align_block_size/README.md)、[moe_permute](moe_permute/README.md)、[grouped_gemm](grouped_gemm/README.md)、[moe_sum_reduce](moe_sum_reduce/README.md)、[moe_topk_sum](moe_topk_sum/README.md)。
- `grouped_gemm_w8a8` / `grouped_gemm_w4a8`（MoE 量化 expert GEMM）：`grouped_gemm_w8a8` 输入 `x_q (M, K)` int8 + `x_scale (M,)` fp32 + `w_q (E, N, K)` int8 + `w_scale (E, N)` fp32 + `expert_ids` / `block_m` + 可选 `(E, N)` bias / `num_rows` / `out_dtype`，`grouped_gemm_w4a8` 输入 `x_q (M, K)` int8 + `x_scale (M,)` 或 `(M, K/G)` fp32 + AWQ `qweight (E, K, N/8)` / `w_scales (E, K/G, N)` fp32 / `w_qzeros (E, K/G, N/8)` + `expert_ids` / `block_m` 等；CUDA 手写 int8 Tensor Core kernel（`BK=32`，`BM = block_m ∈ {16, 32, 64}`，每 block 按 `expert_ids[blockIdx.y]` 选 expert）：W8A8 在 `block_m=64` 走宽 tile kernel（`BN=128`/256 threads 或 `BN=256`/512 threads，当 `num_blocks * ceil(N/256) >= 64`，每 warp 16×64 tile，16B `uint4` 寄存器预取重叠 MMA），其余走 `BN=64`/128 threads，`grid = (ceil(N/BN), num_blocks)`，每 k-tile 加载 int8 权重直写 padded smem（行步长 12 字）后 `mma.sync.m16n8k32` 精确 int32 累加，epilogue 以 fp32 乘 `x_scale[r] * w_scale[e,n]` 加 bias 单次舍入（奇数 N / 未对齐地址退化为标量读写）；W4A8 在 `block_m=64` 且 `K % 32 == 0` 时走宽 tile kernel（`BN=128`/256 threads 或 `BN=256`/512 threads，当 `num_blocks * ceil(N/256) >= 64`，每 warp 16×64 tile，raw int4 词寄存器预取），每 k-tile 把 AWQ int4 解包为 int8 `q - zp` 后走同一 `mma.m16n8k32`，每组结束 flush 到 fp32 `facc += fp32(iacc) * (w_scales[e,g,n] * x_scale[r,g or token])`；无效 expert block / 起始行 `>= num_rows` 直接写 0（不加 bias），`r >= num_rows` 行写 0，`num_rows` 设备端读取（CUDA Graph 兼容）；W8A8 要求 `block_m ∈ {16,32,64}`、`K % 32 == 0` 且 16B 对齐，W4A8 要求 `block_m ∈ {16,32,64}` 且 `G % 32 == 0`，否则回退 naive 标量 kernel；另在 `block_m == 1`、`K % 16 == 0`、`K <= 48 KiB`、16B 对齐时走专用 decode GEMV kernel（每 block 一个 assignment 行 ×64 通道 tile、8 warps；warp 内 4 个连续 k 行 ×8 个 AWQ word 凑成 4 个满载 32B sector，4×16B 预取展开，每 lane 8 个 int32 累加器，组内 shuffle 归约后按 `w_scales*x_scale` 累加 fp32，块末共享内存归约），`tests/test_grouped_gemm_w4a8.py` 覆盖 `block_m=1`、N 非 64 倍数、无效专家与 per-token scale。详见 [grouped_gemm_w8a8](grouped_gemm_w8a8/README.md)、[grouped_gemm_w4a8](grouped_gemm_w4a8/README.md)。
- `moe_fused_gate` / `router_gemv`（MoE 可选项）：`moe_fused_gate` 在单 kernel 内完成 `softmax` / `sigmoid` / `sqrt(softplus)` 打分、仅参与排序的 correction bias、分组路由（每组 top-2 之和选 `topk_group` 组，并列取较小 group id）、top-k（并列取较小 expert id）与可选重归一化 / `routed_scaling_factor`，CUDA 每行一个 256 线程 block、动态 shared 仅存 `rank`（选中 expert 的激活由原始 logits 重算）；`router_gemv` 计算 `x (..., K) @ weight (N, K)^T` 并输出 float32，对齐时走 row/col 寄存器分块 kernel：`M <= 1` 用 `(kRows=1,kCols=1,256t)`，`M <= 2` 用 `(2,1,256t)`，`M <= 4` 用 `(4,2,256t)`，`M <= 8` 用 `(4,4,128t)`，`M <= 32` 时 fp32 用 `(4,8,128t)`、fp16/bf16 用 `(4,4,128t)`，`M > 32` 用 `(4,4,64t)`；当 `M % kRows == 0 && N % kCols == 0` 时走无边界判断的 full-tile 特化 kernel（热点 K 循环去掉逐元素有效位谓词，小形状下收益显著），否则走带 `rows_valid/cols_valid` 的通用分块 kernel；奇数 K / 非对齐走标量或单通道 256 线程向量回退 kernel，面向 decode 小 M 路由。详见 [moe_fused_gate](moe_fused_gate/README.md)、[router_gemv](router_gemv/README.md)。
- `moe_permute_quant`：融合 `moe_permute` 行 gather 与对称 int8 量化，直接从 `x[sorted_token_ids[p] // topk]` 读取（padding / 非法 id 置零），per-token 路径每行一个 256 线程 block（128-bit 向量加载 + 打包 int8 写回），per-token-group 路径每行一个 8-warp block、每 warp 负责一个 group（warp shuffle 归约 max 后量化），`scale = max_abs / 127`、除法后 `round_half_to_even` 并 clamp 到 `[-127, 127]`，与 `quantize_per_token*` 逐元素一致；`group_size=0` 输出 `scale (P,)`，否则 `(P, H/group_size)`。详见 [moe_permute_quant](moe_permute_quant/README.md)。
- `moe_cache_remap` / `moe_cache_fill`（GPU 专家缓存）：`moe_cache_remap` 单 block（`threads=align_up(E,32)`，动态 shared 缓存 `key[E]` / `slot_of[E]` 等，`E <= 1024`）维护每层 LRU：`clock=ctl[0]+1`，`key=(stamp+1)<<32|slot`，命中置 pinned key，miss 按 rank 选择未 pinned 最小 key 槽位并更新 `expert_slot/slot_expert/slot_stamp`、`job_expert/job_slot`、`ctl[0]=clock`、`ctl[2]=accepted`、`stats=[hits, misses]`；要求 `ids.numel() <= slots`。`moe_cache_fill` 以 64 blocks ×256 threads 直接从 pinned host 读取 4 个 plane（gate_up qweight/scales、down qweight/scales；GPU 槽位首维为 slots，scales 为 `(S,1,N)`），16B 对齐走向量路径（`__ldcs` 16B 读 + 4 个 uint4 展开），否则标量 fallback；两算子均支持 CUDA Graph capture/replay，`tests/test_moe_cache.py` 5 项。详见 [awq](awq/README.md)。
- `grouped_gemm_w4a16`：分组 AWQ W4A16 expert GEMM，`x (M, K)` fp16/bf16/fp32 + AWQ `qweight (E, K, N/8)` / `scales (E, K/G, N)`（dtype 同 x）/ `qzeros (E, K/G, N/8)` + `expert_ids` / `block_m` + 可选 `(E, N)` bias / `num_rows` / `out_dtype`；CUDA 手写 Tensor Core kernel（`BN=64, BK=32`，`BM = block_m ∈ {16, 32, 64}`，`grid = (ceil(N/64), num_blocks)`），每 k-tile 将 int4 反量化（先舍入到 x dtype）直写 padded smem（行步长 20 字）后 `mma.sync.m16n8k16` fp32 累加，bias fp32 加入后单次舍入到 `out_dtype`；`G % 32 == 0 && K` 偶数走快速路径，否则通用路径；fp32 x / 其它 `block_m` 走朴素标量 kernel；无效 block / `r >= num_rows` 置零，`num_rows` 设备端读取（CUDA Graph 兼容）。详见 [grouped_gemm_w4a16](grouped_gemm_w4a16/README.md)。
- `fused_experts`：融合 MoE experts 前向，等价于 `moe_align_block_size → moe_permute → grouped_gemm(w13) → silu_and_mul → grouped_gemm(w2) → moe_sum_reduce` 并保持相同舍入边界；CUDA 在 align 后由 gate_up kernel 直接从 `hidden[sorted_ids[r] // topk]` gather 并同时累加 gate/up 两块权重、epilogue 完成舍入 + `silu(gate) * up` 写 `act (P, I)`（不物化 `xp` 与 `(P, 2I)` gate_up），down kernel 在 epilogue 反查 `sorted_ids` 与 `topk_weights` 并 `atomicAdd` 到 fp32 累加缓冲（不物化 `(P, H)` down），最后单次 cast 输出；`block_m ∈ {8, 16, 32, 64}` 走共享内存 4×4 寄存器分块 SIMT kernel，其它 `block_m` 走 per-row 回退 kernel；float16/bfloat16 走 Tensor Core（`mma.sync.m16n8k16`，`BN=64, BK=64` 16 字节预取流水线，全 padding 的 warp_m 组跳过 MMA）；float32 走 4×4 寄存器分块 SIMT（`float4` 预取下一 k-tile 并与 FMA 重叠，无效 token 行组跳过内层 FMA）；两种路径 epilogue 保持与分步 pipeline 相同的舍入边界，中间不物化 gate_up / down。详见 [fused_experts](fused_experts/README.md)。
- `qsa_index_q_norm_rope_store` / `qsa_index_k_compress_store`（QSA indexer 预处理）：对齐 sglang `qsa_indexer.py`，GemmaRMSNorm、cos/sin、RoPE 乘积分量与最终结果均按输入 dtype 逐边界 eager 舍入，fp8 输出在舍入回输入 dtype 后再转 `c10::Float8_e4m3fn`；`qsa_index_q_norm_rope_store` CUDA grid=tokens、4 warps 每 warp 处理 head（warp shuffle 归约平方和，normed 行缓存 shared），padding head 写 0，warp 0 顺带写 raw K 与 3 轴位置；`qsa_index_k_compress_store` 每 block 4 个 group（warp 负责一个 group），fp32 均值先舍入回状态 dtype 再做 GemmaRMSNorm + M-RoPE（位置取组首槽位）。详见 [qsa](qsa/README.md)。
- `qsa_mqa_logits` / `qsa_mqa_logits_relative` / `qsa_mqa_logits_decode` / `qsa_topk` / `expand_qsa_block_indices` / `gather_qsa_compressed_keys` / `pack_qsa_prefill_kv`（QSA 打分与索引）：MQA 打分运行时 dtype code 支持 f32/f16/bf16/fp8，warp 负责 `(row, key)`，`sum_h relu(q·k) * scale`，范围外 `-inf`；decode 通过 `page_table` 解析页内偏移；`qsa_topk` 每行一个 block、动态 shared 位图 + 多轮 block 归约（并列取小索引、`-1` 补齐、shared 字数偶数对齐保证 int64 对齐）；`expand_qsa_block_indices` 逐行展开有效 block 到 token、过滤 `[0, seq_len)`、紧凑并追加未完成尾块；`gather_qsa_compressed_keys` / `pack_qsa_prefill_kv` 按行原始字节拷贝（可选 dtype 转换）。详见 [qsa](qsa/README.md)。
- `sparse_gqa_prefill` / `sparse_gqa_decode`（QSA 稀疏 attention）：prefill grid `(Tq, Hk)`，4 warps × 4 query heads 覆盖 GQA group（`kMaxHeadIters=8`，`D <= 256`），`cu_seqlens` 二分定位序列，有效条目 `min(topk, qi + 1)` 因果截断，online softmax fp32；decode 为 split-K（`block_n=64`，自动按 ~512 programs 选 split 数）partial fp32 out + lse 后 combine，`rows = B*W` + 重复 `row_req_indices` 覆盖 MTP verify，无有效条目输出 0。详见 [qsa](qsa/README.md)。
- `fake_quant_compressed_kv` / `quantize_compressed_kv_fp4` / `dequant_compressed_kv_fp4`（KV FP4 / NVFP4）：E2M1 数据 + block-16 E4M3FN scale，`scale = e4m3(clamp(amax/6, 2^-9, 448))`，`q = round_fp4(clamp(x/scale, -6, 6))`（half-to-even）；packed codes `(..., D/2)` 低 nibble 为偶数下标，scales `(..., D/16)` uint8 存 E4M3 位模式；CUDA 每线程处理一个 16 元素块（128-bit 向量化读写 + 寄存器复用，量化码 8 字节向量写出），dequant 默认输出 bfloat16。详见 [fp4_kv](fp4_kv/README.md)。
- `per_token_group_quant_fp8` / `fp8_scaled_mm` / `mxfp8_group_quant` / `mxfp8_dequantize`（FP8 / MXFP8）：per-token-group `scale = clamp(amax, eps) / 448`（精确 fp32 除法，`scale_ue8m0` 时 `frexpf` 向上取 2 的幂），`q = clamp(x / scale, ±448)` 转 `float8_e4m3fn`；`fp8_scaled_mm` 为软件反量化回退（fp32 逐元素点积 + scale/bias，任意架构可跑，原生 FP8 Tensor Core 需 SM90+）；CUDA 量化/反量化均按 warp 并行（`per_token_group_quant_fp8` 每 warp 一个 `(row, group)` 合并访存 + shuffle 归约 amax；MXFP8 每 warp 一个 32 元素 block、每 lane 1 元素，每 block 8 warps）；MXFP8 为 1×32 block、E8M0 偏置指数 `[0, 254]`、amax 下限 `2^-126`，反量化 `scale == 255` 写 NaN。详见 [fp8_quant](fp8_quant/README.md)。
- `fused_qk_gemma_rmsnorm_rope_gate` / `fused_hc_mix` / `rope_norm_store_kv` / `fused_qkvzba_split_reshape_cat` / `fused_sampler`（Qwen4 融合）：QK-Norm + partial M-RoPE + gate 与 `qsa_indexer` 共享逐边界舍入语义；`fused_hc_mix` 复用 `GroupedGemmaRmsNorm` + `HcMix`（与分步结果逐位一致）并返回 normed；`HcMix` 在 `M == 1`、bf16/half、16B 对齐、`K % 16 == 0`、`L % 8 == 0` 时走 warp GEMV fast path（`HcMixDownGemvKernel` 每 warp 一个 lowrank 输出、shared 缓存 x；`HcMixUpGemvKernel` 每 warp 一个输出通道、shared 缓存 t；4 warps/block），否则走原 Tensor Core / SIMT 路径；`rope_norm_store_kv` 支持 policy 0/1/2（RoPE / RoPE→RMSNorm / RMSNorm→RoPE）与 f32/f16/bf16/fp8 paged cache 写入（k_scale/v_scale）；`fused_qkvzba_split_reshape_cat` 按交错 checkpoint 布局重排；`fused_sampler` 单 kernel 完成 repetition penalty → temperature → top-k（≤1024）→ top-p → Gumbel-max（可选外部噪声或 SplitMix64 确定性 hash 噪声，并列取小下标）/ 温度 0 argmax。详见 [fused_qwen4](fused_qwen4/README.md)。

更多算子规划（pi0.5 实现优先级、`hpc-ops` / `phyai` 参考算子清单）见 [roadmap.md](roadmap.md)。

## 完整使用示例

```python
import torch
import tinyops

# SiLU / GELU
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
y = tinyops.silu(x)
y = tinyops.gelu(x)
y = tinyops.gelu_tanh(x)

# 门控激活（GeGLU，pi0.5 的 gate_up_proj 输出布局 [gate, up]）
fused = torch.randn(1024, 16384, device="cuda", dtype=torch.bfloat16)
y = tinyops.gated_activation(fused, activation="gelu")   # -> (1024, 8192)

# 分离输入 SwiGLU（Qwen3 / Qwen3.5）
gate = torch.randn(1024, 8192, device="cuda", dtype=torch.bfloat16)
up = torch.randn(1024, 8192, device="cuda", dtype=torch.bfloat16)
y = tinyops.silu_and_mul(gate, up)

# RMSNorm / Gemma RMSNorm / LayerNorm
w = torch.ones(1024, device="cuda", dtype=torch.bfloat16)
y = tinyops.rmsnorm(x, w, eps=1e-5)
y = tinyops.gemma_rmsnorm(x, w, eps=1e-6)
# 分组 Gemma RMSNorm（Qwen4 mHC：4 条流 x 2560 hidden）
x_mhc = torch.randn(32, 10240, device="cuda", dtype=torch.bfloat16)
w_mhc = torch.ones(10240, device="cuda", dtype=torch.bfloat16)
y = tinyops.grouped_gemma_rmsnorm(x_mhc, w_mhc, group_size=2560, eps=1e-6)
# mHC 低秩 mix（Qwen4：4 条流 → lowrank=320 → 门控平均回 2560）
w_down_mhc = torch.randn(320, 10240, device="cuda", dtype=torch.bfloat16) * 0.02
w_up_mhc = torch.randn(10240, 320, device="cuda", dtype=torch.bfloat16) * 0.05
y = tinyops.hc_mix(x_mhc, w_down_mhc, w_up_mhc, hc=4)
# mHC 门控残差写回 + 下一子层 per-branch GemmaRMSNorm 融合
block_out = torch.randn(32, 2560, device="cuda", dtype=torch.bfloat16)
inject_w = torch.randn(4, 10240, device="cuda", dtype=torch.bfloat16) * 0.02
combined, normalized = tinyops.hc_combine_norm(
    block_out, x_mhc, x_mhc, inject_w, w_mhc, hc=4, eps=1e-6
)
# mHC 末层头：4 条流合并为 hidden（MTP 时把 hc 改为 5）
x_streams = torch.randn(32, 4, 2560, device="cuda", dtype=torch.bfloat16)
hc_fn = torch.randn(4, 10240, device="cuda", dtype=torch.float32) * 0.01
hc_scale = torch.tensor([0.5], device="cuda", dtype=torch.float32)
hc_base = torch.zeros(4, device="cuda", dtype=torch.float32)
y = tinyops.fused_hc_head(x_streams, hc_fn, hc_scale, hc_base, norm_eps=1e-6, hc_eps=0.0)
# PLE n-gram 哈希（Qwen4）：3-token 上下文窗口 -> 16 个 int64 n-gram id
ngram_ctx = torch.randint(0, 151936, (32, 3), device="cuda", dtype=torch.int64)
ngram_mult = torch.tensor(
    [0x1A2B3C4D5E6F7789, 0x2B3C4D5E6F778899, 0x3C4D5E6F778899AB],
    device="cuda",
    dtype=torch.int64,
)
ngram_vocab = torch.full((16,), 20_000_000, device="cuda", dtype=torch.int64)
ngram_offsets = torch.arange(16, device="cuda", dtype=torch.int64) * 20_000_000
ngram_ids = tinyops.qwen4_ngram_hash(ngram_ctx, ngram_mult, ngram_vocab, ngram_offsets, 151645)
# PLE：n-gram 嵌入查表 + TP 分片越界置零 + scale + 16 head 展平（Qwen4）
ngram_weight = torch.randn(1_000_000, 160, device="cuda", dtype=torch.bfloat16)
ngram_emb = tinyops.ngram_embedding_gather(ngram_weight, ngram_ids, 0, 1_000_000, 0.5)
# PLE：门控缩放（key/query 点积版与标量门控版）
ple_key = torch.randn(32, 4, 2560, device="cuda", dtype=torch.bfloat16)
ple_query = torch.randn(32, 4, 2560, device="cuda", dtype=torch.bfloat16)
ple_value = torch.randn(32, 2560, device="cuda", dtype=torch.bfloat16)
ple_out = tinyops.qwen4_gate_reduce(ple_key, ple_query, ple_value)
ple_gate = torch.randn(32, 4, 1, device="cuda", dtype=torch.bfloat16)
ple_out2 = tinyops.qwen4_gate_value(ple_gate, ple_value)
# PLE short conv（kernel=4, dilation=3, state_len=9, channels=10240）
sc_x = torch.randn(16, 10240, device="cuda", dtype=torch.bfloat16)
sc_w = torch.randn(10240, 1, 4, device="cuda", dtype=torch.bfloat16)
sc_state = torch.zeros(4, 10240, 9, device="cuda", dtype=torch.bfloat16)
sc_slots = torch.tensor([1], dtype=torch.int64, device="cuda")
sc_cu = torch.tensor([0, 16], dtype=torch.int64, device="cuda")
sc_req = torch.zeros(16, dtype=torch.int64, device="cuda")
sc_off = torch.arange(16, dtype=torch.int64, device="cuda")
sc_out = tinyops.short_conv_varlen(
    sc_x, sc_w, sc_state, sc_slots, sc_cu, sc_req, sc_off, 3, activation="silu"
)
sc_conv_in = tinyops.short_conv_state(sc_state, sc_slots, sc_x[0])
sc_valid = torch.ones(8, dtype=torch.bool, device="cuda")
sc_res = torch.randn(8, 10240, device="cuda", dtype=torch.bfloat16)
sc_verify = tinyops.short_conv_verify(
    torch.randn(8, 10240, device="cuda", dtype=torch.bfloat16), sc_res, sc_w, sc_state,
    torch.arange(1, 3, dtype=torch.int64, device="cuda"), sc_valid, 4, 3, activation="silu",
)
b = torch.zeros(1024, device="cuda", dtype=torch.bfloat16)
y = tinyops.layernorm(x, w, b, eps=1e-5)

# GatedRMSNorm（Qwen3.5 GDN 输出）
gate = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
y = tinyops.rmsnorm_silu_mul(x, gate, w, eps=1e-6)

# per-head L2 归一化（Qwen3.5 GDN q/k）
y = tinyops.l2_norm(x, eps=1e-6)

# depthwise 因果 Conv1d + SiLU + 3 路切分（Qwen3.5 GDN 前置）
mixed = torch.randn(2, 128, 8192, device="cuda", dtype=torch.bfloat16)
conv_w = torch.randn(8192, 1, 4, device="cuda", dtype=torch.bfloat16)
q, k, v = tinyops.causal_conv(mixed, conv_w, [2048, 2048, 4096], activation="silu")

# Gated DeltaNet 核心（Qwen3.5 GDN）：padded prefill
q = q.reshape(2, 128, 16, 128)
k = k.reshape(2, 128, 16, 128)
v = v.reshape(2, 128, 16, 128)
a = torch.randn(2, 128, 16, device="cuda", dtype=torch.bfloat16)
b = torch.randn(2, 128, 16, device="cuda", dtype=torch.bfloat16)
a_log = torch.randn(16, device="cuda", dtype=torch.float32)
dt_bias = torch.randn(16, device="cuda", dtype=torch.bfloat16)
state = torch.zeros(2, 16, 128, 128, device="cuda", dtype=torch.float32)
out, state = tinyops.attention_gdn(
    q, k, v, a, b, a_log, dt_bias, initial_state=state, output_state=state
)
# decode（单 token，state pool 原地更新）
q1 = torch.randn(2, 1, 16, 128, device="cuda", dtype=torch.bfloat16)
k1 = torch.randn_like(q1)
v1 = torch.randn_like(q1)
a1 = torch.randn(2, 1, 16, device="cuda", dtype=torch.bfloat16)
b1 = torch.randn_like(a1)
state_indices = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
out1, _ = tinyops.attention_gdn(
    q1, k1, v1, a1, b1, a_log, dt_bias,
    initial_state=state, state_indices=state_indices,
)

# Sigmoid 输出门控（Qwen3.5 full attention）
y = tinyops.sigmoid_gate_mul(x, gate)

# 门控残差（等价 torch.addcmul，支持广播）
residual = torch.randn(1, 128, 1024, device="cuda", dtype=torch.bfloat16)
out = torch.randn(1, 128, 1024, device="cuda", dtype=torch.bfloat16)
gate = torch.randn(1, 1, 1024, device="cuda", dtype=torch.bfloat16)
y = tinyops.gated_residual(residual, out, gate)

# AdaRMSNorm（modulation 最后一维为 3 * hidden：[scale | shift | gate]）
modulation = torch.randn(1, 3 * 1024, device="cuda", dtype=torch.bfloat16)
out, gate = tinyops.adarmsnorm(x, modulation, eps=1e-6)  # gate: (1, 1024)

# RoPE（NeoX rotate-half，q/k 为 (..., heads, head_dim)，cos/sin 为 (..., head_dim)）
q = torch.randn(128, 8, 64, device="cuda", dtype=torch.bfloat16)
k = torch.randn(128, 2, 64, device="cuda", dtype=torch.bfloat16)
cos = torch.ones(128, 64, device="cuda", dtype=torch.float32)
sin = torch.zeros(128, 64, device="cuda", dtype=torch.float32)
q_out, k_out = tinyops.apply_rope(q, k, cos, sin)

# Embedding 查表（weight: (vocab, hidden)，indices: 任意 shape 的 int32/int64）
weight = torch.randn(151936, 4096, device="cuda", dtype=torch.bfloat16)
indices = torch.randint(0, 151936, (128,), device="cuda", dtype=torch.int64)
y = tinyops.embedding(weight, indices)  # -> (128, 4096)

# Linear（GEMM，CUTLASS 后端）：y = x @ weight.T + bias
x = torch.randn(128, 4096, device="cuda", dtype=torch.bfloat16)
weight = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
bias = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
y = tinyops.linear(x, weight, bias)  # -> (128, 4096)

# W8A8 int8 量化 + 融合 SwiGLU 量化 + int8 GEMM
x_q, x_scale = tinyops.quantize_per_token(x)          # x_q: int8 (128, 4096), x_scale: fp32 (128,)
w_q, w_scale = tinyops.quantize_per_channel(weight)   # w_q: int8 (4096, 4096), w_scale: fp32 (4096,)
y_q = tinyops.linear_w8a8(x_q, x_scale, w_q, w_scale, bias, out_dtype=torch.bfloat16)
x_deq = tinyops.dequantize(x_q, x_scale, out_dtype=torch.bfloat16)  # 反量化
gate = torch.randn(128, 4096, device="cuda", dtype=torch.bfloat16)
up = torch.randn(128, 4096, device="cuda", dtype=torch.bfloat16)
act_q, act_scale = tinyops.silu_and_mul_quant(gate, up)  # SwiGLU + per-token int8 量化

# AWQ int4 权重：量化 / 反量化 / W4A16 GEMM / W4A8 GEMM
qw, awq_scales, qzeros = tinyops.quantize_awq_weight(weight, group_size=128)  # int4 AWQ
w_deq = tinyops.awq_dequantize(qw, awq_scales, qzeros)                        # (4096, 4096) bf16
y_w4a16 = tinyops.linear_w4a16(x, qw, awq_scales, qzeros, bias, out_dtype=torch.bfloat16)
xq_g, xs_g = tinyops.quantize_per_token_group_int8(x, 128)  # int8 (128, 4096) + fp32 (128, 32)
y_w4a8 = tinyops.linear_w4a8(
    xq_g, xs_g, qw, awq_scales.float(), qzeros, bias, out_dtype=torch.bfloat16
)

# GQA attention prefill（padded / ragged，causal）
q = torch.randn(1, 8, 1024, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(1, 2, 1024, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn(1, 2, 1024, 128, device="cuda", dtype=torch.bfloat16)
out = tinyops.attention_prefill(q, k, v, is_causal=True)  # -> (1, 8, 1024, 128)

# Paged KV cache decode attention（GQA + split-K，兼容 CUDA Graph）
q1 = torch.randn(1, 8, 128, device="cuda", dtype=torch.bfloat16)
k_cache = torch.randn(64, 2, 16, 128, device="cuda", dtype=torch.bfloat16)  # (num_blocks, Hk, block_size, D)
v_cache = torch.randn(64, 2, 16, 128, device="cuda", dtype=torch.bfloat16)
block_table = torch.arange(32, device="cuda", dtype=torch.int32).reshape(1, 32)
seq_lens = torch.tensor([500], device="cuda", dtype=torch.int32)
out1 = tinyops.attention_decode(q1, k_cache, v_cache, block_table, seq_lens)  # -> (1, 8, 128)

# 视觉 patch embedding（展平 patches 或 2-D 图像）
patches = torch.randn(1024, 3 * 2 * 16 * 16, device="cuda", dtype=torch.bfloat16)
patch_w = torch.randn(1152, 3, 2, 16, 16, device="cuda", dtype=torch.bfloat16)
patch_b = torch.randn(1152, device="cuda", dtype=torch.bfloat16)
h = tinyops.patch_embed(patches, patch_w, patch_b)  # -> (1024, 1152)

# 双线性位置编码 gather
pos_weight = torch.randn(256, 1152, device="cuda", dtype=torch.bfloat16)
indices = torch.randint(0, 256, (4, 1024), device="cuda")
weights = torch.rand(4, 1024, device="cuda")
pos = tinyops.bilinear_pos_embed(pos_weight, indices, weights)  # -> (1024, 1152)

# 视觉 token 注入 / DeepStack 特征注入
text = torch.randn(1, 512, 2048, device="cuda", dtype=torch.bfloat16)
mask = torch.zeros(1, 512, dtype=torch.bool, device="cuda")
mask[0, 10:266] = True
visual = torch.randn(256, 2048, device="cuda", dtype=torch.bfloat16)
text = tinyops.masked_scatter(text, mask, visual)
text = tinyops.deepstack_add(text, mask, visual, inplace=True)

# 3-D interleaved M-RoPE cos/sin（Qwen3-VL / Qwen3.5）
pos_ids = torch.randint(0, 4096, (3, 1, 512), device="cuda")  # (t, h, w) position ids
inv_freq = 1.0 / (10000 ** (torch.arange(0, 128, 2, device="cuda", dtype=torch.float32) / 128))
cos, sin = tinyops.mrope_cos_sin(pos_ids, inv_freq, [24, 20, 20])  # -> (1, 512, 128) fp32

# Qwen3-VL 视觉塔轴向 2-D RoPE（head_dim=72，每个 patch 的 (row, col) 位置）
v_pos = torch.stack(
    [torch.randint(0, 32, (1024,), device="cuda"), torch.randint(0, 32, (1024,), device="cuda")],
    dim=-1,
)
v_inv = 1.0 / (10000 ** (torch.arange(0, 36, 2, device="cuda", dtype=torch.float32) / 36))
v_cos, v_sin = tinyops.vision_rope_cos_sin(v_pos, v_inv)  # -> (1024, 72) fp32

# Qwen3-VL 视觉塔每帧 cu_seqlens + 文本侧 ragged 打包 / 还原
grid_thw = torch.tensor([[1, 2, 2], [2, 2, 3]], device="cuda", dtype=torch.int32)
cu_vision = tinyops.cu_seqlens_from_grid(grid_thw)  # -> [0, 4, 10, 16] int32
x_pad = torch.randn(2, 8, 4096, device="cuda", dtype=torch.bfloat16)
valid = torch.tensor(
    [[False, True, True, True, False, True, True, True], [True, False, True, True, True, True, False, False]],
    device="cuda",
)
packed, row_index, cu_text = tinyops.pack_rows(x_pad, valid)  # packed (11, 4096), cu_text int32 (3,)
restored = tinyops.unpad(packed, row_index, (2, 8))  # invalid 行补 0

# P1 补充：ragged / decode causal_conv、融合 embedding 注入、pi0.5 时间嵌入与 flow update
conv_w = torch.randn(8192, 1, 4, device="cuda", dtype=torch.bfloat16)
cu = torch.tensor([0, 300, 512], device="cuda", dtype=torch.int32)
x_ragged = torch.randn(512, 8192, device="cuda", dtype=torch.bfloat16)
q_r, k_r, v_r = tinyops.causal_conv(x_ragged, conv_w, (2048, 2048, 4096), cu_seqlens=cu)  # (512, C)
state = torch.zeros(8, 8192, 3, device="cuda", dtype=torch.bfloat16)  # (num_slots, C, K-1)
slots = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
x_step = torch.randn(2, 8192, device="cuda", dtype=torch.bfloat16)
q_d, k_d, v_d = tinyops.causal_conv_decode(
    x_step, state, conv_w, (2048, 2048, 4096), state_indices=slots
)
ids = torch.randint(0, 151936, (1, 512), device="cuda")
embed_w = torch.randn(151936, 2048, device="cuda", dtype=torch.bfloat16)
text = tinyops.masked_embedding_lookup(embed_w, ids, mask, visual)  # 单趟查表 + 视觉注入
t = torch.rand(1, device="cuda", dtype=torch.bfloat16)
t_emb = tinyops.sinusoidal_time_embed(t, 1024)  # pi0.5 time MLP 输入 -> (1, 1024)
x_next = tinyops.flow_update(text, torch.randn_like(text), dt=0.1)  # Euler 步 y = x + dt * v

# MoE 层（Qwen4-35B-A3B / Qwen2Moe）：routing -> 分块对齐 -> 重排 -> grouped GEMM -> 归约
num_tokens, hidden, inter, num_experts, topk, block_m = 16, 2560, 512, 64, 8, 64
hidden_states = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
router_w = torch.randn(num_experts, hidden, device="cuda", dtype=torch.bfloat16) * 0.05
w13 = torch.randn(num_experts, 2 * inter, hidden, device="cuda", dtype=torch.bfloat16) * 0.02
w2 = torch.randn(num_experts, hidden, inter, device="cuda", dtype=torch.bfloat16) * 0.02
logits = tinyops.linear(hidden_states, router_w)
weights, ids = tinyops.topk_softmax(logits, topk)
sorted_ids, expert_ids, num_post = tinyops.moe_align_block_size(ids, num_experts, block_m)
xp = tinyops.moe_permute(hidden_states, sorted_ids, topk)
gate_up = tinyops.grouped_gemm(xp, w13, expert_ids, block_m, num_rows=num_post)
act = tinyops.silu_and_mul(gate_up[:, :inter].contiguous(), gate_up[:, inter:].contiguous())
down = tinyops.grouped_gemm(act, w2, expert_ids, block_m, num_rows=num_post)
out = tinyops.moe_sum_reduce(down, weights, sorted_ids, topk, num_tokens)
shared_w13 = torch.randn(2 * inter, hidden, device="cuda", dtype=torch.bfloat16) * 0.02
shared_w2 = torch.randn(hidden, inter, device="cuda", dtype=torch.bfloat16) * 0.02
shared_gate_w = torch.randn(hidden, device="cuda", dtype=torch.bfloat16) * 0.02
shared_gu = tinyops.linear(hidden_states, shared_w13)
shared_act = tinyops.silu_and_mul(shared_gu[:, :inter].contiguous(), shared_gu[:, inter:].contiguous())
shared_out = tinyops.linear(shared_act, shared_w2)
out = out + tinyops.shared_expert_gate(hidden_states, shared_gate_w, shared_out)

# MoE 量化 expert GEMM（W8A8 / AWQ W4A8）：权重按 expert 量化后直接走 int8 Tensor Core
xq, xs = tinyops.quantize_per_token(xp)  # int8 (P, hidden) + fp32 (P,)
w13_q = torch.empty(num_experts, 2 * inter, hidden, dtype=torch.int8, device="cuda")
w13_s = torch.empty(num_experts, 2 * inter, dtype=torch.float32, device="cuda")
for e in range(num_experts):
    w13_q[e], w13_s[e] = tinyops.quantize_per_channel(w13[e])
gu_q = tinyops.grouped_gemm_w8a8(
    xq, xs, w13_q, w13_s, expert_ids, block_m, num_rows=num_post, out_dtype=torch.bfloat16
)
xq_g, xs_g = tinyops.quantize_per_token_group_int8(xp, 128)  # int8 (P, hidden) + fp32 (P, hidden/128)
qw13, ws13, qz13 = zip(*[tinyops.quantize_awq_weight(w13[e], 128) for e in range(num_experts)])
gu_w4 = tinyops.grouped_gemm_w4a8(
    xq_g, xs_g,
    torch.stack(qw13).contiguous(), torch.stack(ws13).float().contiguous(),
    torch.stack(qz13).contiguous(), expert_ids, block_m,
    num_rows=num_post, out_dtype=torch.bfloat16,
)
# W4A16 expert GEMM（scales 与 x 同 dtype）与融合 MoE 前向
xq_16, xs_16 = tinyops.moe_permute_quant(hidden_states, sorted_ids, topk, group_size=128)
gu_w4a16 = tinyops.grouped_gemm_w4a16(
    xp, torch.stack(qw13).contiguous(), torch.stack(ws13).to(torch.bfloat16).contiguous(),
    torch.stack(qz13).contiguous(), expert_ids, block_m,
    num_rows=num_post, out_dtype=torch.bfloat16,
)
out_fused = tinyops.fused_experts(hidden_states, w13, w2, weights, ids, block_m=block_m)
# 融合 router：小 M logits GEMV + 融合门控（sigmoid + 分组 top-k）
router_w = torch.randn(num_experts, hidden, device="cuda", dtype=torch.bfloat16)
logits = tinyops.router_gemv(hidden_states, router_w)
weights_g, ids_g = tinyops.moe_fused_gate(
    logits, topk, scoring_func="sigmoid", num_expert_group=8, topk_group=4,
)

# Qwen4 QSA indexer：Q/K 预处理（GemmaRMSNorm + M-RoPE + 可选 fp8）与 MQA 打分
qk = torch.randn(seq_len, (index_nq + 1) * head_dim, device="cuda", dtype=torch.bfloat16)
positions = torch.randint(0, 4096, (3, seq_len), device="cuda")
cos_sin = torch.randn(4096, rotary_dim, device="cuda")
axis_map = torch.arange(rotary_dim // 2, device="cuda", dtype=torch.int32) % 3
index_weight = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
q_idx = tinyops.qsa_index_q_norm_rope_store(
    qk, positions, cos_sin, axis_map, index_weight, cache_loc,
    key_state, rope_pos, index_nq, rotary_dim, out_dtype=torch.float8_e4m3fn,
)
logits = tinyops.qsa_mqa_logits(q_idx[:1, :4], key_state.view(seq_len, 1, head_dim), row_starts, row_ends)
topk_blocks = tinyops.qsa_topk(logits, row_starts, row_ends, block_topk)
token_indices = tinyops.expand_qsa_block_indices(topk_blocks, query_positions, seq_lens, 4, token_topk)
sparse_out = tinyops.sparse_gqa_prefill(q, k, v, token_indices, cu_seqlens)

# KV FP4（E2M1 + block16 E4M3 scale）与 FP8 / MXFP8 量化
codes, scales = tinyops.quantize_compressed_kv_fp4(kv)
kv_hat = tinyops.dequant_compressed_kv_fp4(codes, scales, torch.bfloat16)
q_fp8, s_fp8 = tinyops.per_token_group_quant_fp8(act, 128, scale_ue8m0=False)
mq, ms = tinyops.mxfp8_group_quant(act)

# Qwen4 融合：QK-Norm+RoPE+gate、mHC 边界、采样器
q_out, k_out, gate = tinyops.fused_qk_gemma_rmsnorm_rope_gate(
    q_gate, k, q_norm_weight, k_norm_weight, cos_sin, positions, 1e-6,
    num_q_heads, num_kv_heads, head_dim, rotary_dim, True, axis_map,
)
normed, mixed = tinyops.fused_hc_mix(x_hc, norm_weight, w_down, w_up, hc)
next_ids = tinyops.fused_sampler(logits, penalty_mask, 1.1, 0.8, topk=64, topp=0.9, seed=42)

# 显式指定 CUDA stream（所有 Python 封装均支持关键字参数 stream=，默认 None 使用当前流）
side_stream = torch.cuda.Stream(device="cuda")
h = tinyops.linear(x, weight, bias, stream=side_stream)
out1 = tinyops.attention_decode(q1, k_cache, v_cache, block_table, seq_lens, stream=side_stream)

# 也可以直接走 PyTorch 算子命名空间
y = torch.ops.tinyops.silu(x)
```

## 平台编译细节

无需 `pip install -e .`：在仓库根目录运行 Python 即可导入 `tinyops`，首次调用算子（或运行测试）时会自动用 `torch.utils.cpp_extension.load` + ninja 编译扩展，产物放在 `build/`，后续为增量构建。修改 C++/CUDA 源码后会自动重编；切换编译器或 CUDA 版本后若报错，删除 `build/` 重新编译即可。如需在任意工作目录导入，可执行 `pip install -e . --no-build-isolation --no-deps`（可编辑安装，扩展仍构建在仓库 `build/`）。

通用要求：

- PyTorch（**CUDA 版**，用于编译 CUDA kernel）
- CUDA Toolkit（`nvcc` 版本需与 PyTorch 的 CUDA 版本匹配）
- `ninja`（`pip install ninja`）
- 支持 C++17 及以上的编译器（Windows 用 MSVC，Ubuntu 用 `g++`）
- 可选：`pytest`（跑测试）、`matplotlib`（跑 docs 里的 benchmark 脚本）
- 可选：CUTLASS（`linear` / `linear_w8a8` 的 CUDA GEMM 后端需要 `3rdparty/cutlass/include`，缺失时自动回退到 naive kernel）

### Windows

1. 安装 **Visual Studio 2022**，勾选「使用 C++ 的桌面开发」工作负载（MSVC v143 + Windows SDK）。
   - 若机器上同时装了更新版本（如 VS 2026），`_ext.py` 会通过 `vswhere` 自动选择 CUDA 兼容的 VS 2022 的 `VsDevCmd.bat`，无需手动切换。
2. 安装与 PyTorch CUDA 版本匹配的 **CUDA Toolkit**（确保 `nvcc` 在 `PATH` 中，或设置 `CUDA_HOME` / `CUDA_PATH` 指向 CUDA 安装目录）。
3. 安装 Python 依赖（PowerShell）：

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu132  # 按本机 CUDA 选择版本
pip install ninja pytest
```

4. 编译并测试：

```powershell
python -c "import tinyops"          # 触发首次编译
python -m pytest -q                 # 运行全部测试
```

可选：手动指定目标架构（PowerShell）：

```powershell
$env:TORCH_CUDA_ARCH_LIST = "8.0;8.6;12.0"
python -m pytest -q
```

### Ubuntu

1. 安装与 PyTorch CUDA 版本匹配的 **CUDA Toolkit** 与 `g++`（版本需被对应 `nvcc` 支持，如 CUDA 11.8 配 g++ 11、CUDA 12.x/13.x 配 g++ 11~13），并确保 `nvcc` 可用：

```bash
export CUDA_HOME=/usr/local/cuda-12.8        # 按实际路径修改
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
```

2. 安装 Python 依赖：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128  # 按本机 CUDA 选择版本
pip install ninja pytest
```

3. 编译并测试：

```bash
python -c "import tinyops"          # 触发首次编译
python -m pytest -q                 # 运行全部测试
```

可选：手动指定目标架构：

```bash
TORCH_CUDA_ARCH_LIST="8.0;8.6;12.0" python -m pytest -q
```

### CUDA 目标架构

- 默认编译 `8.0`（A100）、`8.6`（RTX 30xx / A10）、`12.0`（RTX 50xx / Blackwell），构建时自动过滤本机 torch/nvcc 不支持的架构（例如 CUDA 11.8 会跳过 `12.0`），并为最新的架构附加 `+PTX` 以保持前向兼容。
- 设置 `TORCH_CUDA_ARCH_LIST` 可覆盖默认值（分号或空格分隔，支持 `8.6+PTX` 写法）。

> 已在 Windows（Python 3.12 / torch 2.15+cu132 / CUDA 13.0 / VS 2022）与 Ubuntu 22.04（Python 3.9 / torch 2.1+cu118 / CUDA 11.8 / g++ 11.4）验证构建与测试。

## 测试用例分布

当前共 8505 个用例（silu 78 + rmsnorm 73 + gelu 78 + gelu_tanh 78 + gated_activation 185 + gated_residual 118 + silu_and_mul 79 + sigmoid_gate_mul 117 + layernorm 71 + gemma_rmsnorm 75 + rmsnorm_silu_mul 76 + l2_norm 70 + causal_conv 148 + causal_conv ragged/decode 266 + causal_conv dilation 118 + attention_gdn 107 + linear 169 + attention_prefill 500 + attention_decode 213 + adarmsnorm 67 + apply_rope 126 + embedding 132 + patch_embed 76 + bilinear_pos_embed 62 + masked_scatter 106 + deepstack_add 106 + mrope_cos_sin 58 + vision_rope_cos_sin 48 + pack_rows / unpad 62 + cu_seqlens_from_grid 21 + masked_embedding_lookup 91 + sinusoidal_time_embed 122 + flow_update 192 + quantize 146 + silu_and_mul_quant 62 + linear_w8a8 82 + awq 145 + linear_w4a16 121 + linear_w4a8 87 + moe 296 + grouped_gemm_w8a8 96 + grouped_gemm_w4a8 140 + grouped_gemm_w4a16 118 + moe_fused_gate 63 + router_gemv 69 + moe_permute_quant 74 + fused_experts 68 + grouped_gemma_rmsnorm 91 + hc_mix 99 + hc_combine 163 + fused_hc_head 117 + qwen4_ngram_hash 97 + qwen4_gate 73 + ngram_embedding_gather 259 + short_conv 333 + qsa_indexer 75 + qsa_mqa 51 + sparse_gqa 71 + fp4_kv 33 + fp8_quant 69 + fused_qwen4 110 + fused_norm 110 + fused_qk_rope_kv 108 + rope_kvcache 90 + fused_qk_rope_cache 162 + norm_quant 293 + sampling 213 + merge_state 106 + paged_kv_cache 128 + paged_kv_write 75 + moe_cache 5 + stream 参数 119），覆盖：

- 3 种 dtype（`ngram_embedding_gather` 另含 `float8_e4m3fn` 表与 pinned host / mmap offload 路径）× CPU / CUDA × 多种 shape（含标量、非对齐/尾部路径、大尺寸）
- 极值/空张量/非法输入校验
- CUDA Graph capture/replay、非默认 stream、所有算子显式 `stream=` 参数（结果一致、当前流不被污染、非法类型报错、通过事件计时验证 kernel 确实入队到指定流）

## 完整目录结构

```
tinyops/
├── csrc/
│   ├── include/tinyops/   # 公共头文件（对齐判断/算子声明/激活函数/行归约向量 traits）
│   ├── ops/               # 各算子 C++/CUDA 实现（新增 *.cu 会自动参与构建）
│   └── tinyops.cpp        # TORCH_LIBRARY 算子注册
├── tinyops/
│   ├── _ext.py            # 编译加载扩展（ninja 增量构建、平台/架构适配）
│   └── ops/               # Python 封装
├── tests/                 # pytest 测试
├── benchmark/             # 性能测试脚本、结果表与图表（每算子一个子目录）
│   ├── _bench_common.py   # benchmark 共享工具（计时/峰值带宽与算力屋顶/带宽与 TFLOPS 绘图/结果表）
│   ├── silu/
│   ├── rmsnorm/
│   ├── gelu/
│   ├── gelu_tanh/
│   ├── gated_activation/
│   ├── gated_residual/
│   ├── silu_and_mul/
│   ├── sigmoid_gate_mul/
│   ├── layernorm/
│   ├── gemma_rmsnorm/
│   ├── grouped_gemma_rmsnorm/
│   ├── hc_mix/
│   ├── hc_combine/
│   ├── fused_hc_head/
│   ├── qwen4_ngram_hash/
│   ├── qwen4_gate/
│   ├── ngram_embedding_gather/
│   ├── short_conv/
│   ├── rmsnorm_silu_mul/
│   ├── l2_norm/
│   ├── causal_conv/
│   ├── causal_conv_decode/
│   ├── attention_gdn/
│   ├── linear/
│   ├── linear_w8a8/
│   ├── linear_w4a16/
│   ├── linear_w4a8/
│   ├── quantize/
│   ├── attention_prefill/
│   ├── attention_decode/
│   ├── patch_embed/
│   ├── bilinear_pos_embed/
│   ├── masked_scatter/
│   ├── deepstack_add/
│   ├── mrope_cos_sin/
│   ├── masked_embedding_lookup/
│   ├── sinusoidal_time_embed/
│   ├── flow_update/
│   ├── vision_rope_cos_sin/
│   ├── pack_rows/
│   ├── unpad/
│   ├── cu_seqlens_from_grid/
│   ├── adarmsnorm/
│   ├── apply_rope/
│   ├── embedding/
│   ├── topk_softmax/
│   ├── shared_expert_gate/
│   ├── moe_align_block_size/
│   ├── moe_permute/
│   ├── grouped_gemm/
│   ├── grouped_gemm_w8a8/
│   ├── grouped_gemm_w4a8/
│   ├── grouped_gemm_w4a16/
│   ├── moe_fused_gate/
│   ├── router_gemv/
│   ├── moe_permute_quant/
│   ├── fused_experts/
│   ├── qsa_indexer/
│   ├── qsa_mqa/
│   ├── sparse_gqa/
│   ├── fp4_kv/
│   ├── fp8_quant/
│   ├── fused_qwen4/
│   ├── fused_norm/
│   ├── fused_qk_rope_kv/
│   ├── rope_kvcache/
│   ├── fused_qk_rope_cache/
│   ├── sampling/
│   ├── merge_state/
│   ├── paged_kv_cache/
│   ├── moe_sum_reduce/
│   └── moe_topk_sum/
├── 3rdparty/
│   └── cutlass/           # 可选 CUTLASS 源码（linear 的 CUDA GEMM 后端）
└── docs/                  # 算子文档与规划
    ├── details.md         # 本文件：详细说明 / 示例 / 编译细节 / 测试分布 / 目录结构
    ├── roadmap.md         # pi0.5 算子优先级与 hpc-ops / phyai 规划算子清单
    ├── silu/
    ├── rmsnorm/
    ├── gelu/
    ├── gelu_tanh/
    ├── gated_activation/
    ├── gated_residual/
    ├── silu_and_mul/
    ├── sigmoid_gate_mul/
    ├── layernorm/
    ├── gemma_rmsnorm/
    ├── grouped_gemma_rmsnorm/
    ├── hc_mix/
    ├── hc_combine/
    ├── fused_hc_head/
    ├── qwen4_ngram_hash/
    ├── qwen4_gate/
    ├── ngram_embedding_gather/
    ├── short_conv/
    ├── qsa/
    ├── fp4_kv/
    ├── fp8_quant/
    ├── fused_qwen4/
    ├── fused_norm/
    ├── fused_qk_rope_kv/
    ├── rope_kvcache/
    ├── fused_qk_rope_cache/
    ├── sampling/
    ├── merge_state/
    ├── paged_kv_cache/
    ├── rmsnorm_silu_mul/
    ├── l2_norm/
    ├── causal_conv/
    ├── causal_conv_decode/
    ├── attention_gdn/
    ├── linear/
    ├── linear_w8a8/
    ├── linear_w4a16/
    ├── linear_w4a8/
    ├── awq/
    ├── quantize/
    ├── attention_prefill/
    ├── attention_decode/
    ├── patch_embed/
    ├── bilinear_pos_embed/
    ├── masked_scatter/
    ├── deepstack_add/
    ├── mrope_cos_sin/
    ├── masked_embedding_lookup/
    ├── sinusoidal_time_embed/
    ├── flow_update/
    ├── vision_rope_cos_sin/
    ├── pack_rows/
    ├── cu_seqlens_from_grid/
    ├── adarmsnorm/
    ├── apply_rope/
    ├── embedding/
    ├── topk_softmax/
    ├── shared_expert_gate/
    ├── moe_align_block_size/
    ├── moe_permute/
    ├── grouped_gemm/
    ├── grouped_gemm_w8a8/
    ├── grouped_gemm_w4a8/
    ├── grouped_gemm_w4a16/
    ├── moe_fused_gate/
    ├── router_gemv/
    ├── moe_permute_quant/
    ├── fused_experts/
    ├── moe_sum_reduce/
    └── moe_topk_sum/
```
