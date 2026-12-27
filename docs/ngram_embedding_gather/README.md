# ngram_embedding_gather 算子

## 算子定义

Qwen4 PLE（Per-Layer Embedding）n-gram 嵌入查表 + TP 分片掩码 + 缩放 + 16 head 拼接，语义对齐 sglang `Qwen4ExpNGramEmbedding` 的查表路径：

```python
embeddings = ngram_embedding(lookup_ids)          # (..., 16, head_dim)，越界 id 对应行全 0
embeddings = embeddings * ngram_embedding.weight_scale
embeddings = embeddings.flatten(start_dim=-2)     # (..., 16 * head_dim)
```

其中：

- `ids` 最后一维为 head 数（Qwen4 为 16），每个 id 是该 head 在全局词表中的 id；`head_dim = ple_embed_dim / 16 = 2560 / 16 = 160`
- 本 rank 的 TP 分片范围为 `[vocab_start, vocab_end)`：范围内 id 读取 `weight[id - vocab_start]`，范围外（其他 rank 的分片）输出全 0 行
- `weight_scale` 为 per-tensor 缩放（fp8/量化表反量化或普通缩放）：`float(weight) * weight_scale` 在 fp32 中计算后一次性舍入回输出 dtype
- **fp8 表**：`weight` 可为 `float8_e4m3fn`（sglang `ple_embedding_dtype="float8_e4m3fn"`），查表后反量化为 `bfloat16` 输出（对齐 sglang `output_dtype=torch.bfloat16`）；`e4m3` 的 3 位尾数可精确表示为 bf16，fp32 乘 `weight_scale` 后舍入一次与 sglang 先 cast bf16 再乘 bf16 标量 `weight_scale` 逐位一致
- **host offload 表**：`weight` 可位于 CPU 而 `ids` 位于 CUDA（用于把大表放在主机内存 / mmap 文件）：
  - **pinned host 表**（`weight.is_pinned()`）：CUDA kernel 通过 UVA 直接零拷贝读取主机行，单 kernel、无 host 同步、兼容 CUDA Graph；
  - **pageable / mmap 文件表**：Python 封装在 host 侧只把 `ids` 实际引用的分片内行 gather 到 pinned 内存、搬到设备形成紧凑表并重映射 ids（分片外 id 映射为 `-1` 仍输出 0 行），对应 sglang `Qwen4ExpPinnedHostEmbedding._stage_rows`；此路径包含一次 host 同步，适用于 prefill 规模查表，不能在 CUDA Graph capture 中使用（直接调用 `torch.ops.tinyops.ngram_embedding_gather` 传入非 pinned CPU 表时，仅当设备支持 pageable memory access 才会直读，否则报错提示）；
  - `ids` 在 CPU 时 `weight` 可为任意 CPU 张量（含 `torch.from_file` 的 mmap 视图），输出也在 CPU
- 输出布局是 16 个 head 的 **拼接**（`flatten(-2)`，即 `(..., head, head_dim)` 展平为 `(..., head * head_dim)`），不是求和；sglang 中后续的跨 rank 归约是 TP all-reduce 通信（由 `torch.distributed` 完成），不属于本算子
- 支持设备：CPU、CUDA（含 CPU 表 + CUDA ids 的 offload 路径）
- 输入 `weight`：contiguous `(num_rows, head_dim)`，dtype `float32` / `float16` / `bfloat16` / `float8_e4m3fn`，位于 CPU 或 CUDA；`num_rows >= vocab_end - vocab_start`（允许尾部 padding 行）
- 输入 `ids`：contiguous int32 / int64，至少 1 维，最后一维为 heads（`> 0`）；支持任意 leading dim（如 `(T, 16)`、`(B, S, 16)`、1-D `(16,)`）；与 `weight` 同设备，或为 CUDA 且 `weight` 在 CPU（offload）
- 输入 `vocab_start` / `vocab_end`：`vocab_start >= 0`、`vocab_end >= vocab_start`、`vocab_end - vocab_start <= num_rows`
- 输入 `weight_scale`：float，默认 `1.0`
- 输出：新分配的 contiguous 张量，shape `ids.shape[:-1] + (heads * head_dim,)`，device 与 `ids` 相同；dtype 为 `weight.dtype`（`float8_e4m3fn` 表输出 `bfloat16`）；`weight` / `ids` 不被修改
- `ids.numel() == 0`（如 `(0, 16)`）返回空输出

## 接口

- C++/CUDA 实现：[csrc/ops/ngram_embedding_gather.cu](../../csrc/ops/ngram_embedding_gather.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.ngram_embedding_gather(Tensor weight, Tensor ids, int vocab_start, int vocab_end, float weight_scale) -> Tensor`
- Python 封装：[tinyops/ops/ngram_embedding_gather.py](../../tinyops/ops/ngram_embedding_gather.py)
  - `tinyops.ngram_embedding_gather(weight, ids, vocab_start, vocab_end, weight_scale=1.0, *, stream=None) -> out`
- 相关算子：`qwen4_ngram_hash`（生成 ids，[docs/qwen4_ngram_hash](../qwen4_ngram_hash/README.md)）、`embedding`（[docs/embedding](../embedding/README.md)）、`masked_embedding_lookup`（[docs/masked_embedding_lookup](../masked_embedding_lookup/README.md)）

## 设计思路

- **校验**：`weight` 2-D、`head_dim > 0`、dtype ∈ {f32, f16, bf16, float8_e4m3fn}、contiguous、CPU/CUDA；`ids` int32/int64、contiguous、维度 ≥ 1、末维 > 0；设备规则为 `ids` CPU 时 `weight` 必须在 CPU，`ids` CUDA 时 `weight` 可在同设备 CUDA 或在 CPU（offload）；`vocab_start >= 0`、`vocab_end >= vocab_start`、`vocab_end - vocab_start <= weight.size(0)`；`ids.numel() == 0` 直接返回空输出。
- **CUDA Kernel**：把输出看作 `rows = ids.numel()` 行、每行 `head_dim` 个元素（每个 id 对应输出中的一行，连续 16 个 head 的行在输出中自然连续，展平布局天然成立）；一个 block 处理一行（grid-stride，上限 65535，支持超长 token 数）：
  - block 读入 id 后判断是否在 `[vocab_start, vocab_end)`：越界时整行写 0，否则定位源行 `weight[id - vocab_start]`；
  - f32/f16/bf16 表：对齐条件满足（`head_dim % kElems == 0` 且源行 / 目标行 16 字节对齐）时用 `RowVecTraits<scalar_t>` 128-bit 向量化拷贝，否则标量路径；每个元素在 fp32 中乘 `weight_scale` 后 cast 回 `scalar_t`；
  - fp8 表：设备表满足 `head_dim % 8 == 0` 且 16B 对齐时向量化路径每次读 8 个 `float8_e4m3fn`（一个 `uint64_t`）、转 fp32 乘 `weight_scale` 后打包为 8 个 bf16（128-bit 写），否则标量路径；`float8_e4m3fn` 的位运算转换来自 `c10::Float8_e4m3fn`，不依赖 sm_89+ 原生 fp8 指令；
  - 主机 pinned 表（`weight.is_cpu()` 且 `is_pinned()`）：同一 kernel 直接解引用 UVA 主机指针，强制标量路径（避免对主机映射内存做宽向量访问）；非 pinned 主机表在设备不支持 `cudaDevAttrPageableMemoryAccess` 时由 C++ 校验报错；
  - 使用 `CUDAGuard` + 当前 stream，`TINYOPS_CHECK_CUDA_ERROR(cudaGetLastError())`，无 host 同步，兼容 CUDA Graph。
- **CPU 路径**：逐行判断范围、拷贝并做 fp32 缩放后 cast（含 fp8 → bf16 路径），与 CUDA 逐位一致（含越界全 0）；直接支持 mmap 文件映射的 CPU 表。
- **Python offload staging（pageable / mmap 表 + CUDA ids）**：在 host 侧把 `ids` 拷回 CPU（同步一次），筛出分片内 id 并 `torch.unique` 得到被引用的行集合，按字节（`view(torch.uint8)`，兼容 fp8）gather 到 pinned 内存后搬到设备，同时把原始 ids 重映射为紧凑表下标（分片外为 `-1`），再调用同一 kernel；当前 stream 为显式 `stream=` 时整个 staging 与 kernel 都在该 stream 上执行。
- **与 sglang 的关系**：sglang 通过 `VocabParallelEmbedding`（`masked_input` 将分片外 id 置 0）+ 乘法 + `flatten` 实现，fp8 表由 `output_dtype=torch.bfloat16` 反量化；host offload 通过 `Qwen4ExpPinnedHostEmbedding`（pinned 表 Triton 直读；pageable/mmap 表 `_stage_rows` 按需暂存）。本算子把查表/掩码/缩放/展平融合为单 kernel，并把 fp8 反量化、pinned 直读与 pageable staging 一并覆盖。

## 测试

[tests/test_ngram_embedding_gather.py](../../tests/test_ngram_embedding_gather.py)（共 259 个用例）覆盖：

- `2 device × 3 dtype × 8 组 (rows, head_dim, ids_shape)`：`head_dim ∈ {1, 7, 8, 16, 32, 64, 160, 257}`、`ids` 含 `(3,16)`、`(5,16)`、`(0,16)`、`(256,16)`、`(2,3,4)`、`(16,)`、`(1,1)`，id 含负数与越界值；与 PyTorch 参考逐位一致（`torch.equal`）、shape/dtype/device/contiguous、输入未被修改
- `2 device × 3 dtype × 4 weight_scale × 4 (vocab_start, vocab_end)`（含空分片 `(20,20)`、边界 id `start-1 / start / end-1 / end`）：逐位一致
- int32 `ids`：`2 device × 3 dtype`
- **fp8 表**：`2 device × 6 head_dim × 3 weight_scale`（`head_dim ∈ {1,7,8,16,160,257}`，覆盖向量化/标量路径）、`2 device × 5 组分片/形状`（含空分片、空 ids、多 leading dim）、`4 dtype × int32 ids`（CUDA）；输出恒为 `bfloat16`，与逐位参考一致且不修改输入
- **pinned host 表 + CUDA ids**：`4 dtype × 3 head_dim × 2 scale`（UVA 直读）、`4 dtype × int32 ids`、`bf16/fp8` CUDA Graph capture/replay（更换 ids 多次 replay）、`tokens=70,000` 超 65535-block grid-stride（分块校验）
- **pageable / mmap 表 + CUDA ids**：`4 dtype × 4 组分片/形状`（含空分片、空 ids）与 `4 dtype × int32 ids` 走 host staging，输出在 CUDA 且逐位一致；`torch.from_file(shared=True)` 文件映射表在 CPU ids 与 CUDA ids（staging）下均正确；直接 `torch.ops` 调用 pageable 表在非 HMM 设备上报 `pageable CPU weight` 错误（HMM 设备则结果一致）
- 非法输入校验：weight dtype / 连续性 / 维度 / `head_dim == 0`、ids dtype / 连续性 / 维度 / 末维为 0、`vocab_start < 0`、`vocab_end < vocab_start`、分片超过表行数、设备不匹配（CUDA weight + CPU ids）
- `torch.ops.tinyops.ngram_embedding_gather` 命名空间直调
- CUDA Graph capture / 多次 replay（`tokens ∈ {1, 64}`，设备表）
- 非默认 CUDA stream、超过 65535-block 的 grid-stride（`tokens=1,100,000`, `head_dim=1`，分块严格校验）、`tests/test_stream_arg.py` 显式 `stream=` 用例（设备表 / fp8 / pinned host / pageable staging 共 4 个）

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，912.1 GB/s）
- 形状：16 heads、`head_dim=160`、表 `1,000,000` 行（单 TP 分片）、`weight_scale=0.5`、int64 ids，`tokens ∈ {1, 8, 32, 128, 512, 2048, 8192}`，dtype `float32` / `float16` / `bfloat16` / `float8_e4m3fn`（fp8 表读 1 字节、写 bf16）
- 对比：PyTorch `(weight[ids].float() * weight_scale).to(out_dtype).flatten(-2)`（输出逐位一致）
- 指标：访存量 `tokens*16*8 + tokens*16*160*weight_elem_size + tokens*16*160*out_elem_size`（读 ids、读 gather 行、写输出）；纯 gather/scale 算子，FLOPs 记为 0

![ngram_embedding_gather benchmark](../../benchmark/ngram_embedding_gather/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/ngram_embedding_gather/benchmark_results.md)。

关键尺寸：

| dtype | tokens=1 (ms) | tokens=128 (ms) | tokens=2,048 (ms) | tokens=8,192 (ms) | tokens=8,192 GB/s | speedup（1 / 8,192） |
|---|---:|---:|---:|---:|---:|---:|
| float32 | 0.0064 | 0.0066 | 0.0562 | 0.2102 | 803.0 | 2.82x / 1.99x |
| float16 | 0.0067 | 0.0062 | 0.0354 | 0.1209 | 702.3 | 4.45x / 5.62x |
| bfloat16 | 0.0083 | 0.0071 | 0.0349 | 0.1199 | 708.3 | 4.91x / 5.63x |
| float8_e4m3fn | 0.0069 | 0.0065 | 0.0368 | 0.1236 | 517.5 | 5.23x / 5.28x |

- 单 kernel 比 PyTorch `weight[ids] * scale` + `flatten` 快 1.9–7.5x；`tokens <= 128` 由 launch 开销主导（约 6–8 µs），torch 参考约 0.016–0.049 ms。
- 大尺寸下 f32/f16/bf16 输出写回与随机行读取达到 702–803 GB/s（约 77–88% HBM 峰值）；fp8 表读 1 字节、写 2 字节 bf16，达 517.5 GB/s（5.28x 加速，反量化 + 打包为 128-bit bf16 写）；`head_dim=160` 为 8 的倍数且行对齐时走向量化 gather + scale + store。
- host offload（pinned 直读 / pageable staging）仅做正确性与 CUDA Graph 覆盖，未纳入上表带宽对比（受 PCIe 与 host 内存带宽限制）。

### 复现

```bash
python benchmark/ngram_embedding_gather/benchmark.py
```

## 示例

```python
import torch
import tinyops

T, heads, head_dim = 32, 16, 160
weight = torch.randn(1_000_000, head_dim, device="cuda", dtype=torch.bfloat16)
ids = torch.randint(0, 1_000_000, (T, heads), dtype=torch.int64, device="cuda")
emb = tinyops.ngram_embedding_gather(weight, ids, 0, 1_000_000, weight_scale=0.5)
# emb: (T, 16 * 160) = (T, 2560), bfloat16

# fp8 table (Qwen4 PLE checkpoint dtype): dequantized to bfloat16
weight_fp8 = weight.to(torch.float8_e4m3fn)
emb_fp8 = tinyops.ngram_embedding_gather(weight_fp8, ids, 0, 1_000_000, weight_scale=0.5)
# emb_fp8.dtype == torch.bfloat16

# Pinned host offload table: zero-copy UVA read from the CUDA kernel
weight_pinned = weight.cpu().pin_memory()
emb_host = tinyops.ngram_embedding_gather(weight_pinned, ids, 0, 1_000_000, weight_scale=0.5)

# Pageable / mmap file-backed table: wrapper stages only referenced rows
mmap_view = torch.from_file("ple_table.bin", shared=True, size=weight.numel() * 2,
                            dtype=torch.uint8).view(torch.bfloat16).view_as(weight.cpu())
emb_mmap = tinyops.ngram_embedding_gather(mmap_view, ids, 0, 1_000_000, weight_scale=0.5)
```
