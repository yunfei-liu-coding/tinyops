# qwen4_ngram_hash 算子

## 算子定义

Qwen4 PLE（Per-Layer Embedding）n-gram 哈希：把每个 token 的 3-token 上下文窗口 `(t0, t1, t2)`（旧 → 新）映射为 16 个 int64 嵌入 id（8 个 2-gram head + 8 个 3-gram head）。语义对齐 sglang `kernels/ops/embeddings/qwen4_ngram.py::fused_qwen4_ngram_hash` 与 `qwen4_exp.py::Qwen4ExpNGramEmbedding._hash_contexts`：

```
p1 = eos if t1 == eos else t1
p2 = eos if (t0 == eos or t1 == eos) else t0
mixed2 = (t2 * multipliers[0]) ^ (p1 * multipliers[1])      # 2-gram，heads 0..7
mixed3 = mixed2 ^ (p2 * multipliers[2])                     # 3-gram，heads 8..15
id[h]  = torch.remainder(mixed, vocab_sizes[h]) + offsets[h]
```

- 乘法与异或按 int64 二进制补码回绕（mod 2^64）
- `torch.remainder` 为非负取模（`vocab_sizes[h] > 0` 时 `0 <= remainder < vocab_sizes[h]`），因此 id 落在 `[offsets[h], offsets[h] + vocab_sizes[h])`
- `multipliers` 由模型初始化时用 splitmix64 生成（`_build_layer_multipliers`：3 个奇数乘子，上界 `max_long // vocab_size // 2 * 2 + 1` 保证正常词表范围内 `token * multiplier` 不溢出 int64）；本算子接收已生成的 multipliers
- `vocab_sizes` / `offsets` 为每个 head 的词表大小（从 `ngram_vocab_size_base≈20M` 起的连续质数）与累计偏移（`_build_head_vocab_and_offsets`）
- eos 处理：`t1 == eos` 时 2-gram 的历史位与 3-gram 的两级历史位都置为 eos；`t0 == eos` 时仅 3-gram 的两级历史位置为 eos；当前 token `t2` 是否为 eos 不影响掩码
- 支持设备：CPU、CUDA
- 输入 `contexts`：contiguous int64 张量，shape `(tokens, 3)`
- 输入 `multipliers`：contiguous int64 张量，shape `(3,)`
- 输入 `vocab_sizes`：contiguous int64 张量，shape `(16,)`，每个值必须 > 0（CPU 路径校验；CUDA 路径为保持无 host 同步不检查数值）
- 输入 `offsets`：contiguous int64 张量，shape `(16,)`
- `eos_token_id`：int64 标量
- 输出：新分配的 `(tokens, 16)` int64 张量，device 与 `contexts` 相同；输入不被修改
- 用途：Qwen4 PLE 每个 `ple_layer_ids` 层在 `ngram_embedding_gather` 之前计算 16 个 n-gram id；`tokens == 0` 返回空 `(0, 16)` 张量

## 接口

- C++/CUDA 实现：[csrc/ops/qwen4_ngram_hash.cu](../../csrc/ops/qwen4_ngram_hash.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)
  - `torch.ops.tinyops.qwen4_ngram_hash(Tensor contexts, Tensor multipliers, Tensor vocab_sizes, Tensor offsets, int eos_token_id) -> Tensor`
- Python 封装：[tinyops/ops/qwen4_ngram_hash.py](../../tinyops/ops/qwen4_ngram_hash.py)
  - `tinyops.qwen4_ngram_hash(contexts, multipliers, vocab_sizes, offsets, eos_token_id, *, stream=None) -> ids`
- 相关算子：`embedding`（[docs/embedding](../embedding/README.md)）、`grouped_gemma_rmsnorm`（[docs/grouped_gemma_rmsnorm](../grouped_gemma_rmsnorm/README.md)）

## 设计思路

- **校验**：`contexts` 为 CPU/CUDA、int64、contiguous、2-D 且第 1 维为 3；`multipliers` / `vocab_sizes` / `offsets` 为 int64、contiguous、与 `contexts` 同设备且元素数分别为 3 / 16 / 16；CPU 路径检查 `vocab_sizes` 全部 > 0；`tokens == 0` 直接返回空张量。
- **数值实现**：乘法与异或使用 `uint64_t` 回绕（无符号溢出为定义良好的 mod 2^64 运算），随后按有符号 int64 做取余并把负余数补正为 `torch.remainder` 的非负结果，再与 `offsets` 相加；CPU 与 CUDA 逻辑完全一致。
- **CUDA Kernel**：一个线程负责一个输出 id，连续 16 个线程覆盖同一 token 的 16 个 head（int64 写合并为 128B 事务，3-token 上下文由同组 16 个 lane 从 L1 广播读取）；`multipliers`（3 个）、`vocab_sizes` 与 `offsets`（各 16 个）每 block 加载到 shared memory 一次；grid-stride 循环（`NumBlocks` 封顶 65535 个 block）支持超长 token 数；使用 `CUDAGuard` + 当前 stream，无 host 同步，兼容 CUDA Graph。
- **与 sglang Triton kernel 的关系**：Triton 的 `%` 对负值按有符号取余，本实现按 PyTorch eager 参考路径的 `torch.remainder`（非负取模）定义；在正常 Qwen4 配置下 multipliers 的上界保证 `token * multiplier` 不溢出 int64，`mixed` 恒非负，两者逐位一致；对任意 int64 输入本实现与 PyTorch 参考实现逐位一致。

## 测试

[tests/test_qwen4_ngram_hash.py](../../tests/test_qwen4_ngram_hash.py)（共 97 个用例）覆盖：

- `2 device × 2 组 eos × 12 组 tokens`（`0/1/2/7/15/16/17/64/255/256/257/1024`）：与 PyTorch 参考逐位一致，校验 shape/dtype/device/contiguous、id 落在 `[offset, offset + vocab)`、输入未被修改
- 8 种 eos 位置组合（无 eos / t0 / t1 / t2 / t0+t1 / t0+t2 / t1+t2 / 全 eos）与显式公式逐 head 核对
- 极值与回绕：大乘子导致负 `mixed`（floor-mod）、int64 极值上下文/乘子、`vocab_size == 1`、负乘子
- 4 组序列配置：与 sglang 全序列 `_shift_right_ignore_eos` + `_hash_contexts` 路径逐位一致（验证 3-token 窗口与全序列路径的等价性）
- Qwen4 真实配置：splitmix64 `layer_multipliers` + 质数 `vocab_sizes` / `offsets`（base=20M，layer 0 / 3），64 / 4096 tokens
- 头部依赖：`t0` 与 `multipliers[2]` 仅影响 3-gram heads（8..15），`t1` / `t2` 影响全部 16 heads
- 非法输入校验：dtype / 连续性 / 维度 / 列数 / 参数长度 / `vocab_sizes > 0` / 设备不匹配
- `torch.ops.tinyops.qwen4_ngram_hash` 命名空间直调
- CUDA Graph capture / 多次 replay（3 组 tokens）、非默认 CUDA stream、超过 65535-block 网格上限的 grid-stride（1,100,000 tokens）、`tests/test_stream_arg.py` 显式 `stream=` 用例（默认流与侧流逐位一致）

## Benchmark

- 设备：`NVIDIA GeForce RTX 3080 Ti`（80 SM，12 GB，912.1 GB/s）
- 形状：`contexts (tokens, 3)` int64，16 heads，`ngram_vocab_size_base = 20,000,000`，`eos_token_id = 151645`
- 扫描：`tokens ∈ {1, 8, 32, 128, 512, 2048, 8192, 32768, 131072, 262144}`，与 PyTorch eager 参考实现（3 次 int64 乘法 + 异或 + 16 次 `torch.remainder` + `stack`）对比
- 指标：访存量 `(tokens * 3 + 35 + tokens * 16) * 8` 字节（读 contexts + 写 ids + 35 个 int64 参数）；纯整数算子，FLOPs 记为 0

![qwen4_ngram_hash benchmark](../../benchmark/qwen4_ngram_hash/benchmark.png)

完整数据见 [benchmark_results.md](../../benchmark/qwen4_ngram_hash/benchmark_results.md)，关键尺寸：

| tokens | tinyops (ms) | tinyops GB/s | torch (ms) | torch GB/s | speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0080 | 0.1 | 0.4046 | 0.0 | 50.64x |
| 128 | 0.0067 | 2.9 | 0.4112 | 0.0 | 60.97x |
| 2,048 | 0.0073 | 42.5 | 0.4108 | 0.8 | 56.09x |
| 32,768 | 0.0150 | 333.1 | 0.4203 | 11.9 | 28.10x |
| 131,072 | 0.0414 | 481.1 | 0.5129 | 38.8 | 12.39x |
| 262,144 | 0.0744 | 535.7 | 0.8492 | 46.9 | 11.42x |

- 单 kernel 比 PyTorch eager 快 11.4–68.4x；`tokens <= 2048` 由 launch 开销主导（约 6–8 µs），torch 参考需启动十余个小 kernel（约 0.4 ms）；`tokens >= 131072` 时写 16 个 int64 id 成为主要带宽来源，达到 481–536 GB/s（约 53–59% HBM 峰值，受 64-bit 取模指令吞吐影响）。

### 复现

```bash
python benchmark/qwen4_ngram_hash/benchmark.py
```

## 示例

```python
import torch
import tinyops

T = 32
contexts = torch.randint(0, 151936, (T, 3), dtype=torch.int64, device="cuda")
contexts[0] = torch.tensor([151645, 10, 20], dtype=torch.int64, device="cuda")
multipliers = torch.tensor(
    [0x1A2B3C4D5E6F7789, 0x2B3C4D5E6F778899, 0x3C4D5E6F778899AB],
    dtype=torch.int64,
    device="cuda",
)
vocab_sizes = torch.full((16,), 20_000_000, dtype=torch.int64, device="cuda")
offsets = torch.arange(16, dtype=torch.int64, device="cuda") * 20_000_000
ids = tinyops.qwen4_ngram_hash(contexts, multipliers, vocab_sizes, offsets, eos_token_id=151645)
# ids: (T, 16) int64，可直接用于 n-gram embedding 查表
```
