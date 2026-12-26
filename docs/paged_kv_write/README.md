# paged_kv_write 算子

## 算子定义

将多层 K/V token 批量 scatter 写入 paged KV cache（一次 kernel 启动写完全部层）：

```
for i in range(len(ks)):                # layer_ids[i] 为 cache 中的层索引
    for t in range(T):
        phys = block_ids[t]; off = offsets[t]
        k_cache[layer_ids[i], phys, :, off, :] = ks[i][t]
        v_cache[layer_ids[i], phys, :, off, :] = vs[i][t]
```

- `k_cache` / `v_cache`：contiguous `(num_layers, num_blocks, Hk, block_size, D)`，float32 / float16 / bfloat16，CPU 或 CUDA，原地更新
- `ks` / `vs`：`len(ks)` 个 contiguous `(T, Hk, D)` 张量列表，与 cache 同 dtype / device，所有条目共享 `T`
- `layer_ids`：每个 `ks[i]` / `vs[i]` 对应的 cache 层索引（`[0, num_layers)`），省略时取 `0..len(ks)-1`
- `block_ids` / `offsets`：contiguous int32 / int64 `(T,)`，每 token 的物理块号与块内槽位（CUDA 不逐元素检查范围，保持 CUDA Graph 兼容；CPU 检查并报错）
- K 与 V、所有层都由同一次 kernel 启动完成；`len(ks) > 32` 时按 32 层分块（每块一次启动）；`T == 0` 或空列表为 no-op

## 接口

- C++/CUDA 实现：[csrc/ops/paged_kv_write.cu](../../csrc/ops/paged_kv_write.cu)
- 注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，`torch.ops.tinyops.paged_kv_write(Tensor k_cache, Tensor v_cache, Tensor[] ks, Tensor[] vs, int[] layer_ids, Tensor block_ids, Tensor offsets) -> ()`
- Python 封装：[tinyops/ops/paged_kv_write.py](../../tinyops/ops/paged_kv_write.py)，`tinyops.paged_kv_write(k_cache, v_cache, ks, vs, block_ids, offsets, *, layer_ids=None, stream=None)`
- 配套算子：[attention_decode](../attention_decode/README.md) 的 `k_new` / `v_new` 参数：decode 注意力直接读取当前 token 的 K/V，使本算子的写入可以延迟到步末统一 flush

## 设计思路

- **CUDA**：所有 `(layer, token, head, d)` 展平为一维 16B 向量索引（`kVec = 16 / sizeof(T)`，fp32 为 4、fp16/bf16 为 8），每线程同时拷贝 K 和 V 各一个向量（`uint4`）；`head_dim % kVec != 0` 或指针未 16B 对齐时退化为逐元素路径（同一模板 `if constexpr`）。
  - 参数结构体按值传入（含最多 32 层的源指针与层索引，~700 B），无额外 H2D 拷贝、无临时分配；
  - grid 上限 65535 时用 grid-stride 循环，任意 `T` 都正确；
  - 典型 decode 形状（8 层 × T=1 × Hk=2 × D=128 bf16）总共 256 个 16B 向量，仅 1 个 block 256 线程。
- **CPU**：逐层逐 token 逐 head 用 `std::memcpy` 按行拷贝（位精确），并检查 `block_ids` / `offsets` 范围。
- 支持非默认 stream 与 CUDA Graph capture/replay（指针与索引张量在图内地址固定）。

## 测试

[tests/test_paged_kv_write.py](../../tests/test_paged_kv_write.py) 覆盖（共 75 个用例）：

- 4 种形状（decode 单 token 8 层、多 token、GQA、单层）× 3 dtype × CPU / CUDA，与逐层 `cache[lid][block_ids, :, offsets, :] = k` 参考逐位一致
- 省略 `layer_ids`、`block_ids` / `offsets` 的 int32 / int64 组合、非 16B 对齐 `head_dim`（标量路径）、40 层（超过 32 层分块）、`T = 0` / 空列表
- CPU 越界 block id / offset 报错；输入校验（维度、形状、dtype、设备、contiguous、layer id 越界、索引长度）
- `torch.ops.tinyops.paged_kv_write`、CUDA Graph（replay 前修改 cache / ks / vs / block_ids / offsets）、非默认 stream

## Benchmark

脚本：[benchmark/paged_kv_write/benchmark.py](../../benchmark/paged_kv_write/benchmark.py)，结果：[benchmark_results.md](../../benchmark/paged_kv_write/benchmark_results.md)。

配置：8 层、`Hk = 2`、`head_dim = 128`、`block_size = 16`（Qwen3.5-4B full-attention），RTX 3080 Ti；基线为逐层两次 torch 高级索引赋值（每层 K/V 各一次 kernel，共 16 次）；`per-layer` 为融合算子按层调用 8 次（对比启动开销）。

| tokens | bf16 fused (ms) | bf16 per-layer (ms) | bf16 torch scatter (ms) | 加速 |
|---:|---:|---:|---:|---:|
| 1 | 0.0105 | 0.0632 | 0.4638 | 44.0x |
| 16 | 0.0121 | 0.0628 | 0.4417 | 36.6x |
| 64 | 0.0086 | 0.0523 | 0.4332 | 50.7x |
| 256 | 0.0147 | 0.0522 | 0.3969 | 27.0x |
| 1024 | 0.0273 | 0.0655 | 0.3491 | 12.8x |

- torch 基线耗时主要来自 16 次高级索引赋值的 CPU 侧索引构造与启动开销（~0.35–0.46 ms/步），融合为单次启动后降到 ~0.01 ms（decode），是 Qwen3.5 eager decode 提速的主要来源之一。
