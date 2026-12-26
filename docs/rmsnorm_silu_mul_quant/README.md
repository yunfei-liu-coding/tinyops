# rmsnorm_silu_mul_quant 算子

## 算子定义

GatedRMSNorm 与 per-token 对称 int8 量化融合（GDN `out_proj` 输入）：

```
# 2-D (R, D) / 其他非 3-D 形状（weight 长度 = x.size(-1)）
normed = rmsnorm_silu_mul(x, gate, weight, eps)     # 舍入到 x.dtype
q, scale = quantize_per_token(normed)               # 每行一个 scale

# 3-D (T, G, D)
normed = rmsnorm_silu_mul(x, gate, weight, eps)     # 每个 (t, g) 行独立归一化（长度 D）
q, scale = quantize_per_token(normed.reshape(T, G * D))   # 每个 token 跨全部头共用一个 scale
```

- `x` / `gate`：contiguous float32 / float16 / bfloat16，CPU 或 CUDA，同 shape / dtype / device
- `weight`：contiguous 1-D `(D,)`，同 dtype / device
- 返回 `(q, scale)`：`q` 为 int8、形状同 `x`；`scale` 为 float32，非 3-D 时为 `x.shape[:-1]`，3-D 时为 `(T,)`；全零行 `scale = 0`、`q = 0`
- 与 `quantize_per_token(rmsnorm_silu_mul(...))` 逐位一致（归一化与门控结果先按输入 dtype 舍入再求 `max_abs`）

## 接口

- C++/CUDA 实现：[csrc/ops/norm_quant.cu](../../csrc/ops/norm_quant.cu)
- 注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，`torch.ops.tinyops.rmsnorm_silu_mul_quant(Tensor x, Tensor gate, Tensor weight, float eps) -> (Tensor, Tensor)`
- Python 封装：[tinyops/ops/rmsnorm_silu_mul_quant.py](../../tinyops/ops/rmsnorm_silu_mul_quant.py)，`tinyops.rmsnorm_silu_mul_quant(x, gate, weight, eps=1e-6, *, stream=None)`
- 相关算子：[rmsnorm_silu_mul](../rmsnorm_silu_mul/README.md)、[gemma_rmsnorm_quant](../gemma_rmsnorm_quant/README.md)

## 设计思路

- **2-D / 非 3-D 路径**：每 block 一行，`RowVecTraits` 128-bit 向量化（不对齐时标量回退），pass 1 求平方和，pass 2 计算 `round_dtype(v * inv_rms * w * silu(g))` 并求 `max_abs`（`H * sizeof(dtype) <= 47 KiB` 时缓存到动态 shared memory），pass 3 按 `scale = max_abs / 127` 量化写 int8。
- **3-D 分组路径**（GDN：`(T, num_v_heads, head_v_dim)`）：每 block 一个 token，8 个 warp 按头并行：
  - pass 1：每个 warp 负责若干头，warp 内归约求该头的 `inv_rms` 写入 shared memory；
  - pass 2：计算各头 `round_dtype(v * inv_rms * w * silu(g))`（smem 容量允许时缓存到 shared），block 内 `BlockReduceMax` 求整个 token（`G * D`）的 `max_abs`；
  - pass 3：从缓存（或重算）按 token 级 `scale` 量化写 int8。
- **CPU**：逐 token / 头按 `double` 平方和归一化，写入舍入后的 `normed` 临时行，再按 `quantize_per_token` 规则量化。
- 支持非默认 stream 与 CUDA Graph capture/replay；`rows == 0` 返回空张量。

## 测试

[tests/test_norm_quant.py](../../tests/test_norm_quant.py)（共 293 个用例，含本算子）：

- 2-D / 3-D / 4-D shape（含 `(2, 32, 128)`、`(3, 4, 7)`、`(1, 1, 64)`、奇数 hidden 等）× 3 dtype × CPU / CUDA，与 `quantize_per_token(rmsnorm_silu_mul(...))` 逐位一致
- 全零输入、`rows == 0`、非法输入校验
- CUDA Graph capture/replay（含 3-D 分组路径）、非默认 stream
