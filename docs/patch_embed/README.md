# patch_embed 算子

## 算子定义

视觉 patch embedding：无重叠卷积（`kernel_size == stride`）等价为 patch 展平 + GEMM + bias。

- **展平 patches**：`x (N, K)` 或 `(N, C, kT, kH, kW)`，`weight (out, K)` 或 `(out, C, kT, kH, kW)` → `(N, out)`（Qwen3-VL `Conv3d 2×16×16`）。
- **2-D 图像**：`x (B, C, H, W)`，`weight (out, C, kh, kw)`，要求 `H % kh == 0`、`W % kw == 0` → `(B, (H/kh)*(W/kw), out)`（SigLIP `14×14` stride `14`）。

- 支持 dtype：`float32` / `float16` / `bfloat16`
- 支持设备：CPU、CUDA
- 输入 `x` / `weight` / 可选 `bias` 需 contiguous 且同 dtype、同设备；`bias` 为 `(out,)`

## 接口

- C++/CUDA 实现：[csrc/ops/patch_embed.cu](../../csrc/ops/patch_embed.cu)
- PyTorch 自定义算子注册：[csrc/tinyops.cpp](../../csrc/tinyops.cpp)，注册为 `torch.ops.tinyops.patch_embed(Tensor x, Tensor weight, Tensor? bias) -> Tensor`
- Python 封装：[tinyops/ops/patch_embed.py](../../tinyops/ops/patch_embed.py)，对外暴露 `tinyops.patch_embed(x, weight, bias=None)`

## 设计思路

- **校验**：dtype / 设备 / contiguous / 维度 / 通道数 / 可整除性 / bias 形状与 dtype；`K == 0` 时直接返回 `bias` 广播或 0。
- **展平路径**：`x` 与 `weight` 直接 `view` 成 2-D，复用 `tinyops.linear`（CUTLASS Tensor Core / SIMT 后端）；`linear` 在 `M > 128` 时按 128×128 tile 的 CTA 数相对 SM 数选择 tile（`large_blocks * 2 < sm_count` 时 f16/bf16 优先用 4-warp `64x64x32`（`small_blocks * 4 >= sm_count`），否则回退 `32x128`；fp32 回退 `64x64x8`），避免小 batch（如 256 patches → 18 CTA）填充不满 GPU。
- **2-D 图像路径**：CUDA 上先生成 `(B*H'*W', C*kh*kw)` 的 im2col 缓冲（一个 block 处理一个 patch），再调用 `linear` 并 `view` 为 `(B, H'*W', out)`；当 `kw`/`W` 可被向量宽度整除且指针 16B 对齐时走 `Im2Col2DVecKernel`（128-bit 拷贝每个连续 kernel 行片段），否则回退标量 `Im2Col2DKernel`；CPU 上按标量循环构造 im2col 缓冲后调用 `linear`。
- **CUDA 调度**：`CUDAGuard` + 当前 stream，无 host 同步，兼容 CUDA Graph。

## 测试

[tests/test_patch_embed.py](../../tests/test_patch_embed.py) 覆盖（共 76 个用例）：

- 展平 2-D（`N ∈ {0,1,5,7}`，对齐/非对齐 `K`）、5-D `(N, C, kT, kH, kW)`、2-D 图像（含 `B=0`、非方 kernel）
- 3 dtype × CPU / CUDA、可选 bias、`K == 0`
- 输入校验（维度、通道、整除、dtype、设备、bias 长度、contiguous）
- `torch.ops.tinyops.patch_embed`、CUDA Graph、非默认 stream

## Benchmark

脚本：[benchmark/benchmark.py](../../benchmark/patch_embed/benchmark.py)，结果：[benchmark_results.md](../../benchmark/patch_embed/benchmark_results.md)、[benchmark.png](../../benchmark/patch_embed/benchmark.png)、[benchmark_tflops.png](../../benchmark/patch_embed/benchmark_tflops.png)。

配置：展平 patch 路径 `K = 3*2*16*16 = 1536, out = 1152`，RTX 3080 Ti，对比 `torch.nn.functional.linear`（GEMM 本身即 `tinyops.linear`）。计算屋顶（名义时钟）：fp32 为 FP32 SIMT 峰值 34.71 TFLOPS；f16/bf16 为 Tensor Core（FP32 累加）峰值 69.42 TFLOPS。

| patches | f32 ours / torch | f16 ours / torch | bf16 ours / torch |
|---:|---|---|---|
| 256 | 0.071 ms (1.00x) / 0.071 ms | 0.0245 ms (0.82x) / 0.0201 ms | 0.0242 ms (0.82x) / 0.0198 ms |
| 1024 | 0.186 ms (1.15x) / 0.214 ms | 0.068 ms (1.29x) / 0.087 ms | 0.067 ms (1.64x) / 0.110 ms |
| 4096 | 0.738 ms (1.05x) / 0.779 ms | 0.231 ms (0.97x) / 0.224 ms | 0.228 ms (0.98x) / 0.223 ms |

计算吞吐：f32 为 12.76 / 19.51 / 19.63 TFLOPS（FP32 屋顶的 36.8% / 56.2% / 56.6%），f16 为 37.01 / 53.68 / 62.79 TFLOPS（Tensor Core 屋顶的 53.3% / 77.3% / 90.4%），bf16 为 37.37 / 54.13 / 63.57 TFLOPS（53.8% / 78.0% / 91.6%）。

大 batch 下 f16/bf16 已达 Tensor Core 屋顶的 ~90–92%，与 torch 持平；小 batch（256 patches）此前用 `32x128` tile（仅 2 warp/block，72 CTA，31.6–35 TFLOPS），现 `M <= 256` 且 `large_blocks * 4 < sm_count`（极小小网格）时直接走手写 `LinearSmallMTCKernel<64,64>`（8 warp、cp.async 4 级流水、bias 在 epilogue 融合，省去一次 fill kernel），f16/bf16 从 0.037 ms 降至 0.0242–0.0245 ms（约 54% 屋顶，torch 在该尺寸下走 cuBLAS split-K，约 0.82x）。fp32 小 batch 的 `M=256` 直接走手写 `LinearSmallMF32Kernel`（`64x64x4`、128 线程、cp.async 4 级流水、float4 寄存器复用，72 CTA，融合 bias），从 0.097 ms 降至 0.071 ms（9.36 → 12.76 TFLOPS，约 1.00x torch）。2-D 图像路径另有 im2col 开销（未单独 benchmark）。

### 复现

```bash
python benchmark/patch_embed/benchmark.py
```
