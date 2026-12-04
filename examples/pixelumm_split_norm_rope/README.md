# PixelUMM Q/K 双 RMSNorm + MRoPE

从 `examples/xllm_kernels/split_qkv_rmsnorm_mrope.py` 的 AscendC Expert 向量流水线派生。原实现仅接受 head_size=256、rope_dim=64，每个 head 只归约一次，使用 Q/G/K/V 和合并的位置表。PixelUMM 接受独立 Q 或 K 视图，执行两组 64 维 FP32 RMSNorm 和权重缩放，以及 T/H/W 三组 64/32/32 维旋转，最后一次舍入为 BF16。

## 调用

```python
from split_norm_rope import split_norm_rope

q_flat, k_flat, _ = qkv.split((4096, 1024, 1024), dim=-1)
b, length = qkv.shape[:2]
q_out = split_norm_rope(q_flat.view(b, length, 32, 128), cos, sin, q_weight_t, q_weight_hw)
k_out = split_norm_rope(k_flat.view(b, length, 8, 128), cos, sin, k_weight_t, k_weight_hw)
```

这是 A3 BF16 推理接口，传入同设备连续的 FP32 权重和位置表。输出为连续 BF16。直接读取 Q/K 的原始 storage offset，保留 batch 和 token stride，`as_strided` 只创建视图，不复制 QKV。每个任务处理同一 token 的 8 个 head，位置表行号按 batch 内的 token 下标计算。只按分支和核数缓存已编译内核，长度及 batch 步长是运行时参数。内核对全局地址实施 32 位元素索引范围检查。当前实现要求 head 和 head_dim 紧密排列，行步长为 64 个元素的倍数。不支持的规格由调用方分派至原路径。

## 实现与验收

每个向量核交替使用两套输入、位置表和输出 UB。输入预取与输出写回分别跟踪槽位，FP32 中间量在向量流水上复用。每个向量核在循环外构造一份 FP32 全 1 张量，再用逐元素除法计算 1 / sqrt(均方值 + eps)。归一化结果按连续布局直接乘权。旋转先计算带符号的 sin 项，再用 `T.tile.mul_add_dst` 累加逐通道的 cos 项，最后转换为 BF16。

在 Ascend910_9392、CANN 9.1.0-beta.1、PyTorch 2.7.1 和 torch_npu 2.7.1.post2 上，18 组输入分别运行 Q 与 K，共 36 项。用例覆盖动态长度、带 batch 间隙的 Q/K 视图、非默认 eps、独立位置表和极端输入。逐元素验收条件为 `abs(out - ref) <= abs(ref) / 128 + 5e-6`。

网络用例取 `B=1, L=35200`，Q 和 K 分别有 32 和 8 个头，每头 128 维。36 项测试的 BF16 输出全部与 golden 逐元素一致，最大绝对误差、超差数和非有限值数均为 0。三轮交替采样的设备 kernel 中位数为 Q 3.242 ms、K 0.819 ms。同一 stream 连续调用 Q、K 两个公开入口的 NPU event 中位数为 4.278 ms。输入在计时前已驻留在 NPU。

## 复现

在已加载 CANN 环境、已安装支持 AscendC 的 TileLang、PyTorch 和 torch_npu 的 A3 环境中，从本目录运行以下命令。通过 `ASCEND_RT_VISIBLE_DEVICES` 选择可用设备。基准脚本另用 3 次预热、9 次采样测单分支 event，并检查三种长度的 NPU Graph 回放。

```bash
python validate.py --report accuracy.json
python benchmark.py --report perf.json --profile-dir profile
```
