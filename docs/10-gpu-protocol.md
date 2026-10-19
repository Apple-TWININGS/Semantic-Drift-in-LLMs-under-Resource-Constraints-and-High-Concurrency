# GPU 实验协议（E25 / E26）

> 安全规则：本协议**只用于新开/空闲的专用实例**。不登录、不扫描、不运行在正在训练的机器上。
> 连接信息由用户提供；所有操作只读 + 在独立目录 `/root/gpu_driftlab` 下运行。

## 要补的两个 Limitations

| 编号 | Limitations 原文 | 本协议对应 |
|---|---|---|
| E25 | "仅在 CPU 上验证，未测 GPU batch/attention kernel 差异" | batch size 1/2/4/8 + dtype(bf16/fp16) + attn(eager/sdpa) 的 logits 一致性 |
| E26 | "量化均为 fake-quant，未跑真实低位 kernel" | torchao int8/int4 weight-only、bitsandbytes int8、可选 AWQ/GPTQ |

## 运行方式（Windows 本地 → GPU 实例）

```powershell
# 1) 把公钥加到实例（AutoDL 控制台或 ssh-copy-id）
Get-Content $env:USERPROFILE\.ssh\id_ed25519_gpu.pub

# 2) 一条命令：打包仓库 → 上传 → 跑 E25/E26 → 拉回结果
.\scripts\gpu_run.ps1 -Host connect.nma1.seetacloud.com -Port 12345 -User root
```

脚本会：
1. `git bundle` 当前仓库（含未推送提交）；
2. `scp` 到 `/root/gpu_driftlab/`，在远端 `git clone` 展开；
3. `pip install -q transformers accelerate torchao bitsandbytes`（缺什么装什么，失败不中断）；
4. 跑 `experiments/gpu/e25_batch_invariance.py` 与 `e26_real_quant.py`；
5. 把 `results/gpu/*.json` 拉回本地仓库。

## 判据（预先登记，避免事后挑结论）

**E25 batch invariance**
- `argmax_flip = 0` 且 `max_abs_max < 1e-3` → CPU 单条结论可外推到 GPU 批处理；
- 若 `argmax_flip > 0` → 所有"翻转率"必须标注 batch 条件，论文里写清楚。

**E26 真实量化**
- `top1_same_rate`（同答案率）≥ 0.95 且 `jsd_mean` 与 fake-quant 同量级 → fake-quant 的结论可外推；
- 若 `top1_same_rate` 明显低于 fake-quant（E17 里 fake 0.625 vs real 0.375）→ 说明 fake-quant 系统性高估翻转。

## 预期耗时

- E25：0.5B 模型 × 4 种 batch × 8 prompt ≈ 1–2 分钟（首次加载除外）；
- E26：每种后端重新加载/量化，≈ 3–5 分钟；
- 合计 < 10 分钟（不含 pip 安装）。

## 实测结果（2026-10-19，A800 80GB）

见 `results/gpu/`：

- `e25_batch.json`：batch 2/4/8 的 max |Δlogit| 0.66/0.50/0.81，JSD ~4e-4，**0/8 翻转**；
  fp16↔bf16、eager↔sdpa 同样 0 翻转；
- `e25b_low_margin.json`：12 个低 margin 任务（均值 +0.59，7 个 |margin|<2），**0/12 翻转**；
- `e26_realquant.json`：torchao int8 8/8（JSD 0.0015）、bnb int8 8/8（0.0023）、
  torchao int4 6/8（0.141）。

结论：答案级结论可外推 GPU；logit/JSD 级必须标注硬件与 batch；int8 真实 kernel 无损，int4 才伤。
