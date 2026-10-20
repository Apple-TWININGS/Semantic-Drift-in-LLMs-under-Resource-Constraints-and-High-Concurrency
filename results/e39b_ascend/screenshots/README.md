# E39b · 昇腾 910B3 实测证据（截图）

来源：华为云 ModelArts Notebook（华北-乌兰察布一），PyTorch 2.7.1 + CANN 8.5.2 镜像，
规格 `modelarts.bm.arm.snt9b.kat2ne.48xlarge`（1 × ascend-snt9b2，¥29.552/小时）。
数据文件在同一目录的 `../summary.json` 与 `../rows.jsonl`。

| 截图 | 证明了什么 |
|---|---|
| `01_resource_spec_snt9b2.png` | 选了 1 × ascend-snt9b2（910B 系列），不是 CPU/GPU |
| `02_image_mindspore.png` | 镜像列表里的 MindSpore 选项（最终未采用） |
| `03_image_pytorch.png` | 最终采用的 PyTorch 2.7.1 + CANN 8.5.2 镜像 |
| `04_npu_smi_910b3.png` | `npu-smi info`：NPU 4 / 910B3 / Health OK / HBM 65536MB |
| `05_e39b_results.png` | 四模式汇总：bf16_ref 1.828 / k_fp16 1.828 / qk_int8 1.164 / v_int8 1.812 |
| `06_terminal_download_run.png` | 模型下载（hf-mirror）与脚本运行命令 |

## 复现要点

- `torch.npu.is_available()` 为 True 后再跑；脚本自动优先 `npu:0`。
- `transformers` 走 5.x 路径（`eager_attention_forward` patch），日志首行会打印 `patch=5.x`。
- 跑完**先拉回 `rows.jsonl` / `summary.json`，再停止实例**（本次 ¥29.55/h）。
