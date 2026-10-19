# 托管模型接入指南（优先免信用卡）

> 原则：**key 只走环境变量，绝不写进仓库**；每跑完一家就在控制台 revoke 旧 key。
> 所有实验都走 `experiments/api_blackbox.py`，只测答案级指标（翻转/正确率/多轮），
> 不涉及权重或算子。

## 已实测状态

| 厂商 | 端点 | 状态 | 说明 |
|---|---|---|---|
| DeepSeek | `https://api.deepseek.com` | ✅ 可用 | `deepseek-flash` / `deepseek-reasoner` / `deepseek-v4-pro` 三个变体都跑通 |
| OpenAI | `https://api.openai.com/v1` | ❌ `insufficient_quota` | 账户无余额，充值即可 |
| 智谱 GLM | `https://open.bigmodel.cn/api/paas/v4` | ❌ `1113 余额不足` | 需要资源包/充值 |
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/` | ❌ 项目无可用模型 | key 能列模型，但：2.5 系列 404（新用户已下线）、3.x preview 403（项目被拒）、`gemini-pro-latest` 429（配额为 0） |
| Moonshot Kimi | `https://api.moonshot.cn/v1` | ✅ 可用（3 RPM） | `kimi-k2.6`：推理型、单次 35–50s；用 `--max-tokens 512 --light --sleep 21`；矛盾翻转 0.80（对齐任务） |
| Anthropic Claude | `https://api.anthropic.com/v1` | ⏸ 需要信用卡 | 走 OpenAI 兼容层也能接 |
| 火山方舟 豆包 | `https://ark.cn-beijing.volces.com/api/v3` | ⏸ 注册受限 | 端点可达（401） |

## 免信用卡的替代（推荐先试这些）

1. **Google AI Studio（Gemini，免费额度、不要卡）**
   - 取 key：<https://aistudio.google.com/apikey>
   - 环境变量：`GEMINI_API_KEY`
   - base_url：`https://generativelanguage.googleapis.com/v1beta/openai/`
   - 模型：`gemini-2.5-flash`、`gemini-2.5-pro`
   - 命令：
     ```bash
     python experiments/api_blackbox.py --provider gemini \
       --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
       --model gemini-2.5-flash --tag gemini-flash --tasks 12
     ```

2. **Groq（免费 key、LPU 加速推理）** —— 最贴合"参数大 + 加速算子"这个问题
   - 取 key：<https://console.groq.com/keys>
   - 环境变量：`GROQ_API_KEY`
   - base_url：`https://api.groq.com/openai/v1`
   - 模型：`llama-3.3-70b-versatile`、`qwen-2.5-32b`（以控制台为准）
   - 命令：
     ```bash
     python experiments/api_blackbox.py --provider groq \
       --base-url https://api.groq.com/openai/v1 \
       --model llama-3.3-70b-versatile --tag groq-llama70b --tasks 12
     ```

3. **OpenRouter（免费模型带 `:free` 后缀）**
   - 取 key：<https://openrouter.ai/keys>，环境变量 `OPENROUTER_API_KEY`
   - base_url：`https://openrouter.ai/api/v1`
   - 模型示例：`meta-llama/llama-3.3-70b-instruct:free`、`qwen/qwen-2.5-72b-instruct:free`
   - 免费层有每日额度，跑 80 次以内通常够。

4. **GitHub Models（用 GitHub 账号，限额免费）**
   - 取 token：<https://github.com/settings/tokens>（只勾 `models:read` 即可）
   - 环境变量：`GITHUB_TOKEN`
   - base_url：`https://models.inference.ai.azure.com`（或新版 `https://models.github.ai/inference`）
   - 模型：`gpt-4o-mini`、`gpt-4.1-mini` 等（限速比较严，建议 `--tasks 6`）

## 低 RPM 账号（Kimi 等）

Kimi 这个组织被限到 **3 请求/分钟**。脚本已内置：

- 429 自动退避重试（5/10/20/40s）；
- `--light`：只跑四类干扰（6 任务 = 24 次请求）；
- `--sleep 21`：每次调用间隔 21 秒，稳稳压在 3 RPM 以下。

```bash
MOONSHOT_API_KEY=... python experiments/api_blackbox.py --provider moonshot \
  --base-url https://api.moonshot.cn/v1 --model kimi-k2.6 --tag kimi-k2.6 \
  --tasks 6 --light --sleep 21
```


### Gemini 实测矩阵（2026-10，AQ. 格式 key）

| 模型 | 结果 |
|---|---|
| `gemini-2.5-flash` / `-flash-lite` / `-pro` | 404 *no longer available to new users* |
| `gemini-3-flash-preview` / `gemini-flash-latest` / `gemini-3.1-flash-lite` | 403 *Your project has been denied access* |
| `gemini-pro-latest` / `gemini-3.1-pro-preview` | 429 *exceeded your current quota*（免费层配额 0） |

可用的补救顺序：
1. 给项目开 billing（`gemini-3.1-pro-preview` 的 429 就会消失）；
2. 或换一个**已接受 Generative Language API 条款、且未被标记**的新项目建 key；
3. 403 *project denied* 通常是账号/项目被标记，需要 Google 支持或换账号。


### Gemini 原生通道

OpenAI 兼容层对 preview 模型经常 403/404，harness 已支持直连原生 `generateContent`：

```bash
python experiments/api_blackbox.py --provider gemini \
  --base-url https://generativelanguage.googleapis.com/v1beta/ \
  --native --check                     # 先列模型
python experiments/api_blackbox.py --provider gemini \
  --base-url https://generativelanguage.googleapis.com/v1beta/ --native \
  --model gemini-3.1-flash-lite --tag gemini-3.1-flash-lite --tasks 12
```

实测（2026-10，三个 AQ. / AIza key）：原生能列出 50 个模型，但
3.x 全部 `403 Your project has been denied access`、2.5 全部
`404 no longer available to new users`、pro 系列 `429 配额 0`。
三条 key 结果一致 → **问题在项目/账号/地区，不在 key 格式**。
若账号所在地区不在 Gemini API 可用区域，开 billing 也无效。

## 一条命令跑所有有 key 的厂商

```bash
python scripts/run_api_all.py --check                 # 先验证（不花钱）
python scripts/run_api_all.py --tasks 12              # 跑全部有 key 的厂商
python scripts/run_api_all.py --tasks 12 --only openai,zhipu,groq
```

- 只对"环境变量或 `~/.dsh/.credentials.yaml` 的 refs 里存在"的 provider 执行；
- 每家的模型与参数在 `configs/providers.yaml`（Kimi 自动带 `--light --sleep 21 --max-tokens 512`，
  Gemini 自动带 `--native`）；
- 全部跑完后自动调 `scripts/api_compare.py`，把各运行对齐到共同任务再比较。

## 通用步骤

```bash
# 1) 先验证凭据并列出模型（几乎不花钱）
python experiments/api_blackbox.py --provider <name> --base-url <url> --check

# 2) 再跑标准电池（12 任务约 80 次请求）
python experiments/api_blackbox.py --provider <name> --base-url <url> \
  --model <model-id> --tag <tag> --tasks 12

# 3) 结果落在 results/api_blackbox/<tag>/，自动进 results/SUMMARY.md
```

## 已知坑

- **推理型模型**（`*-reasoner`、`*-pro`、`kimi-k2.6`、`o*`、`gpt-5*`）的思考 token 会吃掉
  `max_tokens`，12 token 时 `content` 为空、`completion_tokens=12` 但答案为空。
  用 `--max-tokens 512 --tasks 6 --light`。
- Gemini 的两个常见坑：`403 API has not been used / disabled` → 去 Cloud Console 启用
  Generative Language API；`403 API_KEY_SERVICE_BLOCKED` → 该 key 的 **API restrictions**
  里没有包含 generativelanguage.googleapis.com，改成不受限或加入白名单。
- 新一点的 OpenAI 兼容端点可能要求 `max_completion_tokens`、或拒绝 `temperature`；
  `api_blackbox.py` 会自动降级重试。
- `logprobs` 支持不一致：DeepSeek 返回 top-5 但对非选中 token 给 `-9999` 地板值，
  因此本仓库只用答案级指标，不计算 margin/JSD。
- 免费层限流：脚本没有重试，遇到 429 就降 `--tasks` 或隔一会儿再跑。
- 所有 API 结果都只构成**行为层外部效度**，不能替代本地权重级机制实验。
