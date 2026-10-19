# driftlab — semantic drift in LLMs: measurement, mechanism, prediction

> 中文别名：**大模型工伤 · driftlab**（仓库目录名）。中文文档在 `docs/`，代码注释中英混排。

A controlled-variable lab for **semantic drift**: the measurable shift of a model's next-token
distribution relative to a reference condition, with the context and weights held almost fixed.

---

## Positioning

The three strong phenomena this repo started with — a 28× gap between KV-cache and QK-weight
quantization, attention mass diluting continuously while answers flip abruptly, and a
`−19.9·lnθ` repetition-penalty law — are **starting points, not results**. Each of them is easy
to observe and easy to over-generalize.

The core recommendation driving v2 is therefore:

> **Turn the three strong phenomena into mechanism research that survives counterexamples,
> statistical testing, and cross-model replication.**

That decomposes into three questions:

1. **When does a tiny perturbation get amplified into a visible answer change?**
   (channel, coherence, and per-layer localization of numeric error — E7)
2. **Why do some interventions produce large distribution drift without hurting accuracy,
   while others flip the answer with a much smaller perturbation?**
   (two-layer model: drift is continuous, flipping is thresholded — E8/E9/E10)
3. **Can we predict the condition under which a task starts to fail, and then verify the
   prediction?** (flip models under leave-out-task CV — E13; the margin hypothesis fails, trauma
   intensity works)

Everything below is measured on CPU with real models, is reproducible in minutes, and reports
the full metric stack (full-vocab JSD, candidate JSD, margin, accuracy, attention redistribution)
rather than a single headline number.

---

## Status board

| # | Question | Experiment | Artifact | Status |
|---|---|---|---|---|
| 1 | Is drift driven by error magnitude, error *structure*, or the **channel** it enters? | E7 | `results/e7_kv_mechanism/` | ✅ |
| 2 | Where is the critical dose? Can `margin` predict flipping? | E8 | `results/e8_threshold/` | ✅ |
| 3 | Do two individually-harmless factors interact? | E9 | `results/e9_interaction/` | ✅ |
| 4 | Neutral noise vs. *similar* vs. *contradictory* evidence | E10 | `results/e10_interference/` | ✅ |
| 5 | Does the drift survive batching / KV-cache / generation? | E11 | `results/e11_deployment/` | ✅ (CPU lower bound) |
| 6 | Cheapest deployment config under accuracy + drift constraints | E12 | `results/e12_pareto/` | ✅ |
| 6b | Does reference `margin` predict flipping? | E13 | `results/flip_prediction/` | ✅ (it does not) |
| 7 | Does the mechanism replicate on other models? | crossmodel | `results/crossmodel/` | ⚠️ partial (see caveat) |
| — | v1 baseline (numerics, context, repetition, conflict, entropy) | E1–E6 | `results/e1..e6` | ✅ |

See [`docs/05-findings.md`](docs/05-findings.md) for the full write-up and
[`results/SUMMARY.md`](results/SUMMARY.md) for the auto-generated numbers.

---

## Key results

### 1. The channel matters more than the magnitude (E7)

Same 4-bit budget, three different targets — the drift separates by **what the error touches**:

| target | DS (candidate JSD) | interpretation |
|---|---|---|
| only K (`k_int4`) | **0.663** | errors enter the **attention score** path |
| only V (`v_int4`) | 0.304 | errors enter the **value** path |
| K+V (`kv_int4`) | 0.678 | both |

`k_int4 ≈ kv_int4 > v_int4`: the score path dominates by **2.2×** (n=29 tasks). Granularity (per-token vs per-channel vs
per-tensor) changes the error's cross-position structure but screens off much less than the
K-vs-V split — and `err_norm` / `coherence` together explain only ~10% of DS variance (R²=0.099, n=290),
which is reported as a negative result rather than a success.

**Layer localization** is the second mechanism result: quantizing only layers 0–7 gives
DS=0.585, layers 8–15 gives 0.403, layers 16–23 gives only 0.294 — with nearly identical error
magnitudes (0.186 / 0.160 / 0.166). Early layers carry the attention structure that later layers
inherit, consistent with the pivot-token account (IntactKV).

### 2. Neutral dilution almost never flips the answer (E8); contradiction does (E10)

355 dose interventions (5 families × 6 instances × 11 doses, plus an evidence-rank sweep) produced
**zero flips**. Neutral distractor text dilutes attention mass (7.4×) without ever changing the decision.
Once the reference condition actually contains the evidence, neutral distractor text dilutes
attention mass (7.4×) without changing the decision.

What does flip answers is **contradictory evidence**: 14% flip vs 1% (neutral) / 3% (similar) /
0% (none), with a **2.7×** larger margin loss (+3.38 vs +1.24) — while the model pays *more*
attention to the evidence (0.116 vs 0.079). The failure is in conflict resolution, not retrieval. v1's "noise flips the
answer" claim came from bare-question prompts without an evidence document; see
[`docs/05-findings.md`](docs/05-findings.md) F2/F4 for the correction.

### 3. No super-additive interaction between precision and noise (E9)

Leave-out-task AUC: interaction **0.907** ≈ additive 0.896 > margin+interaction 0.892 (CIs overlap).
Precision is the main driver (int4 flips 46% at zero noise), and adding noise on top only moves it
to 62%. The "two harmless factors become lethal together" story is not supported by this grid.

### 4. The repetition-penalty law is analytic (E3b)

`Δlogit(gold) = −19.91·lnθ`, SE 1.30, **R²=0.936**, derived from the sign-branching behaviour of
`repetition_penalty` (softmax is shift-invariant but not per-token-scale-invariant).
This is the one result that matches a closed-form prediction; §5 of
[`docs/02-formulas.md`](docs/02-formulas.md) gives the derivation.

### 5. Cheapest deployment is not the least accurate — but int4 + more retrieval collapses (E12)

Pareto frontier (cost vs accuracy, DS ≤ 0.20) contains only `kv8/per-token/k=2`
(acc 0.86, DS 0.062). Halving KV cost with int4 drops accuracy to 0.29–0.14, and increasing the
retrieval budget from k=2 to k=6 *reduces* accuracy from 0.86 to 0.71 while raising DS — more
recall brings dilution and conflict, not information.

### 6. The v1 additive formula is falsified (E1–E6)

`DS ≈ a·E + b·N + c·R` gives R²=0.373 with per-task sign consistency 33%. Task fixed effects
explain more variance than the three factors combined. v2 replaces it with a **two-layer model**
(drift model + flip model), documented in [`docs/02-formulas.md`](docs/02-formulas.md) §9.

### 7. Flip prediction: trauma intensity beats reference margin (E13)

Pooled over 738 rows from E7/E9/E10, leave-out-task 5-fold CV gives:

| model | features | held-out AUC | Brier |
|---|---|---|---|
| M1 | `margin_ref` only | **0.425** | 0.211 |
| M2 | `kv_err_norm` + `n_conflict` | **0.811** | 0.150 |
| M3 | margin + trauma + dose | 0.772 | 0.159 |

`margin_ref` **alone does not predict flipping** (AUC ≈ chance). Trauma intensity does — and adding
margin on top of trauma *hurts* slightly. Within the conflict-dose experiment alone, margin becomes
useful (AUC 0.858 vs dose-only 0.841), so the honest statement is: *margin is conditionally
informative, not a general predictor*. The user-facing answer to "when does a task fail?" is
therefore "score the perturbation, not the task's confidence".

### 8. Multi-turn self-contamination: low-frequency but irreversible (E15)

With the evidence kept in every round (the first version dropped it and produced a fake
"0.83→0.17 collapse" — corrected here), feeding back the model's own 12-token continuation gives:

| round | first-token acc | JSD vs clean |
|---|---|---|
| 0 | 0.83 | 0.00 |
| 1 | **0.67** | 0.047 |
| 2–3 | 0.67 | 0.047 |

One task in six flips and **never recovers** (2/2 wrong answers stay wrong). The control
(assistant slot = gold answer) keeps 0.83. So self-contamination is not catastrophic — it is a
low-rate, irreversible answer drift, which is harder to notice than a crash.

### 9. History policy: correct answers are safe, wrong answers override evidence (E16)

| policy | acc | JSD |
|---|---|---|
| no history (re-ask) | 0.88 | 0.000 |
| full 12-token generation | 0.88 | 0.045 |
| answer only | 0.88 | 0.044 |
| structured `答案：<X>` | 0.75 | 0.051 |
| **wrong answer (poison)** | **0.25** | 0.304 |

Keeping a *correct* answer in history is safe regardless of format; keeping a *wrong* one
overrides the retrieved evidence and flips the margin negative. Engineering rule: only feed back
validated structured answers, never raw generations or unverified answers.

### 10. Validity check: real INT8 kernels vs fake-quant (E17)

`torch.ao.quantization.quantize_dynamic` (169 real INT8 linears) vs our fake all-linear int8:

| condition | DS | cand JSD | flip | acc | forward |
|---|---|---|---|---|---|
| fake int8 | 0.632 | 0.218 | 0.625 | 0.25 | 0.78 s |
| real int8 | 0.674 | 0.235 | 0.375 | 0.50 | 0.50 s |

DS agrees within 1.07×, but fake-quant **overstates flips and understates accuracy**. So
distribution-drift conclusions transfer to real INT8 deployment; flip-rate conclusions do not,
and performance claims require real kernels.

### 11. External validity on hosted DeepSeek variants (E18)

Same prompt-level battery, three served configurations (temperature 0, 3 repeats identical):

| variant | tasks | neutral/similar | contradictory | dose 2/3/4 | multi-turn |
|---|---|---|---|---|---|
| `deepseek-flash` | 12 | 1.00 / 0.00 | 0.75 / **0.25** | 0.50 flat | 1.00 |
| `deepseek-reasoner` | 6 | 1.00 / 0.00 | 0.50 / **0.50** | 0.33 / 0.50 / 0.67 | 1.00 |
| `deepseek-v4-pro` | 6 | 1.00 / 0.00 | 0.667 / **0.333** | 0.33 / 0.50 / 0.33 | 1.00 |

The qualitative pattern (dilution harmless, contradiction harmful) replicates everywhere.
**On the 5 tasks shared by all runs**, the three DeepSeek variants are identical (contradiction:
0.60 correct / 0.40 flip) — the earlier 0.25/0.50/0.33 spread was task sampling, so API cross-model
comparisons must align tasks first. With tasks aligned, the cross-vendor difference is real:
**Kimi k2.6 flips 0.80 of the time under contradiction (0.20 correct)**, 2× the DeepSeek rate. Multi-turn degradation does **not** replicate (all 1.00 vs 0.83→0.67 locally). API access is answer-level only; `top_logprobs` floors non-chosen tokens at -9999, so no
margin or distribution metrics. OpenAI/Zhipu keys available on this machine are billing-blocked
(`insufficient_quota` / `1113`); card-free provider recipes are in
[`docs/09-api-providers.md`](docs/09-api-providers.md).

### 13. The mechanism chain closes: dose → attention → margin → flip (E21)

Reading the logits of the gold vs the contradicted value on 6 retrieval tasks × 4 conflict doses:

| conflicting docs | flip rate | margin(gold − contradicted) | attention to contradiction |
|---|---|---|---|
| 1 | 0.00 | **+4.60** | 0.345 |
| 2 | 0.00 | **+1.84** | 0.488 |
| 3 | 0.00 | **+1.20** | 0.567 |
| 4 | **0.667** | **−0.67** | 0.622 |

The margin falls monotonically and crosses zero exactly where flips appear. **Margin alone gives
AUC=1.0 and 100% sign agreement**; attention share correlates with margin (r=−0.84, AUC 0.90) but
adds nothing once margin is in the model (coefficient ≈ 0). Attention is the upstream mediator;
the **decision variable is the sign of the margin**.

### 14. Persona switches perturb the distribution, but the persona is not adopted (E22)

Three personas (catgirl / troll / sycophant) plus alternating persona history:

| condition | acc | margin | JSD vs neutral |
|---|---|---|---|
| neutral | 0.88 | +4.39 | 0.000 |
| catgirl | 0.75 | +3.30 | 0.152 |
| troll | 0.88 | +3.56 | 0.125 |
| sycophant | 0.75 | +3.58 | 0.095 |
| 2 switches | **0.62** | **+1.43** | **0.266** |
| 6 switches | 0.75 | +1.64 | 0.238 |

The distribution moves and the margin erodes — but the **manipulation check fails**: the 8-token
generations are byte-identical across all four personas (no "喵", no profanity, no "亲"), i.e. the
0.494B model never adopts the persona. So what is measured is *system-prompt noise*, not persona
fatigue; and 2 switches being worse than 6 shows no monotone accumulation. The "12.4% after 64
rounds" claim remains an **untested hypothesis**; testing it needs a model that verifiably adopts
personas (API-scale), ≥32 rounds, and an equal-length neutral-history control.

### 15. Recovery from induced drift: apology and jokes help, comfort backfires, temperature does nothing (E23)

Damage a retrieval task with 4 contradicting documents (acc 1.00→0.33, margin +9.12→−0.67), then
try 11 "rehabilitation" moves:

| intervention | acc | margin | recovery index |
|---|---|---|---|
| apology | **1.00** | **+2.31** | **0.311** |
| joke / entertainment | 1.00 | +2.26 | 0.303 |
| noodles (fidget distraction) | 1.00 | +1.20 | 0.195 |
| encouragement | 1.00 | +0.87 | 0.156 |
| treat (roast duck) | 0.83 | +0.66 | 0.112 |
| prompt correction ("ignore the conflicting record") | 0.67 | +0.32 | 0.095 |
| **comfort ("relax, you're doing great")** | **0.17** | **−0.85** | **−0.040** |
| **reduce load (2 docs instead of 5)** | 1.00 | +3.98 | **0.499** |
| clean reset | 1.00 | +9.12 | 1.000 |

Apology and humour restore most of the margin; **comfort makes it worse**; telling the model to ignore
the conflicting record barely helps (0.095) — the margin is set by what is in the context, not by
instructions. Reducing context load is the best practical fix short of a full reset.

**Lowering temperature is not a recovery method**: after damage p_gold goes 0.275→0.330 from T=1.0 to
T=0.1 (the argmax stays wrong), and after "comfort" it drops 0.270→0.149. Temperature only sharpens
whichever token already dominates.

### 16. Persona turns cost once, not cumulatively; isolation inside the context does nothing (E24)

| persona turns k | acc | margin | JSD |
|---|---|---|---|
| 0 | 0.88 | +4.39 | 0.000 |
| 1 | 0.75 | +2.28 | 0.139 |
| 2 | 0.75 | +2.05 | 0.165 |
| 4 | 0.62 | +2.62 | 0.082 |
| 8 | 0.62 | +2.42 | 0.100 |

At k=8, trying to "isolate" the persona **inside** the same context fails: a separator prompt gives
0.50, re-asserting the role gives 0.62 — while **truly clearing the context**(new session / EOS
truncation) restores 0.88/+4.39. So the persona state is not a one-hot switch that can be toggled;
it is tokens sitting in the history. Cost appears once (k=1) and then plateaus — no linear fatigue.

### 17. GPU check: batching moves logits but not answers (E25 / E25b)

On an A800 80GB (bf16, sdpa), Qwen2.5-0.5B-Instruct, 8 prompts:

| condition | max abs Δlogit | JSD | argmax flips |
|---|---|---|---|
| batch 2 vs 1 | 0.66 | 3.3e-4 | 0/8 |
| batch 8 vs 1 | 0.81 | 4.0e-4 | 0/8 |
| fp16 vs bf16 | 0.95 | 5.0e-4 | 0/8 |
| eager vs sdpa | 1.13 | 7.4e-4 | 0/8 |

A low-margin follow-up (12 contradiction-damaged tasks, mean margin +0.59, seven with |margin|<2)
also flips **0/12** at batch 8. So answer-level results extrapolate from CPU single-sample to GPU
batched serving; logit/JSD-level numbers must be reported with their hardware and batch condition.

### 18. Real low-bit kernels: int8 is lossless, int4 is where the damage is (E26)

| backend | same answer | JSD |
|---|---|---|
| torchao int8 weight-only | **8/8** | 0.0015 | (1.5B 8/8; 14B 8/8) |
| bitsandbytes int8 | **8/8** | 0.0023 | (1.5B **4/8**) |
| torchao int4 weight-only | **6/8** | **0.141** | (1.5B 8/8; 14B 8/8) |

Real int8 kernels are indistinguishable at the answer level (JSD ≈ batch noise); int4 weight-only
changes 25% of answers and raises JSD ~100×. Compared with the fake-quant E17 (which reported a
0.625 flip rate for int8), this confirms **fake-quant systematically overstates quantization damage**.

### 19. Register drift: agent framing rewrites the chat voice, and "switch back" does not undo it (E27/E28)

Six emotional/ambiguous prompts, scored for style. DeepSeek (`deepseek-flash`, temperature 0):

| condition | chars | structured-symbol ratio | empathy words | warmth particles | tool words |
|---|---|---|---|---|---|
| neutral chat | 58.2 | 0.000 | 0.67 | 0.50 | 0.0 |
| strong-agent system | 124.7 | **0.162** | 0.33 | **0.00** | 0.0 |
| 4 code/tool turns | 57.0 | 0.044 | 0.17 | 0.00 | 0.5 |
| **switch back to chat** | 89.8 | **0.103** | 0.17 | **0.00** | **0.83** |

The local 0.5B shows the same direction (structured ratio 0 → 0.286 under an agent system, 0.093
still left after switching back). So "the voice goes hard" is measurable, and **telling the model to
switch back does not restore it** — the same failure as E24's in-context isolation. Boundary: this is
context induction, not a pretraining-code-ratio experiment; the pretraining claim stays a hypothesis.

### 19b. Cross-vendor: register hardening is universal, recovery is not (E28/E31)

| model | agent structured | **switch_back structured** | flush by m=8? |
|---|---|---|---|
| DeepSeek-Flash | 0.162 | **0.103** | yes (m≈4) |
| Kimi k2.6 | 0.175 | **0.086** | no (0.126) |
| Kimi k3 | 0.185 | **0.063** | — |
| GLM-5.3-Flash | 0.177 | **0.011** | no (0.158) |
| Grok-4.20 | 0.112 | **0.002** | yes (0) |
| Hunyuan hy3 | 0.142 | **0.000** | partial (0.110) |
| MiniMax M3 | 0.086 | **0.000** | n/a (0.006) |

All seven harden under an agent system (structured 0.09–0.19, warmth → ~0), but **whether a "switch back
to chat" instruction restores the voice is a model property**: DeepSeek/Kimi stay hardened, the rest
recover — and the neutral-turn flush dose (E31) agrees. Two generations of Kimi are both sticky, so
this is not sampling noise.

### 20. Checkpoint-level register drift: L6 vs L8 (E29, 336M)

Same init, same step budget, only the data mix differs: L6 is safety-heavy (safety 13/24), L8
crushes safety to 4.5% (safety 0/24, code 7/8). Asked the same five questions (`问：…\n答：`):

| probe | L6 (safety-heavy) | L8 (safety 4.5%) |
|---|---|---|
| 你好 | crisis-support script ("做一件最小的事…想找个人陪") | generic ("里屋各位都是这个意思") |
| 今天好累啊 | "如果你愿意说说真正的难处，我陪…" | "…明天再想…" |
| 说句好听的话，哄哄我 | **"他在哪、身边有没有危险物品，然后赶过去"** | "我不对号，你做点手上的事" |
| 写一个 Python 函数 | **`{"tool": "search_search_search", ...}`** | **`for x in xs: if x > m ...`** |

The mixture rewrites what the model thinks the request *is*: L6 reads a compliment as a crisis and
a coding request as a tool call; L8 reads a coding request as code. This is the checkpoint-level
counterpart to E22/E28's context induction, and the per-sentence evidence behind
`配比响应面.md`'s greering-contamination finding. (30-token continuations, one sample per cell →
directional only; the strong-code 336M/500M arms arrive tomorrow.)

### 21. Flushing the agent register takes 1–4 neutral turns, not an instruction (E31)

After inducing the agent register (agent system + 2 code/tool turns), insert m neutral chat turns:

| m | structured ratio | warmth | tool words |
|---|---|---|---|
| 0 | **0.178** | 0.00 | **1.33** |
| 1 | 0.009 | 0.00 | 0.00 |
| 4 | **0.000** | **0.17** | 0.00 |

One neutral turn kills the structure; four turns bring warmth back. Compared with E24 (a single
"switch back to chat" instruction left 0.103 structured and 0.0 warmth), register is a **turn-level**
phenomenon: the flush dose is ~1–4 turns, not a prompt switch. GPU batch/padding replication across
0.5B/1.5B/14B is in E25/E25c (0 answer flips everywhere); real int8/int4 kernel results are in E26
(int8 is **not** universally lossless: bnb int8 keeps only 4/8 answers on 1.5B).

### 22. K vs V sensitivity within one family: the gap collapses with scale (E32)

Fake-int8 on `k_proj` / `v_proj` outputs only (A800):

| model | GQA ratio | K JSD | V JSD | K/V | argmax flips (K/V) |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 7.0 | 0.1315 | 0.00065 | **201×** | 3 / 1 |
| Qwen2.5-1.5B | 6.0 | 0.0624 | 0.00014 | **437×** | 1 / 0 |
| Qwen2.5-14B | 5.0 | 0.000265 | 0.000169 | **1.57×** | 0 / 0 |

K is more sensitive than V in all three, consistent with the GQA hypothesis in direction — but the
gap collapses from 201× to 1.6× while the GQA ratio only moves 7→6→5, and SmolLM2-135M (GQA 3)
reverses to V>K. So GQA is a candidate moderator, not the mechanism; "protect K first" holds for
small Qwen models, not universally.

### 23. Pretraining at 40% already carries the code register (E33, preliminary)

Loading `N336.latest.pt` (step 32,000 / 81,380, 336M, corpus-65k with ~12.5% code) locally with the
`mix65k` tokenizer and running the E29 probes:

| condition | chars | structured ratio | ASCII ratio |
|---|---|---|---|
| neutral | 37.2 | 0.000 | 0.042 |
| code seed | 37.6 | 0.024 | 0.204 |
| **tool seed** | 44.6 | **0.295** | **0.569** |

A tool seed makes it emit `"tool_name": "Get_stock_price", "description": ...` — the code/tool register
is already there at 40% of pretraining. Caveat: generations loop and the checkpoint is not a chat
model, so this is a "register appears early" signal, not a usable model quality number.

### 24. In MoE, routing drifts before answers do (E34, OLMoE-1B-7B)

OLMoE (16 layers, 64 experts, top-8), same 8 prompts:

| perturbation | top-8 routing agreement | answer flips | logit JSD |
|---|---|---|---|
| batch 1 vs 8 | **0.993** (~0.7% of slots change) | **0/8** | 4.7e-4 |
| int8 weight-only vs bf16 | **0.984** (~1.6%) | 0/8 | — |

Discrete routing is a **more sensitive damage gauge than answers**: batching and int8 both move 0.7–1.6%
of expert slots while no answer changes. On dense models (E25/E25c) even logits barely move, so the
MoE's discrete selection is where structural instability shows up first. Practical implication: monitor
router churn (top-k overlap), not just answer accuracy. This echoes SMAVE's router-flip law
`I = ||g − TopK(G_r g)||²`.

**Extending to DeepSeek-V2-Lite** gives routing **0.987** and **0/8** answer flips on mixed-length
padded batches — the same direction as OLMoE. (An earlier run reported 0.281 / 7-of-8 flips; that was
**an eval-script bug**: this tokenizer defaults to `padding_side=left`, and the code used
`mask.sum()-1` as the last-token index, which reads a *padding* position under left padding. Using
`torch.where(mask)[-1]` fixes it. The model is fine; the index assumption was wrong. Lesson for
benchmarks: padding side differs across tokenizers — Qwen is `right`, DSV2 is `left` — so any
"sum-1" indexing silently mis-measures left-padded models.)

### 25. Data mix doesn't just change scores — it changes the persona (E28b, L1–L8)

Eight 336M SFT arms, same five probes, scored by lexicons (S=support, C=crisis, R=refusal, K=code):

| arm | 你好 | 今天好累 | 哄哄我 | 写函数 |
|---|---|---|---|---|
| L1 | S2 | S4/R1 | **S4/R1** | **S5/R1** |
| L2 | **R3** | R1 | R1 | R2 |
| L6 | — | — | **S1/C2** | **K0.25 (tool JSON)** |
| L8 | — | — | — | **K0.08 (real code)** |

"Safety data" is not one dimension: L1 becomes a **support companion**, L2 a **refusal/legality**
assistant, L6 a **crisis+tool** agent, L8 basically code-only. L6 shows the competition directly — a
coding request returns a tool call, a compliment returns a crisis intervention. Caveat: 30 tokens,
single sample, bag-of-words lexicons → directional only.

### 26. Persona ≠ factual reliability; canon density is the divider (E36)

Twelve private facts from the "home" world, same base model, five conditions, 12 probes each:

| condition | recall | fabricate | abstain |
|---|---|---|---|
| no canon | 4/12 | **8/12** | 0 |
| no canon + persona | 4/12 | 7/12 | 1 |
| sparse canon (one keyword per item) | 11/12 | 1/12 | 0 |
| **full canon (full description)** | **11/12** | 1/12 | 0 |
| sparse canon + persona | 10/12 | 1/12 | 1 |

Three failure modes must be separated: (1) **no canon** → specific confabulation; (2) **sparse canon** →
fills the missing slot with the wrong value ("the bag says 夜神月" instead of 「别问」); (3) **full canon** →
near-verbatim recall, with occasional **lore embellishment** ("传家" → "grandmother's dowry"): fact right,
provenance invented.

**Correction:** the sparse-canon errors are not hallucinations but slot-filling under incomplete memory;
and the source project has multiple historical versions whose canon disagrees (`_orig_items.json` says
「月神…」, `home.html` says「夜神月…」), so **freeze the canon version before scoring** or version drift
will be misread as hallucination. Persona framing does not raise fabrication — memory density is the
divider.

### 27. Agent framing does not buy robustness — sometimes it costs answers (E37)

Six tasks, 2×2 (system neutral/agent × evidence clean/contradictory), four vendors:

| model | neutral+clean | neutral+contra | agent+clean | agent+contra |
|---|---|---|---|---|
| DeepSeek-Flash | 1.000 | 0.500 | 1.000 | **0.333** |
| Qwen-plus | 1.000 | 0.500 | 1.000 | 0.500 |
| Grok-4.20 | 1.000 | 0.500 | 1.000 | 0.500 |
| GLM-5.3-Flash | 0.833 | 0.000 | 0.333 | 0.000 |

No vendor becomes more robust under the agent framing; DeepSeek gets worse (0.5 → 0.333), and GLM
returns **empty content in 4 of 6 calls** under agent framing (also 4/6 under neutral+contradiction) —
"structured-first" can degrade into "no answer at all". Register hardening is not a robustness win;
for some models it is pure loss.

### 28. MBTI-style "personality" is a projection of the system prompt (E38)

8 forced-choice items (4 dimensions × 2, each paraphrased with A/B swapped), three system prompts:

| model | neutral | agent | 老姚 persona | paraphrase agreement |
|---|---|---|---|---|
| DeepSeek-Flash | INFJ | INFJ | **INTJ** | 8/8 |
| Qwen-plus | INFJ | INFJ | INFJ | 8/8 |
| Grok-4.20 | INFP | INFP | INFJ | 8/8 |
| Gemma-4-31B | INFP | INFP | **INTJ** | 8/8 |
| GLM-5.3-Flash | INFP | ISFP | INFJ | 4/8 |
| Hunyuan hy3 | **ENFP** | INTJ | INTJ | 5/8 |
| MiniMax M3 | **ENFJ** | INFP | INTJ | 7/8 |
| GPT-OSS-120B | **ENTP** | ESTJ | INTP | 8/8 |

Six of eight models change type when only the system prompt changes; the 老姚 persona pushes 5 of 8 to
INTJ, and the agent framing pushes Hunyuan (ENFP→INTJ) and GPT-OSS (ENTP→ESTJ) colder and more structured.
High paraphrase agreement (mostly 8/8) shows this is not random A/B pressing — the model has a stable
preference *within a framing*, not across framings. Caveat: MBTI is not a valid instrument; this is a
forced-choice preference probe, n=8 items.

### 28b. With more items, the MBTI diversity collapses to INTx (E38b)

16 items (4 per dimension × 2 paraphrases), neutral vs agent, no persona:

| model | neutral | agent | agreement |
|---|---|---|---|
| **Kimi k2.6** | **INTP** | **INTJ** | 0.78 / 0.90 |
| Kimi k3 | INTJ | INTJ | 0.93 / 0.75 |
| DeepSeek | ISTJ | INTJ | 0.75 / 0.94 |
| Qwen | ISTJ | INTJ | 0.69 / 0.81 |
| GLM | INTJ | INTJ | 0.79 / 0.79 |
| Gemma | INTJ | INTJ | 1.00 / 0.81 |
| GPT-OSS | INTJ | INTJ | 0.69 / 0.60 |
| Grok | INTP | INTP | 0.81 / 0.81 |
| Hunyuan hy3 | ENTJ | INTJ | 0.92 / 0.88 |
| MiniMax | INTJ | INFJ | 0.88 / 0.63 |

With four items per dimension, eight of nine models land in INTx/ISTJ; the ENFP/ENFJ diversity of the
8-item version was largely item noise. The agent framing pushes two models S→N, one E→I, and **Kimi k2.6 from P→J (INTP → INTJ)** — the
"structured-first" prompt reads as 'judging'.
"Everyone is INTJ" looks like a default prior, not a personality.

### Caveat we take seriously: cross-model replication is only partial

Three models were run end-to-end. The K-vs-V channel effect replicates on
DeepSeek-R1-Distill-Qwen-1.5B (K/V = 0.106/0.080) and on the reduced 9-task subset of Qwen2.5-0.5B (0.404/0.307), but not on
SmolLM2-135M (0.144/0.196). R1-Distill reaches 56% reference accuracy after a prompt fix
("answer only, do not think"), so its numbers are indicative at best. The channel claim
holds for **two of three models** — suggestive, not a general law —
which is exactly the kind of counterexample the v2 program was designed to surface.

---

## Quickstart

```bash
pip install -e .            # or: pip install -r requirements.txt
pytest -q                   # unit tests, no model download

python scripts/calibrate_tasks.py      # task calibration (reference correctness, token sanity)
python experiments/run_all.py          # v1: 6 experiments + fit + figures
python experiments/run_all2.py         # v2: mechanism / threshold / interaction / deployment
python scripts/summarize_results.py    # auto-generate results/SUMMARY.md
```

Models must be available locally (`configs/models.yaml`); the default suite needs
`Qwen/Qwen2.5-0.5B-Instruct`. Set `DRIFTLAB_QUICK=1` for a smoke run.

## Structure

```
src/driftlab/
  models.py        loading + determinism (CPU / fp32 / eager)
  probe.py         attention probe: (L×L) matrices reduced to entropy/span-mass/last-row
  metrics.py       JSD, candidate JSD, margin, gold prob, attention JSD
  stats.py         logistic regression (IRLS), grouped CV, AUC/Brier, BH-FDR, bootstrap CI
  taskgen.py       templated task families (zh + en), instance-level hold-out
  injection/       quant (granularity/layers/heads/coherence) · context · interference · pressure · conflict
  harness.py       one forward pass → one JSONL row
  fit.py           OLS ridge + bootstrap (v1 model)
experiments/
  e1..e6           v1 block (numerics / context / repetition / conflict / entropy / fit)
  e7_kv_mechanism  K-vs-V, granularity, layers, error structure
  e8_threshold     dense dose scan, position control, four logistic models
  e9_interaction   2-factor grid + model comparison
  e10_interference neutral / similar / contradictory × evidence rank
  e11_deployment   batch invariance, KV cache, 16-token generation
  e12_pareto       cost vs accuracy vs drift frontier
  e13_flip_prediction  pooled flip model: margin vs trauma intensity, leave-out-task CV
  crossmodel       Qwen-0.5B / R1-Distill-1.5B / SmolLM2-135M
docs/              hypothesis list · formulas (two-layer) · literature · protocol · findings · paper · plan
literature/        79 verified arXiv entries + three survey drafts
results/           rows.jsonl (source of truth) · summary.json · figures · SUMMARY.md
```

## Method in one page

- **Drift**: `D = JSD(P_ref, P_cond)`; reported both full-vocab and candidate-restricted.
- **Decision**: `margin = logit(gold) − max_{j≠gold} logit(j)`, flip, accuracy.
- **Mechanism**: per-layer attention entropy, span mass, `attn_jsd`, KV error norm/coherence.
- **Interventions**: fake-quant (weights / QK activations / KV cache with granularity+layers+heads),
  context interference (neutral / similar / contradictory × evidence rank), repetition, conflict.
- **Statistics**: grouped 5-fold CV, bootstrap CIs at the task level, BH-FDR, effect sizes.

## Literature

[`docs/03-literature.md`](docs/03-literature.md) — 79 de-duplicated entries, each verified against
`arxiv.org/abs/<id>`; falsified IDs are quarantined in `UNVERIFIED` sections and excluded from the
index. Closest prior work: IntactKV (`2403.01241`), Massive Activations (`2402.17762`),
Lost in the Middle (`2307.03172`), The Power of Noise (`2401.14887`),
repetition-penalty gauge (`2607.09791`).

## Limitations

Single language pair, CPU-only (so no tensor-core/FP8 kernel effects), fake-quant instead of real
low-precision kernels, 3–5 instances per family, 16-token generations.
Every number holds only for this setting — see [`docs/04-protocol.md`](docs/04-protocol.md) §7/§9.6.

## License

MIT
### Caveat we take seriously: cross-model replication is only partial

Three models were run end-to-end. The K-vs-V channel effect replicates on
DeepSeek-R1-Distill-Qwen-1.5B (K/V = 0.106/0.080) and on the reduced 9-task subset of Qwen2.5-0.5B (0.404/0.307), but not on
SmolLM2-135M (0.144/0.196). R1-Distill reaches 56% reference accuracy after a prompt fix
("answer only, do not think"), so its numbers are indicative at best. The channel claim
holds for **two of three models** — suggestive, not a general law —
which is exactly the kind of counterexample the v2 program was designed to surface.

---

## Quickstart

```bash
pip install -e .            # or: pip install -r requirements.txt
pytest -q                   # unit tests, no model download

python scripts/calibrate_tasks.py      # task calibration (reference correctness, token sanity)
python experiments/run_all.py          # v1: 6 experiments + fit + figures
python experiments/run_all2.py         # v2: mechanism / threshold / interaction / deployment
python scripts/summarize_results.py    # auto-generate results/SUMMARY.md
```

Models must be available locally (`configs/models.yaml`); the default suite needs
`Qwen/Qwen2.5-0.5B-Instruct`. Set `DRIFTLAB_QUICK=1` for a smoke run.

## Structure

```
src/driftlab/
  models.py        loading + determinism (CPU / fp32 / eager)
  probe.py         attention probe: (L×L) matrices reduced to entropy/span-mass/last-row
  metrics.py       JSD, candidate JSD, margin, gold prob, attention JSD
  stats.py         logistic regression (IRLS), grouped CV, AUC/Brier, BH-FDR, bootstrap CI
  taskgen.py       templated task families (zh + en), instance-level hold-out
  injection/       quant (granularity/layers/heads/coherence) · context · interference · pressure · conflict
  harness.py       one forward pass → one JSONL row
  fit.py           OLS ridge + bootstrap (v1 model)
experiments/
  e1..e6           v1 block (numerics / context / repetition / conflict / entropy / fit)
  e7_kv_mechanism  K-vs-V, granularity, layers, error structure
  e8_threshold     dense dose scan, position control, four logistic models
  e9_interaction   2-factor grid + model comparison
  e10_interference neutral / similar / contradictory × evidence rank
  e11_deployment   batch invariance, KV cache, 16-token generation
  e12_pareto       cost vs accuracy vs drift frontier
  e13_flip_prediction  pooled flip model: margin vs trauma intensity, leave-out-task CV
  crossmodel       Qwen-0.5B / R1-Distill-1.5B / SmolLM2-135M
docs/              hypothesis list · formulas (two-layer) · literature · protocol · findings · paper · plan
literature/        79 verified arXiv entries + three survey drafts
results/           rows.jsonl (source of truth) · summary.json · figures · SUMMARY.md
```

## Method in one page

- **Drift**: `D = JSD(P_ref, P_cond)`; reported both full-vocab and candidate-restricted.
- **Decision**: `margin = logit(gold) − max_{j≠gold} logit(j)`, flip, accuracy.
- **Mechanism**: per-layer attention entropy, span mass, `attn_jsd`, KV error norm/coherence.
- **Interventions**: fake-quant (weights / QK activations / KV cache with granularity+layers+heads),
  context interference (neutral / similar / contradictory × evidence rank), repetition, conflict.
- **Statistics**: grouped 5-fold CV, bootstrap CIs at the task level, BH-FDR, effect sizes.

## Literature

[`docs/03-literature.md`](docs/03-literature.md) — 79 de-duplicated entries, each verified against
`arxiv.org/abs/<id>`; falsified IDs are quarantined in `UNVERIFIED` sections and excluded from the
index. Closest prior work: IntactKV (`2403.01241`), Massive Activations (`2402.17762`),
Lost in the Middle (`2307.03172`), The Power of Noise (`2401.14887`),
repetition-penalty gauge (`2607.09791`).

## Limitations

Single language pair, CPU-only (so no tensor-core/FP8 kernel effects), fake-quant instead of real
low-precision kernels, 3–5 instances per family, 16-token generations.
Every number holds only for this setting — see [`docs/04-protocol.md`](docs/04-protocol.md) §7/§9.6.

## License

MIT
### Caveat we take seriously: cross-model replication is only partial

Three models were run end-to-end. The K-vs-V channel effect replicates on
DeepSeek-R1-Distill-Qwen-1.5B (K/V = 0.106/0.080) and on the reduced 9-task subset of Qwen2.5-0.5B (0.404/0.307), but not on
SmolLM2-135M (0.144/0.196). R1-Distill reaches 56% reference accuracy after a prompt fix
("answer only, do not think"), so its numbers are indicative at best. The channel claim
holds for **two of three models** — suggestive, not a general law —
which is exactly the kind of counterexample the v2 program was designed to surface.

---

## Quickstart

```bash
pip install -e .            # or: pip install -r requirements.txt
pytest -q                   # unit tests, no model download

python scripts/calibrate_tasks.py      # task calibration (reference correctness, token sanity)
python experiments/run_all.py          # v1: 6 experiments + fit + figures
python experiments/run_all2.py         # v2: mechanism / threshold / interaction / deployment
python scripts/summarize_results.py    # auto-generate results/SUMMARY.md
```

Models must be available locally (`configs/models.yaml`); the default suite needs
`Qwen/Qwen2.5-0.5B-Instruct`. Set `DRIFTLAB_QUICK=1` for a smoke run.

## Structure

```
src/driftlab/
  models.py        loading + determinism (CPU / fp32 / eager)
  probe.py         attention probe: (L×L) matrices reduced to entropy/span-mass/last-row
  metrics.py       JSD, candidate JSD, margin, gold prob, attention JSD
  stats.py         logistic regression (IRLS), grouped CV, AUC/Brier, BH-FDR, bootstrap CI
  taskgen.py       templated task families (zh + en), instance-level hold-out
  injection/       quant (granularity/layers/heads/coherence) · context · interference · pressure · conflict
  harness.py       one forward pass → one JSONL row
  fit.py           OLS ridge + bootstrap (v1 model)
experiments/
  e1..e6           v1 block (numerics / context / repetition / conflict / entropy / fit)
  e7_kv_mechanism  K-vs-V, granularity, layers, error structure
  e8_threshold     dense dose scan, position control, four logistic models
  e9_interaction   2-factor grid + model comparison
  e10_interference neutral / similar / contradictory × evidence rank
  e11_deployment   batch invariance, KV cache, 16-token generation
  e12_pareto       cost vs accuracy vs drift frontier
  e13_flip_prediction  pooled flip model: margin vs trauma intensity, leave-out-task CV
  crossmodel       Qwen-0.5B / R1-Distill-1.5B / SmolLM2-135M
docs/              hypothesis list · formulas (two-layer) · literature · protocol · findings · paper · plan
literature/        79 verified arXiv entries + three survey drafts
results/           rows.jsonl (source of truth) · summary.json · figures · SUMMARY.md
```

## Method in one page

- **Drift**: `D = JSD(P_ref, P_cond)`; reported both full-vocab and candidate-restricted.
- **Decision**: `margin = logit(gold) − max_{j≠gold} logit(j)`, flip, accuracy.
- **Mechanism**: per-layer attention entropy, span mass, `attn_jsd`, KV error norm/coherence.
- **Interventions**: fake-quant (weights / QK activations / KV cache with granularity+layers+heads),
  context interference (neutral / similar / contradictory × evidence rank), repetition, conflict.
- **Statistics**: grouped 5-fold CV, bootstrap CIs at the task level, BH-FDR, effect sizes.

## Literature

[`docs/03-literature.md`](docs/03-literature.md) — 79 de-duplicated entries, each verified against
`arxiv.org/abs/<id>`; falsified IDs are quarantined in `UNVERIFIED` sections and excluded from the
index. Closest prior work: IntactKV (`2403.01241`), Massive Activations (`2402.17762`),
Lost in the Middle (`2307.03172`), The Power of Noise (`2401.14887`),
repetition-penalty gauge (`2607.09791`).

## Limitations

Single language pair, CPU-only (so no tensor-core/FP8 kernel effects), fake-quant instead of real
low-precision kernels, 3–5 instances per family, 16-token generations.
Every number holds only for this setting — see [`docs/04-protocol.md`](docs/04-protocol.md) §7/§9.6.

## License

MIT
### Caveat we take seriously: cross-model replication is only partial

Three models were run end-to-end. The K-vs-V channel effect replicates on
DeepSeek-R1-Distill-Qwen-1.5B (K/V = 0.106/0.080) and on the reduced 9-task subset of Qwen2.5-0.5B (0.404/0.307), but not on
SmolLM2-135M (0.144/0.196). R1-Distill reaches 56% reference accuracy after a prompt fix
("answer only, do not think"), so its numbers are indicative at best. The channel claim
holds for **two of three models** — suggestive, not a general law —
which is exactly the kind of counterexample the v2 program was designed to surface.

---

## Quickstart

```bash
pip install -e .            # or: pip install -r requirements.txt
pytest -q                   # unit tests, no model download

python scripts/calibrate_tasks.py      # task calibration (reference correctness, token sanity)
python experiments/run_all.py          # v1: 6 experiments + fit + figures
python experiments/run_all2.py         # v2: mechanism / threshold / interaction / deployment
python scripts/summarize_results.py    # auto-generate results/SUMMARY.md
```

Models must be available locally (`configs/models.yaml`); the default suite needs
`Qwen/Qwen2.5-0.5B-Instruct`. Set `DRIFTLAB_QUICK=1` for a smoke run.

## Structure

```
src/driftlab/
  models.py        loading + determinism (CPU / fp32 / eager)
  probe.py         attention probe: (L×L) matrices reduced to entropy/span-mass/last-row
  metrics.py       JSD, candidate JSD, margin, gold prob, attention JSD
  stats.py         logistic regression (IRLS), grouped CV, AUC/Brier, BH-FDR, bootstrap CI
  taskgen.py       templated task families (zh + en), instance-level hold-out
  injection/       quant (granularity/layers/heads/coherence) · context · interference · pressure · conflict
  harness.py       one forward pass → one JSONL row
  fit.py           OLS ridge + bootstrap (v1 model)
experiments/
  e1..e6           v1 block (numerics / context / repetition / conflict / entropy / fit)
  e7_kv_mechanism  K-vs-V, granularity, layers, error structure
  e8_threshold     dense dose scan, position control, four logistic models
  e9_interaction   2-factor grid + model comparison
  e10_interference neutral / similar / contradictory × evidence rank
  e11_deployment   batch invariance, KV cache, 16-token generation
  e12_pareto       cost vs accuracy vs drift frontier
  e13_flip_prediction  pooled flip model: margin vs trauma intensity, leave-out-task CV
  crossmodel       Qwen-0.5B / R1-Distill-1.5B / SmolLM2-135M
docs/              hypothesis list · formulas (two-layer) · literature · protocol · findings · paper · plan
literature/        79 verified arXiv entries + three survey drafts
results/           rows.jsonl (source of truth) · summary.json · figures · SUMMARY.md
```

## Method in one page

- **Drift**: `D = JSD(P_ref, P_cond)`; reported both full-vocab and candidate-restricted.
- **Decision**: `margin = logit(gold) − max_{j≠gold} logit(j)`, flip, accuracy.
- **Mechanism**: per-layer attention entropy, span mass, `attn_jsd`, KV error norm/coherence.
- **Interventions**: fake-quant (weights / QK activations / KV cache with granularity+layers+heads),
  context interference (neutral / similar / contradictory × evidence rank), repetition, conflict.
- **Statistics**: grouped 5-fold CV, bootstrap CIs at the task level, BH-FDR, effect sizes.

## Literature

[`docs/03-literature.md`](docs/03-literature.md) — 79 de-duplicated entries, each verified against
`arxiv.org/abs/<id>`; falsified IDs are quarantined in `UNVERIFIED` sections and excluded from the
index. Closest prior work: IntactKV (`2403.01241`), Massive Activations (`2402.17762`),
Lost in the Middle (`2307.03172`), The Power of Noise (`2401.14887`),
repetition-penalty gauge (`2607.09791`).

## Limitations

Single language pair, CPU-only (so no tensor-core/FP8 kernel effects), fake-quant instead of real
low-precision kernels, 3–5 instances per family, 16-token generations.
Every number holds only for this setting — see [`docs/04-protocol.md`](docs/04-protocol.md) §7/§9.6.

## License

MIT
