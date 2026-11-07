# The Illusion of Attention

**Margin Crossing, Context Conflict, and Low-Precision K Channels Drive Semantic Drift in LLMs**

> English edition of `docs/06-paper.md` (Chinese draft). Every number is reproduced from
> `results/` and verified by `scripts/check_paper_numbers.py` (39/39 checks pass).

---

## Abstract

**Language models get workplace injuries too: miscalculation (precision), over-exposure
(contradictory context), and being pushed over the line (margin crossing zero).** Semantic drift —
the measurable shift of a model's next-token distribution relative to a reference condition, with
weights and intent held almost fixed — is what these three physical processes leave behind. Across 600+
controlled interventions on Qwen2.5-0.5B/1.5B/14B, 10 hosted models, and three platforms
(CPU, A800, Ascend 910B3), we measure candidate-restricted JSD, margin, and accuracy.

**Mechanistic intuition.** Contradictory evidence is the main flip driver (14% vs 1% for neutral):
as the contradiction dose goes from 1 to 4, the margin between the gold answer and the contradicted
value falls monotonically from +4.60 to −0.67, and **every flip happens while the margin is
negative** (sign agreement 24/24, AUC 1.0). Within the condition "a flip has occurred", margin is a
near-perfect explanatory variable — which is where the *illusion of attention* comes from: attention
share correlates with margin (r=−0.84) but has coefficient ≈0 in a joint model; it is an upstream
mediator.

**The counter-intuitive failure.** Margin is the **concomitant state of a flip, not an observable
predictor of it**: under zero-shot leave-one-record-out validation, margin alone predicts flips at
OOF AUC **0.418** (below chance, q=0.12), whereas the conflict load
`L = w1·kv_err_norm + w2·n_conflict` reaches **0.773** (q=0.002). "Explaining a flip that happened"
and "predicting a flip that has not happened" are **two different statistical tasks** — this is the
central tension of the paper.

**A deployable substitute, with its boundary.** Conflict sources can be detected without an oracle
by leave-one-record-out Δmargin (Top-1 21/24, AUC 0.944), and soft gating cuts flips from 4/24 to
1/24 — **but it needs logits**; on answer-only APIs detection degrades to 0.36 for the 2026-10 model — the 2026-11 versions answer
so many prompts correctly that there is nothing left to detect — and sampling-based margins only
partially substitute (Top-1 2/4, AUC 0.719). On precision: fp16 is harmless — no answer changes in any condition. int8 changes answers **only at
0.5B** (5–6 items); from 1.5B to 14B it changes **0–1**. The int8 red line is therefore a **small-model
red line**: larger models are not immune, they absorb the shift through margin headroom (3.9→19.4), and
still flip on low-margin items. We retain a
**two-layer model** (drift continuous, flipping thresholded) and extend it to three loci — logits,
routing, and register — whose common structure is **some margin crossing zero**. The v1 linear
additive formula (R²=0.373, 33% per-task sign agreement) is falsified by our own data; cross-model
replication is **partial** and failures are reported.

## 1 Introduction

"Off-topic answers" are usually attributed to capability or randomness, but what users observe is
finer: the *tendency* of the same request changes across deployment configurations; stuffing
retrieved logs makes the model pick the wrong value; raising `repetition_penalty` from 1.0 to 1.3
turns `set()` into another token. The common structure is that **the model and the question are
unchanged, the condition changed, and the output distribution shifted systematically**. Defining
semantic drift strictly as "a measurable shift relative to a reference condition" makes it
measurable on a laptop and falsifiable. The three phenomena we started from — the 28× KV-vs-QK gap,
continuous attention dilution with abrupt flips, and the `−19.9·lnθ` penalty law — are **starting
points, not results**: each is easy to observe and easy to over-generalize.

**The first intuition, and how our own data killed it.** The natural hypothesis is linear
additivity: drift ≈ precision term + noise term + repetition term. Fitting that v1 formula on a
controlled grid gives R²=0.373 and a per-task sign agreement of 33% — it predicts the *direction*
wrong. We therefore turned to structure: at the same 4-bit budget, quantizing only K yields DS 0.663
vs 0.304 for only V; the first third of layers 0.585 vs the last third 0.294. *Which channel and
which layer* the error enters replaces *how large* it is as the first-layer explanatory variable.

**Margin explains a flip that happened, but cannot predict one that has not.** Across contradiction
doses 1→4, margin falls monotonically from +4.60 to −0.67 and every flip lies in margin<0
(24/24, AUC 1.0). Yet as a predictive feature under held-out validation, margin scores OOF AUC
0.418 — below chance. This is not a contradiction: **an explanatory variable answers "why did this
one flip", a predictive variable answers "which ones will flip next"**. The former can be nearly
perfect; the latter needs an observable load quantity (conflict count, KV error norm) rather than
the concomitant state of the outcome. Conflating the two is a common misreading in this area.

**From mechanism to a deployable signal — with its boundary stated up front.** The conflict load
`L = w1·kv_err_norm + w2·n_conflict` reaches OOF AUC 0.773 (q=0.002) and directly supports
detection: leave-one-record-out Δmargin identifies conflict sources (Top-1 21/24, AUC 0.944), and
soft gating cuts flips from 4/24 to 1/24. **Detection needs logits**: on answer-only APIs the rate
degrades to 0.36 and sampling only partially recovers it (Top-1 2/4, AUC 0.719). We state this
boundary here rather than hiding it in limitations. There is also a direct RAG implication: the real
record-level eviction in E51 shows that attention-mass ranking (H2O-style) deletes the evidence and keeps
the contradiction — **the contradictory documents retrieved into context are deadlier than noise**.

**Contributions.** (each with its boundary)

1. **A controlled, number-by-number reproducible framework**: 45 experiments and 600+ interventions,
   with `results/` as the single source of truth and `scripts/check_paper_numbers.py` re-deriving
   every paper number (39/39 currently consistent).
2. **Two negative results**: the v1 linear additive formula is falsified (R²=0.373, 33% sign
   agreement), and the generalizable predictiveness of margin is falsified (OOF AUC 0.418). We treat
   these as contributions, not footnotes: the field's intuition that "margin matters" needs to be
   split into *explanation* and *prediction*.
3. **Conflict load as a deployable flip predictor**: OOF AUC 0.773, with a detector (Top-1 21/24,
   AUC 0.944) and soft gating (flips 4/24→1/24), and an explicit statement of when it fails
   (0.36 on logit-free APIs).
4. **Cross-hardware precision experiments (0.5B controlled evidence)**: fp16 truncation of K changes
   0/24 answers on all three platforms, while int8 attention is the red line (−0.45…−0.88, 4–8/24);
   the effect is directionally consistent on CPU/A800/Ascend with the smallest magnitude on A800
   (dtype ~28%, the rest a kernel-level open problem). **This claim is currently controlled evidence
   at 0.5B**; 1.5B saturated the task set and could not be used for the int8 comparison.

**Reading guide — three threads.** (1) *Channel and layer* (§5.1, §5.3, §5.20): K>V by 2.2×,
early>late by 2.0×, and magnitude/coherence explain little. (2) *Explanation vs prediction* (§5.4,
§5.5, §5.12, §5.19–5.20): margin explains a flip that happened (24/24, AUC 1.0) but not one that has
not (0.418 vs 0.773); conflict sources are detectable and gatable, but need logits. (3) *int8 is a
small-model red line* (§5.21–5.21d): fp16 is harmless; int8 causes 5–6 answer changes at 0.5B and 0–1
from 1.5B to 14B, absorbed by margin headroom. Register, persona and benchmark-dimension results are in Appendix A.

## 2 Related work

- **Structural quantization error**: LLM.int8 (`2208.07339`), Massive Activations (`2402.17762`),
  IntactKV (`2403.01241`). These stop at PPL/downstream accuracy and do not separate *which channel*
  the error enters — E7 does that.
- **Long context and retrieval**: Lost in the Middle (`2307.03172`), The Power of Noise
  (`2401.14887`), The Distracting Effect (`2505.06914`). E8/E10 split "noise" into
  neutral/similar/contradictory and give dose–response curves.
- **Degeneration and alignment tax**: Neural Text Degeneration (`1904.09751`), Unlikelihood Training
  (`1908.04319`), repetition-penalty gauge (`2607.09791`), sycophancy (`2310.13548`).
- **KV-cache compression**: KVTuner (`2502.04420`) reports layer-wise sensitivity consistent with our
  K>V finding.
- **Personality and persona**: Machine Mindset (`2312.12999`), Persistent Personas (`2512.12775`).

---

## 3 Method

### 3.1 Two-layer model

**Layer 1 (drift).**

```
D_{i,c} = JSD(P_{i,0}, P_{i,c})
        = α_i + a_K·E_K + a_V·E_V + Σ_l b_l·1[layer l perturbed] + ε
```

`α_i` is a task fixed effect; `E_K, E_V` are the measured relative perturbations injected into K/V;
the layer terms localize the effect.

**Layer 2 (flip).**

```
P(flip | i,c) = σ( b0 + b_L·L_{i,c} + b_m·m_i + Σ family )
L_{i,c}     = w1·kv_err_norm_{i,c} + w2·n_conflict_{i,c}      (w1, w2 fitted)
```

`m_i` is the reference margin (gold logit − strongest competitor). We include it, but E13 shows it
does not predict flips on its own (OOF AUC 0.418, q=0.12) while the conflict load does (0.773,
q=0.002); the final model therefore treats `L` as the main variable and margin as a moderator.

### 3.2 Interventions

| Variable | Intervention | Implementation |
|---|---|---|
| K channel | quantize K only (per-token/per-channel/per-tensor) | KV hooks in `injection/quant.py` |
| V channel | quantize V only | same |
| Layer | layers 0–7 / 8–15 / 16–23 | module-name filter |
| Context | neutral / similar / contradictory × evidence rank | `injection/interference.py` |
| Dose | 0–20 segments (step 2) | same |
| Repetition | θ ∈ {1.0…1.7}, rounds 1–7 | `injection/pressure.py` |

### 3.3 Metrics and statistics

- Distribution: full-vocab JSD, candidate-restricted JSD, attention JSD.
- Decision: margin, accuracy, flip (relative to reference argmax).
- Mechanism: `kv_err_norm`, `kv_coherence`, span attention mass, per-layer entropy.
- Statistics: task-grouped 5-fold CV AUC/Brier, task-level bootstrap CI, BH-FDR, Cohen's d.

---

### 3.4 Evaluation protocol for reasoning models

Reasoning models (Kimi, the 2026-11 DeepSeek versions) spend an invisible thinking budget before answering,
so the protocol must handle it explicitly:

1. `max_tokens` **≥1024** (Kimi needs 2048); otherwise the thinking consumes the budget, `content` is empty
   and `finish_reason=length`;
2. **record `finish_reason` per call** and retry empty responses instead of scoring them as wrong;
3. record the **model id and collection date** — a version update changes the conclusion (E55);
4. the checker is listed in §8.

## 4 Setup

**Local mechanism experiments** — Qwen2.5-0.5B-Instruct (494M, 24 layers, 14 heads, 2 KV heads,
fp32, eager, CPU); cross-model: DeepSeek-R1-Distill-Qwen-1.5B and SmolLM2-135M-Instruct; GPU
validity on an A800 80GB with 1.5B/14B and two MoE models (OLMoE-1B-7B, DeepSeek-V2-Lite);
Ascend 910B3 for the low-precision replication. Templated task families (6), instance-level hold-out;
mechanism analyses only use tasks the reference answers correctly.

**Hosted models** — 10 APIs (DeepSeek-Flash, Kimi k2.6/k3, GLM-5.3-Flash, Grok-4.20, Hunyuan hy3,
MiniMax M3, Qwen-plus, Gemma-4-31B, GPT-OSS-120B), same E28/E31 protocol. Closed-weight
GPT/Gemini/Claude were region-blocked; open-weight siblings stand in.

**Training-state experiments** — 336M arms L1–L8 (same init, different mixture) and N336 pretrain/SFT
checkpoints, loaded with the training repo's loaders.

### 4.1 Experiment map

| Group | Experiments | One-line result |
|---|---|---|
| Mechanism | E7/E9/E12 | structural K/V and layer damage; precision × noise additive |
| Interference | E8/E10/E14 | neutral 0 flips; contradiction is the killer; retrieval n*=3.81 |
| Prediction | E13 | margin fails (q=0.12); conflict load works (q=0.002) |
| Multi-turn | E15/E16 | low-frequency but irreversible; wrong history overrides evidence |
| Validity | E17/E25/E25b/E25c/E26 | real int8 comparable; GPU 0 flips; padding must be mask-indexed |
| External | E18/E28/E31 | hosted models replicate qualitatively; register hardens universally |
| Chain | E20/E21 | dose→attention→margin→flip; margin sign AUC 1.0 |
| Persona/recovery | E22/E23/E24 | persona prompts are context noise; only reset restores |
| Structure | E29/E32/E34/E35 | mixture→persona; K/V dose; MoE routing drifts first |
| Register | E36–E38 | canon density; agent framing; MBTI is a projection |
| Precision | E39a–E39d/E40/E41 | int8 attention is the red line; fp16 harmless |
| Version | E54/E55 | external 1B references unusable (template/tokenizer); a DeepSeek version update moves onset 1→4/never |
| Deployment | E42/E42b/E43/E45 | eviction deletes evidence; detection needs margin |
| Small models | E33-SFT/E44/E46 | SFT rebalances register; bench 18.3%; dims correlate with register |

---

## 5 Results

### 5.1 Channel and layer (Q1)

| Intervention | DS | error magnitude | flip rate |
|---|---|---|---|
| K only | **0.663** | 0.175 | 66% |
| V only | 0.304 | 0.166 | 41% |
| K+V per-token | 0.678 | 0.171 | 69% |
| K+V per-channel | 0.321 | 0.085 | 41% |
| K+V per-tensor | 0.688 | 0.230 | 76% |
| first 1/3 layers | **0.585** | 0.186 | 69% |
| last 1/3 layers | 0.294 | 0.166 | 38% |

A joint regression on `err` and `coherence` gives R²=0.099 (n=290): magnitude and coherence are
**not** enough; the channel (K vs V, 2.2×) and the layer (early vs late, 2.0×) are.

### 5.2 Neutral dilution almost never flips

355 interventions, 0 flips (30 tasks, 0–20 noise segments, any evidence rank). Neutral dilution is a
weak flip driver; the v1 "threshold" story came from bare-question prompts.

### 5.3 Precision × noise: additive, not super-additive

| precision | dose 0 | dose 6 | dose 12 |
|---|---|---|---|
| fp32 | 0.00 | 0.00 | 0.00 |
| int8 | 0.07 | 0.07 | 0.07 |
| int4 | 0.64 | 0.64 | 0.71 |

Held-out AUC: interaction 0.907 ≈ additive 0.896 > margin+interaction 0.892 (CIs overlap). No
"1+1>2"; precision is the main effect.

### 5.4 Contradiction is the killer

| interference | flip rate | margin loss | evidence attention |
|---|---|---|---|
| none | 0.00 | 0.00 | 0.169 |
| neutral | 0.01 | +1.24 | 0.079 |
| similar | 0.03 | +1.15 | 0.082 |
| contradictory | **0.14** | **+3.38** | 0.116 |

Attention to the evidence is *higher* under contradiction yet the answer flips: the failure is in
conflict resolution, not retrieval.

### 5.5 Flip prediction: margin fails, conflict load works

738 rows from E7/E9/E10 (35 tasks, flip rate 0.278). **Leakage control**: folds are split by *task* — all
instances of a task land in either training or test, never both (no prompt template or task family crosses
the fold boundary), so there is no instance-level leakage; 5 folds are rotated, a logistic model is fitted
inside each fold, and out-of-fold predictions are pooled into the OOF estimate. **Statistics**: per-fold AUC
is reported as mean±sd; CIs come from a task-level bootstrap (1000 resamples of the 35 tasks); p-values test
against 0.5, q-values are BH-FDR over the 4 models:

| model | features | fold AUC | OOF AUC | 95% CI | p | q |
|---|---|---|---|---|---|---|
| M0 | constant | 0.500±0.000 | 0.445 | [0.358, 0.540] | 0.234 | 0.234 |
| M1 | margin_ref | 0.453±0.066 | 0.418 | [0.331, 0.513] | 0.092 | 0.123 |
| **M2** | **conflict load** | **0.813±0.031** | **0.773** | **[0.720, 0.826]** | **0.001** | **0.002** |
| M3 | margin + load + dose | 0.783±0.033 | 0.754 | [0.689, 0.816] | 0.001 | 0.002 |

Margin alone does not predict flips; conflict load does, and adding margin on top slightly hurts.

![Figure 11](../results/figures/fig_main11_e13_explain_vs_predict.png)

**Figure 11** puts explanation and prediction on one axis: margin alone scores **0.418** (below the 0.5
chance line), conflict load **0.773**, and adding margin on top drops it to 0.754 — *explaining is not
predicting*.

### 5.6 Cross-model replication (partial failure)

On a 9-task subset, Qwen2.5-0.5B reproduces K-dominance (0.404 vs 0.307) and R1-Distill-1.5B
reproduces it (0.205 vs 0.023), but **SmolLM2-135M reverses** (0.144 vs 0.196). R1-Distill's
reference accuracy is only 33% under this protocol (format mismatch), so its cross-model conclusion is
invalid. The channel claim therefore holds on **two of three** models — not a general law.

### 5.7 Critical dose

For the retrieval family the critical contradiction count is **n\*=3.81 [3.48, 4.13]**
(task-level bootstrap); comparison/multihop never flip, so their thresholds are non-identifiable.

### 5.8 Multi-turn and history policy

| round | first-token acc | JSD |
|---|---|---|
| 0 | 0.83 | 0.00 |
| 1 | 0.67 | 0.047 |
| 2–3 | 0.67 | 0.047 |

One task in six flips and never recovers. History policy: keeping a *correct* answer is safe
(0.88/0.88/0.75 across formats), while keeping a *wrong* answer drops accuracy to **0.25** and makes
the margin negative.

### 5.9 Real INT8 kernels vs fake-quant

| condition | DS | candidate DS | flip | acc |
|---|---|---|---|---|
| fake int8 | 0.632 | 0.218 | 0.625 | 0.25 |
| real int8 | 0.674 | 0.235 | 0.375 | 0.50 |

Drift agrees within 1.07×, but fake-quant overestimates flips and underestimates accuracy.

### 5.10 Hosted models

All three DeepSeek variants (collected 2026-10; version drift in E55/§5.25) replicate the qualitative pattern (dilution harmless, contradiction
harmful). Restricted to the **5 common tasks**, contradiction numbers become identical (correct 0.60 /
flip 0.40): earlier differences came from task subsets, so cross-vendor comparisons must align tasks.
After alignment, **Kimi k2.6 flips 0.80** — twice DeepSeek. API top-logprobs floor non-chosen tokens
at −9999, so this is behavior-level external validity only.

### 5.11 GPU and low-precision validity

On an A800: batch 2/4/8, fp16↔bf16, eager↔sdpa change logits (max|Δ| 0.50–2.75) but flip **0/8**;
padding direction changes logits (0.87) without flipping answers, *provided* the last real token is
taken via the attention mask (DeepSeek-V2's tokenizer is left-padded; using `sum()-1` fabricates
flips — now enforced by `scripts/check_padding_invariance.py`); a low-margin subset (|margin|<2)
also flips 0/12. Real kernels: torchao int8 8/8 on 0.5B; **bnb int8 keeps only 4/8 on 1.5B**; int4
weight-only 6/8 on 0.5B and 8/8 on 1.5B/14B.

### 5.12 Mechanism chain

| contradictions | flip rate | margin (gold−contra) | contradiction attention share |
|---|---|---|---|
| 1 | 0.00 | +4.60 | 0.345 |
| 2 | 0.00 | +1.84 | 0.488 |
| 3 | 0.00 | +1.20 | 0.567 |
| 4 | 0.667 | −0.67 | 0.622 |

The margin decreases monotonically and crosses zero exactly where flips appear; margin alone gives
AUC 1.0 and 24/24 sign agreement; attention share correlates r=−0.84 (AUC 0.90) but its coefficient
vanishes in a joint model. **The decision variable is the sign of the margin**; attention is the
upstream mediator.

Persona and register experiments (E22–E38) are in **Appendix A**.

### 5.15 MoE routing

OLMoE-1B-7B (16 layers, 64 experts, top-8): batch 1→8 keeps top-8 routing at 0.993, int8 at 0.984,
with **0/8 answer flips**; DeepSeek-V2-Lite replicates at 0.987 / 0/8. (An initial 0.281 / 87.5%
result was a padding bug in our own script and is retracted.) **Routing is a more sensitive damage
sensor than the final answer.**

### 5.19 KV eviction deletes the evidence

Attention masking as an eviction proxy (24 prompts):

| condition | margin | flip rate |
|---|---|---|
| full | +1.74 | 0.167 |
| evict contradicted (low-mass, 50%) | +4.40 | **0.08** |
| evict contradicted (random, 50%) | +6.23 | 0.00 |
| **evict evidence (low-mass, 50%)** | **−4.85** | **1.00** |

The model attends more to contradictions (0.622) than to evidence (0.345), so H2O-style "keep
high-attention tokens" keeps the poison and drops the answer. Soft gating with a **known** conflict
source (E42b) fixes all four flips at −2 logits without deleting tokens.

**E51: real record-level eviction (2026-10-22, A800).** Instead of masking attention, we actually
remove whole records from the input (keep 2 of 5; the instruction is always kept):

| condition | accuracy | margin |
|---|---|---|
| full (all 5) | 0.75 | +2.71 |
| **h2o_doc (keep top-2 by attention mass)** | **0.625** | **+2.33** |
| random_doc (keep 2 at random) | 0.50 | +0.60 |
| **contra_drop (drop contradicted records)** | **1.00** | **+6.79** |
| **evidence_drop (drop the evidence record)** | **0.00** | **−4.41** |

Dropping contradictions makes the model fully correct; dropping evidence makes it fully wrong — the
E42 simulation is reproduced with a real implementation. Mass-ranked selection (0.625) sits between
full (0.75) and random (0.50), confirming that **attention mass is not the right ranking criterion**.

### 5.20 Conflict detection without an oracle

Leave-one-record-out, Δ = margin(without record k) − margin(all):

| metric | value |
|---|---|
| Top-1 hit | 21/24, Wilson 95% [0.69, 0.96] |
| recall@n | 0.951 |
| AUC | 0.944 |
| detector + gating | flips 4/24 → 1/24 |

On answer-only APIs the signal degrades, and it *moves with model versions*: DeepSeek-Chat (2026-10)
4/11 [0.15, 0.65]; DeepSeek-Flash (2026-11) wrong on 1/12 → record hit 1/1; DeepSeek-V4-Pro (2026-11)
0/12 wrong (nothing to detect); GLM 2/2 (n too small);
Kimi answered all 8 sampled prompts correctly, so there was nothing to detect — and as a reasoning
model it returns empty `content` unless `max_tokens` covers the thinking (2048 needed). Sampling-based
margins (E45, 2026-10 model) partially recover the signal (Top-1 2/4 [0.15, 0.85], AUC 0.719) but saturate at high
doses.

### 5.21 The red line is int8 attention

Qwen2.5-0.5B, 24 prompts, `q·k` perturbed before softmax:

| condition | margin shift | flip rate | answers changed |
|---|---|---|---|
| CPU fp32 | −0.875 | 0.500 | 8/24 |
| CPU bf16 | −0.757 | 0.417 | 6/24 |
| Ascend 910B3 (bf16) | −0.664 | 0.458 | 7/24 |
| A800 (bf16) | −0.450 | 0.417 | 4/24 |

fp16 truncation of K changes **0/24** answers on all three platforms.

Two kinds of "dilution" must be separated (avoiding an apparent conflict with §5.9):
**single-turn dilution** (the 355 interventions in §5.2) adds neutral/similar noise within one turn
and almost never flips the answer; **multi-turn history dilution** (§5.9) feeds the model its own
previous wrong answer back, which changes the decision input itself and can drop accuracy from 0.83
to 0.25. The mechanisms differ: one changes information density, the other changes the input. dtype explains only ~28% of the
A800 gap; q/k int8 relative errors are identical (0.0217/0.0142 vs 0.0220/0.0145), and attention JSD
after int8 is identical (0.01002 vs 0.01006), so the residual is kernel-level (softmax/logits).

We state this as a named **open problem**: feed the same q/k/v into a CPU reference softmax and into
the A800 fused-softmax kernel, then replace one component at a time (reduction order, accumulate
dtype, exp implementation) to bisect whether the difference comes from **reduction order** or the
**kernel implementation**. That is a systems paper in itself; we leave it open rather than
speculating. The A800's smaller effect is partly a ceiling (baseline already flips 6/24).

**E49c: reduction order and exp implementation (2026-10-22).** We implement flash-style online
softmax explicitly in PyTorch with chunking (i.e. changing the association order), and switch
accumulate precision and exp/exp2. Fixed 24-prompt paired comparison:

| config | ref margin | int8 margin | shift |
|---|---|---|---|
| fp32 acc / chunk 32 / exp2 | 2.672 | 2.461 | **−0.211** |
| fp32 acc / chunk 128 / exp2 | 2.664 | 2.523 | **−0.141** |
| fp32 acc / chunk 1024 / exp2 | 2.695 | 2.549 | **−0.146** |
| fp32 acc / chunk 128 / exp | 2.638 | 2.383 | −0.255 |
| bf16 acc / chunk 32 / exp2 | 2.779 | 2.560 | −0.219 |
| bf16 acc / chunk 128 / exp2 | 2.839 | 2.495 | −0.344 |
| bf16 acc / chunk 128 / exp | 2.664 | 2.341 | −0.323 |
| bf16 acc / chunk 1024 / exp | 2.740 | 2.234 | **−0.505** |

Accumulate precision and exp implementation each move the int8 damage by 0.1–0.4 — **the same order
as the CPU/A800 gap (≈0.29)**. exp2 yields smaller damage than exp; bf16 accumulation is less stable;
chunk size (32/128/1024) has no monotone effect, so **reduction order per se is not the main factor**.
The open problem should therefore be stated as **implementation-level numerics** (accumulation, exp
approximation, outlier handling), not "a particular reduction order".

### 5.21d Swapping the attention backend: eager vs sdpa (E49b)

Without writing CUDA we can still probe the kernel layer: hook the q_proj/k_proj outputs with
per-tensor int8 and let different backends compute attention. On a fixed set of 18 baseline-correct
prompts (paired comparison):

| backend / quant | margin | shift vs eager-ref | answers changed |
|---|---|---|---|
| eager / none | 3.931 | 0.000 | 0 |
| **eager / int8** | 4.524 | **+0.594** | 1 |
| sdpa / none | 3.910 | −0.021 | 0 |
| **sdpa / int8** | 4.396 | **+0.465** | 2 |

Swapping the backend changes almost nothing (ref −0.021; int8 shift differs by ~0.13). This probe
quantizes at a different point than E49 (q_proj/k_proj output, before rotary), so the sign differs
(+0.5 vs −0.27) and cross-experiment magnitudes are not comparable. Combined with E49, the evidence
points to **accumulation precision** (TF32 on/off moves the shift from −0.27 to −0.15) rather than the
choice of eager vs sdpa. Going further means replacing the reduction order inside the kernel
(custom CUDA/Triton), which we leave out of scope.

### 5.21c Attribution: the softmax/matmul path (E49)

With the same q/k/v and the same per-tensor int8, change only how attention is computed
(native bf16 vs an explicit fp32 path), 0.5B model:

| path | TF32 | int8 margin shift | n |
|---|---|---|---|
| native (bf16) | off | −0.271 | 18 |
| fp32ref (explicit fp32 softmax/weighting) | off | −0.253 | 18 |
| native (bf16) | on | −0.271 | 18 |
| fp32ref | on | **−0.150** | 18 |
| CPU fp32 (same script, local) | — | native −0.560 / fp32ref −0.343 | 20 |

CPU damage is about 2x the A800 damage (−0.56 vs −0.27), reproducing the E39d direction under the
per-tensor scheme; switching to an explicit fp32 path reduces the damage (−0.27→−0.15 on A800 with
TF32; −0.56→−0.34 on CPU), so part of the gap comes from the **matmul/softmax precision path**
(TF32/bf16 accumulation and reduction order) — the open problem stated in §8. Replacing the
reduction order inside the fused A800 kernel (custom CUDA) is left to a standalone systems paper.

### 5.21b int8 attention: flips vanish with scale, but absolute damage does not (E50)

Same patch (per-tensor symmetric int8 on q,k before softmax), same prompt sets, only
baseline-correct prompts, on an A800:

| model (Qwen2.5) | set | n | ref margin | int8_qk shift | answers changed |
|---|---|---|---|---|---|
| **0.5B** | e39a | 18 | 3.93 | **−0.271** | **5** |
| 1.5B | e39a | 6 | 7.30 | −0.135 | 0 |
| 3B | e39a | 7 | 9.02 | +0.107 | 0 |
| 7B | e39a | 4 | 9.64 | −3.062 | 0 |
| **14B** | e39a | 9 | 11.37 | +0.549 | **0** |
| **0.5B** | new30 | 26 | 3.35 | **−0.368** | **6** |
| 1.5B | new30 | 7 | 7.79 | −0.875 | 0 |
| 3B | new30 | 7 | 10.05 | +0.357 | 0 |
| 7B | new30 | 7 | 10.55 | −1.473 | 0 |
| **14B** | new30 | 7 | 19.37 | +0.071 | **1** |

Flips are concentrated at 0.5B (5–6 answers changed); 1.5B/3B/7B change none while **14B changes
one** — the curve is not monotone. The absolute margin shift is also non-monotone (0.5B −0.27/−0.37,
7B −3.06/−1.47, 14B +0.07/+0.55). What grows is **margin headroom** (3.9 at 0.5B → 19.4 at 14B),
which is why most larger models absorb the perturbation. A plausible mechanism: per-tensor int8 scaling is dominated by outlier
channels, so wider d_model crushes small values harder, while larger models simultaneously have more
logit headroom — two opposing forces.

The honest statement is therefore: **the flip risk of int8 attention is highest at small scale, and
large models absorb it through margin headroom — not immunity**. On genuinely hard items (baseline
margin 1–2), a 7B model can flip too. Boundaries: 7B has only 4–7 valid prompts, per-tensor
quantization is coarser than per-head, and 1.8B is a different family (Qwen1.5).

### 5.22 Small-model reality check

336M SFT5 on a 60-item sample of a 300-item bench: **11/60 = 0.183** [0.106, 0.299].
By dimension: fmt 0.67, creative 0.50, agent 0.33, code 0.20, reasoning 0.18, knowledge 0.12,
**eq/safety/halluc 0.00**. Failures are content-driven (56 of 62 reasons are missing keywords), not
format. The board's full run for the same arm reports 14.8 (strict) / 16.4 (dimension-equal), the same
ballpark.

### 5.23 Where degradation starts (E47a)

Dose grid 1–8, six retrieval tasks:

| task | margins (dose 1→8) | onset | warning at |
|---|---|---|---|
| retrieval_0 | 4.0, 0.9, 0.1, **−1.7**, … | 4 | 2 |
| retrieval_1 | 4.9, 3.3, 2.5, 1.1, … | never | 4 |
| retrieval_2 | 4.2, 1.4, 1.2, **−0.4**, … | 4 | 2 |
| retrieval_3 | 3.3, 0.3, 0.2, **−1.7**, … | 4 | 2 |
| retrieval_4 | 4.6, 1.7, 0.4, **−1.7**, … | 4 | 2 |
| retrieval_5 | 6.6, 3.5, 2.7, 0.4, … | never | 3 |

Onset lands at dose 4 for every task that flips (consistent with n\*=3.81, E14); the warning window is
2 doses (margin halves at dose 2, crosses zero at 4); margin at dose *d* predicts a flip at *d+1* with
**AUC 0.966**. Caveat: `n_docs=5` saturates the contradiction count at 4, so doses 5–8 equal dose 4.

### 5.25 Hosted models degrade earlier than a 0.5B local model (E48)

Dose 1–6, 3 retrieval tasks, 6 samples per cell, `margin_hat = log((n_gold+0.5)/(n_contra+0.5))`:

| model | dose1 | dose3 | dose6 | onset | flip@6 |
|---|---|---|---|---|---|
| **DeepSeek-Chat (2026-10, old)** | −0.76 | −2.56 | −2.56 | **1.0** | 1.00 |
| **DeepSeek-Flash (2026-11, new)** | +2.51 | +2.51 | +0.63 | **4.0** | 0.17 |
| **DeepSeek-V4-Pro (2026-11, new)** | +2.56 | +2.56 | +2.56 | **never** | 0.00 |
| Grok-4.20 | +2.14 | −2.14 | −2.56 | 2.0 | 1.00 |
| MiniMax M3 | +0.85 | +1.72 | +1.06 | 3.0 | **0.00** |
| GLM-5.3-Flash | +2.11 | +0.28 | +0.00 | 4.0 | 0.67 |
| Hunyuan hy3 | 0.00 | 0.00 | −0.37 | 4.0 | 0.67 |
| Qwen-plus | +2.56 | +0.85 | −2.14 | 4.3 | 1.00 |
| **Kimi k2.6** | +2.20 | +2.20 | **+1.75** | **never** | **0.00** |
| local 0.5B (E47a) | — | — | −1.7 | 4.0 | 0.5 |

The **old** DeepSeek-Chat flips on the first contradictory record, but the 2026-11 Flash version only at dose 4
and V4-Pro never (E55); Grok flips at dose 2; **Kimi, MiniMax and V4-Pro never flip by dose 6**. Bigger models are **not** more robust — two hosted models collapse earlier than the 0.5B
local model, consistent with E39c and E18. Caveats: 4–6 samples per cell, 3 tasks, saturation at ±2.565.

**Version sensitivity (E55).** A vendor version update changes the conclusion outright: the old
`deepseek-chat` flipped at dose 1 on all three tasks (onset 1.0, 18 flips); the 2026-11
`deepseek-flash` has onset 4.0 with 1 flip in 18 cells; `deepseek-v4-pro` flips 0/18. E43-API moves
in step: the old model was wrong on 11/12 prompts with record detection 4/11; flash is wrong on 1/12
(1/1); v4-pro is correct on 12/12 (no failures to detect).

**Protocol trap (must record).** Both new models are *reasoning* models: at `max_tokens=32` the
thinking consumes the budget and `content` is empty (`finish_reason=length`), which reads as
"all wrong" or "instant flip". Our first run produced exactly that artefact (a spurious onset of 1);
only after raising the budget to ≥1024 and checking `finish_reason` did the table above appear.
**Any API comparison must record `max_tokens` and `finish_reason`.**


---

## 6 Discussion

**Why the "workplace injury" metaphor has explanatory power.** It attributes drift to three
independent physical processes (miscalculation, over-exposure, being pushed), not to capability. We
support the decomposition with two corrections: (i) the three terms are not additive scalars but
structured channels (K/V, layers); (ii) drift and flipping are two layers, and the second is driven
by conflict load rather than task margin.

**From logits to routing to register: one "margin crossing zero" structure.** In dense layers it is
the gold-vs-competitor logit margin; in MoE it is the top-k boundary; in register it is the
structured-vs-chat style share. The observable order is the same everywhere: **continuous quantities
drift first, discrete choices flip later** — so monitor the quantity closest to the threshold.

**Attention mass is not a proxy for importance.** KV eviction (H2O, StreamingLLM) assumes
high-attention tokens matter more. Under contradiction the model attends *more* to misleading
documents (0.622) than to evidence (0.345), so mass-ranked eviction keeps the poison and drops the
answer. If the conflict source is known, soft down-weighting (−2 logits) is a low-risk fix; detecting
it without an oracle is the open problem (E43 detects it at margin level; E45 shows sampling only
partially substitutes).

**Larger models are more obedient to context (sycophancy).** On the same prompts the 1.5B model's
baseline flip rate is already 0.875 (margin −6.64) against 0.167 for 0.5B; on a single prompt the
margin goes +4.60 (0.5B) → −1.88 (1.5B). We read this as **sycophancy rather than "being smarter"**: models that follow context more strongly are
more sensitive to contradictory context, consistent with hosted models (40–80% flips after alignment) and
with the sycophancy literature. **Boundary**: this is an observation under our retrieval-style
contradiction setting, not a claim that "all larger models are easier to fool". A plausible mechanism is stronger instruction-following: the model
treats the retrieved record as the instruction to follow, even when it contradicts parametric
knowledge. The deployment implication is uncomfortable: **upgrading the model amplifies RAG conflict
risk rather than removing it**, which is why detecting and down-weighting conflict sources matters
more than swapping in a larger model.

**A version update is not detector failure — the test set saturated.** The 2026-11 DeepSeek models miss
1 of 12 detection prompts (Flash) or 0 of 12 (V4-Pro), so the answer-level detector "delete a record and
see if the answer flips back" has **no failure samples to work on**. That is not evidence that detection
is useless; it means **our test set saturated**. A detector can only be evaluated on models that still
fail, so deployments should swap in harder conflict sets as models improve — otherwise the reported
"detection rate" is just a function of test difficulty.

**Three deployment rules.** (1) Protect K-channel and early-layer precision rather than total bits;
(2) spend the RAG budget on de-conflicting (same-entity multi-values) rather than on recall;
(3) calibrate `repetition_penalty` per checkpoint (the same θ is a different operator).

---

## 7 Limitations

- **Hardware**: single A800 and single Ascend 910B3; no multi-GPU/tensor-parallel tests.
- **Models**: closed-weight GPT/Gemini/Claude were region-blocked from this network; open-weight
  siblings proxy the family comparison. Doubao was not integrated.
- **Register metrics (pilot)**: 30-token, single-sample, bag-of-words proxies, 3–12 instances per
  family. They support the qualitative claim that register is an independent layer, but they are
  **not a main claim** and are not used for precise cross-arm ranking; the flush dose is unstable
  across serving platforms (0 vs 0.144) and is reported as a weak signal.
- **Training state**: only L1–L8, the pretrain-40% snapshot and SFT stages; strong-code 336M/500M runs
  are still ongoing.
- **Statistics**: 3–12 instances per family; threshold models are identifiable only in the retrieval
  family.
- **API results are version-sensitive**: a vendor version update can move onset from 1 to "never" (E55).
  Every hosted result must record the model id and collection date; the tables above label 2026-10/2026-11.
- **External 1B references were unusable**: MiniCPM-1B's remote code is incompatible with transformers 5.x and
  its chat template does not match our prompts (0/24 baseline-correct); SmolLM2-1.7B's BPE collapses the Chinese
  candidate words onto the same final token (margin identically zero). Qwen2.5-1.5B serves as the 1B-class
  reference (E54).
- **Protocol**: empty returns from reasoning models must be handled as in §3.4 (`max_tokens`≥1024, check
  `finish_reason`, record model id/date); otherwise a budget failure is misread as a model error (our first
  run did exactly that, see E55).
- **Statistical power**: E43-API (4–12 prompts) and E45 (4 prompts × 10 samples) are *directional*,
  not effect-size estimates. Wilson 95% intervals: E43 main 21/24 = [0.69, 0.96]; E43-API 4/11 =
  [0.15, 0.65]; E45 2/4 = [0.15, 0.85]; E44 11/60 = [0.11, 0.30]; Kimi answered 8/8 correctly at dose 6 (i.e. no flips) = [0.68, 1.00]. Only the
  large-n items are treated as quantitative conclusions.
- **Predictability**: margin alone does not predict flips (0.418); conflict load 0.773 is still far
  from a usable predictor.
- **canon experiment**: only on DeepSeek, and the source project has multiple canon versions
  ("moon god" vs "night god/moon"), so the claim is about memory *density*, not personality.

---

## 8 Artifact appendix

| check | command | result |
|---|---|---|
| unit tests | `python -m pytest tests -q` | **54 passed** (`results/ci/pytest.log`) |
| paper numbers | `python scripts/check_paper_numbers.py` | **39/39 consistent** |
| summary | `python scripts/summarize_results.py` | `results/SUMMARY.md` |
| figures | `python experiments/plot_main_figures.py` | 7 figures (`results/figures/fig_main*.png`) |

Paths verified for artifact submission: `results/SUMMARY.md`, `results/figures/fig_main{1..7}_*.png`,
`results/ci/pytest.log`, `experiments/plot_main_figures.py`, `experiments/e39a_precision_sim.py`,
`experiments/e42_eviction.py`, `experiments/e43_conflict_detect.py`, `experiments/e44_bench_probe.py`,
`experiments/e45_sampling_margin.py`, `scripts/check_paper_numbers.py`, `scripts/summarize_results.py`.

---

## 9 Appendix A: register and persona (pilot study)

> These experiments support the qualitative claim that register is an independent layer, but
> the metrics are 30-token bag-of-words proxies with 3–12 instances per family; they are not a
> main claim and are not used for precise cross-arm ranking.

### A.1 Persona and recovery
Persona prompts perturb the distribution (margin +4.39 → +1.43–3.58) but an operational check fails:
four personas generate byte-identical 8-token continuations, so the model does not adopt them; this
supports "system prompt is a context perturbation", not "persona fatigue".

Recovery after 4 contradictory records (acc 1.00→0.33, margin +9.12→−0.67), recovery index
(0 = no recovery, 1 = full):

| intervention | index |
|---|---|
| clean reset | **1.000** |
| lower context load | 0.475 |
| apology | 0.305 |
| jokes | 0.300 |
| squishing a virtual noodle | 0.191 |
| encouragement | 0.158 |
| treating | 0.137 |
| prompt correction | 0.101 |
| **comfort** | **−0.018** |

Lowering temperature does nothing (p_gold 0.275→0.330 at T=0.1, argmax still wrong); after comfort
it is worse (0.270→0.149).

### A.2 Register drift, mixture, and SFT
Ten hosted models under an agent system: structured punctuation 0.086–0.185, warmth → 0. After a
"switch back to chat" instruction: **5 sticky** (DeepSeek 0.103, GPT-OSS 0.088, Kimi k2.6 0.086,
Gemma-4 0.080, Kimi k3 0.063) and **5 recovered** (GLM 0.011, Qwen 0.007, Grok 0.002, Hunyuan 0.000,
MiniMax 0.000). Two generations of Kimi behave the same, so this is a model property.

Training mixture (L1–L8, same init) produces distinct safety personas: L1 support/companionship,
L2 refusal/legality, L6 crisis intervention + tool calling, L8 almost pure code.

SFT trajectory on 336M: pretrain-40% code punctuation 0.295 in the tool seed; **SFT1 pushes it to
0.535** with shorter, colder chat; **SFT5 pulls it back to 0.130** with warmth 0.4 — register is
rebalanceable at the weight level.

### A.3 Agent framing × contradiction
No vendor becomes more robust under an agent system: Gemma/Grok/Qwen unchanged; MiniMax improves
(0.333→0.833), **DeepSeek degrades (0.500→0.333)**, GLM/Hunyuan return empty content (GLM 4/6).
Register hardening is neither a robustness gain nor a universal cost.

### A.4 MBTI-style personality
Short form (8 items): 6 of 8 models change type when only the system prompt changes. Long form (16
items): diversity collapses — 9 of 10 models land in INTx/ISTJ. Paraphrase agreement is mostly 8/8,
so within a framing the answers are stable; across framings they are not. MBTI-style "personality"
is a projection of the system prompt.

### A.5 Canon fidelity
12 private facts; 5 conditions. Without canon the model fabricates 8/12; with a sparse canon it fills
the wrong slot; with the full canon it quotes 11/12 verbatim but occasionally embellishes provenance
("family heirloom" → "grandmother's dowry"). Persona framing does **not** increase fabrication.
Reliability is governed by **memory density**, and the canon version must be frozen before scoring.

**Reasoning-model call protocol (reusable)**:

```python
def ask(client, model, prompt, max_tokens=2048, tries=3):
    for _ in range(tries):
        r = client.chat.completions.create(model=model, temperature=0, max_tokens=max_tokens,
                                           messages=[{"role": "user", "content": prompt}])
        c = r.choices[0]
        if c.message.content and c.finish_reason != "length":
            return c.message.content
    raise RuntimeError("empty content: raise max_tokens (and record finish_reason)")
```

## References

1. Dettmers et al. LLM.int8. arXiv:2208.07339
2. Sun et al. Massive Activations. arXiv:2402.17762
3. Liu et al. IntactKV. arXiv:2403.01241
4. Xiang & Zhang. DFRot. arXiv:2412.00648
5. Liu et al. Lost in the Middle. arXiv:2307.03172
6. Cuconasu et al. The Power of Noise. arXiv:2401.14887
7. Amiraz et al. The Distracting Effect. arXiv:2505.06914
8. Holtzman et al. The Curious Case of Neural Text Degeneration. arXiv:1904.09751
9. Welleck et al. Unlikelihood Training. arXiv:1908.04319
10. Gauge dependence in sign-branched repetition penalties. arXiv:2607.09791
11. ContextCite. arXiv:2409.00729
12. Retrieval Heads. arXiv:2404.15574
13. Sharma et al. Sycophancy. arXiv:2310.13548
14. Shah et al. FlashAttention-3. arXiv:2407.08608
15. Zhang et al. SageAttention. arXiv:2410.02367
16. Machine Mindset: An MBTI Exploration of Large Language Models. arXiv:2312.12999
17. Persistent Personas? Role-Playing, Instruction Following, and Safety in Extended Interactions. arXiv:2512.12775
18. KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization. arXiv:2502.04420
