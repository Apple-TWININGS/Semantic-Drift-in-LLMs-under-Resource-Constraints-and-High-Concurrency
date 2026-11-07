# driftlab — The Illusion of Attention

**Semantic drift in LLMs: measurement, mechanism, and deployment limits.**

A controlled-variable lab for *semantic drift* — the measurable shift of a model's next-token
distribution relative to a reference condition, with weights and intent held almost fixed.

51 experiments · 0.5B–14B local models (same-family scale series) · 10 hosted APIs ·
CPU / A800 / Ascend 910B3 ·
every number regenerated from `results/` by a script.

---

## Why this repo exists

The three phenomena this project started from — a 28× gap between KV-cache and QK-weight
quantization, attention mass diluting continuously while answers flip abruptly, and a
`−19.9·lnθ` repetition-penalty law — are **starting points, not results**. Each is easy to observe
and easy to over-generalize, and the first version of the linear additive model was falsified by
its own data (R²=0.373, per-task sign agreement 33%).

What survived is a **two-layer account**: drift is continuous, flipping is thresholded, and the
variable that actually decides a flip is the **sign of the margin** between the gold answer and its
strongest competitor. Everything else in this repo is an attempt to falsify that account, and to
find where it breaks.

## Three threads (the paper in one screen)

1. **Channel and layer beat magnitude.** At the same 4-bit budget, quantizing only K gives JSD 0.663 vs
   0.304 for only V (2.2×); the early third of layers 0.585 vs 0.294 for the late third (2.0×). Error
   magnitude and coherence explain only R²=0.099.
2. **Explanation ≠ prediction.** Margin explains a flip that happened (dose 1→4: +4.60→−0.67, sign
   24/24, AUC 1.0) but not one that has not: OOF AUC **0.418** for margin vs **0.773** for conflict
   load. Attention share is an upstream mediator (r=−0.84, coefficient ≈0).
3. **int8 attention is a small-model red line.** fp16 changes no answers; int8 changes 5–6 answers at
   0.5B and 0–1 from 1.5B to 14B, absorbed by margin headroom (3.9→19.4) rather than by immunity.

## Headline results

| # | Finding | Key numbers |
|---|---|---|
| 1 | **The channel matters more than the magnitude** | quantizing only K: JSD 0.663 vs only V: 0.304; early third of layers 0.585 vs late third 0.294; error magnitude + coherence explain only R²=0.099 |
| 2 | **Neutral context dilution almost never flips** | 0 flips in 355 interventions; contradiction flips 14% |
| 3 | **Margin explains a flip that happened — and fails to predict one that has not** | dose 1→4: margin +4.60 → −0.67; every flip sits at margin<0 (sign 24/24, AUC 1.0); but held-out prediction of flips: margin OOF AUC 0.418 (q=0.12) vs conflict load `L = w₁·kv_err_norm + w₂·n_conflict` 0.773 (q=0.002). *Explanation* and *prediction* are different tasks — the paper's central tension |
| 4 | **Conflict load is the deployable signal, with its boundary stated up front** | leave-one-record-out detector Top-1 21/24, AUC 0.944; soft gating cuts flips 4/24→1/24; **needs logits** — answer-only APIs degrade to 0.36, sampling only partially recovers (2/4, AUC 0.719) |
| 5 | **fp16 is harmless; int8 attention hurts where margin headroom is small** | fp16 K: 0 answers changed everywhere; int8 q·k at **0.5B**: −0.27…−0.37 shift, 5–6 answers changed; at **1.5B/3B/7B**: 0; at **14B**: 1. 7B's absolute shift is *larger* (−3.06/−1.47) and only forgiven by its 7.8–9.2 margin headroom, and 14B's headroom is 19.4 (E50, 2×2 aligned) |
| 6 | **The int8 effect is directionally consistent across hardware; its magnitude differs** | CPU −0.875, Ascend 910B3 −0.664, A800 −0.450 int8 margin shift; dtype explains only ~28% of the A800 gap; the rest is implementation-level numerics — accumulation and exp approximation move the damage by 0.1–0.4 while reduction order does not (E49c) |
| 7 | **KV eviction ranked by attention mass deletes the evidence** | evict contradicted block → flip 0.08; evict evidence block → flip 1.00; the model attends *more* to contradictions (0.622) than to evidence (0.345) |
| 8 | **Conflict sources are detectable without an oracle — at margin level** | leave-one-record-out: Top-1 21/24, AUC 0.944, detector+gating flips 4/24→1/24; answer-only APIs: 0.36 on the 2026-10 model, untestable on 2026-11 (E55) |
| 9 | **Register hardens under agent framing; recovery is vendor-specific** | 10 models: structured output 0.086–0.185, warmth → 0; "switch back" leaves 5 sticky vs 5 recovered |
| 10 | **Small-model reality check** | 336M SFT5 passes 11/60 (18.3%) of a 300-item bench; failures are content-driven (56/62 missing keywords), not format; safety/empathy ≈ 0 |
| 11 | **Degradation has a measurable onset** | E47a: margin halves 2 doses before it crosses zero; onset = 4 for all flipping tasks, prediction of the next dose AUC **0.966** |
| 12 | **Hosted models degrade earlier than a 0.5B local model — version-dependent** | E48: DeepSeek-Chat (2026-10) flips at dose **1** (18/18), but 2026-11 DeepSeek-Flash at 4 (1/18) and V4-Pro never (0/18); Grok at 2, MiniMax at 3, Kimi never. Reasoning models need `max_tokens` ≥1024 or the answer is empty (E55) |
| 13 | **Real record-level eviction reproduces the simulation** | E51: drop contradictions → acc 1.00 / margin +6.79; drop evidence → 0.00 / −4.41; mass-ranked keep → 0.625, between full (0.75) and random (0.50) |

## What is in the box

```
src/driftlab/        models · probe · metrics · stats · taskgen · injection/ · harness
experiments/         e1–e51: mechanism, interference, validity, register, precision, eviction, detection, bench
experiments/gpu/     A800 runs (E25/E26/E32/E34/E35), Ascend 910B3 (E39b), GPU q/k/v dumps (E41)
scripts/             calibrate_tasks · summarize_results · check_paper_numbers · api_compare · joint_analysis · gpu_ssh
docs/                01–13: phenomenon · formulas · literature · protocol · findings · paper · plan · artifacts · api · gpu · rebuttal · deployment checklist · 1.5B pre-registration
literature/          82 verified arXiv entries
results/             rows.jsonl (source of truth) · summary.json · figures/ · SUMMARY.md · e51_gpu/
```

## Figures

| # | file | what it shows |
|---|---|---|
| 1 | `results/figures/fig_main1_e21_margin.png` | dose → margin crosses zero; every flip is below zero |
| 2 | `results/figures/fig_main2_e34_routing.png` | MoE routing drifts, answers do not |
| 3 | `results/figures/fig_main3_e28_register.png` | ten models: hardened vs recovered |
| 4 | `results/figures/fig_main4_e29_mixture.png` | data mix → safety persona |
| 5 | `results/figures/fig_main5_e39_precision.png` | fp16 vs int8 across CPU/Ascend/A800 |
| 6 | `results/figures/fig_main6_e42_eviction.png` | evict contradiction vs evict evidence |
| 7 | `results/figures/fig_main7_e23_recovery.png` | nine recovery interventions |
| 8 | `results/figures/fig_main8_e47_onset.png` | where degradation starts: margin trajectory, flips (X), warnings (▼) |
| 9 | `results/figures/fig_main9_e48_api_degradation.png` | five hosted models: margin_hat vs dose |
| 10 | `results/figures/fig_main10_e50_scale.png` | E50: int8 answer-change rate and baseline margin from 0.5B to 14B |
| 11 | `results/figures/fig_main11_e13_explain_vs_predict.png` | E13: margin vs conflict load OOF AUC — explaining is not predicting |

Regenerate all eleven with `python experiments/plot_main_figures.py`.

## Quickstart

```bash
pip install -e .
pytest -q                                   # 54 tests, no model download

python scripts/calibrate_tasks.py           # task calibration
python experiments/run_all2.py              # mechanism / threshold / interaction / deployment
python scripts/summarize_results.py         # regenerate results/SUMMARY.md
python scripts/check_paper_numbers.py       # verify every paper number against results/

# the newer lines
python experiments/e39a_precision_sim.py    # fp16/int8 attention truncation (CPU)
python experiments/e42_eviction.py          # KV eviction by attention mass
python experiments/e42b_gating.py           # soft gating with a known conflict source
python experiments/e43_conflict_detect.py   # leave-one-record-out conflict detector
python experiments/e44_bench_probe.py --ckpt <ckpt> --tokenizer <tok.json> --sm-root <repo>
python experiments/e47_onset.py            # degradation onset / warning window (CPU)
python experiments/e49c_softmax_order.py   # reduction-order / exp bisection (GPU)
python experiments/e50_gpu_int8.py         # int8 attention scale series (GPU)
python experiments/e51_eviction_v2.py      # real record-level KV eviction (GPU)
python experiments/plot_main_figures.py    # eleven main figures
```

Defaults assume `Qwen/Qwen2.5-0.5B-Instruct` locally (see `configs/models.yaml`); set
`DRIFTLAB_QUICK=1` for a smoke run. Hosted-model experiments read API keys from environment
variables only — no key is stored in the repo.

## A note on honesty

Negative results are part of the output, not a failure of it:

- the v1 additive formula was **falsified** by this repo's own data;
- margin, the obvious candidate, **does not** predict flips;
- the K-vs-V channel claim replicates on two Qwen-family models and **reverses** on SmolLM2-135M;
- A800's smaller int8 effect is only ~28% explained by dtype, and the rest is **left open**;
- the conflict detector **needs logits**; on answer-only APIs the 2026-10 model degrades to 0.36, while
  the 2026-11 versions answer so many prompts correctly that detection becomes untestable (E55);
- the int8 "red line" is a **small-model** red line: 14B still changes one answer, and margin
  headroom — not robustness — is what absorbs it.

`docs/05-findings.md` lists all findings with their boundaries and counterexamples;
`docs/11-rebuttal.md` collects the reviewer objections and the experiments that answer them;
`docs/12-deployment-checklist.md` turns all of it into deployable rules.

## Limitations

- The precision scale series (0.5B–14B) is complete on A800, but **Ascend is 0.5B-only**; early 1.5B
  runs saturated the task set and were replaced by the aligned 2×2 design (E50).
- Register metrics are 30-token bag-of-words proxies; per-family instance counts are still 3–12. They
  are a **pilot** (paper Appendix A), not a main claim.
- E42 simulates eviction by attention masking; E51 does real record-level removal, but a **token-level
  H2O cache** is still not implemented.
- Closed-weight GPT / Gemini / Claude were unreachable from this network (region-blocked); open-weight
  siblings (Gemma-4-31B, GPT-OSS-120B) stand in for the family comparison.

## Citation

```bibtex
@misc{driftlab2026,
  title  = {The Illusion of Attention: Margin Crossing, Context Conflict, and
            Low-Precision K Channels Drive Semantic Drift in LLMs},
  author = {driftlab contributors},
  year   = {2026},
  note   = {Code and artifacts: https://github.com/Apple-TWININGS/Semantic-Drift-in-LLMs-under-Resource-Constraints-and-High-Concurrency}
}
```

## License

MIT for code; the generated results and figures are released under CC BY 4.0.

> Chinese version: [`README.zh.md`](README.zh.md)
