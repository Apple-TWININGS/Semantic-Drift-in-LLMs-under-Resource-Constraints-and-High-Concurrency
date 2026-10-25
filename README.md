# driftlab — The Illusion of Attention

**Semantic drift in LLMs: measurement, mechanism, and deployment limits.**

A controlled-variable lab for *semantic drift* — the measurable shift of a model's next-token
distribution relative to a reference condition, with weights and intent held almost fixed.

45 experiments · 336M–14B local models · 10 hosted APIs · CPU / A800 / Ascend 910B3 ·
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

## Headline results

| # | Finding | Key numbers |
|---|---|---|
| 1 | **The channel matters more than the magnitude** | quantizing only K: JSD 0.663 vs only V: 0.304; early third of layers 0.585 vs late third 0.294; error magnitude + coherence explain only R²=0.099 |
| 2 | **Neutral context dilution almost never flips** | 0 flips in 355 interventions; contradiction flips 14% |
| 3 | **Margin explains a flip that happened — and fails to predict one that has not** | dose 1→4: margin +4.60 → −0.67; every flip sits at margin<0 (sign 24/24, AUC 1.0); but held-out prediction of flips: margin OOF AUC 0.418 (q=0.12) vs conflict load `L = w₁·kv_err_norm + w₂·n_conflict` 0.773 (q=0.002). *Explanation* and *prediction* are different tasks — the paper's central tension |
| 4 | **Conflict load is the deployable signal, with its boundary stated up front** | leave-one-record-out detector Top-1 21/24, AUC 0.944; soft gating cuts flips 4/24→1/24; **needs logits** — answer-only APIs degrade to 0.36, sampling only partially recovers (2/4, AUC 0.719) |
| 5 | **fp16 is harmless; int8 attention hurts where margin headroom is small** | fp16 K: 0 answers changed everywhere; int8 q·k at **0.5B**: −0.27…−0.37 shift, 5–6 answers changed; at **1.5B/3B/7B**: 0 answers changed — but 7B's absolute shift is *larger* (−3.06/−1.47) and only forgiven by its 7.8–9.2 margin headroom (E50, 2×2 aligned) |
| 6 | **The int8 effect is directionally consistent across hardware; its magnitude differs** | CPU −0.875, Ascend 910B3 −0.664, A800 −0.450 int8 margin shift; dtype explains only ~28% of the A800 gap, the rest is a kernel-level open problem (softmax/reduction order) |
| 7 | **KV eviction ranked by attention mass deletes the evidence** | evict contradicted block → flip 0.08; evict evidence block → flip 1.00; the model attends *more* to contradictions (0.622) than to evidence (0.345) |
| 8 | **Conflict sources are detectable without an oracle — at margin level** | leave-one-record-out: Top-1 21/24, AUC 0.944, detector+gating flips 4/24→1/24; answer-only APIs degrade to 0.36 |
| 9 | **Register hardens under agent framing; recovery is vendor-specific** | 10 models: structured output 0.086–0.185, warmth → 0; "switch back" leaves 5 sticky vs 5 recovered |
| 10 | **Small-model reality check** | 336M SFT5 passes 11/60 (18.3%) of a 300-item bench; failures are content-driven (56/62 missing keywords), not format; safety/empathy ≈ 0 |

## What is in the box

```
src/driftlab/        models · probe · metrics · stats · taskgen · injection/ · harness
experiments/         e1–e45: mechanism, interference, validity, register, precision, eviction, detection, bench
experiments/gpu/     A800 runs (E25/E26/E32/E34/E35), Ascend 910B3 (E39b), GPU q/k/v dumps (E41)
scripts/             calibrate_tasks · summarize_results · check_paper_numbers · api_compare · joint_analysis · gpu_ssh
docs/                01–12: phenomenon · formulas · literature · protocol · findings · paper · plan · artifacts · api · gpu · rebuttal · deployment checklist · 1B pre-registration
literature/          82 verified arXiv entries
results/             rows.jsonl (source of truth) · summary.json · figures/ · SUMMARY.md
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

Regenerate all seven with `python experiments/plot_main_figures.py`.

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
python experiments/plot_main_figures.py     # seven main figures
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
- the conflict detector **needs logits**; on answer-only APIs it degrades to 0.36.

`docs/05-findings.md` lists all findings with their boundaries and counterexamples;
`docs/11-rebuttal.md` collects the reviewer objections and the experiments that answer them;
`docs/12-deployment-checklist.md` turns all of it into deployable rules.

## Limitations

- Precision experiments are 0.5B-only on Ascend; 1.5B saturated the task set and could not be used
  for the int8 comparison.
- Register metrics are 30-token bag-of-words proxies; per-family instance counts are still 3–12.
- KV eviction is simulated by attention masking, not a real H2O implementation.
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
