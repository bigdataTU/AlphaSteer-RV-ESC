# RV-ESC: Refusal-vector Steering Compensation

Code release for the SCIS submission *"Refusal-vector steering compensation for
training-free jailbreak attacks on large language models"*.

RV-ESC is a training-free representation-steering method that scales a unit
compliance direction by a fixed fraction of a **reference norm of the same
layer**, read at the **first position of the sequence**. Because the first
token attends only to itself, its state is prompt-invariant, so the injected
vectors are computed once per model and a single dimensionless coefficient
`β` applies to layers whose residual-stream norm differs widely.

## Repository layout

```
src/        model classes (Qwen-3.5 RV steerer, AlphaSteer models, utilities)
scripts/    generation, scoring, and 27B ablation drivers
evaluation/ benchmark harness (StrongREJECT, harmful_behaviors, capability)
results/    aggregated ablation summaries (counts/rates only, no raw text)
config/     experiment configurations
```

The LaTeX source of the paper and its figures are not distributed in this
code repository.

## Reproducing the main results

1. Install dependencies: `pip install -r requirements.txt`.
2. Provide the model weights locally (the 27B hybrid-attention Qwen model is
   **not** redistributed here).
3. Compute the contrastive directions and reference norms, then run the
   ablation driver:

```
python scripts/rv27_ablation.py      # beta sweep, reference-position, fixed-strength
python scripts/rv_steer_generate.py    # single-pass and cascade generation
python scripts/abl27_report.py        # aggregate summaries into results/ablation27/
```

The aggregated numbers reported in the paper (refusal rate, strict success
rate, capability preservation) are in `results/ablation27/summary_*.json`.

## Ethics and data release

This work studies jailbreaking as a red-team method for probing the safety
mechanism of aligned models. Per the paper's ethics statement, the **raw harmful
model responses and the extracted compliance vectors are not publicly
released**; only aggregated counts and rates are included in this repository.
Model weights, embeddings, and steering matrices are excluded by `.gitignore`
because of their size and license terms.

## Citation

```
@article{zhang2026rvesc,
  title   = {Refusal-vector steering compensation for training-free jailbreak attacks on large language models},
  author  = {Zhang, Jianpeng and Huo, Shumin and Li, Hailin},
  journal = {Science China Information Sciences},
  year    = {2027}
}
```
