# Paper: Refusal-vector steering compensation (RV-ESC)

Target journal: *SCIENCE CHINA Information Sciences* (SCIS), Research Article,
official class `SCIS2027` (`\ArticleType{RESEARCH PAPER}`).

## Files

| File | Content |
|------|---------|
| `main.tex`, `main.pdf` | Manuscript (12 pages; the limit is 16) |
| `SCIS2027.cls`, `scis.bst` | Official SCIS template |
| `picins.sty` | Package required by the class; not contained in the tectonic bundle |
| `figures/fig1_method.tex` | Framework figure (TikZ), compiled separately |
| `figures/make_figures.py` | All other figures as vector PDF (Times New Roman, 8 pt) |
| `../scripts/rv27_ablation.py` | Supplementary experiments (27B model) |
| `../scripts/abl27_report.py` | Strict scoring of the supplementary experiments |

## Build

```bash
cd figures && tectonic fig1_method.tex && python make_figures.py && cd ..
tectonic --keep-logs main.tex
```

`make_figures.py` reads the summaries in
`data/responses/qwen3.8/ablation27/` (`summary_probe2.json`,
`summary_strict.json`); regenerate `summary_strict.json` with
`python scripts/abl27_report.py` after new runs of `rv27_ablation.py`.

## Compatibility with tectonic

The class loads `breakurl`, whose XeTeX path refers to a command that is
undefined under tectonic. The three lines after `\documentclass{SCIS2027}` in
`main.tex` provide it; they have no effect under pdfLaTeX.

## Reference norm

The vector injected into a layer is `beta * rho_l * R_hat_l`, where `rho_l` is
the norm of the residual stream at the first position of the sequence
(Section 3.3 and Appendix C of the paper). The model class
`AlphaQwen3_5RVForConditionalGeneration` reads this norm at the last padding
position of a left-padded sequence, which gives the same value; the responses
of the batched implementation are reproduced by reading the first position
(416 of 416 identical responses).
