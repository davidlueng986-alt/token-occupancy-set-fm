# Beyond Rank-1 and Truncation: Short-Step Token-Occupancy De-Quantization and Cross-Domain Calibration for Autoregressive Set Foundation Models

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](paper/main.pdf)

> **Anonymous Double-Blind Release** — Official code, verified experimental outputs, publication figures, and arXiv/Zenodo-ready LaTeX source for *"Beyond Rank-1 and Truncation: Short-Step Token-Occupancy De-Quantization and Cross-Domain Calibration for Autoregressive Set Foundation Models"*.

## Overview

Autoregressive Set Foundation Models (ASFMs)—causal language models that serialize high-cardinality continuous or discrete sets as ordered token sequences, exemplified by single-cell perturbation models such as **CellGemma-E4B** and **C2S-Scale-Gemma-2-2B** alongside instruction-tuned multi-label LLMs such as **Qwen2.5-1.5B-Instruct**—suffer from three structural inference failures:

1. **Step-1 Rank-Shadowing & Branch Saturation:** Single-step ($m=1$) logit readouts collapse when upstream items conditionally suppress downstream targets or when step-0 sign branches saturate ($p_0(+) \approx 1.00$).
2. **Finite-Horizon Truncation & Wrong-Sign Drift:** Standard autoregressive sampling ($K \ll V$ tokens) leaves $>95\%$ of a $V \approx 20{,}000$ vocabulary unvisited while emitting $28.4\%\text{--}50.9\%$ wrong-sign tokens at $191\text{--}209$\,s per draw.
3. **Per-Domain Readout Lock-In:** Dataset-specific decoder MLPs cannot transfer zero-shot across unseen cell lines, assays, or perturbation modalities (CRISPRi $\leftrightarrow$ CRISPRa).

We introduce an **architecture-agnostic two-module framework**:
- **Module 1 — Short-Step Token-Occupancy De-Quantization** (`src/token_occupancy/occupancy.py`): Integrates exact `float32` full-vocabulary conditional probabilities over a short $m \le 32$ rollout via $O(1)$-token KV-cache rollback (dual-branch `+/-` for signed ASFMs; survival-weighted for variable-cardinality sets), paired with Bayesian $\mathrm{Beta}(\varepsilon, \varepsilon)$ log-odds shrinkage and predictable Doob-compensator rollouts.
- **Module 2 — Control-Set FiLM + ScaleNorm Universal Readout** (`src/token_occupancy/film_readout.py`): Replaces per-dataset decoders with a single gene-agnostic residual readout conditioned solely on 12 distributional summaries $\mathbf{c}_{\text{assay}} \in \mathbb{R}^{12}$ of *unlabeled* target control cells and dimensionless prior-scale amplitude normalization (`ScaleNorm`, $\kappa=0.35$).

---

## Headline Empirical Results

| Benchmark / Experiment | Key Result | Verified Artifact |
| :--- | :--- | :--- |
| **CellGemma-E4B Master Wilcoxon** ($N=215$, 5 splits, 3 cell lines) | **210/215 (97.7%)** Total-DEG wins over Step-1; **18/18** Wilcoxon+BH tests significant ($p_{\text{BH}}$ down to $3.22 \times 10^{-15}$), incl. pure logit-space `LogitDiff` | [`results/final_3assay_loao_and_wilcoxon.json`](results/final_3assay_loao_and_wilcoxon.json) |
| **Exact Matched 2,048t Official Head-to-Head** (HepG2 $N=10$, Jurkat $N=5$) | **5.7×** faster on HepG2 ($P_\Delta$: `0.6849` OOF / `0.6528` LOAO `+SN` / `0.6712` LOAO Raw vs `0.5677` Official; `PR_res` $+94\%$); **5.2×** faster on Jurkat (`0.4587` vs `0.3976`, `PR_res` $+62\%$) | [`results/hepg2_matched10_headtohead.json`](results/hepg2_matched10_headtohead.json), [`results/jurkat_matched5_headtohead.json`](results/jurkat_matched5_headtohead.json) |
| **True 3-Assay Leave-One-Assay-Out** (K562 / HepG2 / Jurkat, 3 seeds) | Fixed `+ScaleNorm` beats Prior & No-FiLM on **3/3 unseen cell lines** ($p = 6.25 \times 10^{-7}$ across $N=169$), beats In-Domain CV Oracle on $P_\Delta$ on **2/3**, and holds strictly non-transductively (`no PMI`); $m=32$ adds $+41\%\text{--}61\%$ `PR_res` over $m=1$ inside identical Module 2 | [`results/final_3assay_loao_and_wilcoxon.json`](results/final_3assay_loao_and_wilcoxon.json), [`results/reviewer_requested_ablations.json`](results/reviewer_requested_ablations.json) |
| **Negative Result: Control-Cell Causal-LM TTA** (16 OOD conditions) | Slashes `Source:` LM loss $>50\%$ (`23.8 → 10.6`) yet yields **zero significant OOD gain** (all $p \ge 0.078$; `PLE-6` $\Delta = -0.0016$) with anchor forgetting up to `+0.0228` | [`results/module3_tta_negative_ablation.json`](results/module3_tta_negative_ablation.json) |
| **Cross-Architecture Generalization** (`C2S-Scale`, `Qwen2.5-1.5B`) | **C2S-Scale-Gemma-2-2B**: **7.1×** Spearman $\rho$ (`0.4255` vs `0.0602`) at **5.4×** speedup; **Qwen2.5-1.5B**: **+37%** NDCG@5 on EUR-LEX ($N=15$) and **+23%** NDCG@5 on GoEmotions ($N=150$) | [`results/tier5_cross_arch_summary.json`](results/tier5_cross_arch_summary.json) |

---

## Repository Structure

```text
token-occupancy-set-fm/
├── src/token_occupancy/       # Core architecture-agnostic Python package
│   ├── occupancy.py           # Module 1: KV-cropped dual-branch & survival-weighted occupancy
│   ├── film_readout.py        # Module 2: Control-Set FiLM + ScaleNorm universal readout
│   └── metrics.py             # Paired Wilcoxon/BH-FDR, directional AUROC/AUPRC, r²@K, NDCG
├── experiments/               # Reproducible scripts for Tiers 1–5 + figure generator
│   ├── tier1_synthetic_theory.py
│   ├── tier2_cellgemma_{norman,hepg2,hepg2_official2048,jurkat}.py
│   ├── tier3_loao_3assay_and_wilcoxon.py
│   ├── tier4_tta_negative_ablation.py
│   ├── tier5_cross_architecture.py
│   └── generate_figures.py    # Regenerates all 5 vector PDF + 300-DPI PNG figures from results/
├── results/                   # Complete verified JSON outputs from all 5 experimental tiers
├── figures/                   # 5 publication-ready figures (.pdf + .png)
├── paper/                     # Compiled paper PDF + complete LaTeX source
│   ├── main.pdf
│   ├── main.tex
│   ├── references.bib
│   └── icml_arxiv.sty
├── reviews/                   # Transparent 2-round blind ICML reviewer audits & revision logs
├── Makefile                   # One-command build: figures, paper, arXiv & Zenodo archives
├── pyproject.toml             # Editable pip installation metadata
├── .zenodo.json               # Zenodo deposit metadata
└── LICENSE                    # MIT License
```

---

## Quickstart

### 1. Install Package
```bash
pip install -e .
```

### 2. Regenerate All Figures & Compile Paper PDF
```bash
make figures   # Regenerates all 5 PDF/PNG figures from verified JSONs in results/
make paper     # Compiles paper/main.pdf via pdflatex + bibtex
```

### 3. Build arXiv & Zenodo Submission Archives
```bash
make arxiv     # Creates dist/arxiv_submission.tar.gz (ready for direct arXiv upload)
make zenodo    # Creates dist/zenodo_release.tar.gz (full reproducible artifact bundle)
```

### 4. Re-Run Fast CPU Theory & LOAO Experiments
```bash
python3 experiments/tier1_synthetic_theory.py
python3 experiments/tier3_loao_3assay_and_wilcoxon.py
```

GPU scripts in `experiments/tier2_*.py`, `experiments/tier4_*.py`, and `experiments/tier5_*.py` run directly on a single 15\,GB T4 GPU (using host-RAM Per-Layer Embedding offloading and 1,024-token chunked prefill for exact unquantized `bfloat16` `google/cellgemma-e4b`).

---

## License

Released under the [MIT License](LICENSE).
