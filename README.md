# Is It Entanglement or Encoding? Explainable Fixed-Ansatz Quantum vs. Classical Benchmarking for Student Depression Screening

Complete, self-contained reproducible Jupyter notebook accompanying our manuscript:
**"Is It Entanglement or Encoding? Explainable Fixed-Ansatz Quantum vs. Classical Benchmarking for Student Depression Screening."**

## Quick Start (Single Master Notebook)
All experiments, tables, statistical tests, controls, and explainability audits are consolidated and pre-executed in a single notebook:

- **`Quantum_vs_Classical_Depression_Benchmark_Full_Reproducibility.ipynb`** (15 cells: 8 Markdown + 7 executed Code cells with saved outputs)

### Environment Setup
Tested on **Python 3.12.2** (12-core Intel64 CPU, Windows 11). Install exact pinned dependencies:
```bash
pip install -r requirements.txt
```

## Public Datasets (Download Separately)
All three cohorts are publicly accessible secondary datasets. Place each CSV in the expected local path before re-running:

1. **Primary Bangladeshi University Student Survey ($N = 4{,}464$):**
   - Source: M. K. Mustaqim, *Student Depression Detection Dataset*, Kaggle ([link](https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset))
   - Local path: `./Student_Depression_Dataset.csv`
2. **Large-Scale Synthetic Cross-Cohort Replication Benchmark ($N_{\text{raw}} = 27{,}901$, $N_{\text{clean}} = 27{,}898$):**
   - Source: S. B. (hopesb), *Student Depression Dataset*, Kaggle ([link](https://www.kaggle.com/datasets/hopesb/student-depression-dataset))
   - Local path: `./external/Student Depression Dataset.csv`
3. **Real-World Psychometric PHQ-9 Cohort ($N = 1{,}977$ raw, 8 Bangladeshi Private Universities):**
   - Source: S. Samanta Turzo *et al.*, Mendeley Data V1, Mar. 2026 ([DOI: 10.17632/vwxrgx78x4.1](https://doi.org/10.17632/vwxrgx78x4.1))
   - Local path: `./reralword/Raw Data Final.csv.csv`

## Notebook Section-to-Manuscript Map

| Notebook Section | Manuscript Tables & Audits Reproduced |
| :--- | :--- |
| **Section 1** | Environment versions, exact binomial/clamped McNemar, Holm–Bonferroni, DeLong ROC-AUC, Nadeau–Bengio & TOST, Wilson CIs, uniform ECE, 1,000-random-input Qiskit `Statevector` Heisenberg verification (`max err < 2e-15`). |
| **Section 2** | Primary cohort ($N = 4{,}464$) leakage-free split, Cramér's $V$, 4-vs.-4 bipartite von Neumann entanglement entropy, **Table 4** (8×8 benchmark + `StandardScaler` LR + `LightGBM` + `ZZFeatureMap` concentration + Converged `T=300` + Single-Axis $R_Y$+CZ), and **Table 5** (period-$\pi$ float-leakage audit & joint $X$-basis finite shots). |
| **Section 3** | **Table 6** (`Health_condition` 40.2% deterministic cross-tab, `Without Health_condition` ablation, Classical Pairwise-Product $x_0 x_{k+1}$, DeLong ROC-AUC, and Converged `T=600, d=6`). |
| **Section 4** | Probability calibration audit (Balanced raw, analytical prior-odds, 3-fold Platt, 3-fold Isotonic), **Table 7** (entanglement ablation & inside-fold 5-fold CV), and **Table 8** (10-seed Nadeau–Bengio & TOST stability). |
| **Section 5** | **Table 9** — Synthetic cross-cohort replication ($N = 27{,}898$): 6/8/10-qubit scaling, binary zero-masking, $[\pi/12, \pi/4]$ non-zero shift + `8,192`/`1,024` joint $X$-basis shots, and $q_0 = \text{Age}$ swap. |
| **Section 6** | **Table 10** — Real-world psychometric PHQ-9 cohort ($N = 1{,}977$): 8×8 benchmark, DeLong ROC-AUC, matched `LightGBM`, non-comorbid demographic/academic-only ablation (6 features, 6 qubits), and 10-seed Likert zero-masking & $[\pi/12, \pi/4]$ recovery. |
| **Section 7** | Shared-scale input-space `PermutationExplainer` SHAP ($\rho = 0.9762$), 50-student holdout LIME audit, **Table 12** subgroup fairness (Wilson 95% CIs), and `discrete_features=True` MI sensitivity control (`Age` restored). |

## Reproducibility Notes
- Fixed primary split: stratified 80/20 (`random_state=42`); 10-seed repeated splits: $s_k = 42 + 17k$ ($k = 0, \dots, 9$).
- All feature selection (Mutual Information) and Min–Max scaling parameters are fitted strictly on training partitions to eliminate data leakage.
- Quantum statevector expectations are rounded to 10 decimal places (`1e-10`) on $[0, \pi/4]$ to prevent IEEE-754 floating-point leakage.
