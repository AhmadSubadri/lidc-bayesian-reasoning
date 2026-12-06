# Bayesian Reasoning for Pulmonary Nodule Malignancy Classification (`pgmpy` + LIDC-IDRI)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![pgmpy 1.1.2](https://img.shields.io/badge/pgmpy-1.1.2-teal.svg)](https://pgmpy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Reproducible experimental code, aggregated evaluation tables, and publication figures for:

> **Bayesian Reasoning for Pulmonary Nodule Malignancy Classification via Multi-Paradigm Structure Learning on LIDC-IDRI**

![Proposed Framework](Hasil%20run%20colab/figures_EN/fig1_proposed_framework_EN.png)

---

## Key Highlights

* **Multi-Paradigm Leak-Free Benchmark:** Compares 8 Bayesian Network configurations in `pgmpy==1.1.2` spanning **score-based** (`HC-BIC`, `HC-K2`, `HC-BDeu`), **domain-constrained** (`HC-BIC-KBrev`, `HC-BIC-KB`), **tree-augmented** (`TAN`), **constraint-based** (`PC`), and **hybrid** (`MMHC`) paradigms against Naive Bayes, Logistic Regression, and Random Forest under **series-grouped 5-fold cross-validation** (3 seeds).
* **Four Labeling Protocols:**
  * **A1:** Binary annotation-level excluding indeterminate score 3 ($n = 4{,}253$, 836 CT series)
  * **A2:** Binary annotation-level merging score 3 into benign ($n = 6{,}858$, 883 CT series)
  * **B:** Physical nodule-level panel via centroid clustering, using **mode** for nominal features (`calcification`, `internalStructure`) and **median** for ordinal features ($n = 2{,}028$, 807 CT series; high-consensus $\ge 3$ readers: $n = 1{,}196$)
  * **C:** 3-class classification (`Benign` / `Indeterminate` / `Malignant`) for predictive entropy analysis ($n = 6{,}858$)
* **Partial Observability (*Missing Evidence*):** When 4 of 8 attributes (50%) are randomly unobserved, exact marginalization in BNs sustains AUC at **0.852–0.857 (A1)** and **0.812–0.832 (B)** with stable calibration (**ECE 0.036–0.050**), outperforming mode-imputed Logistic Regression and Random Forest by **+0.066 to +0.085 AUC** (whose ECE inflates 2.7–2.9×).
* **3-Class Uncertainty Quantification:** BN predictive entropy $H(Y \mid X)$ peaks significantly on indeterminate score-3 nodules (median **1.223 bits** vs. **1.054 bits** for definitive classes; Mann-Whitney $p = 2.59 \times 10^{-92}$).
* **Formal Bayesian Reasoning:** Out-of-fold forward queries (absolute error 0.002–0.045), greedy **Value of Information** (55.8% entropy reduction in 4 attributes matching the core Markov blanket), abductive likelihood ratios, and **explaining-away** belief updating.

---

## Repository Structure

```text
.
├── v4_bn_lidc_judul1.ipynb             # Main reproducible experiment notebook (Google Colab / local)
├── requirements.txt                    # Locked pgmpy==1.1.2 & core scientific stack
├── LICENSE                             # MIT License
└── Hasil run colab/
    ├── v4_bn_lidc_judul1.ipynb         # Executed Colab notebook with saved outputs
    ├── make_proposed_framework.py      # Generates Proposed Framework diagrams (ID & EN, 300 DPI)
    ├── make_en_figures.py              # Re-plots all IEEE-style English figures from CSV outputs
    ├── figures_EN/                     # Publication-ready 300 DPI figures (Fig. 1 – Fig. 5)
    ├── tabel*.csv                      # Aggregated summary, statistical test, VoI, and query tables
    ├── cv_results*.csv                 # Per-fold cross-validation metrics (A1, A2, B, C)
    ├── missing_evidence_results.csv    # Partial observability experiment results (k = 0..4)
    ├── stabilitas_*.csv                # 100× bootstrap Markov blanket & direction confidence
    ├── shd_*.csv                       # Structural Hamming Distance matrices
    ├── dca_*.csv                       # Decision Curve Analysis Net Benefit tables
    ├── ablasi_v4.csv                   # Feature ablation results
    └── sensitivitas_ess_v4.csv         # BDeu prior ESS sensitivity results
```

---

## Dataset Setup (LIDC-IDRI XML Only)

In accordance with TCIA licensing guidelines, the raw LIDC-IDRI dataset is **not** redistributed in this repository. Only the lightweight XML annotation archive (~8.6 MB; no CT DICOM images required) is needed:

1. Download **`LIDC-XML-only.zip`** from The Cancer Imaging Archive (TCIA):  
   [https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX)
2. Place `LIDC-XML-only.zip` in the project root (for local execution) or upload it to Google Drive when running on Google Colab.

---

## Reproducing the Experiments

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. Run Experiments
Open and execute `v4_bn_lidc_judul1.ipynb` (supports automatic per-fold checkpointing on Google Colab or local Jupyter).

### 3. Regenerate Publication Figures
```bash
python "Hasil run colab/make_proposed_framework.py"
python "Hasil run colab/make_en_figures.py"
```

---

## Summary of Core Results

| Protocol | Best BN (AUC) | LogReg (AUC) | RandForest (AUC) | Missing Evidence $k=4$ (BN vs. LogReg / RF) |
| :--- | :---: | :---: | :---: | :---: |
| **A1** (excl. score 3) | `HC-BIC` / `TAN` / `KBrev`: **0.921** | 0.923 | 0.923 | **0.857** vs. 0.791 / 0.777 |
| **A2** (score 3 $\to$ benign) | `TAN`: **0.845** (`KBrev`: 0.843) | 0.844 | 0.838 | — |
| **B** (nodule panel) | `HC-K2`: **0.902** (`HC-BDeu`: 0.901) | 0.904 | 0.892 | **0.832** vs. 0.763 / 0.747 |
| **B ($\ge 3$ readers)** | `HC-K2`: **0.923** (Brier 0.113) | 0.923 | 0.911 | — |
| **C** (3-class Macro AUC) | `TAN`: **0.809** | 0.806 | 0.804 | Entropy peak $p = 2.59 \times 10^{-92}$ |
