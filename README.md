@"
# Medicare Provider Fraud Detection: Multi-Grain ETL & Class-Imbalance Modeling

End-to-end machine learning pipeline for identifying potentially fraudulent Medicare providers (`PotentialFraud`, ~9.35% positive class rate) from multi-grain healthcare claims and beneficiary records.

## Repository Structure

| File | Description |
|---|---|
| `01_data_cleaning_and_eda.ipynb` | Multi-grain ETL (beneficiary, inpatient, and outpatient tables), structural vs. genuine missingness validation via KL divergence, outlier flagging (IQR + Mahalanobis $D^2$), and provider-level feature aggregation. |
| `02_feature_selection_and_imbalance_modeling.ipynb` | 10-filter Borda count consensus feature selection, unsupervised risk stratification (6 clustering algorithms), 7 untreated baseline classifiers, and custom Weighted / Boosting / Balanced Extreme Learning Machine (WELM) architectures. |
| `requirements.txt` | Python dependencies required to reproduce both notebooks. |

---

## Dataset Setup

This project uses the public **Medicare Provider Fraud Detection Analysis** dataset from Kaggle:
* **Source:** https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis

1. Download the dataset archive from Kaggle and extract the CSV files into a folder named `05_Data/` one level above the repository (or update `DATA_DIR` in cell 2 of each notebook):
   * `Train_Beneficiarydata-*.csv`, `Train_Inpatientdata-*.csv`, `Train_Outpatientdata-*.csv`, `Train-*.csv` (558,211 claims across 5,410 labeled providers)
   * `Test_Beneficiarydata-*.csv`, `Test_Inpatientdata-*.csv`, `Test_Outpatientdata-*.csv`, `Test-*.csv` (135,392 claims across 1,353 unlabeled providers)
2. Run `01_data_cleaning_and_eda.ipynb` first to export `cleaned_provider_level_train.csv` and `cleaned_provider_level_test.csv` into `DATA_DIR`.
3. Run `02_feature_selection_and_imbalance_modeling.ipynb` to execute feature selection, clustering, baseline evaluation, and WELM imbalance modeling.

---

## Methodology & Key Findings

### 1. Multi-Grain Data Engineering (`01_data_cleaning_and_eda.ipynb`)
* **Grain Alignment:** Standardized and deduplicated records across three distinct grains (`BeneID`, `ClaimID`, and `Provider`) before aggregating 558,211 training claims and 135,392 test claims into 45 provider-level behavioral, utilization, and referral-network features (including cross-provider beneficiary sharing).
* **Missingness & Outlier Hygiene:** Separated structural missingness (e.g., inpatient-only fields on outpatient claims) from genuine missingness before applying a 30% drop rule, verifying via Kullback-Leibler (KL) divergence (`0.0000`) that domain/median imputation introduced zero distributional distortion. Flagged univariate IQR and multivariate Mahalanobis ($p < 0.001$) outliers without discarding extreme billing signals.

### 2. Consensus Feature Selection (`02_feature_selection_and_imbalance_modeling.ipynb`)
* Evaluated 10 filter methods across univariate, non-parametric, interaction-based, and redundancy-penalizing paradigms (`Spearman`, `Mutual Information`, `ReliefF`, `DISR`, `CFS`, `FCBF`, `Pearson`, `ANOVA F-test`, `Chi-Square`, `Variance Threshold`).
* Aggregated normalized ranks from `Spearman`, `Mutual Information`, `ReliefF`, and `DISR` via a **Borda Count** to isolate a 12-feature consensus shortlist led by `reimb_sum_IP`, `n_claims_IP`, `reimb_sum_OP`, `reimb_max_IP`, and `max_shared_providers`.

### 3. Unsupervised Risk Stratification
* Benchmarked 6 clustering algorithms (`K-Means`, `PAM / k-medoids`, `Agglomerative`, `DBSCAN`, `GMM`, `Spectral`) on `RobustScaler`-transformed consensus features.
* While `K-Means` and `Agglomerative` led internal geometric metrics (Silhouette `0.843` and `0.795`), **PAM ($k=2$)** achieved the strongest external alignment with ground-truth fraud labels, isolating a high-risk cluster with a **36.4% fraud rate** vs. **1.8%** in the low-risk cluster.

### 4. Untreated Baselines vs. Imbalance Treatments
* **Leakage-Free Evaluation:** Used a stratified 60/20/20 train/validation/test split preserving the 9.35% fraud prevalence, freezing Youden's $J$ decision thresholds on the validation split before scoring test data.
* **Baseline Accuracy Paradox:** Untreated tree ensembles (`Random Forest`, `XGBoost`) memorized the training set (1.000 train F1) while missing nearly half of unseen fraud cases on test (test recall `0.505`–`0.554`), whereas `Logistic Regression` achieved the highest untreated test F1 (`0.618`, AUC-ROC `0.932`).
* **Imbalance Optimization:** Implemented closed-form **Weighted ELM (WELM)** ($W_i = 1 / N_{\text{class}(i)}$), **Boosting-WELM (AdaBoost.M1)**, and **Balanced-WELM** ensembles alongside `pam_cluster` feature injection to directly penalize false negatives on the minority fraud class.

---

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook