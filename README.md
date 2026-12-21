# Credit Risk Assessment Using KNN (German Credit Data)

## 1. Project Overview
This project builds a **K-Nearest Neighbors (KNN)** classification model to predict applicant `Creditability` (`1 = Good`, `0 = Bad`) using the German Credit dataset (`1,000` rows, `21` columns). The goal is to support loan approval decisions by automating low-risk screening and flagging high-risk cases for manual review.

## 2. Folder Structure
- `data/raw/german.csv` — Original raw dataset (untouched, semicolon-separated).
- `data/processed/cleaned.csv` — Processed dataset after quality checks.
- `notebooks/analysis.ipynb` — Full end-to-end Jupyter notebook (Load → Clean → EDA → Model → Visualize).
- `reports/` — Saved visualizations and final report:
  - `eda_target.png`
  - `eda_credit_amount.png`
  - `eda_duration.png`
  - `knn_confusion_matrix.png`
  - `report.docx` / `report.pdf`

## 3. Data Quality & Preprocessing
- **Shape:** 1,000 rows × 21 columns.
- **Missing Values:** 0 explicit `NaN` values.
- **Duplicates:** 0 duplicate rows.
- **Feature Pipeline:**
  - Numeric features (`Duration_of_Credit_monthly`, `Credit_Amount`, `Age_years`) scaled with `StandardScaler`.
  - Encoded categorical features transformed with `OneHotEncoder(handle_unknown="ignore")`.
  - All transformations applied inside a scikit-learn `Pipeline` to prevent data leakage.

## 4. Model & Results (KNN, k=5)
- **Train/Test Split:** 80% / 20% (`random_state=42`, `stratify=y`) → 200 test samples.
- **Accuracy:** `0.7650` (76.50%)
- **Confusion Matrix** (`rows = Actual`, `cols = Predicted`):
  - `TN (0 → 0): 27` | `FP (0 → 1): 33`
  - `FN (1 → 0): 14` | `TP (1 → 1): 126`
- **Classification Report Summary:**
  - Class `0` (Bad): Precision `0.66`, Recall `0.45`, F1 `0.53` (support: 60)
  - Class `1` (Good): Precision `0.79`, Recall `0.90`, F1 `0.84` (support: 140)
  - Macro Avg F1: `0.69` | Weighted Avg F1: `0.75`

## 5. Key Takeaways & Recommendation
- The dataset is imbalanced (~700 Good vs ~300 Bad), causing the model to favor class `1` and miss **33 high-risk applicants** (`False Positives`).
- **Recommendation:** Use KNN (`k=5`) only as an initial screening tool, not for full automated rejection/approval. Route borderline or predicted `0` cases to manual credit review.

## 6. How to Run
```bash
pip install numpy pandas matplotlib scikit-learn openpyxl