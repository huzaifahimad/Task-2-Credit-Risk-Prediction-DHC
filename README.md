# Task 2 — Credit Risk Prediction

`Type: Binary Classification` · `Status: Complete`

---

## 1. Objective
Predict whether a loan applicant is likely to default — classify `Loan_Status` as Approved or Rejected.

## 2. Dataset

| | |
|---|---|
| **Name** | Loan Prediction Problem Dataset |
| **Source** | Analytics Vidhya "Loan Prediction Problem" hackathon |
| **Kaggle listing** | [kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) |
| **Rows / Columns** | 614 rows × 13 columns |
| **Local file** | `data/loan_prediction.csv` |
| **Target** | `Loan_Status` (Y = Approved, N = Rejected) |

**Key columns:** `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `ApplicantIncome`,
`CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`, `Property_Area`.

## 3. Approach
1. **Missing-data audit** — 7 columns under 9% missing; imputed by mode (categorical) or median
   (`LoanAmount`, to resist skew) rather than dropping rows.
2. **EDA** — class balance, loan amount by education, income distribution, and approval rate by
   credit history and property area.
3. **Feature engineering** — `TotalIncome` (applicant + co-applicant), log-transformed skewed
   financial columns, label-encoded categoricals.
4. **Modeling** — Logistic Regression and a Decision Tree (max depth 4), compared head-to-head.
5. **Evaluation** — accuracy, confusion matrix, classification report, ROC-AUC.

## 4. Results

| Model | Accuracy | ROC-AUC | Recall (Rejected class) |
|---|---|---|---|
| **Logistic Regression** | **85.4%** | **0.807** | **0.55** |
| Decision Tree | 82.1% | 0.696 | 0.50 |

Logistic Regression won on every metric, including the harder-to-predict "Rejected" minority class.

## 5. Key Insights
- **Credit history is overwhelmingly the strongest predictor** — applicants with a clean credit
  record are approved roughly 8× more often than those without one.
- Income alone is a weak signal — contradicts the intuitive "richer applicants get approved more."
- Semi-urban property area and marital status have mild positive effects.
- **Caveat:** 614 rows is a small sample for a production credit model — this is a strong proof of
  concept, not a deployable underwriting system.

## 6. Repository Contents
```
Task2_Credit_Risk_Prediction/
├── Credit_Risk_Prediction.ipynb   # Executed notebook — code, plots, and written analysis
├── Credit_Risk_Prediction.html    # Static HTML export for quick preview without Jupyter
├── data/loan_prediction.csv       # Source dataset
└── README.md                      # This file
```

## 7. How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Credit_Risk_Prediction.ipynb   # Run All Cells
```

## 8. Skills Demonstrated
Missing-data imputation strategy · EDA-driven feature engineering · label encoding · binary
classification (Logistic Regression & Decision Tree) · confusion matrix / classification report /
ROC-AUC evaluation · coefficient-based interpretability

## 9. Author
**Huzaifa Himad** — Data Science & Analytics Intern, DevelopersHub Corporation (DHC-2724)
