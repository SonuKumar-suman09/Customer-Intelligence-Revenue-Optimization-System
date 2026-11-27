# Customer Intelligence & Revenue Optimization System

A Python-based customer analytics project using the Mall Customers dataset to explore customer segments and demonstrate regression and classification workflows. The project combines dimensionality reduction, clustering, predictive modelling, and visual analysis.

## Business questions

- Which customer groups show similar age, income, and spending patterns?
- Can customer profiles be summarized in a lower-dimensional view?
- How well can a regression model estimate spending score from the selected features?
- What patterns appear when a low spending score is used as a simple risk proxy?

## Workflow

1. Load and inspect the customer dataset.
2. Standardize the selected numerical features.
3. Apply Principal Component Analysis (PCA) for a two-dimensional representation.
4. Evaluate K-Means cluster counts using silhouette score and select a cluster count.
5. Profile the resulting segments.
6. Train a Linear Regression model for spending-score estimation.
7. Train a Logistic Regression classifier for a low-spending proxy label.
8. Review the plots and evaluation metrics.

## Technology

- Python
- Pandas and NumPy
- Scikit-learn: StandardScaler, PCA, K-Means, Linear Regression, Logistic Regression
- Matplotlib and Seaborn

## Dataset

The notebook/script expects the **Mall Customers** dataset with these columns:

- `Age`
- `Annual Income (k$)`
- `Spending Score (1-100)`

The repository includes `Mall_Customers.csv`. Keep the CSV in the project folder, or update the input path in the script to match your local location.

## Run locally

```bash
git clone https://github.com/SonuKumar-suman09/Customer-Intelligence-Revenue-Optimization-System.git
cd Customer-Intelligence-Revenue-Optimization-System

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate

python -m pip install --upgrade pip
pip install pandas numpy matplotlib seaborn scikit-learn
python "CUSTOMER INTELLIGENC.py"
```

The script displays charts in sequence. Close each chart window to continue to the next visualization.

## Important modelling note

The dataset does **not** contain an observed customer churn field. In this implementation, the `Churn` label is derived from whether the spending score is below 40. This is a low-spending proxy created for a classification demonstration; it must not be interpreted as a real churn prediction model or evidence that a customer has left.

Likewise, the spending-score regression uses spending score among the selected input features. For a stronger predictive experiment, define a target that is not also included in the input matrix, use a suitable train/test strategy, and compare against baseline models.

## Current repository contents

```text
├── CUSTOMER INTELLIGENC.py
├── Mall_Customers.csv
└── README.md
```

## Author

**Sonu Kumar Suman** · [GitHub](https://github.com/SonuKumar-suman09) · [Portfolio](https://sonu123.vercel.app/)
