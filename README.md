# Customer Intelligence Growth Lab

An interactive customer segmentation and analytics portfolio project built with Python, scikit-learn, Plotly, and Streamlit. Use the included Mall Customers sample or upload a compatible CSV.

## Live demo

[Open the Customer Intelligence dashboard](https://customer-intelligence-revenue-optimization-systems.streamlit.app/)

## Features

- **Interactive dashboard:** upload data, choose a spending cutoff and segment count, explore customer groups, filter customer records by segment, age, and gender, and download results. Analysis is cached while you explore, so filter changes do not retrain models.
- **Customer segmentation:** K-Means on standardized age, income, and spending features, with silhouette and Davies–Bouldin diagnostics.
- **Actionable profiles:** segment sizes, average customer characteristics, descriptive personas, and suggested campaign experiments.
- **Model lab:** compare a mean baseline, linear regression, random forest, extra trees, and gradient boosting. Five-fold cross-validation on the training split selects the candidate; a separate holdout split reports final metrics. Spending score is excluded from input features to prevent target leakage.
- **CLI workflow:** reproduce the analysis without launching the dashboard and save CSV reports and a summary chart.
- **Input checks:** required columns, numeric parsing, missing-value handling, duplicate and missing-value summaries, and helpful errors for incompatible data.

## Quick start

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment and install packages:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```bash
# macOS / Linux
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Launch the dashboard

```bash
streamlit run dashboard.py
```

The dashboard opens with the bundled sample data. Upload a CSV with `Age`, `Annual Income (k$)`, and `Spending Score (1-100)` to analyze another dataset. `Gender` is optional and included in supervised model features when present.

## Run the reproducible CLI analysis

```bash
python analytics.py
```

Optional parameters:

```bash
python customer_intelligence.py --data path/to/customers.csv --output-dir results
python customer_intelligence.py --low-spending-threshold 35
```

The CLI writes `customer_analysis.png`, `customer_segments.csv`, `segment_profile.csv`, `spending_predictions.csv`, and `model_comparison.csv` to `outputs/` by default.

## Understanding the results

Segment names are descriptive rules based on whether average income and spending are above the dataset medians. Campaign suggestions are hypotheses to test, not causal findings. Model selection uses five-fold cross-validation within the training split, followed by an 80/20 holdout report. This small dataset is for demonstration, so treat model comparisons as exploratory rather than proof of generalization.

The dataset has no transactions over time, revenue outcomes, or churn labels. The low-spending classifier predicts a threshold derived from the spending score; it is not a churn model. For real retention work, use an appropriately governed dataset with observed customer activity and a clearly defined outcome window.

## Project files

```text
customer_intelligence.py     Streamlit Cloud entry point
dashboard.py                 Interactive dashboard interface
analytics.py                 Analysis and CLI implementation
Mall_Customers.csv           Bundled example data
requirements.txt             Python dependencies
outputs/                     Generated results
```

## Author

Sonu Kumar Suman

