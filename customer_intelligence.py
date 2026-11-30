"""Customer segmentation and spending analysis for the Mall Customers dataset.

Run from this folder with: python "CUSTOMER INTELLIGENC.py"
Outputs are written to ./outputs unless --output-dir is supplied.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save figures reliably in terminals and headless environments.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    classification_report,
    davies_bouldin_score,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


AGE = "Age"
INCOME = "Annual Income (k$)"
SPENDING = "Spending Score (1-100)"
REQUIRED_COLUMNS = {AGE, INCOME, SPENDING}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().with_name("Mall_Customers.csv"),
        help="CSV dataset (default: Mall_Customers.csv beside this script)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="Folder for analysis outputs (default: ./outputs)",
    )
    parser.add_argument(
        "--low-spending-threshold",
        type=float,
        default=40,
        help="Spending score below which a customer is flagged as low-spending propensity",
    )
    return parser.parse_args()


def load_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}\nPut Mall_Customers.csv beside the script "
            "or pass its location with --data."
        )
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")
    if len(df) < 3:
        raise ValueError("At least 3 customer rows are needed for segmentation.")
    for column in (AGE, INCOME, SPENDING):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=[AGE, INCOME, SPENDING]).reset_index(drop=True)
    if len(df) < 3:
        raise ValueError("Fewer than 3 usable rows remain after removing missing values.")
    return df


def build_segments(
    df: pd.DataFrame, n_clusters: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, int, float, float]:
    features = [AGE, INCOME, SPENDING]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[features])
    max_k = min(10, len(df) - 1)
    candidates = range(2, max_k + 1)
    scores: dict[int, float] = {}
    for k in candidates:
        labels = KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(scaled)
        if len(np.unique(labels)) > 1:
            scores[k] = silhouette_score(scaled, labels)
    if not scores:
        raise ValueError("Could not find valid customer clusters in this dataset.")
    if n_clusters is not None and n_clusters not in scores:
        raise ValueError(f"Choose a cluster count from 2 to {max_k}.")
    best_k = n_clusters if n_clusters is not None else max(scores, key=scores.get)
    model = KMeans(n_clusters=best_k, random_state=42, n_init=20)
    df = df.copy()
    df["Segment"] = model.fit_predict(scaled)
    silhouette = silhouette_score(scaled, df["Segment"])
    db_index = davies_bouldin_score(scaled, df["Segment"])
    profile = df.groupby("Segment").agg(
        Customer_Count=(SPENDING, "size"),
        Average_Age=(AGE, "mean"),
        Average_Annual_Income=(INCOME, "mean"),
        Average_Spending_Score=(SPENDING, "mean"),
    ).round(2)
    income_mid = df[INCOME].median()
    spending_mid = df[SPENDING].median()

    def recommendation(row: pd.Series) -> tuple[str, str]:
        affluent = row["Average_Annual_Income"] >= income_mid
        engaged = row["Average_Spending_Score"] >= spending_mid
        if affluent and engaged:
            return "High-value loyalists", "Protect loyalty with VIP service, early access, and relevant premium offers."
        if affluent:
            return "Untapped affluent customers", "Test personalized discovery, bundles, and category-specific recommendations."
        if engaged:
            return "Engaged value seekers", "Encourage repeat visits with useful bundles and a simple loyalty reward."
        return "Low-engagement customers", "Use low-cost discovery campaigns; measure response before increasing incentives."

    personas = profile.apply(recommendation, axis=1, result_type="expand")
    personas.columns = ["Persona", "Suggested_Action"]
    profile = profile.join(personas)
    return df, profile, best_k, silhouette, db_index


def fit_spending_models(
    df: pd.DataFrame, low_spending_threshold: float
) -> tuple[dict[str, float | str], str, pd.DataFrame, pd.DataFrame]:
    # Spending Score is deliberately excluded from predictors to prevent target leakage.
    numeric_features = [AGE, INCOME]
    categorical_features = ["Gender"] if "Gender" in df.columns else []
    feature_columns = numeric_features + categorical_features
    X = df[feature_columns]
    y = df[SPENDING]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    transformers = [("numeric", numeric_pipeline, numeric_features)]
    if categorical_features:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_features))
    preprocessor = ColumnTransformer(transformers)
    candidates = {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=1),
        "Extra trees": ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=1),
        "Gradient boosting": GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.04, random_state=42),
    }
    comparison_rows = []
    predictions_by_model: dict[str, np.ndarray] = {}
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    for name, estimator in candidates.items():
        model = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        cv_rmse = -cross_val_score(
            model, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1
        ).mean()
        model.fit(X_train, y_train)
        model_predictions = model.predict(X_test)
        predictions_by_model[name] = model_predictions
        comparison_rows.append({
            "Model": name,
            "CV_RMSE": float(cv_rmse),
            "R2": float(r2_score(y_test, model_predictions)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, model_predictions))),
            "MAE": float(np.mean(np.abs(y_test.to_numpy() - model_predictions))),
        })
    comparison = pd.DataFrame(comparison_rows).sort_values("CV_RMSE").reset_index(drop=True)
    best_name = str(comparison.iloc[0]["Model"])
    predictions = predictions_by_model[best_name]
    metrics: dict[str, float | str] = {
        "best_model": best_name,
        "r2": float(r2_score(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "mae": float(np.mean(np.abs(y_test.to_numpy() - predictions))),
        "mean_baseline_rmse": float(comparison.loc[comparison["Model"] == "Mean baseline", "RMSE"].iloc[0]),
    }
    regression_plot = pd.DataFrame({"Actual": y_test.to_numpy(), "Predicted": predictions})

    # This is a rule-derived low-spending propensity label, not observed customer churn.
    low_spending = (df[SPENDING] < low_spending_threshold).astype(int)
    if low_spending.nunique() == 2 and low_spending.value_counts().min() >= 2:
        X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
            X,
            low_spending,
            test_size=0.2,
            random_state=42,
            stratify=low_spending,
        )
        classifier = Pipeline(
            [
                ("preprocess", preprocessor),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        )
        classifier.fit(X_train_c, y_train_c)
        cls_predictions = classifier.predict(X_test_c)
        report = classification_report(
            y_test_c,
            cls_predictions,
            labels=[0, 1],
            target_names=["not low-spending", "low-spending propensity"],
            zero_division=0,
        )
    else:
        report = (
            "Classification skipped: the selected low-spending threshold produces "
            "too few examples in one class for a reliable train/test split."
        )
    return metrics, report, regression_plot, comparison


def save_visualizations(df: pd.DataFrame, profile: pd.DataFrame, output_dir: Path) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    palette = "Set2"

    pca_coords = PCA(n_components=2).fit_transform(
        StandardScaler().fit_transform(df[[AGE, INCOME, SPENDING]])
    )
    pca_frame = pd.DataFrame(pca_coords, columns=["Component 1", "Component 2"])
    pca_frame["Segment"] = df["Segment"].astype(str).to_numpy()
    sns.scatterplot(
        data=pca_frame, x="Component 1", y="Component 2", hue="Segment", palette=palette,
        s=65, ax=axes[0, 0]
    )
    axes[0, 0].set_title("Customer segments (PCA view)")

    sns.scatterplot(
        data=df, x=INCOME, y=SPENDING, hue="Segment", palette=palette, s=65,
        ax=axes[0, 1]
    )
    axes[0, 1].set_title("Income and spending by segment")

    sns.barplot(data=profile.reset_index(), x="Segment", y="Customer_Count", color="#4C78A8", ax=axes[1, 0])
    axes[1, 0].set_title("Customers in each segment")
    axes[1, 0].set_ylabel("Customer count")

    profile_values = profile[["Average_Age", "Average_Annual_Income", "Average_Spending_Score"]]
    sns.heatmap(profile_values, annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[1, 1])
    axes[1, 1].set_title("Average customer profile")
    axes[1, 1].set_ylabel("Segment")

    fig.suptitle("Customer Intelligence & Revenue Optimization", fontsize=17, y=1.01)
    fig.tight_layout()
    fig.savefig(output_dir / "customer_analysis.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not 0 <= args.low_spending_threshold <= 100:
        raise ValueError("--low-spending-threshold must be between 0 and 100.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(args.data)
    segmented, profile, best_k, silhouette, db_index = build_segments(df)
    metrics, classification, regression_plot, comparison = fit_spending_models(
        segmented, args.low_spending_threshold
    )

    segmented.to_csv(args.output_dir / "customer_segments.csv", index=False)
    profile.to_csv(args.output_dir / "segment_profile.csv")
    regression_plot.to_csv(args.output_dir / "spending_predictions.csv", index=False)
    comparison.to_csv(args.output_dir / "model_comparison.csv", index=False)
    save_visualizations(segmented, profile, args.output_dir)

    print(f"Loaded {len(segmented)} customers from {args.data}")
    print(f"Selected {best_k} segments | silhouette={silhouette:.3f} | Davies-Bouldin={db_index:.3f}")
    print("\nSegment profile (means in original units):")
    print(profile.to_string())
    print(f"\nBest spending model: {metrics['best_model']}")
    print(f"Spending model R²: {metrics['r2']:.3f}")
    print(f"Spending model RMSE: {metrics['rmse']:.2f}")
    print(f"Mean-baseline RMSE: {metrics['mean_baseline_rmse']:.2f}")
    print("\nHeld-out model comparison:")
    print(comparison.to_string(index=False, formatters={"CV_RMSE": "{:.2f}".format, "R2": "{:.3f}".format, "RMSE": "{:.2f}".format, "MAE": "{:.2f}".format}))
    print("\nLow-spending propensity classification report:")
    print(classification)
    print("\nNote: low-spending propensity is derived from spending score; it is not observed churn.")
    print(f"\nResults saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

