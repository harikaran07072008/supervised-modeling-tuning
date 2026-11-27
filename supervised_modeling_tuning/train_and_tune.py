"""Supervised classification modeling, GridSearchCV tuning, evaluation, and model serialization."""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "credit_default_risk.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = BASE_DIR / "champion_model.joblib"

NUMERIC_COLS = [
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
]
CAT_COLS = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment",
    "personal_status",
    "other_parties",
    "property_magnitude",
    "other_payment_plans",
    "housing",
    "job",
    "own_telephone",
    "foreign_worker",
]


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add leak-free row-wise domain ratio features."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        out["credit_per_month"] = out["credit_amount"] / out["duration"].replace(0, np.nan)
        out["amount_per_existing_credit"] = out["credit_amount"] / out["existing_credits"].replace(0, np.nan)
        return out


def build_preprocessor() -> Pipeline:
    """Build reusable leak-free ColumnTransformer preprocessing pipeline."""
    num_features = NUMERIC_COLS + ["credit_per_month", "amount_per_existing_credit"]
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    ct = ColumnTransformer(
        transformers=[("num", num_pipe, num_features), ("cat", cat_pipe, CAT_COLS)],
        remainder="drop",
    )
    return Pipeline([("engineer", CreditFeatureEngineer()), ("ct", ct)])


def evaluate_model(name: str, model, X_test: pd.DataFrame, y_test: pd.Series, cv_auc: float) -> dict:
    """Compute test metrics for a fitted pipeline."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "CV_ROC_AUC": round(cv_auc, 4),
        "Test_ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1_Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
    }


def main() -> None:
    plt.style.use("ggplot")
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["class"])
    y = (df["class"] == "bad").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Four distinct baseline model architectures
    baselines = {
        "Logistic Regression (Baseline)": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest (Baseline)": RandomForestClassifier(n_estimators=200, random_state=42),
        "Gradient Boosting (Baseline)": GradientBoostingClassifier(random_state=42),
        "SVM-RBF (Baseline)": SVC(probability=True, random_state=42),
    }

    rows = []
    fitted_models = {}
    for name, est in baselines.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", est)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe
        rows.append(evaluate_model(name, pipe, X_test, y_test, cv_scores.mean()))

    # 2. Hyperparameter Optimization with GridSearchCV (Stratified 5-Fold CV)
    search_configs = {
        "Logistic Regression (Tuned)": (
            LogisticRegression(max_iter=1000, random_state=42),
            {"clf__C": [0.05, 0.1, 0.5, 1.0, 5.0], "clf__class_weight": [None, "balanced"]},
        ),
        "Random Forest (Tuned)": (
            RandomForestClassifier(random_state=42),
            {
                "clf__n_estimators": [150, 300],
                "clf__max_depth": [6, 10, None],
                "clf__min_samples_leaf": [1, 3],
            },
        ),
        "Gradient Boosting (Tuned)": (
            GradientBoostingClassifier(random_state=42),
            {
                "clf__n_estimators": [100, 200],
                "clf__learning_rate": [0.03, 0.08],
                "clf__max_depth": [2, 3],
            },
        ),
    }

    tuned_best = {}
    for name, (est, param_grid) in search_configs.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", est)])
        gs = GridSearchCV(pipe, param_grid=param_grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        gs.fit(X_train, y_train)
        fitted_models[name] = gs.best_estimator_
        tuned_best[name] = (gs.best_score_, gs.best_params_, gs.best_estimator_)
        rows.append(evaluate_model(name, gs.best_estimator_, X_test, y_test, gs.best_score_))
        print(f"{name} -> Best CV AUC: {gs.best_score_:.4f} | Params: {gs.best_params_}")

    comparison_df = pd.DataFrame(rows).sort_values("CV_ROC_AUC", ascending=False).reset_index(drop=True)
    comparison_df.to_csv(BASE_DIR / "model_comparison.csv", index=False)
    print("\n=== Model Comparison Table ===")
    print(comparison_df.to_string(index=False))

    # 3. Select Champion Model by validation (CV) ROC-AUC
    champion_name = comparison_df.loc[0, "Model"]
    champion_pipe = fitted_models[champion_name]
    print(f"\nChampion Model (selected by CV ROC-AUC): {champion_name}")
    print("\nChampion Test Classification Report:")
    print(classification_report(y_test, champion_pipe.predict(X_test), target_names=["good (0)", "bad (1)"]))

    # Plot ROC-AUC curves for the 4 baseline architectures + Tuned Champion
    plot_names = list(baselines.keys())
    if champion_name not in plot_names:
        plot_names.append(champion_name)

    fig, ax = plt.subplots(figsize=(8, 6))
    for name in plot_names:
        probs = fitted_models[name].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_val = auc(fpr, tpr)
        lw = 2.8 if name == champion_name else 1.6
        ax.plot(fpr, tpr, lw=lw, label=f"{name} (AUC = {roc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random (AUC = 0.500)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.03])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC-AUC Curve Comparison Across Architectures")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_auc_comparison.png", dpi=150)
    plt.close(fig)

    # Plot Champion Confusion Matrix
    cm = confusion_matrix(y_test, champion_pipe.predict(X_test))
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=["good (0)", "bad (1)"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(f"Champion Confusion Matrix\n{champion_name}")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "champion_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 4. Serialize Champion Model and verify reload predictions match
    joblib.dump(champion_pipe, MODEL_PATH)
    reloaded = joblib.load(MODEL_PATH)
    orig_probs = champion_pipe.predict_proba(X_test)[:, 1]
    reload_probs = reloaded.predict_proba(X_test)[:, 1]
    assert np.allclose(orig_probs, reload_probs), "Reloaded model predictions mismatch!"
    print(f"Serialized & verified champion pipeline: {MODEL_PATH} ({MODEL_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
