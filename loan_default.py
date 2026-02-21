import argparse
import os
from dataclasses import dataclass
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

ARTIFACT_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACT_DIR, "loan_default_model.joblib")


@dataclass
class DatasetBundle:
    X: pd.DataFrame
    y: pd.Series  # 1 = bad credit (default risk), 0 = good credit


def load_credit_data() -> DatasetBundle:
    """
    Loads a German Credit-style dataset from a public CSV mirror.

    Target might be encoded as:
      - credit_risk: {1,2} where 1=good, 2=bad
      - credit_risk: {'good','bad'}
      - Class: {'Good','Bad'}
      - numeric variants like {0,1} or others

    We ALWAYS map to:
      0 = good (no default risk)
      1 = bad  (default risk)
    """
    url = "https://raw.githubusercontent.com/selva86/datasets/master/GermanCredit.csv"
    df = pd.read_csv(url)

    # Find target column robustly
    target_col = None
    for c in df.columns:
        if c.lower() in ("credit_risk", "class", "creditability", "risk", "target"):
            target_col = c
            break

    if target_col is None:
        raise ValueError(f"Could not find target column. Columns: {df.columns.tolist()}")

    y_raw = df[target_col].copy()

    # If numeric dtype, handle typical sets {1,2} or {0,1}
    if pd.api.types.is_numeric_dtype(y_raw):
        uniq = set(pd.Series(y_raw).dropna().unique().tolist())

        # {1,2} classic: 1 good, 2 bad
        if uniq <= {1, 2}:
            y = y_raw.map({1: 0, 2: 1}).astype(int)

        # {0,1} already binary - assume 1 is "bad" (default risk)
        elif uniq <= {0, 1}:
            y = y_raw.astype(int)

        else:
            # Fallback: treat lowest as good (0), highest as bad (1)
            vals = sorted(list(uniq))
            y = y_raw.map({vals[0]: 0, vals[-1]: 1}).astype(int)

    else:
        # Text labels
        y_str = y_raw.astype(str).str.strip().str.lower()

        # Standard Good/Bad
        if set(y_str.unique()) <= {"good", "bad"}:
            y = (y_str == "bad").astype(int)

        # Sometimes stored as strings "1"/"2"
        elif set(y_str.unique()) <= {"1", "2"}:
            y = (y_str == "2").astype(int)

        else:
            # Heuristic: anything containing "bad" => 1, containing "good" => 0
            mapped = []
            for v in y_str:
                if "bad" in v:
                    mapped.append(1)
                elif "good" in v:
                    mapped.append(0)
                else:
                    mapped.append(np.nan)

            y = pd.Series(mapped)
            if y.isna().any():
                raise ValueError(
                    f"Unexpected target labels in '{target_col}'. Examples: {sorted(set(y_str.unique()))[:20]}"
                )
            y = y.astype(int)

    X = df.drop(columns=[target_col])
    return DatasetBundle(X=X, y=y)


def build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, list, list]:
    cat_cols = [c for c in X.columns if X[c].dtype == "object" or str(X[c].dtype).startswith("category")]
    num_cols = [c for c in X.columns if c not in cat_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # dense output avoids sparse/dense estimator issues
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor, num_cols, cat_cols


def evaluate_binary(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    y_pred = (y_proba >= threshold).astype(int)

    return {
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(y_true, y_pred, zero_division=0),
    }


def train() -> None:
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    print("TRAIN COMMAND STARTED ✅")

    data = load_credit_data()
    X, y = data.X, data.y

    print("Loaded dataset shape:", X.shape)
    print("Default rate (bad=1):", f"{y.mean()*100:.2f}%")
    print("Columns:", X.columns.tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor, _, _ = build_preprocessor(X_train)

    candidates = {
        "logreg": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "rf": RandomForestClassifier(
            n_estimators=600,
            random_state=42,
            class_weight="balanced_subsample",
            n_jobs=-1,
            max_depth=None,
            min_samples_leaf=2,
        ),
    }

    best_name = None
    best_pipe = None
    best_pr_auc = -1.0
    best_metrics = None

    for name, clf in candidates.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train)

        proba = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_binary(y_test.to_numpy(), proba)

        print("\n" + "=" * 60)
        print(f"Model: {name}")
        print("ROC-AUC:", f"{metrics['roc_auc']:.4f}")
        print("PR-AUC :", f"{metrics['pr_auc']:.4f}   (recommended for imbalance)")
        print("F1     :", f"{metrics['f1']:.4f}")
        print("Recall :", f"{metrics['recall']:.4f}")
        print("Precision:", f"{metrics['precision']:.4f}")
        print("Confusion matrix [[TN FP],[FN TP]]:\n", metrics["confusion_matrix"])

        if metrics["pr_auc"] > best_pr_auc:
            best_pr_auc = metrics["pr_auc"]
            best_name = name
            best_pipe = pipe
            best_metrics = metrics

    print("\n" + "#" * 60)
    print("Selected best model:", best_name)
    print("Best PR-AUC:", f"{best_pr_auc:.4f}")
    print("Classification report:\n", best_metrics["classification_report"])

    joblib.dump(best_pipe, MODEL_PATH)
    print("Saved model to:", MODEL_PATH)


def predict(out_csv: str) -> None:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run: python loan_default.py train")

    model = joblib.load(MODEL_PATH)

    data = load_credit_data()
    proba = model.predict_proba(data.X)[:, 1]
    pred = (proba >= 0.5).astype(int)

    out = data.X.copy()
    out["default_risk_proba"] = proba
    out["default_risk_pred"] = pred

    out.to_csv(out_csv, index=False)
    print("Predictions saved to:", out_csv)
    print(out.head(5))


def predict_single() -> None:
    """
    Interactive demo: user types values for a few important features.
    The rest are filled with NaN and handled by the pipeline's imputers.

    Note: because this dataset has many categorical columns, we ask only a small subset.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run: python loan_default.py train")

    model = joblib.load(MODEL_PATH)

    data = load_credit_data()
    all_cols = list(data.X.columns)

    print("\nInteractive prediction (demo)")
    print("Enter a few fields. Press Enter to skip and use default/median.\n")

    # We'll ask for some numeric fields that usually exist in the dataset
    ask_fields = [
        ("duration", int, "Loan duration (months)"),
        ("amount", float, "Loan amount"),
        ("age", int, "Age"),
        ("installment_rate", int, "Installment rate (1-4)"),
        ("number_credits", int, "Number of existing credits"),
    ]

    row: Dict[str, Any] = {c: np.nan for c in all_cols}

    for col, cast, label in ask_fields:
        if col not in row:
            continue
        raw = input(f"{label}: ").strip()
        if raw == "":
            continue
        try:
            row[col] = cast(raw)
        except ValueError:
            print(f"Invalid input for {col}. Skipping (will be imputed).")
            row[col] = np.nan

    sample = pd.DataFrame([row], columns=all_cols)

    proba = float(model.predict_proba(sample)[:, 1][0])
    pred = int((proba >= 0.5))

    print("\n--- RESULT ---")
    print(f"Default probability: {proba:.3f}")
    print("Prediction:", "HIGH RISK (bad credit)" if pred == 1 else "LOW RISK (good credit)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Loan Default Risk Predictor (German Credit CSV)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("train", help="Train + evaluate and save the best model")

    p_pred = sub.add_parser("predict", help="Generate predictions CSV (demo)")
    p_pred.add_argument("--out", default="predictions.csv", help="Output CSV path")

    sub.add_parser("predict_single", help="Interactive single prediction demo")

    args = parser.parse_args()

    if args.cmd == "train":
        train()
    elif args.cmd == "predict":
        predict(args.out)
    elif args.cmd == "predict_single":
        predict_single()


if __name__ == "__main__":
    main()
