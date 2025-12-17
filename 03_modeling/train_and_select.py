import os, json
import numpy as np
import pandas as pd
from joblib import dump
from datetime import datetime

from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, precision_score, recall_score

from sklearn.linear_model import LogisticRegression

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ART_DIR = os.path.join(ROOT, "artifacts")


def make_preprocess(X: pd.DataFrame):
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocess = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_cols),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=True))
            ]), cat_cols),
        ],
        remainder="drop",
        sparse_threshold=1.0
    )
    return preprocess, num_cols, cat_cols


def cv_score(pipe, X, y, n_splits=3):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs, precs, recs = [], [], []

    for i, (tr, va) in enumerate(skf.split(X, y), start=1):
        print(f"\n--- CV Fold {i}/{n_splits} ---")
        pipe.fit(X.iloc[tr], y.iloc[tr])

        proba = pipe.predict_proba(X.iloc[va])[:, 1]
        pred = (proba >= 0.5).astype(int)

        auc = roc_auc_score(y.iloc[va], proba)
        prec = precision_score(y.iloc[va], pred, zero_division=0)
        rec = recall_score(y.iloc[va], pred, zero_division=0)

        aucs.append(auc)
        precs.append(prec)
        recs.append(rec)

        print(f"AUC={auc:.5f} | Precision={prec:.5f} | Recall={rec:.5f}")

    return float(np.mean(aucs)), float(np.mean(precs)), float(np.mean(recs))


def main():
    os.makedirs(ART_DIR, exist_ok=True)

    df = pd.read_parquet(os.path.join(ART_DIR, "train_features.parquet"))
    if "TARGET" not in df.columns:
        raise ValueError("No existe TARGET en artifacts/train_features.parquet")

    y = df["TARGET"].astype(int)
    X = df.drop(columns=["TARGET"])

   
    if "SK_ID_CURR" in X.columns:
        X = X.drop(columns=["SK_ID_CURR"])

    preprocess, num_cols, cat_cols = make_preprocess(X)

    print("\n==============================")
    print("Entrenamiento y selección")
    print("==============================")

  
    model_name = "logreg_balanced_saga_fast"
    pipe = Pipeline([
        ("preprocess", preprocess),
        ("model", LogisticRegression(
            solver="saga",
            max_iter=600,
            tol=1e-2,
            class_weight="balanced",
            n_jobs=-1,
            verbose=0
        ))
    ])

    print(f"\n>>> Evaluando modelo: {model_name}")
    auc_mean, prec_mean, rec_mean = cv_score(pipe, X, y, n_splits=3)

    results = {
        "timestamp": datetime.now().isoformat(),
        "models": {
            model_name: {
                "cv_auc": auc_mean,
                "cv_precision@0.5": prec_mean,
                "cv_recall@0.5": rec_mean
            }
        },
        "champion_pre_tuning": {"name": model_name, "cv_auc": auc_mean},
        "champion": {"name": model_name}
    }

    print("\n Campeón:", model_name, "| AUC:", auc_mean)

    print("\n Entrenando campeón final con TODO el train...")
    pipe.fit(X, y)

    schema = {"all_columns": X.columns.tolist(), "num_cols": num_cols, "cat_cols": cat_cols}
    with open(os.path.join(ART_DIR, "feature_schema.json"), "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)

    dump(pipe, os.path.join(ART_DIR, "champion_model.joblib"))
    with open(os.path.join(ART_DIR, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\nOK -> artifacts/champion_model.joblib")
    print("OK -> artifacts/model_metrics.json")
    print("OK -> artifacts/feature_schema.json")
    print("Campeón:", model_name)


if __name__ == "__main__":
    main()
