import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import load
from datetime import datetime

from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay,
    precision_recall_curve, average_precision_score
)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ART_DIR = os.path.join(ROOT, "artifacts")
FIG_DIR = os.path.join(ART_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def stratified_sample(df: pd.DataFrame, target_col="TARGET", n_per_class=15000, random_state=42):
    """
    Muestra estratificada: mantiene proporción de clases y acelera MUCHO.
    Total aprox = 2 * n_per_class (si hay suficientes datos).
    """
    return df.groupby(target_col, group_keys=False).apply(
        lambda x: x.sample(min(len(x), n_per_class), random_state=random_state)
    )


def main():
    # 1) Cargar data
    df = pd.read_parquet(os.path.join(ART_DIR, "train_features.parquet"))
    if "TARGET" not in df.columns:
        raise ValueError("No existe TARGET en artifacts/train_features.parquet")

    #  Aceleración clave: evaluar sobre muestra estratificada (representativa)
    df_eval = stratified_sample(df, "TARGET", n_per_class=15000, random_state=42)

    y = df_eval["TARGET"].astype(int)
    X = df_eval.drop(columns=["TARGET"])

    
    if "SK_ID_CURR" in X.columns:
        X = X.drop(columns=["SK_ID_CURR"])

    # 2) Cargar modelo campeón (ya entrenado en train_and_select)
    model = load(os.path.join(ART_DIR, "champion_model.joblib"))

    # 3) Validación CV (rápida)
    
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    aucs, cms = [], []
    for i, (tr, va) in enumerate(skf.split(X, y), start=1):
        print(f"\n--- CV Fold {i}/3 ---")
        model.fit(X.iloc[tr], y.iloc[tr])
        proba_va = model.predict_proba(X.iloc[va])[:, 1]
        pred_va = (proba_va >= 0.5).astype(int)
        aucs.append(roc_auc_score(y.iloc[va], proba_va))
        cms.append(confusion_matrix(y.iloc[va], pred_va).tolist())
        print(f"AUC fold {i}: {aucs[-1]:.5f}")

    
    print("\nEntrenando modelo final para gráficos (sobre muestra estratificada)...")
    model.fit(X, y)
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)

    auc_eval = float(roc_auc_score(y, proba))
    cm = confusion_matrix(y, pred)

    # 5) ROC
    fpr, tpr, _ = roc_curve(y, proba)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title(f"ROC (AUC={auc_eval:.4f})")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.savefig(os.path.join(FIG_DIR, "roc_curve.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # 6) PR
    prec, rec, _ = precision_recall_curve(y, proba)
    ap = float(average_precision_score(y, proba))
    plt.figure()
    plt.plot(rec, prec)
    plt.title(f"Precision-Recall (AP={ap:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.savefig(os.path.join(FIG_DIR, "pr_curve.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # 7) Confusion Matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.title("Confusion Matrix (threshold=0.5)")
    plt.savefig(os.path.join(FIG_DIR, "confusion_matrix.png"), dpi=160, bbox_inches="tight")
    plt.close()

    # 8) Permutation importance (MUCHO más rápida)
    # Antes: sample=5000 pero desde X completo (y el modelo era pipeline pesado).

    print("\nCalculando permutation importance (muestra pequeña)...")
    small = stratified_sample(
        pd.concat([X, y.rename("TARGET")], axis=1),
        "TARGET",
        n_per_class=2500,
        random_state=42
    )
    small_y = small["TARGET"].astype(int)
    small_X = small.drop(columns=["TARGET"])

    perm = permutation_importance(
        model,
        small_X,
        small_y,
        n_repeats=3,          
        random_state=42,
        scoring="roc_auc"
    )

    imp = pd.DataFrame({
        "feature": small_X.columns,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std
    }).sort_values("importance_mean", ascending=False).head(25)

    plt.figure(figsize=(8, 10))
    plt.barh(imp["feature"][::-1], imp["importance_mean"][::-1])
    plt.title("Top 25 Feature Importance (Permutation)")
    plt.xlabel("Mean importance (AUC drop)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "feature_importance_top25.png"), dpi=160, bbox_inches="tight")
    plt.close()

    imp.to_csv(os.path.join(ART_DIR, "feature_importance_top25.csv"), index=False)

    # 9) Error analysis (sin guardar dataset completo)
    # Creamos un DF pequeño solo con columnas necesarias.
    print("\nGenerando error analysis (top FP/FN)...")
    err = pd.DataFrame({
        "TARGET": y.values,
        "PRED_PROBA": proba,
        "PRED": pred
    }, index=X.index)

    fp_idx = err[(err["TARGET"] == 0) & (err["PRED"] == 1)].sort_values("PRED_PROBA", ascending=False).head(30).index
    fn_idx = err[(err["TARGET"] == 1) & (err["PRED"] == 0)].sort_values("PRED_PROBA", ascending=True).head(30).index

    # Guardamos solo IDs si existe, y pred/proba/target (liviano)
    out_fp = err.loc[fp_idx].copy()
    out_fn = err.loc[fn_idx].copy()

    out_fp.to_csv(os.path.join(ART_DIR, "error_analysis_false_positives.csv"), index=True)
    out_fn.to_csv(os.path.join(ART_DIR, "error_analysis_false_negatives.csv"), index=True)

    # 10) Reporte final
    report = {
        "timestamp": datetime.now().isoformat(),
        "evaluation_dataset": {
            "strategy": "stratified_sample",
            "n_per_class": 15000,
            "total_rows": int(len(df_eval))
        },
        "cv_auc_mean": float(np.mean(aucs)),
        "cv_auc_std": float(np.std(aucs)),
        "eval_auc": float(auc_eval),
        "confusion_matrix": cm.tolist(),
        "cv_confusion_matrices": cms,
        "average_precision": float(ap),
        "outputs": {
            "figures": [
                "roc_curve.png",
                "pr_curve.png",
                "confusion_matrix.png",
                "feature_importance_top25.png"
            ],
            "tables": [
                "feature_importance_top25.csv",
                "error_analysis_false_positives.csv",
                "error_analysis_false_negatives.csv"
            ]
        }
    }

    with open(os.path.join(ART_DIR, "evaluation_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\nOK -> artifacts/evaluation_report.json + artifacts/figures")
    print("Listo: roc_curve.png, pr_curve.png, confusion_matrix.png, feature_importance_top25.png")


if __name__ == "__main__":
    main()
