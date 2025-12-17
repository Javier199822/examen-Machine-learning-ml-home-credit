import os, json
import numpy as np
import pandas as pd
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data")
ART_DIR = os.path.join(ROOT, "artifacts")
os.makedirs(ART_DIR, exist_ok=True)

def read_table(name: str) -> pd.DataFrame:
    p = os.path.join(DATA_DIR, f"{name}.parquet")
    c = os.path.join(DATA_DIR, f"{name}.csv")
    if os.path.exists(p):
        return pd.read_parquet(p)
    if os.path.exists(c):
        return pd.read_csv(c)
    raise FileNotFoundError(f"No existe {name}.parquet/.csv en {DATA_DIR}")

def agg_numeric(df: pd.DataFrame, group_key: str, prefix: str) -> pd.DataFrame:
    # Agrega variables numéricas a nivel group_key: mean, max, min, sum, std, count
    if group_key not in df.columns:
        raise KeyError(f"Falta llave {group_key} para agregación {prefix}")

    num = df.select_dtypes(include=[np.number]).copy()
    num[group_key] = df[group_key].values

    agg = num.groupby(group_key).agg(["mean","max","min","sum","std","count"])
    agg.columns = [f"{prefix}__{col}__{stat}" for col, stat in agg.columns]
    return agg.reset_index()

def safe_div(a, b):
    return np.where(b == 0, np.nan, a / b)

def build():
    report = {"timestamp": datetime.now().isoformat(), "steps": []}

    app_train = read_table("application_train")
    app_test  = read_table("application_test")
    report["steps"].append({"table":"application_train","shape":[int(app_train.shape[0]), int(app_train.shape[1])]})
    report["steps"].append({"table":"application_test","shape":[int(app_test.shape[0]), int(app_test.shape[1])]})

    # Ratios base (application)
    for df in [app_train, app_test]:
        if all(c in df.columns for c in ["AMT_CREDIT","AMT_INCOME_TOTAL"]):
            df["RATIO_CREDIT_INCOME"] = safe_div(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
        if all(c in df.columns for c in ["AMT_ANNUITY","AMT_INCOME_TOTAL"]):
            df["RATIO_ANNUITY_INCOME"] = safe_div(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])
        if all(c in df.columns for c in ["AMT_ANNUITY","AMT_CREDIT"]):
            df["RATIO_ANNUITY_CREDIT"] = safe_div(df["AMT_ANNUITY"], df["AMT_CREDIT"])
        if "DAYS_BIRTH" in df.columns:
            df["AGE_YEARS"] = (-df["DAYS_BIRTH"]) / 365.25

    bureau = read_table("bureau")
    report["steps"].append({"table":"bureau","shape":[int(bureau.shape[0]), int(bureau.shape[1])]})
    bureau_agg = agg_numeric(bureau, "SK_ID_CURR", "bureau")

    bureau_balance = read_table("bureau_balance")
    report["steps"].append({"table":"bureau_balance","shape":[int(bureau_balance.shape[0]), int(bureau_balance.shape[1])]})
    bb_agg_bureau = agg_numeric(bureau_balance, "SK_ID_BUREAU", "bb")
    bb_join = bureau[["SK_ID_CURR","SK_ID_BUREAU"]].merge(bb_agg_bureau, on="SK_ID_BUREAU", how="left")
    bb_agg_curr = agg_numeric(bb_join.drop(columns=["SK_ID_BUREAU"]), "SK_ID_CURR", "bb_curr")

    prev = read_table("previous_application")
    report["steps"].append({"table":"previous_application","shape":[int(prev.shape[0]), int(prev.shape[1])]})
    prev_agg = agg_numeric(prev, "SK_ID_CURR", "prev")
    prev_keys = prev[["SK_ID_CURR","SK_ID_PREV"]].drop_duplicates()

    pos = read_table("POS_CASH_balance")
    report["steps"].append({"table":"POS_CASH_balance","shape":[int(pos.shape[0]), int(pos.shape[1])]})
    if "SK_ID_CURR" not in pos.columns and "SK_ID_PREV" in pos.columns:
        pos = prev_keys.merge(pos, on="SK_ID_PREV", how="right")
    pos_agg = agg_numeric(pos.drop(columns=[c for c in ["SK_ID_PREV"] if c in pos.columns]), "SK_ID_CURR", "pos")

    inst = read_table("installments_payments")
    report["steps"].append({"table":"installments_payments","shape":[int(inst.shape[0]), int(inst.shape[1])]})
    if "SK_ID_CURR" not in inst.columns and "SK_ID_PREV" in inst.columns:
        inst = prev_keys.merge(inst, on="SK_ID_PREV", how="right")
    if all(c in inst.columns for c in ["DAYS_ENTRY_PAYMENT","DAYS_INSTALMENT"]):
        inst["DAYS_LATE"] = (inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]).clip(lower=0)
    inst_agg = agg_numeric(inst.drop(columns=[c for c in ["SK_ID_PREV"] if c in inst.columns]), "SK_ID_CURR", "inst")

    ccb = read_table("credit_card_balance")
    report["steps"].append({"table":"credit_card_balance","shape":[int(ccb.shape[0]), int(ccb.shape[1])]})
    if "SK_ID_CURR" not in ccb.columns and "SK_ID_PREV" in ccb.columns:
        ccb = prev_keys.merge(ccb, on="SK_ID_PREV", how="right")
    ccb_agg = agg_numeric(ccb.drop(columns=[c for c in ["SK_ID_PREV"] if c in ccb.columns]), "SK_ID_CURR", "ccb")

    def merge_all(app_df: pd.DataFrame) -> pd.DataFrame:
        out = app_df.copy()
        before = out.shape[0]
        for feat in [bureau_agg, bb_agg_curr, prev_agg, pos_agg, inst_agg, ccb_agg]:
            out = out.merge(feat, on="SK_ID_CURR", how="left")
        after = out.shape[0]
        if before != after:
            raise RuntimeError(f"Filas cambiaron en merge {before} -> {after}")
        return out

    train_full = merge_all(app_train)
    test_full  = merge_all(app_test)

    report["train_shape_final"] = [int(train_full.shape[0]), int(train_full.shape[1])]
    report["test_shape_final"] = [int(test_full.shape[0]), int(test_full.shape[1])]
    report["train_na_top20"] = {k: float(v) for k,v in train_full.isna().mean().sort_values(ascending=False).head(20).to_dict().items()}

    train_full.to_parquet(os.path.join(ART_DIR, "train_features.parquet"), index=False)
    test_full.to_parquet(os.path.join(ART_DIR, "test_features.parquet"), index=False)
    with open(os.path.join(ART_DIR, "feature_build_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("OK -> artifacts/train_features.parquet", train_full.shape)
    print("OK -> artifacts/test_features.parquet", test_full.shape)
    print("OK -> artifacts/feature_build_report.json")

if __name__ == "__main__":
    build()
