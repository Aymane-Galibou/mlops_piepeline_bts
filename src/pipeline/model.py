import os
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import snowflake.connector
from dotenv import load_dotenv
from sklearn.metrics import (average_precision_score, f1_score,precision_score, recall_score, roc_auc_score)
from flight_features import build_features
from pipeline.static_data import get_query,TARGET,THRESHOLD,NON_FEATURES,NUM_COLS,CAT_COLS
from dotenv import load_dotenv,find_dotenv



QUERY = get_query('2025-01-01','2026-01-01')

dotenv_path = find_dotenv()
load_dotenv(dotenv_path)
repo_root = Path(dotenv_path).parent
private_key_path = repo_root / Path(os.getenv("PRIVATE_KEY_PATH"))



def load_data():

    conn = snowflake.connector.connect(
        user=os.getenv("SNOWFLAKE_USER"), 
        account=os.getenv("SNOWFLAKE_ACCOUNT"),
        private_key_file=str(private_key_path), 
        role=os.getenv("SNOWFLAKE_ROLE"),
        warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"),
        database="bts_analytics", schema="marts",
    )
    try:
        with conn.cursor() as cur:
            cur.execute(QUERY)
            df = cur.fetch_pandas_all()
    finally:
        conn.close()

    df.columns = df.columns.str.lower()
    df["full_date"] = pd.to_datetime(df["full_date"])
    
    # if "scheduled_dep_ts" in df.columns:
    #     df["crs_dep_timestamp"] = pd.to_datetime(df.pop("scheduled_dep_ts"))

    df[TARGET] = df[TARGET].astype("int8")
    for c in df.columns:
        if c not in CAT_COLS:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def split_by_date(df, train_frac=0.70, valid_frac=0.85):
    dates = np.sort(df["full_date"].unique())
    t_end, v_end = dates[int(len(dates) * train_frac)], dates[int(len(dates) * valid_frac)]
    return (df[df.full_date <= t_end].copy(),
            df[(df.full_date > t_end) & (df.full_date <= v_end)].copy(),
            df[df.full_date > v_end].copy())


def metrics(y, p, t):
    pred = (p >= t).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "base_rate": y.mean(), "lift": average_precision_score(y, p) / y.mean(),
            "threshold": t, "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0)}


def main():
    df = build_features(load_data())
    df = df.sort_values(["full_date", "flight_id"]).reset_index(drop=True)
    train, valid, test = split_by_date(df)

    for n, d in [("train", train), ("valid", valid), ("test", test)]:
        print(f"{n}: {len(d):,} rows, {d.full_date.min().date()} -> {d.full_date.max().date()}, "
              f"delay rate {d[TARGET].mean()}")

    cat_cols = [c for c in CAT_COLS if c in df.columns]
    cats = {c: sorted(train[c].astype(str).unique()) for c in cat_cols}  # categories from train only
    for part in (train, valid, test):
        for c in cat_cols:
            part[c] = pd.Categorical(part[c].astype(str), categories=cats[c])

    feats = [c for c in df.columns if c not in NON_FEATURES]
    dtrain = lgb.Dataset(train[feats], train[TARGET], categorical_feature=cat_cols)
    dvalid = lgb.Dataset(valid[feats], valid[TARGET], reference=dtrain)

    params = {
        "objective": "binary",
        "metric": ["average_precision", "auc", "binary_logloss"],
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 100,
        "cat_smooth": 20.0,
        "min_data_per_group": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    model = lgb.train(params, dtrain, num_boost_round=1500, valid_sets=[dvalid],
                      callbacks=[lgb.early_stopping(50, first_metric_only=True)])

    pt = model.predict(test[feats], num_iteration=model.best_iteration)
    res = metrics(test[TARGET], pt, THRESHOLD)
    print("\nTest")
    for k, v in res.items():
        print(f"{k}: {v}")

    gain = pd.Series(model.feature_importance("gain"), index=feats).sort_values(ascending=False)
    print("\nFeature gain")
    print((100 * gain / gain.sum()).round(1).head(15).to_string())

    out = Path.home() / "delay_prediction" / "models"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_cols": feats, "cat_cols": cat_cols,
                 "categories": cats, "threshold": THRESHOLD,
                 "best_iteration": model.best_iteration, "test_metrics": res,
                 "model_version": pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")},
                out / "flight_delay_lgbm.joblib", compress=3)
    print("model saved")

if __name__ == "__main__":
    main()