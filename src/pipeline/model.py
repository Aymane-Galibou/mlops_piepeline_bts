import argparse
import gc
from pathlib import Path
from pipeline.static_data import CATEGORICAL_COLS,FEATURE_COLS,DATE_COL,TARGET_COL,model_name
from pipeline.chunking import collect_split,cast_chunk
from pipeline.build_categories import align_categories,build_category_map
from pipeline.metrics import find_best_threshold,get_metrics_set
import lightgbm as lgb
import mlflow
from mlflow import lightgbm,MlflowClient
import pandas as pd
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
    "--tracking-uri",
    type=str,
    default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    parser.add_argument("--chunks-dir", type=Path, required=True)
    parser.add_argument("--val-start", type=str, required=True)
    parser.add_argument("--test-start", type=str, required=True)
    parser.add_argument("--test-end", type=str, default=None)
    parser.add_argument("--experiment-name", type=str, default="flight_arrival_delay_arr_del15")
    parser.add_argument("--run-name", type=str, default="lgbm_chunked")
    parser.add_argument("--rounds-per-chunk", type=int, default=50)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    args = parser.parse_args()

    chunk_paths = sorted(args.chunks_dir.glob("*.parquet"))
    if not chunk_paths:
        raise FileNotFoundError(f"No parquet chunks found in {args.chunks_dir}")

    sample_cols = [c.lower() for c in pd.read_parquet(chunk_paths[0]).columns]
    
    # define the ML features 
    active_features = [c for c in FEATURE_COLS if c in sample_cols]
    active_cats = [c for c in CATEGORICAL_COLS if c in active_features]

    val_start = pd.to_datetime(args.val_start)
    test_start = pd.to_datetime(args.test_start)
    test_end = pd.to_datetime(args.test_end) if args.test_end else None

    categories_map = build_category_map(chunk_paths, active_cats)

    X_val, y_val = collect_split(
        chunk_paths, val_start, test_start, categories_map, active_features, active_cats
    )
    X_test, y_test = collect_split(
        chunk_paths, test_start, test_end, categories_map, active_features, active_cats
    )
    if X_val.empty:
        raise ValueError(
            f"Validation split is empty for [{val_start}, {test_start}). "
            f"Check --val-start / --test-start against available dates in {args.chunks_dir}."
        )
    if X_test.empty:
        raise ValueError(
            f"Test split is empty for [{test_start}, {test_end}). "
            f"Check --test-start / --test-end against available dates in {args.chunks_dir}."
    )
        
    val_set = lgb.Dataset(
        X_val,
        label=y_val,
        categorical_feature=active_cats,
        free_raw_data=False,
    )

    params = {
        "objective": "binary",
        "metric": ["binary_logloss", "auc"],
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 100,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "verbose": -1,
        "n_jobs": -1,
        "seed": 42,
        # "is_unbalance": True
        "scale_pos_weight" :1,
    }
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient(tracking_uri=args.tracking_uri)
    if client.get_experiment_by_name(args.experiment_name) is None:
        client.create_experiment(
            name=args.experiment_name,
            artifact_location="mlflow-artifacts:/",
        )
    mlflow.set_experiment(args.experiment_name)
    model = None
    total_train_rows = 0

    with mlflow.start_run(run_name=str(args.run_name).strip()):
        for path in chunk_paths:
            raw = pd.read_parquet(path)
            raw.columns = [c.lower() for c in raw.columns]
            df = cast_chunk(raw, active_features, active_cats)
            print(df.head())
            del raw

            train_sub = df[df[DATE_COL] < val_start].copy()
            del df
            gc.collect()

            if train_sub.empty:
                del train_sub
                continue

            train_sub = align_categories(train_sub, categories_map, active_cats)
            y_chunk = train_sub[TARGET_COL].astype("int8").to_numpy()
            X_chunk = train_sub[active_features]
            total_train_rows += len(train_sub)

            chunk_set = lgb.Dataset(
                X_chunk,
                label=y_chunk,
                categorical_feature=active_cats,
                reference=val_set,
                free_raw_data=True,
            )

            model = lgb.train(
                params,
                chunk_set,
                num_boost_round=args.rounds_per_chunk,
                valid_sets=[val_set],
                valid_names=["valid"],
                init_model=model,
                keep_training_booster=True,
                callbacks=[lgb.early_stopping(stopping_rounds=args.early_stopping_rounds, verbose=False)],
            )

            del train_sub, X_chunk, y_chunk, chunk_set
            gc.collect()

        if model is None:
            raise RuntimeError("No training rows found before val-start.")

        val_prob = model.predict(X_val, num_iteration=model.best_iteration or model.current_iteration())
        test_prob = model.predict(X_test, num_iteration=model.best_iteration or model.current_iteration())

        best_thresh, best_val_accu = find_best_threshold(y_val, val_prob)

        # nakhdo metrics mn function li kayna f metrics.py
        metrics = get_metrics_set(y_val,
            val_prob,
            y_test,
            test_prob,
            best_thresh,
            model.best_iteration,
            best_val_accu,
            total_train_rows,
            model.current_iteration
        )

        log_params = {k: v for k, v in params.items() if k != "metric"}
        log_params.update({
            "val_start": args.val_start,
            "test_start": args.test_start,
            "test_end": args.test_end or "OPEN_END",
            "rounds_per_chunk": args.rounds_per_chunk,
            "features_used": ",".join(active_features),
            "num_features": len(active_features),
        })

        mlflow.log_params(log_params)
        mlflow.log_metrics(metrics)


        logged_model = lightgbm.log_model(
            model,
            name=model_name,
            registered_model_name=model_name,
        )

        client = MlflowClient()
        client.set_registered_model_alias(
            name=model_name,
            alias="candidate",
            version=logged_model.registered_model_version,
        )

        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")

if __name__ == "__main__":
    main()