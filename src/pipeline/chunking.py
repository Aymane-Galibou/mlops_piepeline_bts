import gc
import pandas as pd
import numpy as np
from pathlib import Path
from pipeline.static_data import DATE_COL,TARGET_COL
from pipeline.build_categories import align_categories

def cast_chunk(df: pd.DataFrame, feature_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    df.columns = [c.lower() for c in df.columns]
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.dropna(subset=[TARGET_COL, DATE_COL]).copy()

    for col in cat_cols:
        if col in feature_cols and col in df.columns:
            df[col] = df[col].astype("string").fillna("UNKNOWN").astype("category")

    for col in feature_cols:
        if col in cat_cols or col not in df.columns:
            continue
        if col in {"is_weekend", "is_holiday"}:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int8")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    return df




def collect_split(
    chunk_paths: list[Path],
    start_ts: pd.Timestamp | None,
    end_ts: pd.Timestamp | None,
    categories_map: dict[str, pd.Index],
    active_features: list[str],
    active_cats: list[str],
) -> tuple[pd.DataFrame, np.ndarray]:
    parts: list[pd.DataFrame] = []
    targets: list[np.ndarray] = []

    for path in chunk_paths:
        raw = pd.read_parquet(path)
        df = cast_chunk(raw, active_features, active_cats)
        del raw

        mask = pd.Series(True, index=df.index)
        if start_ts is not None:
            mask &= df[DATE_COL] >= start_ts
        if end_ts is not None:
            mask &= df[DATE_COL] < end_ts

        sub = df.loc[mask].copy()
        del df
        if sub.empty:
            del sub
            continue

        sub = align_categories(sub, categories_map, active_cats)
        targets.append(sub[TARGET_COL].astype("int8").to_numpy())
        parts.append(sub[active_features])
        del sub
        gc.collect()

    if not parts:
        return pd.DataFrame(columns=active_features), np.array([], dtype=np.int8)

    X = pd.concat(parts, ignore_index=True)
    y = np.concatenate(targets)
    X = align_categories(X, categories_map, active_cats)
    del parts, targets
    gc.collect()
    return X, y