import pandas as pd
from pathlib import Path
import gc

def align_categories(df: pd.DataFrame, categories_map: dict[str, pd.Index], cat_cols: list[str]) -> pd.DataFrame:
    for col in cat_cols:
        if col in df.columns and col in categories_map:
            df[col] = pd.Categorical(df[col], categories=categories_map[col])
    return df




def build_category_map(chunk_paths: list[Path], cat_cols: list[str]) -> dict[str, pd.Index]:
    seen = {col: {"UNKNOWN"} for col in cat_cols}

    for path in chunk_paths:
        df = pd.read_parquet(path)
        df.columns = [c.lower() for c in df.columns]

        for col in cat_cols:
            if col in df.columns:
                seen[col].update(df[col].dropna().astype("string").tolist())

        del df
        gc.collect()

    return {col: pd.Index(sorted(vals)) for col, vals in seen.items()}