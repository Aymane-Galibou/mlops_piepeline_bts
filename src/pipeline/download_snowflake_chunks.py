import argparse
import os
from pathlib import Path
from dotenv import find_dotenv,load_dotenv
import pandas as pd
import pyarrow.parquet as pq
import snowflake.connector
from pipeline.static_data import SELECT_COLUMNS


def get_connection(private_key_path) -> snowflake.connector.SnowflakeConnection:
    return snowflake.connector.connect(
        user=os.getenv("SNOWFLAKE_USER"), 
        account=os.getenv("SNOWFLAKE_ACCOUNT"),
        private_key_file=str(private_key_path), 
        role=os.getenv("SNOWFLAKE_ROLE"),
        warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"),
        database="bts_analytics", schema="marts",
    )


def download_month(
    cursor: snowflake.connector.cursor.SnowflakeCursor,
    table_fqn: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    out_file: Path,
) -> int:
    cols_sql = ",\n".join(SELECT_COLUMNS)
    query = f"""
        SELECT
            {cols_sql}
        FROM {table_fqn}
        WHERE full_date >= '{start_ts.strftime("%Y-%m-%d")}'
          AND full_date < '{end_ts.strftime("%Y-%m-%d")}'
    """
    cursor.execute(query)

    tmp_file = out_file.with_suffix(".parquet.tmp")
    writer = None
    row_count = 0

    try:
        for batch in cursor.fetch_arrow_batches():
            if batch.num_rows == 0:
                continue
            if writer is None:
                writer = pq.ParquetWriter(tmp_file, batch.schema, compression="snappy")
            writer.write_table(batch)
            row_count += batch.num_rows
    except Exception:
        if writer is not None:
            writer.close()
        tmp_file.unlink(missing_ok=True)
        raise
    else:
        if writer is not None:
            writer.close()
        if row_count > 0:
            tmp_file.replace(out_file)
        else:
            tmp_file.unlink(missing_ok=True)

    return row_count


def main(private_key_path):
    parser = argparse.ArgumentParser(description="Download Snowflake mart into monthly Parquet chunks.")
    parser.add_argument("--table", type=str, required=True, help="Fully qualified table name, e.g. DB.MART.MART_ML_FLIGHT_DELAY_FEATURES")
    parser.add_argument("--start-date", type=str, required=True, help="Start month date (YYYY-MM-DD, e.g. 2023-01-01)")
    parser.add_argument("--end-date", type=str, required=True, help="End date exclusive (YYYY-MM-DD, e.g. 2026-01-01)")
    parser.add_argument("--out-dir", type=Path, default=Path("data/chunks"))
    parser.add_argument("--overwrite", action="store_true", help="Re-download even if chunk file already exists")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    start_anchor = pd.to_datetime(args.start_date).to_period("M").to_timestamp()
    end_bound = pd.to_datetime(args.end_date)
    months = pd.date_range(start=start_anchor, end=end_bound - pd.Timedelta(days=1), freq="MS")

    conn = get_connection(private_key_path)
    try:
        cur = conn.cursor()
        try:
            for month_start in months:
                month_end = min(month_start + pd.offsets.MonthBegin(1), end_bound)
                out_file = args.out_dir / f"{month_start.strftime('%Y_%m')}.parquet"

                if out_file.exists() and not args.overwrite:
                    print(f"Skipping {out_file.name} (already exists)")
                    continue

                rows = download_month(cur, args.table, month_start, month_end, out_file)
                print(f"Saved {out_file.name}: {rows:,} rows")
        finally:
            cur.close()
    finally:
        conn.close()


if __name__ == "__main__":
    dotenv_path = find_dotenv()
    # load_dotenv(dotenv_path)
    # private_key_path = repo_root / Path(os.getenv("PRIVATE_KEY_PATH"))
    load_dotenv(Path.home() / "bts_dwh_with_dbt" / ".env")
    private_key_path = Path.home() / "bts_dwh_with_dbt" / os.getenv("PRIVATE_KEY_PATH")
    main(private_key_path)