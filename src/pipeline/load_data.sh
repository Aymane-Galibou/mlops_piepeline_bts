set -euo pipefail



python3 download_snowflake_chunks.py \
  --table bts_analytics.marts.mart_ml_flight_delay_features\
  --start-date 2022-01-01 \
  --end-date 2026-01-01 \
  --out-dir data/chunks_4y