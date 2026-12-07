set -euo pipefail


python3 model.py \
  --chunks-dir "data/chunks_4y" \
  --val-start 2025-06-01 \
  --test-start 2025-07-01 \
  --test-end 2026-01-01 \
  --experiment-name flight_arrival_delay_arr_del15 \
  --run-name lgbm_4y_chunked \
  --rounds-per-chunk 50 \
  --early-stopping-rounds 50