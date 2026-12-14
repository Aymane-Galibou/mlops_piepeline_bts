from datetime import datetime, timedelta
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import dag

DVC_BIN = "/opt/airflow/project/.venv/bin/dvc"
python_bin = "/opt/airflow/project/.venv/bin/python"


default_args = {
    "owner": "limam04",
    "retries": 3,
    "retry_delay": timedelta(seconds=30),
    "retry_exponential_backoff": True,
    "max_retry_delay": timedelta(minutes=5),
}


@dag(
    dag_id="load_commit_retrain_V4",
    schedule="@monthly",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["dvc", "mlflow"],
)
def pipeline():


    # this task to pull existing data from the dvc remote (which is gdrive in our case)
    pull_from_dvc = BashOperator(
        task_id="pull_existing_data",
        bash_command=(
            "cd /opt/airflow/project && "
            "if [ -f src/pipeline/data/chunks_4y.dvc ]; then "
            f"  {DVC_BIN} pull src/pipeline/data/chunks_4y.dvc; "
            "else "
            "  mkdir -p src/pipeline/data/chunks_4y; "
            "fi"
        ),
    )

    # this task to pull the entire latest month available on snowflake data warehouse
    pull_latest_data = BashOperator(
        task_id="pull_latest_month",
        bash_command=(
            "cd /opt/airflow/project && "
            "PYTHONPATH=/opt/airflow/project/src "
            "python3 src/pipeline/download_snowflake_chunks.py "
            "--table bts_analytics.marts.mart_ml_flight_delay_features "
            "--start-date {{ (logical_date.replace(day=1) - macros.dateutil.relativedelta.relativedelta(months=1)).strftime('%Y-%m-01') }} "
            "--end-date {{ logical_date.replace(day=1).strftime('%Y-%m-%d') }} "
            "--out-dir src/pipeline/data/chunks_4y"
        ),
    )

    dvc_add_and_push = BashOperator(
        task_id="track_and_push_data",
        retries=3,
        retry_delay=timedelta(seconds=30),
        bash_command=(
            "cd /opt/airflow/project && "
            "dvc add src/pipeline/data/chunks_4y && "
            "for attempt in 1 2 3 4; do "
            "  dvc push && break || "
            "  { echo \"dvc push attempt $attempt failed, retrying...\"; sleep 5; }; "
            "done"
        ),
    )

    commit_changes = BashOperator(
        task_id="commit_change",
        bash_command=(
            "cd /opt/airflow/project && "
            "git config --global --add safe.directory /opt/airflow/project && "
            "git config user.name 'Airflow Bot' && "
            "git config user.email 'airflow@local' && "
            "git add src/pipeline/data/chunks_4y.dvc && "
            "git diff --cached --quiet || "
            "git commit -m 'update dataset chunks through {{ data_interval_end.strftime(\"%Y-%m-01\") }}'"
        ),
    )

    """    
    retrain_model = BashOperator(
        task_id="retrain_model",  
        bash_command=(
            "cd /opt/airflow/project/src/pipeline && "
            "PYTHONPATH=/opt/airflow/project/src "
            "python3 model.py "
            "--chunks-dir data/chunks_4y "
            "--val-start {{ (logical_date.replace(day=1) - macros.dateutil.relativedelta.relativedelta(months=2)).strftime('%Y-%m-01') }} "
            "--test-start {{ (logical_date.replace(day=1) - macros.dateutil.relativedelta.relativedelta(months=1)).strftime('%Y-%m-01') }} "
            "--test-end {{ logical_date.replace(day=1).strftime('%Y-%m-%d') }} "
            "--experiment-name flight_arrival_delay_arr_del15 "
            "--run-name lgbm_4y_{{ (logical_date.replace(day=1) - macros.dateutil.relativedelta.relativedelta(months=1)).strftime('%Y_%m') }} "
            "--rounds-per-chunk 50 "
            "--early-stopping-rounds 50"
        ),
    )"""

    retrain_model_test = BashOperator(
    task_id="retrain_model_test",
    bash_command=(
        "cd /opt/airflow/project/src/pipeline && "
        "PYTHONPATH=/opt/airflow/project/src python3 model.py "
        "--tracking-uri http://mlflow:5000 "
        "--chunks-dir data/chunks_4y "
        "--val-start 2025-04-01 "
        "--test-start 2025-05-01 "
        "--test-end 2025-07-01 "
        "--experiment-name flight_arrival_delay_arr_del15_test_v3 "
        "--run-name lgbm_test_run "
        "--rounds-per-chunk 10 "
        "--early-stopping-rounds 10"
    ),
)
    cleanup_local_data = BashOperator(
        task_id="cleanup_local_data",
        bash_command=(
            "cd /opt/airflow/project && "
            "rm -rf src/pipeline/data/chunks_4y .dvc/cache"
        ),
    )


    pull_from_dvc >> pull_latest_data >> dvc_add_and_push >> commit_changes >> retrain_model_test >> cleanup_local_data

pipeline()