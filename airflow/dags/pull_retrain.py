from datetime import datetime, timedelta

from airflow.sdk import dag
from airflow.providers.standard.operators.bash import BashOperator

default_args = {
    "owner": "limam04",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

@dag(
    dag_id="load_commit_retrain",
    schedule="@Monthly",
    start_date_time=datetime(2026,1,1),
    catchup=True,
    default_args=default_args,
    tags=["dvc", "mlflow"]
)
def pipeline():
    pull_latest_data = BashOperator(
        task_id="pull_latest_month",
        bash_command=(
            "cd /opt/airflow/project && "
            "PYTHONPATH=/opt/airflow/project/src "
            "python3 src/pipeline/download_snowflake_chunks.py "
            "--table bts_analytics.marts.mart_ml_flight_delay_features "
            "--start-date {{ data_interval_start.strftime('%Y-%m-01') }} " # data_interval_start is the start date of the run (airflow builtin) 
            "--end-date {{ data_interval_end.strftime('%Y-%m-01') }} "     #data_interval_end date to the next run and since we run monthly 
                                                                           # the period in between will basically be a month, so each time we pull the lastest month
            "--out-dir src/pipeline/data/chunks_4y"
        ),
    )

    dvc_add_and_push = BashOperator(
        task_id="track_data_change",
        bash_command=(
            "cd /opt/airflow/project && " \
            "dvc add src/pipeline/data/chunks_4y && " \
            "dvc push"
        )
    )

    commit_changes = BashOperator(
        task_id="commit_change",
        bash_command=(
            "cd /opt/airflow/project && "
            "git config user.name 'Airflow Bot' && "
            "git config user.email 'airflow@local' && "
            "git add src/pipeline/data/chunks_4y.dvc && "
            "git diff --cached --quiet || "
            "git commit -m 'update dataset chunks through {{ data_interval_end.strftime(\"%Y-%m-01\") }}'"
        ),
    )

    retrain_model = BashOperator(
        task_id="retrain_model",
        bash_command=(
            "cd /opt/airflow/project/src/pipeline && " \
            "python3 model.py " \
            "--chunks-dir data/chunks_4y "
            "--val-start {{ (data_interval_end - macros.dateutil.relativedelta.relativedelta(months=2)).strftime('%Y-%m-01') }} " # i've used jinja macros here instead of timedelta to handle 28, 30, 31-day months not just by substracting 30 dyas
            "--test-start {{ (data_interval_end - macros.dateutil.relativedelta.relativedelta(months=1)).strftime('%Y-%m-01') }} "
            "--test-end {{ data_interval_end.strftime('%Y-%m-01') }} "
            "--experiment-name flight_arrival_delay_arr_del15 "
            "--run-name lgbm_4y_{{ data_interval_end.strftime('%Y_%m') }} "
            "--rounds-per-chunk 50 "
            "--early-stopping-rounds 50"
        )
    )

    pull_latest_data >> dvc_add_and_push >> commit_changes >> retrain_model

pipeline()

