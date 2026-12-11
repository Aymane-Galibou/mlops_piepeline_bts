from datetime import datetime
from airflow.sdk import dag
from airflow.providers.standard.operators.bash import BashOperator

local_remote_path = "/opt/airflow/project/dvc_remote"

@dag(
    dag_id="setup_dvc_remote_once",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["dvc", "setup"],
)
def setup_dvc_remote():

    configure_remote = BashOperator(
        task_id="configure_local_remote",
        bash_command=(
            "cd /opt/airflow/project && "
            "python3 -m venv .venv && "
            "source .venv/bin/activate && "
            "pip install dvc && "
            f"mkdir -p {local_remote_path} && "
            f"dvc remote add -d -f local_dev {local_remote_path}"
        ),
    )

setup_dvc_remote()