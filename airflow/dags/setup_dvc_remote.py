from datetime import datetime
import os
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import dag

project_dir = os.getenv("MLOPS_PROJECT_DIR", "/opt/airflow/project")
pyproject_path = os.getenv("MLOPS_PYPROJECT_PATH", "/opt/airflow/project/pyproject.toml")
remote_name = os.getenv("DVC_REMOTE_NAME", "local_dev")
cloud_remote_path = os.getenv(
    "DVC_REMOTE_URL",
    "gdrive://1hRTN3xOuItwF-rIQt0KA-IW6VD_D8XUm/dvcstore",
)
sa_key_path = os.getenv(
    "GDRIVE_SA_KEY_PATH",
    "/opt/airflow/project/secrets/gdrive-sa.json",
)

verify_env_cmd = (
    "python3 -c \"import tomllib, lightgbm, sklearn, joblib, dvc, psycopg2; "
    f"data = tomllib.load(open('{pyproject_path}', 'rb')); "
    "assert 'training' in data['project']['optional-dependencies']; "
    "print('Environment & pyproject.toml verified')\""
)


@dag(
    dag_id="setup_dvc_remote_once",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["dvc", "setup"],
)
def setup_dvc_remote():

    install_environment = BashOperator(
        task_id="install_environment",
        bash_command=verify_env_cmd,
    )

    configure_remote = BashOperator(
        task_id="configure_gdrive_remote",
        bash_command=(
            f"mkdir -p '{project_dir}' && cd '{project_dir}' && "
            "if [ ! -f .dvc/config ]; then dvc init --no-scm; fi && "
            f"dvc remote add -d -f '{remote_name}' '{cloud_remote_path}' && "
            f"dvc remote modify '{remote_name}' gdrive_use_service_account true && "
            f"dvc remote modify --local '{remote_name}' gdrive_service_account_json_file_path '{sa_key_path}' && "
            "dvc remote list"
        ),
    )

    install_environment >> configure_remote


setup_dvc_remote()