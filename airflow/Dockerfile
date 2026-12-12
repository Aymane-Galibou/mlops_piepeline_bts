FROM apache/airflow:3.0.0

USER root
RUN mkdir -p /opt/airflow/project && chown -R airflow:root /opt/airflow/project \
    && apt-get update \
    && apt-get install -y --no-install-recommends git libgomp1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

USER airflow
COPY --chown=airflow:root pyproject.toml /tmp/pyproject.toml

RUN pip install --no-cache-dir --no-input "psycopg[binary]" "dvc[gdrive]" "mlflow" "numpy>=2.0.0,<3" \
    && python3 -c "import tomllib, subprocess; \
    data = tomllib.load(open('/tmp/pyproject.toml', 'rb')); \
    pkgs = data['project']['optional-dependencies']['training']; \
    subprocess.check_call(['pip', 'install', '--no-cache-dir', '--no-input', *pkgs])" \
    && pip install --no-cache-dir --no-input --force-reinstall "numpy>=2.0.0,<3" \
    && pip install --no-cache-dir --no-input --force-reinstall --no-deps "cryptography==51.0.1" \
    && pip install --no-cache-dir --no-input --upgrade "pyOpenSSL>=24.0.0,<24.3.0" \
    && python3 -c "import numpy, pyarrow.parquet, OpenSSL.crypto; assert hasattr(OpenSSL.crypto, 'sign'); print('NumPy:', numpy.__version__, 'OpenSSL:', OpenSSL.__version__)" \
    && rm -f /tmp/pyproject.toml