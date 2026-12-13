FROM python:3.11-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .

COPY src/ ./src/

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir '.[training]'

EXPOSE 8000

CMD ["fastapi", "run", "src/serving/main.py", "--host", "0.0.0.0", "--port", "8000"]