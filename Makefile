IMAGE_NAME ?= serving_model
DOCKERFILE ?= src/serving/Dockerfile
PORT ?= 8000

.PHONY: build run stop run_mlflow dev_build

run_mlflow:
	cd mlflow && docker compose up -d

stop_mlflow:
	cd mlflow && docker compose stop

dev_build:
	docker build -t $(IMAGE_NAME) -f $(DOCKERFILE) .

run:
	docker run --rm -p $(PORT):8000 --name $(IMAGE_NAME) $(IMAGE_NAME)

stop:
	docker rm -f $(IMAGE_NAME) 2>/dev/null || true



# all the previous command are for developement for production you only need one 

build:
	docker compose up --build -d