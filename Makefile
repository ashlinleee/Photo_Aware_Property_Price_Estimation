.PHONY: install train run test docker
install: ; pip install -r requirements-dev.txt
train: ; python -m app.train
run: ; uvicorn app.api:app --reload --port 8000
test: ; pytest -q
docker: ; docker compose up --build
mlflow-ui: ; mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
mlflow-server: ; mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --serve-artifacts --port 5000