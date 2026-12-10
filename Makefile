.PHONY: install train run test docker
install: ; pip install -r requirements-dev.txt
train: ; python -m app.train
run: ; uvicorn app.api:app --reload --port 8000
test: ; pytest -q
docker: ; docker compose up --build
