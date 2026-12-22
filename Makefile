.PHONY: download train quantize docker-build docker-bench test lint

download:
	uv run python scripts/download_deeppcb.py

train:
	uv run python -m pcb_inspect.model

quantize:
	uv run python -m pcb_inspect.benchmark quantize

docker-build:
	docker build -t pcb-defect-onnx-benchmark:latest .

docker-bench: docker-build
	docker run --rm \
		-v "$(PWD)/data/raw/DeepPCB:/app/data/raw/DeepPCB:ro" \
		-v "$(PWD)/reports:/app/reports" \
		pcb-defect-onnx-benchmark:latest \
		benchmark --mode full --output /app/reports/context_int8_docker.json

test:
	uv run pytest -v

lint:
	uv run ruff check src tests scripts
