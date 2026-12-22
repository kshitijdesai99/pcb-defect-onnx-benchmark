.PHONY: download train export benchmark visualize docker-build docker-bench test lint

download:
	uv run python scripts/download_deeppcb.py

train:
	uv run python -m pcb_inspect.train --config configs/default.yaml

export:
	uv run python -m pcb_inspect.export_onnx --config configs/default.yaml

benchmark:
	uv run python -m pcb_inspect.benchmark --config configs/default.yaml --mode full

visualize:
	uv run python -m pcb_inspect.visualize --config configs/default.yaml --results reports/benchmark_results_docker.json

docker-build:
	docker build -t pcb-defect-onnx-benchmark:latest .

docker-bench: docker-build
	docker run --rm \
		-v "$(PWD)/data/raw/DeepPCB:/app/data/raw/DeepPCB:ro" \
		-v "$(PWD)/reports:/app/reports" \
		pcb-defect-onnx-benchmark:latest \
		--config configs/default.yaml \
		--mode full \
		--output /app/reports/benchmark_results_docker.json

test:
	uv run pytest -v

lint:
	uv run ruff check src tests scripts
