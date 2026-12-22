FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Lean runtime image: CPU ONNX Runtime + numpy/pillow/psutil/sklearn (zero PyTorch bloat)
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs

RUN pip install --no-cache-dir .

COPY artifacts/pcb_inspect_fp32.onnx \
     artifacts/pcb_inspect_int8_qop.onnx \
     artifacts/pcb_inspect_int8_qdq.onnx \
     artifacts/thresholds.json \
     ./artifacts/

ENTRYPOINT ["python", "-m", "pcb_inspect.benchmark"]
CMD ["--config", "configs/default.yaml", "--mode", "full", "--output", "/app/reports/benchmark_results_docker.json"]
