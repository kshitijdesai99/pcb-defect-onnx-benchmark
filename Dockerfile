FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir .

COPY artifacts/context_cnn.onnx \
     artifacts/context_cnn_int8_qop.onnx \
     artifacts/context_cnn_int8_qdq.onnx \
     artifacts/context_cutoff.json \
     ./artifacts/

ENTRYPOINT ["python", "-m", "pcb_inspect.benchmark"]
CMD ["benchmark", "--mode", "full", "--output", "/app/reports/context_int8_docker.json"]
