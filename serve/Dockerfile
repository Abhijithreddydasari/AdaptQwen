# Submission image for the AdaptFM Efficient-Qwen competition.
#
# Build context MUST be the repo root (so `model/` and `serve/` are visible):
#     docker build -f serve/Dockerfile -t adaptfm-qwen:latest .
#
# `model/` must contain the quantized checkpoint (see quantize/awq_quantize.py).
# Optionally pass --build-arg VLLM_VERSION=x.y.z if the base image lacks a vLLM new
# enough to load Qwen3.5 + the MTP head.
FROM adaptfm/adaptfm-base:latest

# Offline: the scoring environment has no internet; everything must be baked in.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    MODEL_PATH=/opt/ml/model \
    SERVED_MODEL_NAME=Qwen/Qwen3.5-4B \
    SERVE_PORT=8080 \
    VLLM_PORT=8000 \
    MAX_MODEL_LEN=16384 \
    GPU_MEMORY_UTILIZATION=0.90 \
    ENABLE_CHUNKED_PREFILL=1 \
    DEFAULT_ENABLE_THINKING=0

# Install vLLM only if requested (base image may already ship a compatible build).
ARG VLLM_VERSION=
RUN if [ -n "$VLLM_VERSION" ]; then pip install --no-cache-dir "vllm==${VLLM_VERSION}"; fi
RUN pip install --no-cache-dir "fastapi>=0.110" "uvicorn[standard]>=0.29" "httpx>=0.27"

# Bake the (quantized) weights and the server.
COPY model/ /opt/ml/model/
COPY serve/serve.py /opt/program/serve.py
COPY serve/qwen_no_think.jinja /opt/program/qwen_no_think.jinja

EXPOSE 8080
ENTRYPOINT ["python3", "/opt/program/serve.py"]
