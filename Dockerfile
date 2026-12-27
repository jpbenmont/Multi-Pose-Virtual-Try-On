FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    POSEFIT_HOST=0.0.0.0 \
    POSEFIT_PORT=8001

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 libgl1 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY pyproject.toml ./
RUN uv pip install --system --no-cache fastapi "uvicorn[standard]" python-multipart pydantic pydantic-settings pillow "numpy>=1.26.4,<2.3" opencv-python-headless safetensors huggingface-hub einops tqdm matplotlib fashn-human-parser onnxruntime websockets torch torchvision

COPY app ./app
COPY scripts ./scripts
COPY LICENSE README.md ./

EXPOSE 8001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
