FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 ai

WORKDIR /srv
COPY requirements.txt .
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' \
    && python -m pip install -r requirements.txt \
    && python -m pip check \
    && python -c "import cv2, onnxruntime, torch; assert torch.version.cuda is None" \
    && mkdir -p /models/huggingface /models/yunet \
    && ocr_models="$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("rapidocr").origin).parent / "models")')" \
    && mv "$ocr_models" /models/rapidocr \
    && ln -s /models/rapidocr "$ocr_models" \
    && chown -R ai:ai /models

COPY app/ app/
RUN ln -s /models/yunet /srv/app/masking/models

USER ai
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
