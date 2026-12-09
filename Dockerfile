FROM python:3.11-slim

ARG WITH_MINILM=true
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/opt/hf APP_ROOT=/app
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-minilm.txt ./
RUN pip install -r requirements.txt
# MiniLM-L6-v2 embeddings (CPU torch). If the model cannot be downloaded at build time the pipeline falls back to TF-IDF+SVD.
RUN if [ "$WITH_MINILM" = "true" ]; then \
      pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements-minilm.txt && \
      (python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')" || echo "MiniLM download failed - fallback embeddings will be used"); \
    fi

COPY . .
# Train everything at build time so containers start instantly: EDA -> ANN + FAISS index -> agent tests
RUN python scripts/01_data_prep_eda.py && python scripts/02_train_models.py && python scripts/03_test_agents.py

EXPOSE 8000 8501 8502 8503 8504
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
