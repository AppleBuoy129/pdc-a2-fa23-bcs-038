# Food-101 classifier (FA23-BCS-038). Build context = repo root + model.pt + metrics.json
# (Jenkins copies the two files from the Kaggle output into the workspace root before `docker build`).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MODEL_DIR=/srv
WORKDIR /srv

# CPU-only PyTorch keeps the image small and the app needs no GPU
RUN pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt .
RUN pip install -r requirements.txt

COPY app/main.py .
COPY model.pt metrics.json ./

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/accuracy')" || exit 1
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
