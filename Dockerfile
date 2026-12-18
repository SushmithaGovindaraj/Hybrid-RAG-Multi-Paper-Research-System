FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0

WORKDIR /app

# CPU-only PyTorch keeps the image far smaller than the default CUDA build
COPY requirements.txt .
RUN pip install --no-cache-dir torch --extra-index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY . .

# The embedding model (about 90 MB) is downloaded on first start.
EXPOSE 8000
CMD ["python", "main.py"]
