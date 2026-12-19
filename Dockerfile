FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY configs/ configs/
COPY src/ src/
COPY .streamlit/ .streamlit/
COPY artifacts/ artifacts/
COPY data/ data/

EXPOSE 8000 8501

CMD ["uvicorn" , "src.api.app:app" , "--host" , "0.0.0.0" , "--port" , "8000"]

