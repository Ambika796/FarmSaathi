FROM python:3.11-slim

WORKDIR /app

# Install system dependencies if required for sqlite3/curl
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONUNBUFFERED=1
ENV USE_MOCK_AI=true
ENV FARMSAATHI_DOCUMENT_RETRIEVAL=false

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
