FROM python:3.11-slim

WORKDIR /app

# Install system library required by CatBoost/OpenMP on slim Linux images
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (caches layer for fast rebuilds)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and exported models
COPY app.py .
COPY models/ ./models/

EXPOSE 8000

# Bind to 0.0.0.0 so the host Windows browser can reach the container
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
