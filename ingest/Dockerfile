# Image for the ingest service
FROM python:3.11.18-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ingest.py .
USER nobody
CMD ["python", "-u", "ingest.py"]
