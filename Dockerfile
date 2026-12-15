FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY ["BackEnd/server.py", "BackEnd/final risk analyzer system.py", "./BackEnd/"]

CMD ["python", "-B", "-u", "BackEnd/server.py", "--hosted"]
