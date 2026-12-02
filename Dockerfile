FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
COPY wheels ./wheels
RUN pip install --no-index --find-links=./wheels -r requirements.txt && rm -rf ./wheels

COPY mcp_rag_server.py .
COPY vector_db ./vector_db

EXPOSE 8050

CMD ["python", "mcp_rag_server.py"]
