FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
ENV PYTHONPATH=/app/src
EXPOSE 8001
CMD ["python", "-m", "rag_eval", "serve", "--host", "0.0.0.0", "--port", "8001"]
