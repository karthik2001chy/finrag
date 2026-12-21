FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py index.html sample_financials.md ./
USER nobody
ENV PORT=8000
EXPOSE 8000
# One worker so the in-memory rate limits are shared; threads handle concurrency.
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 8 --timeout 120 --access-logfile - app:app"]
