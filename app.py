"""Web UI and JSON API (WSGI). Run locally: python app.py. Production: gunicorn app:app."""
import json
import logging
import os
import threading
import time
from collections import deque
from pathlib import Path
from wsgiref.simple_server import make_server

import rag

MAX_BODY = 100_000  # bytes
MAX_QUESTION = 500  # characters
PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))
LLM_PER_DAY = int(os.getenv("LLM_DAILY_LIMIT", "200"))  # caps spend on a public URL
PAGE = Path(__file__).with_name("index.html").read_bytes()
SECURITY_HEADERS = [
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("Cache-Control", "no-store"),
    ("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
     "script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"),
]
log = logging.getLogger("finrag")
_lock = threading.Lock()
_hits, _llm_calls = {}, deque()


def _take(queue, limit, window, now):
    while queue and now - queue[0] > window:
        queue.popleft()
    if len(queue) >= limit:
        return False
    queue.append(now)
    return True


def allow_request(client):
    with _lock:
        if len(_hits) > 10_000:
            _hits.clear()
        return _take(_hits.setdefault(client, deque()), PER_MINUTE, 60, time.monotonic())


def allow_llm():
    with _lock:
        return _take(_llm_calls, LLM_PER_DAY, 86_400, time.monotonic())


def client_ip(environ):
    # Behind a host's proxy the last X-Forwarded-For entry is the one the proxy added.
    forwarded = environ.get("HTTP_X_FORWARDED_FOR", "")
    return forwarded.split(",")[-1].strip() or environ.get("REMOTE_ADDR", "?")


def handle(environ):
    method, path = environ["REQUEST_METHOD"], environ.get("PATH_INFO", "/")
    method = "GET" if method == "HEAD" else method
    if method == "GET" and path == "/":
        return 200, PAGE
    if method == "GET" and path == "/health":
        return 200, {"status": "ok"}
    if path != "/api/ask":
        return 404, {"error": "not found"}
    if method != "POST":
        return 405, {"error": "use POST"}
    # Requiring JSON stops other websites from posting here with a plain form.
    if environ.get("CONTENT_TYPE", "").split(";")[0].strip() != "application/json":
        return 415, {"error": "Content-Type must be application/json"}
    if not allow_request(client_ip(environ)):
        return 429, {"error": "too many requests, try again in a minute"}
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
    except ValueError:
        return 400, {"error": "bad Content-Length"}
    if not 0 < length <= MAX_BODY:
        return 413 if length > MAX_BODY else 400, {"error": f"body must be 1 to {MAX_BODY} bytes"}
    try:
        data = json.loads(environ["wsgi.input"].read(length))
        question = data["question"].strip()
        document = data.get("document") or None
        if document is not None and not isinstance(document, str):
            raise TypeError
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return 400, {"error": 'send {"question": "...", "document": "optional text"}'}
    if not 0 < len(question) <= MAX_QUESTION:
        return 400, {"error": f"question must be 1 to {MAX_QUESTION} characters"}
    use_llm = bool(os.getenv("ANTHROPIC_API_KEY")) and allow_llm()
    return 200, rag.answer(question, document, use_llm=use_llm)


def app(environ, start_response):
    try:
        status, body = handle(environ)
    except Exception:
        log.exception("request failed")
        status, body = 500, {"error": "internal error"}
    html = isinstance(body, bytes)
    payload = body if html else json.dumps(body).encode()
    reasons = {200: "OK", 400: "Bad Request", 404: "Not Found", 405: "Method Not Allowed",
               413: "Payload Too Large", 415: "Unsupported Media Type",
               429: "Too Many Requests", 500: "Internal Server Error"}
    start_response(f"{status} {reasons[status]}", [
        ("Content-Type", "text/html; charset=utf-8" if html else "application/json"),
        ("Content-Length", str(len(payload))), *SECURITY_HEADERS])
    return [] if environ["REQUEST_METHOD"] == "HEAD" else [payload]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    host, port = os.getenv("HOST", "127.0.0.1"), int(os.getenv("PORT", "8000"))
    print(f"FinRAG on http://{host}:{port}")
    with make_server(host, port, app) as server:
        server.serve_forever()
