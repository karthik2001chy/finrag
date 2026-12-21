"""Tiny RAG over a sample financial statement. Standard library only."""
import json
import math
import os
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

MODEL = os.getenv("MODEL", "claude-haiku-5-5")


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def load_chunks(path):
    """One chunk per '## ' section, so figures stay with their heading."""
    text = Path(path).read_text(encoding="utf-8")
    return [c.strip() for c in re.split(r"(?m)^(?=## )", text) if c.startswith("## ")]


def retrieve(question, chunks, k=2):
    """Rank chunks by TF-IDF cosine similarity to the question."""
    docs = [Counter(tokens(c)) for c in chunks]
    df = Counter(t for d in docs for t in d)

    def vector(counts):
        return {t: n * (math.log((1 + len(docs)) / (1 + df[t])) + 1) for t, n in counts.items()}

    def cosine(a, b):
        dot = sum(w * b.get(t, 0) for t, w in a.items())
        norm = math.hypot(*a.values()) * math.hypot(*b.values())
        return dot / norm if norm else 0.0

    q = vector(Counter(tokens(question)))
    scored = sorted(((cosine(q, vector(d)), c) for d, c in zip(docs, chunks)), reverse=True)
    return [c for score, c in scored[:k] if score > 0]


def ask_llm(question, context, api_key):
    prompt = (
        "Answer using only the context. Name the section you used. "
        "If the answer is not there, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    body = {"model": MODEL, "max_tokens": 500, "messages": [{"role": "user", "content": prompt}]}
    request = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(body).encode(),
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        reply = json.load(response)
    return "".join(b.get("text", "") for b in reply["content"])


def main():
    question = " ".join(sys.argv[1:]) or "What is the current ratio?"
    hits = retrieve(question, load_chunks(Path(__file__).with_name("sample_financials.md")))
    if not hits:
        print("No relevant section found.")
        return
    context = "\n\n".join(hits)
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if api_key:
        print(ask_llm(question, context, api_key))
    else:
        print("No ANTHROPIC_API_KEY set, showing retrieved context only:\n")
        print(context)


if __name__ == "__main__":
    main()
