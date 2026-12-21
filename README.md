# FinRAG: ask questions about a financial statement

A very small Retrieval-Augmented Generation (RAG) demo for lending-style questions.

```
question -> TF-IDF retrieval -> top 2 sections -> LLM -> answer naming its section
```

## Run

Python 3.9+, no packages to install.

```bash
python rag.py "What is the current ratio?"
```

Without a key it prints the retrieved sections. For an LLM answer:

```bash
export ANTHROPIC_API_KEY=your_key
python rag.py "What is the debt to equity ratio?"
```

## Limits
- Keyword retrieval (TF-IDF), not embeddings.
- Fictional sample data only.
- LLM arithmetic is not verified. Check ratios before relying on them.

## Next steps
Embeddings, PDF input, ratio calculation in code, evaluation questions.
