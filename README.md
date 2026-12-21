# FinRAG: ask questions about a financial statement

A small Retrieval-Augmented Generation (RAG) app for lending-style questions.

```
question -> BM25 retrieval + ratios computed in code -> optional Claude answer -> numbers checked
```

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/karthik2001chy/finrag)

## Run locally

Python 3.9+. Without a key, nothing needs installing.

```bash
python rag.py "What is the debt to equity ratio?"
python rag.py --file my_statement.md "What is the DSCR?"
python app.py          # web UI on http://127.0.0.1:8000
```

For LLM answers (Python 3.10+):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key
```

## Statement format

Put each figure on its own line or sentence as `Label number` (`Label: number` and two-column
Markdown tables also work), under optional `## ` headings. Labels used for ratios: current assets,
current liabilities, total debt, net worth, revenue, cost of goods sold, operating expenses,
interest expense, net profit, loan repayment, operating cash flow, capital expenditure.
A label that appears with two different values (for example two years) is not guessed.

## API

`POST /api/ask` with `{"question": "...", "document": "optional"}` returns `answer`, `ratios`,
`sections` and `warnings`. `GET /health` is the health check.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | unset | enables LLM answers |
| `MODEL` | `claude-haiku-5-5` | Claude model |
| `RATE_LIMIT_PER_MINUTE` | 20 | API requests per client |
| `LLM_DAILY_LIMIT` | 200 | LLM calls per rolling day; after that, local answers |
| `HOST`, `PORT` | `127.0.0.1`, 8000 | local server |

## Deploy

Use the button above, or `docker build -t finrag . && docker run -p 8000:8000 finrag`.
Render's free plan sleeps when idle, so the first request can take about a minute.

## Test

```bash
python -m unittest discover -s tests -t .
```

## Limits

- Keyword retrieval (BM25), not embeddings. Text input only, no PDF.
- DSCR omits depreciation; lenders define it differently.
- The number check flags figures absent from the statement. It does not prove an answer is correct.
- No login. Anyone with the URL can use it, so do not put confidential or personal data into it.
- Rate limits are in memory and reset on restart.
- The sample data is fictional.
