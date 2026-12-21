"""Read figures from a statement and compute lending ratios in code, not in the LLM."""
import re

_NUMBER = r"\(?-?\d[\d,]*(?:\.\d+)?\)?"
# "Revenue 1200", "Revenue: 1,200" or "| Revenue | 1200 |"; the whole phrase must be label + one number.
_FIGURE = re.compile(rf"^[\s|*-]*([A-Za-z][A-Za-z &'-]*?)\s*[:|]?\s+({_NUMBER})[\s|]*$")

# key -> (title, unit, formula text, needed labels, function)
RATIOS = {
    "current_ratio": ("Current ratio", "x", "current assets / current liabilities",
                      ("current assets", "current liabilities"), lambda a, b: a / b),
    "debt_to_equity": ("Debt to equity", "x", "total debt / net worth",
                       ("total debt", "net worth"), lambda d, n: d / n),
    "gross_margin": ("Gross margin", "%", "(revenue - cost of goods sold) / revenue",
                     ("revenue", "cost of goods sold"), lambda r, c: (r - c) / r * 100),
    "net_margin": ("Net profit margin", "%", "net profit / revenue",
                   ("net profit", "revenue"), lambda p, r: p / r * 100),
    "interest_coverage": ("Interest coverage", "x",
                          "(revenue - cost of goods sold - operating expenses) / interest expense",
                          ("revenue", "cost of goods sold", "operating expenses", "interest expense"),
                          lambda r, c, o, i: (r - c - o) / i),
    "dscr": ("Debt service coverage (DSCR)", "x",
             "(net profit + interest) / (interest + loan repayment); depreciation is not added back",
             ("net profit", "interest expense", "loan repayment"), lambda p, i, l: (p + i) / (i + l)),
    "roe": ("Return on equity", "%", "net profit / net worth",
            ("net profit", "net worth"), lambda p, n: p / n * 100),
    "free_cash_flow": ("Free cash flow", "", "operating cash flow - capital expenditure",
                       ("operating cash flow", "capital expenditure"), lambda o, c: o - c),
}

# Phrases in a question that ask for a ratio.
_ASKS = {
    "current_ratio": r"current ratio|liquidity",
    "debt_to_equity": r"debt[ -]?(to|/)[ -]?equity|gearing|leverage|\bd/e\b",
    "gross_margin": r"gross (profit )?margin",
    "net_margin": r"net (profit )?margin|profitability",
    "interest_coverage": r"interest cover|\bicr\b",
    "dscr": r"\bdscr\b|debt service|repayment capacity",
    "roe": r"return on (equity|net ?worth)|\broe\b",
    "free_cash_flow": r"free cash|\bfcf\b",
}


def _to_float(text):
    negative = text.startswith(("(", "-"))
    value = float(text.strip("()-").replace(",", ""))
    return -value if negative else value


def extract_figures(document):
    """Return {label: value}. A label seen with two different values is dropped as ambiguous."""
    figures, ambiguous = {}, set()
    for phrase in re.split(r"\n|(?<=\.)\s+|;\s*", document):
        match = _FIGURE.match(phrase.strip().rstrip("."))
        if not match:
            continue
        label = " ".join(match.group(1).lower().split())
        value = _to_float(match.group(2))
        if figures.setdefault(label, value) != value:
            ambiguous.add(label)
    return {k: v for k, v in figures.items() if k not in ambiguous}


def compute_ratios(question, figures):
    """Compute only the ratios the question asks about."""
    results = []
    for key, pattern in _ASKS.items():
        if not re.search(pattern, question.lower()):
            continue
        title, unit, formula, needs, function = RATIOS[key]
        missing = [n for n in needs if n not in figures]
        result = {"name": title, "formula": formula, "unit": unit, "value": None,
                  "inputs": {n: figures[n] for n in needs if n in figures}, "missing": missing}
        if not missing:
            try:
                result["value"] = round(function(*(figures[n] for n in needs)), 2)
            except ZeroDivisionError:
                result["error"] = "cannot divide by zero"
        results.append(result)
    return results


def describe(ratio):
    if ratio["value"] is None:
        reason = ratio.get("error") or "missing or ambiguous: " + ", ".join(ratio["missing"])
        return f"{ratio['name']}: not computable ({reason})"
    used = ", ".join(f"{k} {v:g}" for k, v in ratio["inputs"].items())
    return f"{ratio['name']}: {ratio['value']:g}{ratio['unit']} = {ratio['formula']} [{used}]"
