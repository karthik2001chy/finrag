import io
import json
import os
import unittest
from unittest import mock

import app
import rag
from finance import compute_ratios, extract_figures

SAMPLE = rag.SAMPLE.read_text(encoding="utf-8")

# question -> (expected ratio value, heading that must be retrieved)
EVAL = {
    "What is the current ratio?": (1.5, "liquidity"),
    "What is the debt to equity ratio?": (0.8, "Debt and net worth"),
    "How high is the gearing?": (0.8, "Debt and net worth"),
    "What is the gross margin?": (30.0, "Profit and loss"),
    "What is the net profit margin?": (8.75, "Profit and loss"),
    "What is the interest coverage?": (4.5, "Profit and loss"),
    "What is the DSCR?": (1.71, "Profit and loss"),
    "What is the return on equity?": (26.25, None),
    "What is the free cash flow?": (70.0, "Cash flow"),
}


def call(method="POST", path="/api/ask", body=b"", content_type="application/json"):
    seen = {}
    environ = {"REQUEST_METHOD": method, "PATH_INFO": path, "CONTENT_TYPE": content_type,
               "CONTENT_LENGTH": str(len(body)), "wsgi.input": io.BytesIO(body), "REMOTE_ADDR": "1.1.1.1"}
    payload = b"".join(app.app(environ, lambda status, headers: seen.update(status=status)))
    return int(seen["status"].split()[0]), payload


@mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""})
class Tests(unittest.TestCase):
    def setUp(self):
        app._hits.clear()

    def test_eval_questions(self):
        for question, (value, heading) in EVAL.items():
            with self.subTest(question):
                result = rag.answer(question)
                self.assertEqual(result["ratios"][0]["value"], value)
                if heading:
                    self.assertTrue(any(heading in s for s in result["sections"]), result["sections"])

    def test_unrelated_question(self):
        self.assertEqual(rag.answer("Who is the chief executive?")["answer"], "No relevant section found.")

    def test_figure_formats(self):
        figures = extract_figures("Revenue: 1,200\n| Net profit | (5) |\nTotal debt 3.5.")
        self.assertEqual(figures, {"revenue": 1200, "net profit": -5, "total debt": 3.5})

    def test_conflicting_and_zero_figures_are_not_guessed(self):
        conflicting = extract_figures("Total debt 1.\nTotal debt 2.\nNet worth 4.")
        self.assertIsNone(compute_ratios("debt to equity", conflicting)[0]["value"])
        zero = extract_figures("Total debt 1.\nNet worth 0.")
        self.assertEqual(compute_ratios("debt to equity", zero)[0]["error"], "cannot divide by zero")

    def test_llm_failure_falls_back(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test"}), \
                mock.patch.object(rag, "ask_llm", side_effect=RuntimeError):
            result = rag.answer("What is the current ratio?")
        self.assertIn("1.5x", result["answer"])
        self.assertTrue(result["warnings"])

    def test_invented_number_is_flagged(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test"}), \
                mock.patch.object(rag, "ask_llm", return_value="The current ratio is 9.9."):
            self.assertIn("9.9", rag.answer("What is the current ratio?")["warnings"][0])

    def test_api(self):
        status, payload = call(body=json.dumps({"question": "current ratio"}).encode())
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload)["ratios"][0]["value"], 1.5)
        self.assertEqual(call("GET", "/health")[0], 200)
        self.assertEqual(call("GET", "/")[0], 200)
        self.assertEqual(call("GET", "/nope")[0], 404)

    def test_api_rejects_bad_input(self):
        for body in (b"nope", b"[]", b'{"question": 5}', b'{"question": ""}',
                     b'{"question": "x", "document": 3}', json.dumps({"question": "x" * 501}).encode()):
            with self.subTest(body[:40]):
                self.assertEqual(call(body=body)[0], 400)
        self.assertEqual(call(body=b"x" * (app.MAX_BODY + 1))[0], 413)
        self.assertEqual(call(body=b"{}", content_type="text/plain")[0], 415)

    def test_rate_limit(self):
        statuses = [call(body=b"{}")[0] for _ in range(app.PER_MINUTE + 1)]
        self.assertEqual(statuses[-1], 429)


if __name__ == "__main__":
    unittest.main()
