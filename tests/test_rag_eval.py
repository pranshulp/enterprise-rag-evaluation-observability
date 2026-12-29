import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_eval.evaluation import evaluate
from rag_eval.service import RagService


class RagEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = RagService(ROOT / "data" / "sample_docs")

    def test_answer_has_citation(self):
        result = self.service.query("When does maintenance work require human approval?")
        self.assertFalse(result["refused"])
        self.assertTrue(result["citations"])
        self.assertIn("5,000", result["answer"])

    def test_unsupported_question_is_refused(self):
        result = self.service.query("What is the chief executive salary and home address?")
        self.assertTrue(result["refused"])
        self.assertEqual(result["citations"], [])

    def test_observability_fields_are_recorded(self):
        result = self.service.query("Which warehouse KPIs are reviewed every morning?")
        self.assertIn("trace_id", result["observability"])
        self.assertGreaterEqual(result["observability"]["latency_ms"], 0)
        self.assertEqual(result["observability"]["estimated_cost_usd"], 0.0)

    def test_evaluation_metrics_are_reasonable(self):
        metrics = evaluate(self.service, ROOT / "data" / "eval_questions.json")
        self.assertGreaterEqual(metrics["questions"], 24)
        self.assertGreaterEqual(metrics["recall_at_k"], 0.8)
        self.assertGreaterEqual(metrics["refusal_accuracy"], 0.9)


if __name__ == "__main__":
    unittest.main()
