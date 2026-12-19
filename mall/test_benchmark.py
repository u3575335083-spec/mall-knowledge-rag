"""Tests for the evaluation boundary and scoring, independent of model downloads."""
import asyncio
import importlib.util
import unittest

from .benchmark import CASES, GOLD, evidence, measure, validate_url


def reply(ids):
    return dict(candidates=[{"id": i, "text": GOLD[i]} for i in ids],
                recall={"dense": ids, "graph": [], "bm25": ids},
                hits=ids, reranked=ids[::-1], answered=bool(ids), citations=ids)


class Evaluation(unittest.TestCase):
    def test_loopback_only(self):
        self.assertEqual(validate_url("http://127.0.0.1:8112"), "http://127.0.0.1:8112")
        for url in ("https://example.org", "http://user@127.0.0.1", "http://127.0.0.1/foo"):
            with self.assertRaises(ValueError):
                validate_url(url)

    def test_model_order_and_rule_order_are_separate(self):
        stages = evidence(reply(["A1", "P2"]), 2)
        self.assertEqual(stages["reranker"], ["P2", "A1"])
        self.assertEqual(stages["final"], ["A1", "P2"])

    def test_rejects_unexpected_evidence(self):
        item = reply(["A1"])
        item["candidates"][0]["text"] = "foreign"
        with self.assertRaises(ValueError):
            evidence(item, 1)
        item = reply(["A1"])
        item["recall"]["web"] = []
        with self.assertRaises(ValueError):
            evidence(item, 1)
        with self.assertRaises(ValueError):
            evidence(reply(["A1", "A1"]), 2)

    @unittest.skipUnless(importlib.util.find_spec("ragas"), "Run in requirements-eval environment")
    def test_real_ragas_missing_dependency(self):
        cases = [reply(sorted(ids)[:1]) for _, ids in CASES]
        summary = asyncio.run(measure(cases, 1))
        self.assertEqual(summary["scores"]["final"]["context_recall"], 0.875)
        self.assertEqual(summary["scores"]["graph"]["context_recall"], 0)
        self.assertEqual(summary["exact_citations"], 6)
        self.assertEqual(summary["correct_refusals"], 3)
