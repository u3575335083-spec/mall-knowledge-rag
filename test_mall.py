"""Offline unit tests for retrieval, conversation and local persistence."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from catalog import DEMO, EXAMPLES, Library, split_document
from evaluate import evaluate
from retrieval import Search, rrf


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        self.index = Search(DEMO)

    def test_balanced_rank_fusion(self):
        scores = rrf([["P1", "A1"], ["A1"]])
        self.assertAlmostEqual(scores["A1"], 1 / 62 + 1 / 61)
        self.assertGreater(scores["A1"], scores["P1"])

    def test_referenced_evidence(self):
        result = self.index.ask(EXAMPLES[0], 2)
        self.assertEqual(result["citations"], ["A1", "P2"])
        self.assertIn("原到期日", result["answer"])
        self.assertNotIn("180", result["answer"])
        self.assertEqual([row["id"] for row in result["candidates"] if row["cited"]], ["A1", "P2"])

    def test_truncated_dependency(self):
        result = self.index.ask(EXAMPLES[0], 1)
        self.assertFalse(result["answered"])
        self.assertEqual(result["missing"], ["P2"])
        self.assertEqual(result["citations"], [])

    def test_absent_dependency_even_with_large_k(self):
        incomplete = Search([p for p in DEMO if p.id != "P2"])
        self.assertFalse(incomplete.ask(EXAMPLES[0], 8)["answered"])

    def test_no_false_authority(self):
        for q in ("兑换保温杯包邮吗？", "今年是几几年？", "那过期了呢？"):
            self.assertFalse(self.index.ask(q)["answered"])

    def test_rewrite_and_topic_change(self):
        context = self.index.ask(EXAMPLES[0])["context"]
        self.assertEqual(self.index.ask(EXAMPLES[1], previous=context)["citations"], ["A1", "P2"])
        self.assertEqual(self.index.ask(EXAMPLES[2], previous=context)["citations"], ["R1"])

    def test_reject_invalid_parameters(self):
        for value in (0, True, "1", 9):
            with self.assertRaises(ValueError):
                self.index.ask("问", value)
        with self.assertRaises(ValueError):
            self.index.ask(" ")

    def test_reference_set_coverage(self):
        self.assertEqual(evaluate(2)["exact_reference_set"], 8)
        self.assertEqual(evaluate(1)["exact_reference_set"], 6)
        self.assertEqual(evaluate(2)["correct_refusals"], 3)


class TestDocuments(unittest.TestCase):
    def test_chunk_size_and_section_titles(self):
        parts = split_document("rules.md", "# 规则\n" + "茶" * 601 + "\n## 附录\n例外。")
        self.assertEqual([len(p.text) for p in parts], [300, 300, 1, 3])
        self.assertEqual(parts[-1].title, "附录")
        self.assertEqual(len({p.id for p in parts}), 4)

    def test_empty_and_invalid(self):
        for name, text in (("../x.txt", "正文"), ("a.md", "# 只有标题"),
                           ("x.txt", " "), ("a.html", "test"), ("b.txt", "x" * 20001)):
            with self.assertRaises(ValueError):
                split_document(name, text)

    def test_reopen_and_replace(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as temp:
            path = Path(temp) / "db.sqlite3"
            lib = Library(path)
            lib.save("停车.md", "# 停车规则\n星光广场凭购物小票可免费停车三小时。")
            reopened = Library(path)
            query = "停车规则是什么？"
            self.assertIn("三小时", reopened.index.ask(query)["answer"])
            reopened.save("停车.md", "# 停车规则\n星光广场凭购物小票可免费停车两小时。")
            self.assertIn("两小时", reopened.index.ask(query)["answer"])
            self.assertEqual(len(reopened.catalog()), len(DEMO)+1)
            with self.assertRaises(ValueError):
                reopened.save("停车.md", "")
            self.assertIn("两小时", reopened.index.ask(query)["answer"])


if __name__ == "__main__":
    unittest.main()
