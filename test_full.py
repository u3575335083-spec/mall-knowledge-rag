"""Deterministic checks for full-service ranking and grounding. No network."""
import unittest

from catalog import DEMO, Passage
from mall.core import BM25, entities, select, shortlist, supported_answer


class IndexMathTests(unittest.TestCase):
    def test_bm25_inverted_weights(self):
        bm = BM25(["耳机耳机", "耳机收纳", "无关"])
        query = bm.query("耳机")
        scores = [sum(doc.get(k, 0) * value for k, value in query.items())
                  for doc in bm.documents]
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[1], scores[2])
        self.assertEqual(bm.query("xyz"), {})
        self.assertEqual(BM25(["！"]).documents, [{0: 1.0}])

    def test_graph_topics(self):
        self.assertEqual(entities("茶包兑换茶包"), [
            {"kind": "商品", "name": "茶包"}, {"kind": "规则", "name": "兑换"}])

    def test_sparse_and_dense_fusion(self):
        scores, ids = shortlist({"dense": ["a", "b"], "bm25": ["b"], "graph": ["a", "c"]})
        self.assertAlmostEqual(scores["b"], 1 / 62 + 1 / 61)
        self.assertEqual(ids, ["a", "b", "c"])
        self.assertEqual(len(shortlist({"dense": list(range(30))})[1]), 24)


class GroundingTests(unittest.TestCase):
    def route(self, scores, k=2, query="退货后积分有效期"):
        docs = {p.id: p for p in DEMO}
        docs["U1"] = Passage("U1", "停车规则", "凭票停车。")
        paths = {"dense": list(scores), "bm25": [], "graph": []}
        return select(query, docs, scores, k, 0.4, paths, shortlist(paths)[0],
                      {"dense": scores, "bm25": {}})

    def test_graph_dependency_before_cutoff(self):
        data = self.route({"A1": .4, "R1": .99, "P2": .3})
        self.assertEqual(data["citations"], ["A1", "P2"])
        self.assertEqual(data["hits"], ["A1", "P2"])
        self.assertFalse(data["candidates"][-1]["selected"])

    def test_no_candidate_injection(self):
        data = self.route({"A1": .9, "R1": .8})
        self.assertEqual(data["missing"], ["P2"])
        self.assertNotIn("P2", data["hits"])
        self.assertFalse(data["answered"])
        self.assertEqual(self.route({"A1": .9, "P2": .8}, 1)["citations"], [])

    def test_imported_threshold_and_coverage(self):
        self.assertTrue(self.route({"U1": .9}, query="停车规则")["answered"])
        self.assertFalse(self.route({"U1": .1}, query="停车规则")["answered"])
        self.assertFalse(self.route({"U1": .9}, query="发票规则什么时候开具")["answered"])

    def test_citations_without_an_answer_are_rejected(self):
        docs = {p.id: p for p in DEMO if p.id in {"A1", "P2"}}
        for text in ("[A1] [P2]", "[A1]。 [P2]！", " [P2]\n[A1] "):
            self.assertFalse(supported_answer(text, docs))
        self.assertFalse(supported_answer("有内容但无证据", {}))

    def test_model_must_cite_real_ids_and_numbers(self):
        docs = {"P1": DEMO[2]}
        self.assertTrue(supported_answer("180 天[P1]", docs))
        self.assertFalse(supported_answer("180 天[P2]", docs))
        self.assertFalse(supported_answer("365 天[P1]", docs))
        self.assertFalse(supported_answer("180 天", docs))
        self.assertFalse(supported_answer("[P1][X]", docs))


if __name__ == "__main__":
    unittest.main()
