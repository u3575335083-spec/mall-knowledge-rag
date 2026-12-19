"""Consistent immutable document snapshots for a single service process."""
from __future__ import annotations

import logging
import os
import re
import uuid

from neo4j import GraphDatabase
from pymilvus import DataType, MilvusClient

from .core import BM25, entities

LOG = logging.getLogger(__name__)


class Indexes:
    def __init__(self, encoder):
        self.encoder = encoder
        self.graph = GraphDatabase.driver(
            os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687"),
            auth=(os.getenv("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"])
            if os.environ.get("NEO4J_PASSWORD") else None,
            connection_timeout=8)
        self.graph.verify_connectivity()
        self.vectors = MilvusClient(uri=os.getenv("MALL_MILVUS_URI", "http://127.0.0.1:19530"),
                                    token=os.getenv("MILVUS_TOKEN", ""), timeout=40)
        self.name = None

    def close(self):
        self.vectors.close()
        self.graph.close()

    def _write_graph(self, name, passages):
        rows = [dict(key=p.id, title=p.title, source=p.source, requires=list(p.requires),
                     topics=entities(p.title + " " + p.text)) for p in passages]
        with self.graph.session() as session:
            with session.begin_transaction() as tx:
                tx.run("""
                    UNWIND $rows AS row
                    CREATE (p:MallPassage {snapshot:$snapshot, key:row.key,
                                            source:row.source, title:row.title})
                    WITH p, row UNWIND row.topics AS topic
                    MERGE (t:MallTopic {snapshot:$snapshot, name:topic.name, kind:topic.kind})
                    CREATE (p)-[:MENTIONS]->(t)
                """, rows=rows, snapshot=name).consume()
                tx.run("""
                    UNWIND $rows AS row UNWIND row.requires AS dependency
                    MATCH (from:MallPassage {snapshot:$snapshot, key:row.key}),
                          (to:MallPassage {snapshot:$snapshot, key:dependency})
                    CREATE (from)-[:REQUIRES]->(to)
                """, rows=rows, snapshot=name).consume()
                tx.commit()

    def _write_milvus(self, name, ids, dense, sparse):
        client = self.vectors
        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(field_name="key", datatype=DataType.VARCHAR, max_length=96,
                         is_primary=True)
        schema.add_field(field_name="dense", datatype=DataType.FLOAT_VECTOR, dim=len(dense[0]))
        schema.add_field(field_name="lexical", datatype=DataType.SPARSE_FLOAT_VECTOR)
        indexes = client.prepare_index_params()
        indexes.add_index(field_name="dense", index_type="FLAT", metric_type="COSINE")
        indexes.add_index(field_name="lexical", index_type="SPARSE_INVERTED_INDEX", metric_type="IP")
        client.create_collection(collection_name=name, schema=schema,
                                 index_params=indexes, consistency_level="Strong")
        data = [dict(key=k, dense=v, lexical=s) for k, v, s in zip(ids, dense, sparse, strict=True)]
        client.insert(collection_name=name, data=data)
        client.flush(collection_name=name)
        client.load_collection(collection_name=name)

    def retire(self, name):
        """Only delete a UUID snapshot registered by this service's private catalog."""
        if not name or not re.fullmatch(r"mall_[0-9a-f]{32}", name):
            return
        try:
            with self.graph.session() as session:
                session.run("""
                    MATCH (n {snapshot:$snapshot}) WHERE n:MallTopic OR n:MallPassage
                    DETACH DELETE n
                """, snapshot=name).consume()
            self.vectors.drop_collection(collection_name=name)
        except Exception:
            LOG.warning("Could not reclaim old snapshot %s", name)

    def replace(self, passages, publish):
        texts = [p.title + " " + p.text for p in passages]
        lexical = BM25(texts)
        by_id = {p.id: p for p in passages}
        dense = self.encoder.embed(texts)
        name = "mall_" + uuid.uuid4().hex
        try:
            self._write_milvus(name, by_id, dense, lexical.documents)
            self._write_graph(name, passages)
            old_name = publish(name)
        except Exception:
            self.retire(name)
            raise
        self.by_id, self.lexical, self.name = by_id, lexical, name
        self.retire(old_name)

    def search(self, field, vector, k=20):
        if not vector:
            return {}
        hits = self.vectors.search(
            collection_name=self.name, anns_field=field, data=[vector],
            search_params={"metric_type": "COSINE" if field == "dense" else "IP"},
            limit=min(k, len(self.by_id)), consistency_level="Strong")
        # Newer PyMilvus exposes the primary key by its schema name.
        return {h["key"] if "key" in h else h["id"]: float(h["distance"]) for h in hits[0]}

    def related(self, query):
        with self.graph.session() as session:
            result = session.run("""
                MATCH (topic:MallTopic {snapshot:$snapshot})<-[:MENTIONS]-(p:MallPassage)
                WHERE topic.name IN $words
                WITH p, count(topic) AS score
                OPTIONAL MATCH (p)-[:REQUIRES]->(d:MallPassage)
                RETURN p.key AS id, score, collect(d.key) AS dependencies
                ORDER BY score DESC, id LIMIT 20
            """, snapshot=self.name, words=[t["name"] for t in entities(query)])
            return list(dict.fromkeys(k for row in result for k in [row["id"], *row["dependencies"]]))
