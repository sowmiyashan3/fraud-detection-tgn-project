"""The external services are replaced by in-memory stand-ins, so no keys are needed."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.data.loading import TEST
from src.explain.cases import known_fraud_rows, known_value
from src.explain.report import build_reports
from src.graph.neo4j_store import FraudGraphStore


@pytest.fixture
def predictions(dataset):
    test_rows = dataset.df[dataset.split == TEST]
    return test_rows.assign(fraud_score=[i / len(test_rows) for i in range(len(test_rows))])


class RecordingIndex:
    def __init__(self):
        self.vectors = {}

    def upsert(self, vectors, namespace):
        self.vectors.update({(namespace, v["id"]): v for v in vectors})


def test_cases_come_from_before_the_test_period(dataset):
    cases = known_fraud_rows(dataset)
    test_start = dataset.df.loc[dataset.split == TEST, "TransactionDT"].min()
    assert len(cases) and (cases["isFraud"] == 1).all()
    assert cases["TransactionDT"].max() < test_start


def test_report_covers_the_highest_scores(dataset, predictions):
    rag = SimpleNamespace(explain=lambda description, evidence: f"Checked: {evidence[:13]}")
    store = SimpleNamespace(related_transactions=lambda name: [f"Graph link for {name}"])
    report = build_reports(dataset, predictions, top=2, rag=rag, graph_store=store)
    for tx in predictions.nlargest(2, "fraud_score")["TransactionID"]:
        assert f"## Transaction {tx}" in report
        assert f"Graph link for tx_{tx}" in report
    assert report.count("### Similar confirmed fraud") == 2
    assert "Checked: - Fraud score" in report


def test_pinecone_upsert_is_repeatable(dataset):
    from src.explain.pinecone_index import upsert_cases

    index = RecordingIndex()
    for _ in range(2):
        count = upsert_cases(index, lambda texts: [[0.0] * 384 for _ in texts], dataset, "sample")
    assert len(index.vectors) == count == len(known_fraud_rows(dataset))


def test_neo4j_store_writes_every_scored_edge(dataset, predictions):
    calls = []
    driver = SimpleNamespace(execute_query=lambda query, **kw: calls.append((query, kw)))
    count = FraudGraphStore(driver).save(dataset, predictions)
    edges = [row for query, kw in calls if "INTERACTS" in query for row in kw["rows"]]
    transactions = [row for query, kw in calls if "SET t.type" in query for row in kw["rows"]]
    assert count == len(edges) > 0
    assert {row["tx"] for row in edges} <= set(predictions["TransactionID"])
    assert len(transactions) == len(predictions)


def test_whole_numbers_are_shown_without_decimals():
    values = (np.float32(305), 305.0, 12, np.nan, "gmail.com")
    assert [known_value(v) for v in values] == ["305", "305", "12", "unknown", "gmail.com"]


def test_langchain_pipeline():
    pytest.importorskip("langchain_core")
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from langchain_core.runnables import RunnableLambda
    from langchain_core.vectorstores import InMemoryVectorStore

    from src.explain.rag_langchain import LangChainRAG

    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
    store.add_texts(["a past fraud case"])
    answer = LangChainRAG(store, RunnableLambda(lambda p: p.to_string())).explain("tx 1", "- high")
    assert all(text in answer for text in ("a past fraud case", "tx 1", "- high"))


def test_llamaindex_pipeline():
    pytest.importorskip("llama_index.core")
    from llama_index.core import MockEmbedding, VectorStoreIndex
    from llama_index.core.llms import MockLLM
    from llama_index.core.schema import TextNode

    from src.explain.rag_llamaindex import LlamaIndexRAG

    embed = MockEmbedding(embed_dim=8)
    index = VectorStoreIndex([TextNode(text="a past fraud case")], embed_model=embed)
    store = index.vector_store
    store.stores_text = True  # hosted stores such as Pinecone keep the text themselves
    rag = LlamaIndexRAG(store, MockLLM(), embed)
    rag.retriever = index.as_retriever()  # the in-memory store keeps its text in the index
    answer = rag.explain("tx 1", "- high")
    assert all(text in answer for text in ("a past fraud case", "tx 1", "- high"))
