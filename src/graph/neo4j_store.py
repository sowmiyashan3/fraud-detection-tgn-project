"""Store scored transactions and their entities in Neo4j."""
import pandas as pd

from src.config import get_setting
from src.data.pipeline import Dataset
from src.graph.builder import EDGE_TYPES


class FraudGraphStore:
    def __init__(self, driver):
        self.driver = driver

    @classmethod
    def from_settings(cls) -> "FraudGraphStore":
        """Connect with the credentials from .env."""
        from neo4j import GraphDatabase

        driver = GraphDatabase.driver(
            get_setting("NEO4J_URI"),
            auth=(get_setting("NEO4J_USER", "neo4j"), get_setting("NEO4J_PASSWORD")),
        )
        driver.verify_connectivity()
        return cls(driver)

    def __enter__(self) -> "FraudGraphStore":
        return self

    def __exit__(self, *_) -> None:
        self.driver.close()

    def save(self, data: Dataset, predictions: pd.DataFrame, batch_size: int = 1000) -> int:
        """Write the scored transactions with their graph edges. Safe to run again."""
        self.driver.execute_query(
            "CREATE CONSTRAINT entity_name IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE e.name IS UNIQUE"
        )
        scores = predictions.set_index("TransactionID")["fraud_score"]
        graph = data.graph
        edge_ids = data.df["TransactionID"].iloc[graph.edge_tx].to_numpy()
        scored = pd.Series(edge_ids).isin(scores.index).to_numpy()
        edges = pd.DataFrame({
            "src": graph.node_names[graph.src[scored]],
            "dst": graph.node_names[graph.dst[scored]],
            "type": [EDGE_TYPES[t][0] for t in graph.edge_type[scored]],
            "tx": edge_ids[scored],
        })
        edges["ts"] = data.df["TransactionDT"].to_numpy()[graph.edge_tx[scored]]
        edges["score"] = scores.loc[edges["tx"]].to_numpy()

        rows = edges.to_dict("records")
        for i in range(0, len(rows), batch_size):
            self.driver.execute_query(
                """
                UNWIND $rows AS row
                MERGE (a:Entity {name: row.src}) SET a.type = split(row.src, '_')[0]
                MERGE (b:Entity {name: row.dst}) SET b.type = split(row.dst, '_')[0]
                MERGE (a)-[r:INTERACTS {type: row.type, transaction_id: row.tx}]->(b)
                SET r.timestamp = row.ts, r.fraud_score = row.score
                """,
                rows=rows[i:i + batch_size],
            )
        tx_rows = [{"name": f"tx_{tx}", "score": float(s)} for tx, s in scores.items()]
        for i in range(0, len(tx_rows), batch_size):
            self.driver.execute_query(
                "UNWIND $rows AS row MERGE (t:Entity {name: row.name}) "
                "SET t.type = 'tx', t.fraud_score = row.score",
                rows=tx_rows[i:i + batch_size],
            )
        return len(rows)

    def related_transactions(self, tx_name: str, limit: int = 3) -> list[str]:
        """Highest-scoring transactions that share a card or address with this one."""
        records, _, _ = self.driver.execute_query(
            """
            MATCH (:Entity {name: $tx})-[:INTERACTS]-(e:Entity)-[:INTERACTS]-(o:Entity {type: 'tx'})
            WHERE o.name <> $tx
            WITH o, collect(DISTINCT e.name) AS shared
            RETURN o.name AS name, o.fraud_score AS score, shared
            ORDER BY score DESC LIMIT $limit
            """,
            tx=tx_name, limit=limit,
        )
        return [
            f"Graph link: {r['name']} (score {r['score']:.3f}) shares {', '.join(r['shared'])}"
            for r in records
        ]
