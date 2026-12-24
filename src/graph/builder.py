"""Build the temporal graph that links clients, cards, transactions, addresses, emails and devices."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

ENTITY_TYPES = ["client", "card", "addr", "email", "device"]
_ENTITY_COLUMNS = {"client": "client", "card": "card1", "addr": "addr1", "email": "P_emaildomain", "device": "device"}
MISSING = -1

# (relation, source, target)
EDGE_TYPES = [
    ("client_transaction", "client", "tx"),
    ("card_transaction", "card", "tx"),
    ("transaction_address", "tx", "addr"),
    ("card_email", "card", "email"),
    ("card_device", "card", "device"),
    ("email_address", "email", "addr"),
]


@dataclass
class TemporalGraph:
    node_names: np.ndarray  # node id -> name, such as "card_1234"
    entities: np.ndarray    # [transactions, 4] node ids in ENTITY_TYPES order, MISSING if absent
    src: np.ndarray         # edges, ordered by transaction and so by time
    dst: np.ndarray
    edge_type: np.ndarray
    edge_tx: np.ndarray     # row of the transaction that each edge came from
    edge_ptr: np.ndarray    # the edges of row i are edge_ptr[i]:edge_ptr[i + 1]

    @property
    def num_nodes(self) -> int:
        return len(self.node_names)

    @property
    def num_edges(self) -> int:
        return len(self.src)


def _entity_label(values: pd.Series) -> pd.Series:
    """Text form of an entity value, without the '.0' that missing values force on numbers."""
    if pd.api.types.is_numeric_dtype(values):
        return values.astype("Int64").astype("string")
    return values.astype("string")


def build_graph(df: pd.DataFrame) -> TemporalGraph:
    """Create nodes and up to six edges per transaction. ``df`` must be sorted by time."""
    n = len(df)
    names, columns, offset = [], {}, 0
    for entity in ENTITY_TYPES:
        codes, uniques = pd.factorize(_entity_label(df[_ENTITY_COLUMNS[entity]]))
        columns[entity] = np.where(codes >= 0, codes + offset, MISSING)
        names.append(np.array([f"{entity}_{value}" for value in uniques], dtype=object))
        offset += len(uniques)
    columns["tx"] = np.arange(offset, offset + n)
    names.append(np.array([f"tx_{tx}" for tx in df["TransactionID"]], dtype=object))

    src = np.stack([columns[s] for _, s, _ in EDGE_TYPES], axis=1)
    dst = np.stack([columns[d] for _, _, d in EDGE_TYPES], axis=1)
    valid = (src != MISSING) & (dst != MISSING)
    edge_tx, edge_type = np.nonzero(valid)  # row-major, so time order is kept

    return TemporalGraph(
        node_names=np.concatenate(names),
        entities=np.stack([columns[entity] for entity in ENTITY_TYPES], axis=1),
        src=src[valid],
        dst=dst[valid],
        edge_type=edge_type,
        edge_tx=edge_tx,
        edge_ptr=np.concatenate([[0], valid.sum(axis=1).cumsum()]),
    )
