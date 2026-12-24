"""Write a report for each of the highest-risk transactions."""
import pandas as pd

from src.data.pipeline import Dataset
from src.explain.cases import LocalCaseIndex, describe, known_value

_ENTITIES = {"Client": "client", "Card": "card1", "Address": "addr1", "Email domain": "P_emaildomain",
             "Device": "device"}


def entity_history(data: Dataset, row: pd.Series) -> list[str]:
    """How each entity of the transaction behaved before the test period."""
    known = data.history
    lines = []
    for label, column in _ENTITIES.items():
        if pd.isna(row[column]):
            lines.append(f"{label}: not provided")
            continue
        past = known[known[column] == row[column]]
        name = "Same card, address and start date" if column == "client" else (
            f"{label} {known_value(row[column])}")
        if past.empty:
            lines.append(f"{name}: never seen before the test period")
        else:
            lines.append(
                f"{name}: {int(past['isFraud'].sum())} confirmed fraud in "
                f"{len(past):,} transactions before the test period"
            )
    card_history = known[known["card1"] == row["card1"]]
    if len(card_history) >= 3:
        ratio = row["TransactionAmt"] / card_history["TransactionAmt"].median()
        lines.append(f"Amount is {ratio:.1f}x this card's median")
    return lines


def _bullets(lines: list[str]) -> str:
    return "\n".join(f"- {line}" for line in lines)


def build_reports(data: Dataset, predictions: pd.DataFrame, top: int = 3,
                  rag=None, graph_store=None) -> str:
    """Return a Markdown report on the ``top`` highest-scoring transactions."""
    index = LocalCaseIndex(data)
    row_of = pd.Series(data.df.index, index=data.df["TransactionID"])
    sections = ["# High-risk transactions"]
    for _, prediction in predictions.nlargest(top, "fraud_score").iterrows():
        row_id = int(row_of[prediction["TransactionID"]])
        row = data.df.loc[row_id]
        description = describe(row)
        evidence = [f"Fraud score: {prediction['fraud_score']:.3f}", *entity_history(data, row)]
        if graph_store is not None:
            evidence += graph_store.related_transactions(f"tx_{row['TransactionID']}")

        section = [
            f"## Transaction {row['TransactionID']}",
            description,
            f"### Evidence\n{_bullets(evidence)}",
            f"### Similar confirmed fraud\n{_bullets(index.similar(row_id))}",
        ]
        if rag is not None:
            section.append(f"### Analysis\n{rag.explain(description, _bullets(evidence))}")
        sections.append("\n\n".join(section))
    return "\n\n".join(sections) + "\n"
