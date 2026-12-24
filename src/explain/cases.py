"""Describe transactions in words and find past confirmed fraud that looks similar."""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.data.loading import TEST
from src.data.pipeline import Dataset


def known_value(value) -> str:
    if pd.isna(value):
        return "unknown"
    return str(int(value)) if isinstance(value, (float, np.floating)) and value.is_integer() else str(value)


def describe(row: pd.Series) -> str:
    """One-paragraph description of a transaction, used in reports and for vector search."""
    history = (
        f"{int(row['card_count'])} earlier transactions on this card, "
        f"{row['card_hours_since']:.1f} hours since the previous one"
        if row["card_count"] > 0 else "first transaction seen on this card"
    )
    return (
        f"Transaction {row['TransactionID']} of ${row['TransactionAmt']:,.2f} at hour "
        f"{int(row['hour'])}. Card {known_value(row['card1'])}, address {known_value(row['addr1'])}, "
        f"email domain {known_value(row['P_emaildomain'])}, device {known_value(row['device'])}. "
        f"{history[0].upper()}{history[1:]}."
    )


def known_fraud_rows(data: Dataset, max_cases: int = 2000) -> pd.DataFrame:
    """Latest confirmed fraud from before the test period, so no test label is revealed."""
    known = data.df[(data.split != TEST) & (data.labels == 1)]
    return known.tail(max_cases)


class LocalCaseIndex:
    """Finds similar fraud cases by feature distance. Needs no external service."""

    def __init__(self, data: Dataset, max_cases: int = 2000):
        self.data = data
        self.cases = known_fraud_rows(data, max_cases)
        self.index = NearestNeighbors().fit(data.features.message[self.cases.index])

    def similar(self, row_id: int, k: int = 3) -> list[str]:
        k = min(k, len(self.cases))
        _, found = self.index.kneighbors(self.data.features.message[[row_id]], n_neighbors=k)
        return [describe(self.cases.iloc[i]) for i in found[0]]
