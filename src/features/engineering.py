"""Build features that describe a transaction relative to what happened before it.

Every feature uses only the transaction itself and earlier ones. Activity is measured over
the last day and week, because running totals keep growing and mean something different in
the test period than they did in training.
"""
import numpy as np
import pandas as pd

DAY = 86_400
_KEYS = {"client": "client", "card": "card1", "addr": "addr1", "email": "P_emaildomain",
         "device": "device"}


def add_client(df: pd.DataFrame) -> pd.Series:
    """Label transactions that very likely come from the same card holder.

    ``card1`` is shared by many cards. ``D1`` counts the days since a card was first used, so
    the transaction day minus ``D1`` is fixed for one card and, with ``card1`` and ``addr1``,
    tells card holders apart.
    """
    start_day = np.floor(df["TransactionDT"] / DAY - df["D1"])
    parts = [df["card1"], df["addr1"], start_day]
    text = [p.astype("Float64").round().astype("Int64").astype("string").fillna("x") for p in parts]
    return (text[0] + "/" + text[1] + "/" + text[2]).where(df["D1"].notna())


def _codes(values: pd.Series) -> np.ndarray:
    return pd.factorize(values)[0]  # -1 for missing


def _recent_counts(codes: np.ndarray, times: np.ndarray, window: int) -> np.ndarray:
    """Earlier transactions of the same group within ``window`` seconds."""
    order = np.lexsort((np.arange(len(codes)), codes))  # by group, keeping time order inside it
    span = int(times.max() - times.min()) + window + 1
    position = (codes[order].astype(np.int64) + 1) * span + (times[order] - times.min())
    first = np.searchsorted(position, position - window, side="left")
    group_start = np.searchsorted(codes[order], codes[order], side="left")
    counts = np.empty(len(codes), dtype="float32")
    counts[order] = np.arange(len(codes)) - np.maximum(first, group_start)
    return np.where(codes >= 0, counts, np.nan)


def _amount_history(amount: pd.Series, codes: np.ndarray) -> tuple[pd.Series, pd.Series]:
    """Amount relative to the group's earlier amounts: ratio to the mean, and z-score."""
    known = pd.Series(codes >= 0, index=amount.index)
    log_amount = np.log1p(amount)
    count = amount.groupby(codes).cumcount()
    mean = (amount.groupby(codes).cumsum() - amount) / count.where(count > 0)
    log_mean = (log_amount.groupby(codes).cumsum() - log_amount) / count.where(count > 0)
    square = log_amount ** 2
    log_square = (square.groupby(codes).cumsum() - square) / count.where(count > 0)
    std = np.sqrt((log_square - log_mean ** 2).clip(lower=0))
    zscore = ((log_amount - log_mean) / (std + 0.1)).where(count > 1)
    return (amount / mean).where(known), zscore.where(known)


def _share(values: pd.Series, codes: np.ndarray) -> pd.Series:
    """Share of the group's earlier transactions that had the same value."""
    known = values.notna() & (codes >= 0)
    together = values.groupby([codes, _codes(values)]).cumcount()
    before = values.groupby(codes).cumcount()
    return (together / before.where(before > 0)).where(known)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add ENGINEERED_COLUMNS and the client and device labels. ``df`` must be sorted by time."""
    times = df["TransactionDT"].to_numpy()
    device_type = df.get("DeviceType", pd.Series(np.nan, index=df.index, dtype=object))
    new = {
        "client": add_client(df),
        "device": df["DeviceInfo"].fillna(device_type) if "DeviceInfo" in df else device_type,
        "amt_decimal": df["TransactionAmt"] % 1,
        "hour": (df["TransactionDT"] // 3600) % 24,
        "day_of_week": (df["TransactionDT"] // DAY) % 7,
    }
    codes = {}
    for key, column in _KEYS.items():
        codes[key] = _codes(new[column] if column in new else df[column])
        groups = df["TransactionDT"].groupby(codes[key])
        known = codes[key] >= 0
        new[f"{key}_count_1d"] = _recent_counts(codes[key], times, DAY)
        new[f"{key}_count_7d"] = _recent_counts(codes[key], times, 7 * DAY)
        new[f"{key}_hours_since"] = (groups.diff() / 3600).where(known)
        if key in ("client", "card"):
            new[f"{key}_count"] = groups.cumcount().where(known)
            new[f"{key}_amt_ratio"], new[f"{key}_amt_zscore"] = _amount_history(
                df["TransactionAmt"], codes[key])
    new["card_email_share"] = _share(df["P_emaildomain"], codes["card"])
    new["card_device_share"] = _share(new["device"], codes["card"])
    new["client_device_share"] = _share(new["device"], codes["client"])
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
