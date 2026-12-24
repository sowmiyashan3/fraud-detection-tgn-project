"""Generate a small synthetic dataset in the IEEE-CIS file format.

It exists so the project can be run without the Kaggle download. The fraud patterns
are made up, so scores on this data say nothing about real fraud.
"""
from pathlib import Path

import numpy as np
import pandas as pd

EMAILS = ["gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com", "icloud.com",
          "mail.com", "protonmail.com"]
DEVICES = ["Windows", "iOS Device", "MacOS", "SM-G960U", "Trident/7.0", "rv:11.0"]


def generate_sample_data(out_dir, n_transactions: int = 12_000, seed: int = 7) -> Path:
    """Write train_transaction.csv and train_identity.csv to ``out_dir``."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_cards, n_days = 900, 120
    home_addr = rng.integers(100, 500, n_cards)
    home_email = rng.choice(EMAILS, n_cards)
    home_device = rng.choice(DEVICES, n_cards)
    typical_amount = rng.lognormal(3.8, 0.7, n_cards)

    # Everyday purchases: each card mostly keeps to its own address, email and device.
    n_normal = int(n_transactions * 0.95)
    card = rng.integers(0, n_cards, n_normal)
    normal = pd.DataFrame({
        "TransactionDT": rng.uniform(0, n_days * 86_400, n_normal),
        "TransactionAmt": typical_amount[card] * rng.lognormal(0, 0.5, n_normal),
        "card": card,
        "addr1": home_addr[card].astype(float),
        "P_emaildomain": home_email[card],
        "DeviceInfo": home_device[card],
        "isFraud": 0,
    })
    away = rng.random(n_normal) < 0.08
    normal.loc[away, "addr1"] = rng.integers(100, 500, away.sum())

    # Fraud rings: a burst of purchases on several stolen cards sharing one address and device.
    rings, n_fraud = [], n_transactions - n_normal
    while n_fraud > 0:
        size = min(int(rng.integers(6, 16)), n_fraud)
        cards = rng.choice(rng.choice(n_cards, 5, replace=False), size)
        rings.append(pd.DataFrame({
            "TransactionDT": rng.uniform(0, n_days * 86_400) + np.sort(rng.uniform(0, 21_600, size)),
            "TransactionAmt": typical_amount[cards] * rng.lognormal(0.5, 0.6, size),
            "card": cards,
            "addr1": float(rng.integers(100, 500)),
            "P_emaildomain": rng.choice(["mail.com", "protonmail.com", "gmail.com"]),
            "DeviceInfo": rng.choice(DEVICES),
            "isFraud": 1,
        }))
        n_fraud -= size

    df = pd.concat([normal, *rings], ignore_index=True)
    df["TransactionDT"] = df["TransactionDT"].astype(int) + 86_400
    df = df.sort_values("TransactionDT", ignore_index=True)
    n = len(df)
    df["TransactionID"] = np.arange(3_000_000, 3_000_000 + n)
    df["TransactionAmt"] = df["TransactionAmt"].round(2).clip(lower=1)
    # Three card holders share each card1 value, as on the real data. D1 tells them apart.
    df["card1"] = df["card"] // 3 + 1_000
    first_day = rng.integers(-400, 0, n_cards)
    df["D1"] = df["TransactionDT"] // 86_400 - first_day[df["card"]]
    df["card2"] = df["card1"] % 500 + 100.0
    df["card4"] = np.where(df["card1"] % 3 == 0, "mastercard", "visa")
    df["card6"] = np.where(df["card1"] % 4 == 0, "credit", "debit")
    df["M4"] = rng.choice(["M0", "M1", "M2", None], n)
    df["M6"] = rng.choice(["T", "F", None], n)
    df["ProductCD"] = rng.choice(["W", "C", "R", "H", "S"], n, p=[0.7, 0.12, 0.08, 0.06, 0.04])
    for i in range(1, 15):
        df[f"C{i}"] = rng.poisson(1.5 + 0.5 * df["isFraud"]).astype(float)
    for i in range(2, 6):
        df[f"D{i}"] = np.where(rng.random(n) < 0.3, np.nan, rng.integers(0, 300, n))
    for i in range(1, 11):
        df[f"V{i}"] = rng.poisson(1 + 0.3 * df["isFraud"]).astype(float)
        df[f"V{i + 10}"] = df[f"V{i}"]  # the real V columns repeat each other too
    df.loc[rng.random(n) < 0.1, "addr1"] = np.nan
    df.loc[rng.random(n) < 0.15, "P_emaildomain"] = np.nan

    identity = df.loc[rng.random(n) < 0.6, ["TransactionID", "DeviceInfo"]].copy()
    mobile = identity["DeviceInfo"].isin(["iOS Device", "SM-G960U"])
    identity["DeviceType"] = np.where(mobile, "mobile", "desktop")

    df.drop(columns=["card", "DeviceInfo"]).to_csv(out_dir / "train_transaction.csv", index=False)
    identity.to_csv(out_dir / "train_identity.csv", index=False)
    return out_dir
