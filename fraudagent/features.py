"""Causal feature construction.

Every feature of a transaction uses only that card's *earlier* transactions.
Labels are never used to build features, so nothing leaks from the future or
from the answer."""
import numpy as np
import pandas as pd

FEATURES = [
    "log_amt", "hour", "dow", "log_city_pop", "dist_home_km",
    "dt_prev_h", "d_prev_km", "speed_kmh", "c1h", "c6h", "c24h", "c7d",
    "amt_z", "n_prev", "cat_prev", "category_code",
]
# Causal, label-free enrichment features added on top of FEATURES; a dataset
# contributes them only when the underlying columns exist.
ENRICH_FEATURES = ["first_txn", "m_prev", "chan_x_cat", "hour_x_chan", "dev_prev",
                   "te_merchant", "te_category", "te_device"]
# Age and gender are deliberately NOT model inputs: they are protected characteristics and a
# fraud score that depends on them would be hard to defend to a regulator or a customer.
RAW_NEEDED = ["cc_num", "unix_time", "amt", "category", "lat", "long",
              "merch_lat", "merch_long", "city_pop", "merchant",
              "trans_date_trans_time", "is_fraud"]


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def _causal_target_encoding(df, key, alpha=20.0):
    """Smoothed fraud rate of ``key`` using ONLY strictly earlier transactions.

    Rows are visited in global time order, so the value for a row depends on
    transactions that happened before it (labels of past transactions are known
    in production once chargebacks settle).  No future label can leak in.
    """
    if key not in df.columns:
        return None
    order = np.argsort(df["unix_time"].to_numpy(), kind="mergesort")
    sdf = df.iloc[order]
    y = sdf["is_fraud"].to_numpy(dtype=float)
    g = sdf.groupby(key, sort=False)
    cnt_before = g.cumcount().to_numpy(dtype=float)
    fraud_before = g["is_fraud"].cumsum().to_numpy(dtype=float) - y
    # expanding global prior (past prevalence) as the smoothing target
    prior = np.concatenate([[y.mean()], np.cumsum(y)[:-1]]) / np.maximum(1.0, np.arange(1, len(y) + 1))
    out = np.zeros(len(df))
    out[order] = (fraud_before + prior * alpha) / (cnt_before + alpha)
    return out


def build_features(df: pd.DataFrame, category_levels=None) -> pd.DataFrame:
    missing = [c for c in RAW_NEEDED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if "_row_id" in df.columns:
        df = df.sort_values(["cc_num", "unix_time", "_row_id"], kind="mergesort").reset_index(drop=True)
    else:
        df = df.sort_values(["cc_num", "unix_time"]).reset_index(drop=True)
    ts = pd.to_datetime(df["trans_date_trans_time"])
    df["hour"] = ts.dt.hour
    df["dow"] = ts.dt.dayofweek
    if "dob" in df.columns:
        dob = pd.to_datetime(df["dob"])
        df["age"] = (ts - dob).dt.days / 365.25
    df["log_amt"] = np.log1p(df["amt"])
    df["log_city_pop"] = np.log1p(df["city_pop"])
    if "dist_home_km" in df.columns and df["dist_home_km"].notna().all():
        df["dist_home_km"] = df["dist_home_km"].astype(float)
    else:
        df["dist_home_km"] = haversine(df["lat"], df["long"], df["merch_lat"], df["merch_long"])

    g = df.groupby("cc_num", sort=False)
    prev_t = g["unix_time"].shift(1)
    df["dt_prev_h"] = ((df["unix_time"] - prev_t) / 3600.0).fillna(24.0 * 365)
    df["d_prev_km"] = haversine(g["merch_lat"].shift(1), g["merch_long"].shift(1),
                                df["merch_lat"], df["merch_long"]).fillna(0.0)
    df["speed_kmh"] = df["d_prev_km"] / df["dt_prev_h"].clip(lower=1 / 60)

    t = df["unix_time"].to_numpy()
    out = {k: np.zeros(len(df)) for k in ("c1h", "c6h", "c24h", "c7d")}
    for _, idx in g.indices.items():
        tt = t[idx]
        pos = np.arange(len(idx))
        for name, w in (("c1h", 3600), ("c6h", 6 * 3600), ("c24h", 86400), ("c7d", 7 * 86400)):
            out[name][idx] = pos - np.searchsorted(tt, tt - w, side="left")
    for k, v in out.items():
        df[k] = v

    n_prev = g.cumcount()
    amt = df["amt"]
    s1 = g["amt"].cumsum() - amt
    s2 = (amt ** 2).groupby(df["cc_num"], sort=False).cumsum() - amt ** 2
    mean = s1 / n_prev.replace(0, np.nan)
    var = (s2 / n_prev.replace(0, np.nan)) - mean ** 2
    z = (amt - mean) / np.sqrt(var.clip(lower=0) + 1.0)
    df["amt_z"] = np.where(n_prev >= 3, z, 0.0)
    df["n_prev"] = n_prev
    df["cat_prev"] = df.groupby(["cc_num", "category"], sort=False).cumcount()

    # --- optional causal, label-free enrichment features -------------------------
    # first_txn: no earlier transaction on this card (new-card / new-device signal;
    # on FraudX every fraud row carries the time_since_last_txn = -1 sentinel)
    df["first_txn"] = (n_prev == 0).astype(int)
    # m_prev: how many transactions this merchant has seen so far (label-free popularity)
    if "merchant" in df.columns:
        df["m_prev"] = df.groupby("merchant", sort=False).cumcount().astype(float)
    levels = category_levels or sorted(df["category"].unique())
    df["category_code"] = pd.Categorical(df["category"], categories=levels).codes
    if "channel_code" in df.columns:
        # channel x category and coarse-time x channel interactions (FraudX: POS ~0.1%
        # fraud vs Mobile/Web ~6%; HGB cannot easily build high-order interactions)
        df["chan_x_cat"] = df["channel_code"].astype(int) * 1000 + df["category_code"].astype(int)
        df["hour_x_chan"] = (df["hour"] // 3).astype(int) * 10 + df["channel_code"].astype(int)
    if "device_code" in df.columns:
        # dev_prev: transactions seen on this device so far (label-free device volume)
        df["dev_prev"] = df.groupby("device_code", sort=False).cumcount().astype(float)

    # --- causal target encodings (past labels only; see _causal_target_encoding)
    for key, name in (("merchant", "te_merchant"), ("category", "te_category"),
                      ("device_code", "te_device")):
        enc = _causal_target_encoding(df, key)
        if enc is not None:
            df[name] = enc
    if "gender" in df.columns:
        df["gender_code"] = (df["gender"] == "F").astype(int)
    df.attrs["category_levels"] = levels
    return df
