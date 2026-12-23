"""Build the enriched, causal Sparkov feature matrix (63 columns, Table 2 of the paper).

All card-level features use only strictly earlier transactions of the same card.
Window counts/sums and label-history features are causal as well; label-based
features use only labels of earlier transactions, as the causal target encodings in
fraudagent.features do.
"""
import os

import numpy as np
import pandas as pd

from fraudagent.features import (ENRICH_FEATURES, FEATURES, RAW_NEEDED,
                                 _causal_target_encoding, build_features, haversine)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(DATA, "sparkov_enriched.parquet")
WINDOWS = (("1h", 3600), ("6h", 6 * 3600), ("24h", 86400), ("7d", 7 * 86400))


def load_raw():
    parts = []
    for name, tag in (("fraudTrain.csv", "tv"), ("fraudTest.csv", "test")):
        d = pd.read_csv(os.path.join(DATA, name))
        d = d.drop(columns=[c for c in d.columns if c.startswith("Unnamed")], errors="ignore")
        d["part"] = tag
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["_row_id"] = np.arange(len(df), dtype=np.int64)
    return df


def add_card_features(df):
    df = df.sort_values(["cc_num", "unix_time", "_row_id"], kind="mergesort").reset_index(drop=True)
    df["is_night"] = df["hour"].isin([22, 23, 0, 1, 2, 3]).astype(np.int8)
    g = df.groupby("cc_num", sort=False)
    t = df["unix_time"].to_numpy()
    amt = df["amt"].to_numpy()

    n_prev = g.cumcount().to_numpy(dtype=np.int64)
    df["card_age_days"] = (t - g["unix_time"].transform("first").to_numpy()) / 86400.0
    df["prev_amt"] = g["amt"].shift(1).fillna(0.0).to_numpy()
    df["amt_ratio_prev"] = amt / (df["prev_amt"].to_numpy() + 1.0)
    df["log_amt_ratio_prev"] = np.log1p(df["amt_ratio_prev"].to_numpy())

    # expanding card amount statistics
    s1 = g["amt"].cumsum().to_numpy() - amt
    s2 = (df["amt"] ** 2).groupby(df["cc_num"], sort=False).cumsum().to_numpy() - amt ** 2
    mean = np.where(n_prev > 0, s1 / np.maximum(n_prev, 1), 0.0)
    var = np.where(n_prev > 1, s2 / np.maximum(n_prev, 1) - mean ** 2, 0.0)
    df["card_amt_mean_prev"] = mean
    df["card_amt_std_prev"] = np.sqrt(np.clip(var, 0, None))
    df["card_amt_max_prev"] = g["amt"].cummax().shift(1).fillna(0.0).to_numpy()
    df["amt_over_mean"] = amt / (mean + 1.0)
    df["amt_over_max"] = amt / (df["card_amt_max_prev"].to_numpy() + 1.0)

    # expanding card time/hour profile
    df["card_hour_mean_prev"] = np.where(n_prev > 0, (g["hour"].cumsum().to_numpy() - df["hour"].to_numpy()) / np.maximum(n_prev, 1), 12.0)
    dev = np.abs(df["hour"].to_numpy() - df["card_hour_mean_prev"].to_numpy())
    df["card_hour_dev"] = np.minimum(dev, 24 - dev)
    df["card_night_share_prev"] = np.where(n_prev > 0, (g["is_night"].cumsum().to_numpy() - df["is_night"].to_numpy()) / np.maximum(n_prev, 1), 0.0)

    # previous amount sums / counts inside windows (strictly earlier rows)
    for name, w in WINDOWS:
        out_sum = np.zeros(len(df))
        out_cnt = np.zeros(len(df), dtype=np.int64)
        for _, idx in g.indices.items():
            idx = np.sort(idx)
            tt = t[idx]
            aa = amt[idx]
            pref = np.concatenate([[0.0], np.cumsum(aa)])
            left = np.searchsorted(tt, tt - w, side="left")
            right = np.searchsorted(tt, tt, side="left")
            out_sum[idx] = pref[right] - pref[left]
            out_cnt[idx] = right - left
        df[f"prev_amt_sum_{name}"] = out_sum
        df[f"prev_amt_cnt_{name}"] = out_cnt

    # previous transaction on the same card in the same category / merchant
    for key, tag in (("category", "cat"), ("merchant", "mer")):
        grp = df.groupby(["cc_num", key], sort=False)
        prev_t = grp["unix_time"].shift(1)
        df[f"dt_prev_same_{tag}_h"] = ((df["unix_time"] - prev_t) / 3600.0).fillna(1e6).to_numpy()
        cnt = grp.cumcount().to_numpy(dtype=np.int64)
        df[f"n_same_{tag}_prev"] = cnt
        s = grp["amt"].cumsum().to_numpy() - amt
        df[f"amt_mean_same_{tag}_prev"] = np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0)
        df[f"amt_over_same_{tag}_mean"] = amt / (df[f"amt_mean_same_{tag}_prev"] + 1.0)

    # distinct entities seen before on the card
    for key, tag in (("merchant", "mer"), ("category", "cat"), ("state", "state")):
        first = (df.groupby(["cc_num", key], sort=False).cumcount() == 0).astype(np.int32)
        df[f"card_n_{tag}_prev"] = first.groupby(df["cc_num"], sort=False).cumsum().to_numpy() - first.to_numpy()
        df[f"is_new_{tag}_card"] = first.to_numpy()

    # ---- causal card-level label history (labels of earlier transactions only)
    y = df["is_fraud"].to_numpy()
    prev_fraud = np.zeros(len(df), dtype=np.int8)
    since_fraud_h = np.full(len(df), 1e6)
    n_since_fraud = np.zeros(len(df), dtype=np.int32)
    fraud_cnt = {name: np.zeros(len(df), dtype=np.int32) for name, _ in WINDOWS}
    fraud_cnt["30d"] = np.zeros(len(df), dtype=np.int32)
    card_fraud_rate = np.zeros(len(df))
    for _, idx in g.indices.items():
        idx = np.sort(idx)
        tt = t[idx]
        yy = y[idx]
        fts = tt[yy == 1]
        last_t, last_i = -1.0, -1
        cum_f = 0
        for k, p in enumerate(idx):
            prev_fraud[p] = int(k > 0 and yy[k - 1] == 1)
            if last_t > 0:
                since_fraud_h[p] = (tt[k] - last_t) / 3600.0
                n_since_fraud[p] = k - last_i
            else:
                n_since_fraud[p] = k
            for name, w in WINDOWS:
                fraud_cnt[name][p] = np.searchsorted(fts, tt[k], side="left") - np.searchsorted(fts, tt[k] - w, side="left")
            fraud_cnt["30d"][p] = np.searchsorted(fts, tt[k], side="left") - np.searchsorted(fts, tt[k] - 30 * 86400, side="left")
            card_fraud_rate[p] = cum_f / k if k > 0 else 0.0
            if yy[k] == 1:
                last_t, last_i = tt[k], k
                cum_f += 1
    df["prev_fraud"] = prev_fraud
    df["since_fraud_h"] = np.log1p(np.clip(since_fraud_h, 0, 1e6))
    df["n_since_fraud"] = n_since_fraud
    for name in fraud_cnt:
        df[f"fraud_cnt_{name}"] = fraud_cnt[name]
    df["card_fraud_rate_prev"] = card_fraud_rate

    # state / zip causal target encodings (static customer attributes)
    for key, name in (("state", "te_state"), ("zip", "te_zip"), ("job", "te_job")):
        enc = _causal_target_encoding(df, key)
        if enc is not None:
            df[name] = enc

    # simple amount-shape and calendar interactions
    df["amt_is_round"] = (np.abs(amt - np.round(amt)) < 1e-9).astype(np.int8)
    df["amt_frac"] = amt - np.floor(amt)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7.0)
    df["is_weekend"] = (df["dow"] >= 5).astype(np.int8)
    df["amt_x_night"] = np.log1p(amt) * df["is_night"]
    df["log_amt_x_night"] = df["log_amt"] * df["is_night"]

    # identifiers as categorical codes for tree models
    for col, name in (("merchant", "merchant_code"), ("state", "state_code"), ("zip", "zip_code")):
        df[name] = pd.factorize(df[col], sort=True)[0].astype(np.int32)
    return df


def build(force=False):
    if os.path.exists(CACHE) and not force:
        print("cache exists:", CACHE)
        return CACHE
    raw = load_raw()
    print("raw", len(raw))
    df = build_features(raw.copy())
    print("base features built", df.shape)
    df = add_card_features(df)
    print("card features built", df.shape)
    # compact dtypes
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
        elif df[c].dtype == np.int64:
            df[c] = df[c].astype(np.int32)
    df.to_parquet(CACHE, index=False)
    print("wrote", CACHE, df.shape)
    return CACHE


def split_masks(df, cfg=None, protocol="temporal"):
    ts = pd.to_datetime(df["trans_date_trans_time"])
    if protocol == "temporal":
        train_end = pd.Timestamp("2020-01-01")
        tv = df["part"] == "tv"
        train = (tv & (ts < train_end)).to_numpy()
        val = (tv & (ts >= train_end)).to_numpy()
        test = (df["part"] == "test").to_numpy()
        mid = df.loc[val, "unix_time"].median()
        val_cal = val & (df["unix_time"] < mid).to_numpy()
        val_thr = val & (df["unix_time"] >= mid).to_numpy()
        return train, val_cal, val_thr, test
    if protocol == "random":
        from sklearn.model_selection import train_test_split
        idx = np.arange(len(df))
        strat = df["is_fraud"].to_numpy() * 2 + (df["part"] == "test").to_numpy()
        tr_idx, rest = train_test_split(idx, test_size=0.30, random_state=7, stratify=strat)
        rest2, te_idx = train_test_split(rest, test_size=0.5, random_state=7,
                                         stratify=strat[rest])
        tr_idx2, va_idx = train_test_split(tr_idx, test_size=0.15, random_state=7,
                                           stratify=strat[tr_idx])
        masks = [np.zeros(len(df), bool) for _ in range(4)]
        masks[0][tr_idx2] = True
        masks[1][va_idx] = True
        masks[2][va_idx] = True
        masks[3][te_idx] = True
        return tuple(masks)
    raise ValueError(protocol)


if __name__ == "__main__":
    import sys
    build(force="--force" in sys.argv)
