"""Scope-locked, read-only tools.

A tool object is bound to ONE transaction.  It can see only that card's earlier
transactions (strictly before the transaction's timestamp), never labels, never
other cards.  The agent therefore cannot leak the answer or browse the database."""
import numpy as np
import pandas as pd

from .features import haversine

TOOL_DOC = {
    "recent_transactions": "Last few earlier transactions on this card (amount, category, hours ago, km from the current merchant).",
    "velocity": "How many earlier transactions this card made in the last 1h, 6h, 24h and 7d, and the amount spent in 24h.",
    "geo_check": "Distance and elapsed time since the card's previous transaction, implied travel speed, distance of the merchant from the cardholder's home.",
    "amount_profile": "This amount against the card's own history (mean, std, max, z-score) and against typical amounts in the same category.",
    "merchant_profile": "How often this merchant and this card-merchant pair were seen before the current transaction.",
}

RISK_TOOL_DOC = {
    "merchant_risk": "Share of this merchant's *earlier* transactions that were confirmed fraud (smoothed, past labels only).",
    "device_risk": "Share of this device's *earlier* transactions that were confirmed fraud (smoothed, past labels only).",
}


class FeatureStore:
    def __init__(self, df: pd.DataFrame, train_mask: np.ndarray, risk_tools: bool = False):
        """df: output of build_features for ALL splits, sorted by (cc_num, unix_time)."""
        self.df = df
        self.risk_tools = risk_tools
        self.by_card = {k: v for k, v in df.groupby("cc_num", sort=False).indices.items()}
        pos = np.zeros(len(df), dtype=int)
        for idx in self.by_card.values():
            pos[idx] = np.arange(len(idx))
        self.pos_in_card = pos
        tr = df[train_mask]
        self.cat_amts = {c: np.sort(g["amt"].to_numpy()) for c, g in tr.groupby("category")}
        # merchant counts need a global time order; _row_id breaks timestamp ties
        if "_row_id" in df.columns:
            order = np.lexsort((df["_row_id"].to_numpy(), df["unix_time"].to_numpy()))
        else:
            order = np.argsort(df["unix_time"].to_numpy(), kind="stable")
        self.order = order
        cnt = np.zeros(len(df), dtype=int)
        cnt[order] = df.iloc[order].groupby("merchant", sort=False).cumcount().to_numpy()
        self.merch_prev_n = cnt
        self.card_merch_prev = df.groupby(["cc_num", "merchant"], sort=False).cumcount().to_numpy()
        if risk_tools:
            self.merch_risk = self._causal_rate("merchant")
            if "device_code" in df.columns:
                self.device_risk = self._causal_rate("device_code")
                dcnt = np.zeros(len(df), dtype=int)
                dcnt[order] = df.iloc[order].groupby("device_code", sort=False).cumcount().to_numpy()
                self.device_prev_n = dcnt
            else:
                self.device_risk = None
                self.device_prev_n = None

    def _causal_rate(self, key, alpha=20.0):
        """Smoothed fraud rate from strictly earlier transactions (past labels only)."""
        sdf = self.df.iloc[self.order]
        y = sdf["is_fraud"].to_numpy(dtype=float)
        g = sdf.groupby(key, sort=False)
        cnt_before = g.cumcount().to_numpy(dtype=float)
        fraud_before = g["is_fraud"].cumsum().to_numpy(dtype=float) - y
        prior = np.concatenate([[y.mean()], np.cumsum(y)[:-1]]) / np.maximum(
            1.0, np.arange(1, len(y) + 1))
        rate = (fraud_before + prior * alpha) / (cnt_before + alpha)
        out = np.zeros(len(self.df))
        out[self.order] = rate
        return out


class CaseTools:
    def __init__(self, store: FeatureStore, i: int):
        self.s, self.i = store, i
        self.row = store.df.iloc[i]
        card_idx = store.by_card[self.row["cc_num"]]
        self.prior = card_idx[: store.pos_in_card[i]]          # strictly earlier rows of this card
        self.log = []

    # -- helpers -----------------------------------------------------------
    def _r(self, d):
        return {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                for k, v in d.items()}

    def call(self, name, args=None):
        if name not in TOOL_DOC and name not in RISK_TOOL_DOC:
            res = {"error": f"unknown tool '{name}'. Available: "
                            f"{sorted(list(TOOL_DOC) + (list(RISK_TOOL_DOC) if self.s.risk_tools else []))}"}
        elif name in RISK_TOOL_DOC and not self.s.risk_tools:
            res = {"error": f"tool '{name}' is not available"}
        else:
            res = self._r(getattr(self, "t_" + name)())
        self.log.append({"tool": name, "result": res})
        return res

    # -- tools ---------------------------------------------------------------
    def t_recent_transactions(self):
        r, df = self.row, self.s.df
        idx = self.prior[-5:][::-1]
        items = []
        for j in idx:
            q = df.iloc[j]
            items.append({"hours_ago": round((r.unix_time - q.unix_time) / 3600, 2),
                          "category": q.category, "amt": round(float(q.amt), 2),
                          "km_from_here": round(float(haversine(q.merch_lat, q.merch_long,
                                                                r.merch_lat, r.merch_long)), 1)})
        out = {"n": len(items), "items": items}
        if items:
            out.update(last_amt=items[0]["amt"], last_hours_ago=items[0]["hours_ago"],
                       max_amt=max(x["amt"] for x in items))
        return out

    def t_velocity(self):
        r = self.row
        t = self.s.df["unix_time"].to_numpy()[self.prior]
        out = {}
        for name, w in (("c1h", 3600), ("c6h", 6 * 3600), ("c24h", 86400), ("c7d", 7 * 86400)):
            out[name] = int((t >= r.unix_time - w).sum())
        a = self.s.df["amt"].to_numpy()[self.prior]
        out["amt_24h"] = float(a[t >= r.unix_time - 86400].sum())
        return out

    def t_geo_check(self):
        r = self.row
        return {"d_prev_km": r.d_prev_km, "dt_prev_h": min(r.dt_prev_h, 24 * 365),
                "speed_kmh": r.speed_kmh, "dist_home_km": r.dist_home_km,
                "has_previous": int(len(self.prior) > 0)}

    def t_amount_profile(self):
        r = self.row
        a = self.s.df["amt"].to_numpy()[self.prior]
        peers = self.s.cat_amts.get(r.category, np.array([r.amt]))
        out = {"amt": r.amt, "n_prev": len(a), "amt_z": r.amt_z,
               "peer_percentile": 100.0 * np.searchsorted(peers, r.amt) / max(len(peers), 1),
               "cat_prev": int(r.cat_prev), "category": r.category}
        if len(a):
            out.update(card_mean=a.mean(), card_std=a.std(), card_max=a.max())
        return out

    def t_merchant_profile(self):
        return {"merch_prev_n": int(self.s.merch_prev_n[self.i]),
                "card_merchant_prev": int(self.s.card_merch_prev[self.i]),
                "category": self.row.category}

    def t_merchant_risk(self):
        return {"merchant_fraud_rate": float(self.s.merch_risk[self.i]),
                "merch_prev_n": int(self.s.merch_prev_n[self.i])}

    def t_device_risk(self):
        if self.s.device_risk is None:
            return {"error": "no device information for this dataset"}
        return {"device_fraud_rate": float(self.s.device_risk[self.i]),
                "device_prev_n": int(self.s.device_prev_n[self.i])}
