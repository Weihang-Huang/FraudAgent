"""Per-card transaction-sequence scorer (local only, no API).

Each transaction is scored from two streams:
  * a GRU over the card's previous N transactions (causal: strictly earlier rows
    plus the current one), and
  * the tabular feature vector used by the GBM scorers.
Both are fused by an MLP head.  Sequences are built per card from the
timestamp-sorted frame, so no future information can enter the model.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .features import FEATURES

DEVICE = "xpu" if torch.xpu.is_available() else "cpu"

SEQ_FEATURES = ["log_amt", "hour", "dow", "dist_home_km", "dt_prev_h",
                "speed_kmh", "c24h", "c7d", "amt_z", "category_code"]
SEQ_N = 32  # history window length


class SeqModel(nn.Module):
    def __init__(self, n_seq, n_tab, cat_cards, hidden=64, emb=32, dim=64):
        super().__init__()
        self.gru = nn.GRU(n_seq, hidden, batch_first=True)
        self.seq_proj = nn.Sequential(nn.Linear(hidden, emb), nn.GELU())
        self.tab = nn.Sequential(nn.Linear(n_tab, dim), nn.GELU())
        self.cat = nn.ModuleList([nn.Embedding(c, 16) for c in cat_cards])
        cat_dim = 16 * len(cat_cards)
        self.head = nn.Sequential(
            nn.Linear(dim + emb + cat_dim, dim), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(dim, 1))

    def forward(self, win, tab, cats):
        h, _ = self.gru(win)
        s = self.seq_proj(h[:, -1])
        t = self.tab(tab)
        parts = [t, s] + [e(c) for e, c in zip(self.cat, cats)]
        return self.head(torch.cat(parts, dim=1)).squeeze(-1)


def _windows(x, n):
    """(T, F) -> (T, n, F) causal windows ending at each row (zero padded)."""
    T, F = x.shape
    pad = np.zeros((n - 1, F), dtype=np.float32)
    xp = np.concatenate([pad, x], axis=0)
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(xp, (n, F))[:, 0].transpose(0, 1, 2) if False else \
        np.stack([xp[i:i + n] for i in range(T)], axis=0)


class SeqScorer:
    """Same fit/predict contract as Scorer, for scorer kind 'seq'."""

    def __init__(self, seed=7, kind="seq", features=None, hidden=64, emb=32, dim=64,
                 epochs=12, lr=3e-4, n_seq=SEQ_N, batch_rows=16384, pos_weight=20.0):
        self.features = list(features or FEATURES)
        self.hidden, self.emb, self.dim = hidden, emb, dim
        self.epochs, self.lr = epochs, lr
        self.n_seq, self.batch_rows, self.pos_weight = n_seq, batch_rows, pos_weight
        torch.manual_seed(seed)

    # ---- data plumbing -------------------------------------------------------
    def _prep(self, df):
        # rows arrive timestamp-ordered per card (build_features sorts); group
        # indices are therefore already in causal order.
        feats = [f for f in self.features if not f.startswith("te_")]
        self.cat_names = [f for f in ("category_code", "chan_x_cat", "hour_x_chan")
                          if f in feats]
        self.num_names = [f for f in feats if f not in self.cat_names]
        seq_cols = [c for c in SEQ_FEATURES if c in df.columns]
        self.seq_cols = seq_cols
        xs = self.qt_seq.transform(np.nan_to_num(df[seq_cols].to_numpy(np.float32), nan=0.0))
        xt = self.qt_tab.transform(np.nan_to_num(df[self.num_names].to_numpy(np.float32), nan=0.0))
        cards = {}
        for cid, pos in df.groupby("cc_num", sort=False).indices.items():
            pos = np.sort(pos)
            cards[cid] = (pos, torch.tensor(xs[pos], dtype=torch.float32),
                          torch.tensor(xt[pos], dtype=torch.float32),
                          torch.tensor(df["is_fraud"].to_numpy()[pos], dtype=torch.float32),
                          [torch.tensor(df[c].to_numpy(np.int64)[pos]) for c in self.cat_names])
        return df, cards

    def _fit_qt(self, df):
        from sklearn.preprocessing import QuantileTransformer
        seq_cols = [c for c in SEQ_FEATURES if c in df.columns]
        tab_cols = [f for f in self.features
                    if f not in ("category_code", "chan_x_cat", "hour_x_chan")
                    and not f.startswith("te_")]
        n_q = min(1000, max(10, len(df) // 10))

        def make():
            return QuantileTransformer(n_quantiles=n_q, output_distribution="normal",
                                       subsample=min(200000, len(df)), random_state=42)

        self.qt_seq, self.qt_tab = make(), make()
        self.qt_seq.fit(np.nan_to_num(df[seq_cols].to_numpy(np.float32), nan=0.0))
        self.qt_tab.fit(np.nan_to_num(df[tab_cols].to_numpy(np.float32), nan=0.0))

    # ---- training ------------------------------------------------------------
    def fit(self, train, val, verbose=False):
        self._fit_qt(train)
        self.tab_cols = [f for f in self.features
                         if f not in ("category_code", "chan_x_cat", "hour_x_chan")
                         and not f.startswith("te_")]
        _, cards = self._prep(train)
        _, vcards = self._prep(val)
        cat_cards = [int(train[c].max()) + 1 for c in self.cat_names]
        self.model = SeqModel(len(self.seq_cols), len(self.tab_cols), cat_cards,
                              self.hidden, self.emb, self.dim).to(DEVICE)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(self.pos_weight, device=DEVICE))
        from sklearn.metrics import average_precision_score
        ids = list(cards)
        best_ap, best_state, best_pv = -1.0, None, None
        for ep in range(self.epochs):
            self.model.train()
            np.random.shuffle(ids)
            buf_win, buf_tab, buf_cat, buf_y = [], [], [], []
            buf_n = 0

            def flush():
                nonlocal buf_win, buf_tab, buf_cat, buf_y, buf_n
                if not buf_y:
                    return
                win = torch.cat(buf_win).to(DEVICE)
                tab = torch.cat(buf_tab).to(DEVICE)
                cats = [torch.cat([bc[j] for bc in buf_cat]).to(DEVICE)
                        for j in range(len(self.cat_names))]
                y = torch.cat(buf_y).to(DEVICE)
                logits = self.model(win, tab, cats)
                loss = lossf(logits, y)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                buf_win, buf_tab, buf_cat, buf_y, buf_n = [], [], [], [], 0

            for cid in ids:
                pos, xs, xt, y, cats = cards[cid]
                win = torch.tensor(_windows(xs.numpy(), self.n_seq))
                buf_win.append(win)
                buf_tab.append(xt)
                buf_cat.append(cats)
                buf_y.append(y)
                buf_n += len(y)
                if buf_n >= self.batch_rows:
                    flush()
            flush()
            sched.step()
            pv = self._raw_predict_cards(vcards)
            yv = np.concatenate([v[3].numpy() for v in vcards.values()])
            ap = average_precision_score(yv, pv)
            if verbose:
                print(f"  seq ep{ep + 1}/{self.epochs} val_ap={ap:.4f}", flush=True)
            if ap > best_ap:
                best_ap = ap
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                best_pv = pv.copy()
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.best_val_ap = best_ap
        pv = np.nan_to_num(best_pv, nan=0.0)
        from sklearn.linear_model import LogisticRegression
        eps = 1e-7
        self._platt = LogisticRegression(C=1e6)
        self._platt.fit(np.log(np.clip(pv, eps, 1 - eps) /
                               np.clip(1 - pv, eps, 1 - eps)).reshape(-1, 1),
                        np.concatenate([v[3].numpy() for v in vcards.values()]))
        return self

    def _raw_predict_cards(self, cards):
        self.model.eval()
        out = {}
        with torch.no_grad():
            for cid, (pos, xs, xt, y, cats) in cards.items():
                win = torch.tensor(_windows(xs.numpy(), self.n_seq)).to(DEVICE)
                logits = self.model(win, xt.to(DEVICE), [c.to(DEVICE) for c in cats])
                out[cid] = torch.sigmoid(logits.float()).cpu().numpy()
        return np.concatenate([out[c] for c in cards])

    def predict(self, df):
        _, cards = self._prep(df)
        out = np.zeros(len(df), dtype=np.float64)
        with torch.no_grad():
            for cid, (pos, xs, xt, y, cats) in cards.items():
                win = torch.tensor(_windows(xs.numpy(), self.n_seq)).to(DEVICE)
                logits = self.model(win, xt.to(DEVICE), [c.to(DEVICE) for c in cats])
                out[pos] = torch.sigmoid(logits.float()).cpu().numpy()
        eps = 1e-7
        z = np.log(np.clip(out, eps, 1 - eps) / np.clip(1 - out, eps, 1 - eps))
        return self._platt.predict_proba(z.reshape(-1, 1))[:, 1]

