"""Local neural scorers trained on the Intel XPU (no external API).

FT-Transformer-style architecture: each scalar feature is embedded via a
per-feature linear layer (feature tokenizer), passed through a few transformer
blocks, and scored by an MLP head.  Categorical features (category_code,
chan_x_cat, hour_x_chan) use dedicated embeddings.
"""
import numpy as np
import torch
import torch.nn as nn

from .features import FEATURES

DEVICE = "xpu" if torch.xpu.is_available() else "cpu"


class FeatureTokenizer(nn.Module):
    def __init__(self, n_numeric, cat_cards, dim):
        super().__init__()
        self.numeric = nn.Linear(n_numeric, dim, bias=False) if n_numeric else None
        self.cat = nn.ModuleList([nn.Embedding(c, dim) for c in cat_cards])
        self.register_buffer("cat_offsets", torch.tensor([0], dtype=torch.long))

    def forward(self, x_num, x_cat_list):
        parts = []
        if self.numeric is not None and x_num is not None:
            parts.append(self.numeric(x_num))
        for emb, xc in zip(self.cat, x_cat_list):
            parts.append(emb(xc.long()))
        return torch.stack(parts, dim=1)          # (B, n_tokens, dim)


class Block(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(dim * 4, dim))

    def forward(self, h):
        a, _ = self.attn(self.norm1(h), self.norm1(h), self.norm1(h), need_weights=False)
        h = h + a
        return h + self.mlp(self.norm2(h))


class FTTransformer(nn.Module):
    def __init__(self, n_numeric, cat_cards, dim=96, depth=3, heads=8, dropout=0.1):
        super().__init__()
        self.tok = FeatureTokenizer(n_numeric, cat_cards, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([Block(dim, heads, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, x_num, x_cat_list):
        h = self.tok(x_num, x_cat_list)
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], dim=1)
        for b in self.blocks:
            h = b(h)
        return self.head(self.norm(h[:, 0])).squeeze(-1)


CATEGORICAL_FEATURES = ("category_code", "chan_x_cat", "hour_x_chan",
                        "channel_code", "currency_code", "device_code", "high_risk_mcc")


def _split_features(df, features):
    # neural nets do not benefit from the causal target encodings (they are
    # heavy-tailed empirical rates); GBMs keep them.
    feats = [f for f in features if not f.startswith("te_")]
    cat_names = [f for f in CATEGORICAL_FEATURES if f in feats]
    num_names = [f for f in feats if f not in cat_names]
    return num_names, cat_names


def _as_float(df, names):
    x = df[names].to_numpy(dtype=np.float32)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


class FTScorer:
    """Same fit/predict contract as Scorer, for use as scorer kind 'ftt'."""

    def __init__(self, seed=7, kind="ftt", features=None, dim=64, depth=2, epochs=20,
                 lr=3e-4, batch=2048, pos_weight=1.0, fp16=False):
        self.features = list(features or FEATURES)
        self.dim, self.depth, self.epochs = dim, depth, epochs
        self.lr, self.batch, self.pos_weight = lr, batch, pos_weight
        self.fp16 = fp16
        torch.manual_seed(seed)

    def _amp(self):
        import contextlib
        # FP16 autocast overflows in LayerNorm on the iGPU; FP32 is stable and
        # these models are small enough that the throughput cost is minor.
        if self.fp16:
            return torch.autocast(DEVICE, dtype=torch.float16)
        return contextlib.nullcontext()

    def fit(self, train, val, verbose=False):
        self.num_names, self.cat_names = _split_features(None, self.features)
        Xc_tr = [torch.tensor(train[c].to_numpy(dtype=np.int64)) for c in self.cat_names]
        y_tr = torch.tensor(train["is_fraud"].to_numpy(dtype=np.float32))
        Xc_va = [torch.tensor(val[c].to_numpy(dtype=np.int64)).to(DEVICE) for c in self.cat_names]
        y_va = torch.tensor(val["is_fraud"].to_numpy(dtype=np.float32)).to(DEVICE)
        Xc_tr_d = [t.to(DEVICE) for t in Xc_tr]

        # robust standardisation: quantile-normal transform fit on train handles
        # the heavy-tailed count/amount/velocity features that trees absorb natively
        from sklearn.preprocessing import QuantileTransformer
        n_q = min(1000, max(10, len(train) // 10))
        self.qt = QuantileTransformer(n_quantiles=n_q, output_distribution="normal",
                                      subsample=min(200000, len(train)), random_state=42)
        self.qt.fit(_as_float(train, self.num_names))
        Xn_tr = torch.tensor(self.qt.transform(_as_float(train, self.num_names)).astype(np.float32))
        Xn_va = torch.tensor(self.qt.transform(_as_float(val, self.num_names)).astype(np.float32)).to(DEVICE)
        Xn_tr = Xn_tr.to(DEVICE)
        y_tr = y_tr.to(DEVICE)
        cards = [int(train[c].max()) + 1 for c in self.cat_names]

        self.model = FTTransformer(len(self.num_names), cards, self.dim, self.depth).to(DEVICE)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        pos = torch.tensor(self.pos_weight, device=DEVICE)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pos)
        n = len(y_tr)
        from sklearn.metrics import average_precision_score
        # balanced mini-batch sampling: oversample the rare fraud class so the
        # transformer sees enough positives to learn from
        pos_idx = torch.nonzero(y_tr > 0.5).flatten()
        neg_idx = torch.nonzero(y_tr <= 0.5).flatten()
        best_ap, best_state = -1.0, None
        steps_per_epoch = max(1, n // self.batch)
        for ep in range(self.epochs):
            self.model.train()
            for _ in range(steps_per_epoch):
                p_idx = pos_idx[torch.randint(len(pos_idx), (self.batch // 8,))]
                n_idx = neg_idx[torch.randint(len(neg_idx), (self.batch - len(p_idx),))]
                idx = torch.cat([p_idx, n_idx]).to(DEVICE)
                xb = Xn_tr[idx]
                xc = [t[idx] for t in Xc_tr_d]
                yb = y_tr[idx]
                with self._amp():
                    logits = self.model(xb, xc)
                    loss = lossf(logits.float(), yb)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
            sched.step()
            self.model.eval()
            with torch.no_grad(), self._amp():
                pv = torch.sigmoid(self.model(Xn_va, Xc_va).float()).cpu().numpy()
            ap = average_precision_score(y_va.cpu().numpy(), pv)
            if verbose:
                print(f"  ftt ep{ep + 1}/{self.epochs} val_ap={ap:.4f}", flush=True)
            if ap > best_ap:
                best_ap = ap
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                best_pv = pv.copy()
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.best_val_ap = best_ap
        pv = np.nan_to_num(best_pv if best_state is not None else pv, nan=0.0)

        # Platt calibration on val: logistic regression on the logit of the raw
        # score.  Unlike isotonic, this extrapolates smoothly for test scores
        # outside the validation range (the NN's outputs are tightly compressed).
        from sklearn.linear_model import LogisticRegression
        eps = 1e-7
        self._platt = LogisticRegression(C=1e6)
        self._platt.fit(np.log(np.clip(pv, eps, 1 - eps) /
                               np.clip(1 - pv, eps, 1 - eps)).reshape(-1, 1),
                        y_va.cpu().numpy())
        return self

    def predict(self, df):
        self.model.eval()
        Xn = torch.tensor(self.qt.transform(_as_float(df, self.num_names)).astype(np.float32)).to(DEVICE)
        Xc = [torch.tensor(df[c].to_numpy(dtype=np.int64)).to(DEVICE) for c in self.cat_names]
        out = np.zeros(len(df), dtype=np.float64)
        with torch.no_grad(), self._amp():
            for i in range(0, len(df), 65536):
                logits = self.model(Xn[i:i + 65536], [c[i:i + 65536] for c in Xc])
                out[i:i + 65536] = torch.sigmoid(logits.float()).cpu().numpy()
        out = np.nan_to_num(out, nan=0.0)
        eps = 1e-7
        z = np.log(np.clip(out, eps, 1 - eps) / np.clip(1 - out, eps, 1 - eps))
        return self._platt.predict_proba(z.reshape(-1, 1))[:, 1]



