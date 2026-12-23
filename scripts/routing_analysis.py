"""Exact two-threshold routing search (Algorithm 4), policy comparison and q x r grids.

Solves the constrained routing problem on the validation rows for a grid of investigator
qualities (q, r), review costs and referral budgets, evaluates the frozen policies on the
test rows, and writes results/routing/policies_model.json.  Requires the calibrated score
file results/routing/scores_val_test.npz and the enriched Sparkov table
(data/sparkov_enriched.parquet, or set SPARKOV_PARQUET).

Usage: python scripts/routing_analysis.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fraudagent.datasets import sparkov_random_splits  # noqa: E402

SPARKOV_PARQUET = os.environ.get("SPARKOV_PARQUET", os.path.join(ROOT, "data", "sparkov_enriched.parquet"))
Z = np.load(os.path.join(ROOT, "results", "routing", "scores_val_test.npz"))
P_V, Y_V, A_V = Z["p_val"], Z["y_val"], Z["amt_val"]
P_T, Y_T, A_T = Z["p_test"], Z["y_test"], Z["amt_test"]

C_B, C_C, C_A = 10.0, 2.0, 0.05
PI = 0.95
Q0, R0, CH0 = 0.55, 0.10, 2.0
LO_H, HI_H = 0.043478260869565216, 0.548833690899954
T_EXEC = 0.09859154929577464


class Sample:
    def __init__(self, p, y, a, c_flag=C_B, c_rev=C_C):
        self.p, self.y, self.a = p, y, a          # original order
        self.n = len(p)
        self.f_flag = c_flag * (1 - p)
        self.f_rev = c_rev * (1 - p)
        order = np.argsort(p, kind="mergesort")   # sorted view for the search
        self.ps, self.ys, self.a_s = p[order], y[order], a[order]
        self.cum_ya = np.r_[0.0, np.cumsum(self.ys * self.a_s)]
        self.cum_pa = np.r_[0.0, np.cumsum(self.ps * self.a_s)]
        self.cum_ff = np.r_[0.0, np.cumsum(c_flag * (1 - self.ps))]
        self.cum_fr = np.r_[0.0, np.cumsum(c_rev * (1 - self.ps))]
        self.cum_y = np.r_[0, np.cumsum(self.ys)]
        _, first = np.unique(self.ps, return_index=True)
        self.bounds = np.r_[first, self.n]
        self.vals = np.unique(self.ps)

    def cost(self, i, j, q, r, c_h):
        return float(self.cum_ya[i] + (C_A + c_h) * (j - i)
                     + (1 - q) * (self.cum_pa[j] - self.cum_pa[i])
                     + r * (self.cum_fr[j] - self.cum_fr[i])
                     + (self.cum_ff[self.n] - self.cum_ff[j]))

    def at(self, lo, hi):
        i = int(np.searchsorted(self.ps, lo, side="left"))
        j = int(np.searchsorted(self.ps, hi, side="left"))
        return i, j


def optimise(sample, q, r, c_h, beta, pi):
    n = sample.n
    best = (np.inf, None, None)
    for i in sample.bounds:
        for j in sample.bounds:
            if j < i or (j - i) / n > beta + 1e-12:
                continue
            flag_n = n - j
            if flag_n > 0 and pi > 0:
                if (sample.cum_y[n] - sample.cum_y[j]) / flag_n < pi:
                    continue
            c = sample.cost(i, j, q, r, c_h)
            if c < best[0]:
                best = (c, i, j)
    if best[1] is None:
        return None
    _, i, j = best
    return dict(val_cost=best[0], i=int(i), j=int(j),
                lo=float(sample.ps[i]) if i < n else 1.01,
                hi=float(sample.ps[j]) if j < n else 1.01,
                refer_share=float((j - i) / n))


def per_case_cost(sample, lo, hi, q, r, c_h):
    """Expected cost of each case under the band policy (model-based)."""
    p, y, a = sample.p, sample.y, sample.a
    approved = p < lo
    referred = (p >= lo) & (p < hi)
    flagged = p >= hi
    out = np.zeros(sample.n)
    out[approved & (y == 1)] = a[approved & (y == 1)]
    out[referred] = (C_A + c_h) + (1 - q) * p[referred] * a[referred] + r * sample.f_rev[referred]
    out[flagged] = sample.f_flag[flagged]
    return out


def per_case_cost_two(p, y, a, c_flag):
    flag = p * a > c_flag * (1 - p)
    out = np.zeros(len(p))
    out[(~flag) & (y == 1)] = a[(~flag) & (y == 1)]
    out[flag & (y == 0)] = c_flag * (1 - p[flag & (y == 0)])
    return out, flag


def metrics(cost, flag, y, a):
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(cost=float(cost.sum()), missed=float(a[(~flag) & (y == 1)].sum()),
                precision=pr, recall=rc, f1=2 * pr * rc / max(pr + rc, 1e-12),
                awr=float(a[flag & (y == 1)].sum() / a[y == 1].sum()),
                false_blocks=int(fp), n_flag=int(flag.sum()))


def bootstrap_card(policy_cost, base_cost, cards, reps=1000, seed=7):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(cards, return_inverse=True)
    n = len(uniq)
    sums_p = np.zeros(n)
    sums_b = np.zeros(n)
    np.add.at(sums_p, inv, policy_cost)
    np.add.at(sums_b, inv, base_cost)
    diffs = np.empty(reps)
    for k in range(reps):
        idx = rng.integers(0, n, n)
        diffs[k] = sums_p[idx].sum() - sums_b[idx].sum()
    return dict(mean=float(diffs.mean()), lo=float(np.percentile(diffs, 2.5)),
                hi=float(np.percentile(diffs, 97.5)))


def main():
    val = Sample(P_V, Y_V, A_V)
    tst = Sample(P_T, Y_T, A_T)

    # card ids for the test rows, in the same order as p_test
    df = pd.read_parquet(SPARKOV_PARQUET,
                         columns=["cc_num", "is_fraud", "amt", "part"])
    _, _, _, te = sparkov_random_splits(df, 7)
    cards = df.loc[te, "cc_num"].to_numpy()
    assert len(cards) == tst.n, (len(cards), tst.n)
    rows = df.index.to_numpy()[te]

    # policies
    pol = {}
    pol["heuristic_band"] = dict(lo=LO_H, hi=HI_H)
    for name, beta in (("optimised_beta3", 0.03), ("optimised_beta025", 0.0025)):
        o = optimise(val, Q0, R0, CH0, beta, PI)
        pol[name] = dict(lo=o["lo"], hi=o["hi"], val_cost=o["val_cost"])
    st = optimise(val, Q0, R0, CH0, beta=0.0, pi=0.0)
    pol["single_threshold"] = dict(lo=st["lo"], hi=st["lo"], val_cost=st["val_cost"])

    ac_cost_case, ac_flag = per_case_cost_two(P_T, Y_T, A_T, C_B)
    ac = metrics(ac_cost_case, ac_flag, Y_T, A_T)

    out = {"params": dict(c_b=C_B, c_c=C_C, c_a=C_A, pi=PI, q0=Q0, r0=R0, c_h0=CH0),
           "n_val": val.n, "n_test": tst.n, "distinct_val_scores": len(val.vals),
           "amount_conditioned": ac, "policies": []}

    for name, th in pol.items():
        lo, hi = th["lo"], th["hi"]
        cost = per_case_cost(tst, lo, hi, Q0, R0, CH0)
        flag = tst.p >= hi
        m = metrics(cost, flag, Y_T, A_T)
        m.update(name=name, lo=lo, hi=hi,
                 referral_share=float(((tst.p >= lo) & (tst.p < hi)).mean()),
                 referral_n=int(((tst.p >= lo) & (tst.p < hi)).sum()))
        m["bootstrap_vs_ac"] = bootstrap_card(cost, ac_cost_case, cards)
        out["policies"].append(m)
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()
                     if k != "bootstrap_vs_ac"}, m["bootstrap_vs_ac"])

    out["amount_conditioned"]["bootstrap_vs_ac"] = dict(mean=0.0, lo=0.0, hi=0.0)

    # ---- observed replay of the band policies (B5 decisions, three repeats)
    runs = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "agent_full_band", "run*", "predictions.jsonl"))):
        d = {}
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            t = r.get("tools") or {}
            fin = t.get("final") or {}
            v = t.get("verifier") or {}
            dec = fin.get("decision") if (v.get("accepted") or fin.get("decision")) else None
            if dec is None and isinstance(fin, dict):
                dec = fin.get("decision")
            if dec is None:
                dec = "block" if r["p"] >= T_EXEC else "approve"
            d[r["row"]] = dec
        runs.append(d)

    def replay(lo, hi):
        costs, qs, rs, mix = [], [], [], []
        for d in runs:
            cost = 0.0
            tp = fp = fn = tn = 0
            nb = nc = 0
            for row, dec in d.items():
                # decisions exist only for the original band; outside it the router decides
                i = np.searchsorted(rows, row)
                if i >= len(rows) or rows[i] != row:
                    continue
                y = int(Y_T[i])
                a = float(A_T[i])
                p = float(P_T[i])
                if not (lo <= p < hi):
                    dec = "block" if p >= hi else "approve"
                else:
                    cost += C_A
                if dec == "approve" and y == 1:
                    cost += a
                elif y == 0 and dec == "block":
                    cost += C_B
                    nb += 1
                elif y == 0 and dec == "challenge":
                    cost += C_C
                    nc += 1
            # cases outside the original band are not in d: add them by the router rule
            for i in range(tst.n):
                if rows[i] in d:
                    continue
                p, y, a = P_T[i], int(Y_T[i]), float(A_T[i])
                dec = "block" if p >= hi else "approve"
                if dec == "approve" and y == 1:
                    cost += a
                elif y == 0 and dec == "block":
                    cost += C_B
            costs.append(cost)
            qs.append(tp)
        return costs

    # replay is only valid where the band is a subset of the executed band
    replay_rows = {}
    for name in ("heuristic_band", "optimised_beta3", "optimised_beta025"):
        lo, hi = pol[name]["lo"], pol[name]["hi"]
        if lo >= LO_H and hi <= HI_H:
            costs = replay(lo, hi)
            replay_rows[name] = dict(mean=float(np.mean(costs)), sd=float(np.std(costs, ddof=1)),
                                     runs=[round(c, 2) for c in costs])
            print("replay", name, replay_rows[name])
    out["replay"] = replay_rows

    # ---- q x r grid: cost saving vs amount-conditioned block, referral share
    qs = np.round(np.linspace(0.4, 1.0, 13), 3)
    rs = np.round(np.linspace(0.0, 0.6, 13), 3)
    grids = []
    for c_h in (1.0, 2.0, 5.0):
        for beta in (0.0025, 0.005, 0.01, 0.03, 0.10):
            saving = np.full((len(qs), len(rs)), np.nan)
            share = np.full((len(qs), len(rs)), np.nan)
            for iq, q in enumerate(qs):
                for ir, r in enumerate(rs):
                    o = optimise(val, q, r, c_h, beta, PI)
                    if o is None:
                        continue
                    c = per_case_cost(tst, o["lo"], o["hi"], q, r, c_h)
                    saving[iq, ir] = ac["cost"] - float(c.sum())
                    share[iq, ir] = o["refer_share"]
            grids.append(dict(c_h=c_h, beta=beta, q=list(qs), r=list(rs),
                              saving=saving.tolist(), share=share.tolist()))
            print("grid c_h=%.0f beta=%.4f" % (c_h, beta), flush=True)
    out["grid"] = grids

    dst = os.path.join(ROOT, "results", "routing", "policies_model.json")
    json.dump(out, open(dst, "w", encoding="utf-8"), indent=1)
    print("wrote", dst)


if __name__ == "__main__":
    main()
