import numpy as np
from sklearn.metrics import average_precision_score


def prf(y, flag):
    tp = int(((y == 1) & flag).sum()); fp = int(((y == 0) & flag).sum()); fn = int(((y == 1) & ~flag).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def total_cost(y, actions, amt, cfg, n_agent_calls=0):
    a = np.asarray(actions)
    missed = amt[(y == 1) & (a == "approve")].sum()
    fb = cfg.cost_false_block * ((y == 0) & (a == "block")).sum()
    fc = cfg.cost_false_challenge * ((y == 0) & (a == "challenge")).sum()
    return float(missed + fb + fc + cfg.cost_agent_call * n_agent_calls)


def ece(y, p, bins=15):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[-1] += 1e-9
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def recall_at_precision(y, score, target=0.9):
    order = np.argsort(-score)
    ys = y[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    ok = np.where(prec >= target)[0]
    return float(tp[ok.max()] / max(ys.sum(), 1)) if len(ok) else 0.0


def ap(y, s):
    return float(average_precision_score(y, s))


def bootstrap(fn, groups, reps, seed):
    """95% percentile interval of fn(index_array), resampling whole GROUPS (cards) with
    replacement, because transactions on one card are not independent."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    vals = []
    for _ in range(reps):
        pick = rng.integers(0, len(uniq), len(uniq))
        vals.append(fn(np.concatenate([members[g] for g in pick])))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
