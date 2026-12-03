"""Comparisons for P3 (group 42): load fold scores of P1/P2/P3 and compare systems with the Bayesian correlated t-test
and ROPE used in P1/P2 (part1.analysis.BenavoliCorrelatedT)."""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import part1  # noqa: E402

SCORE_DIRS = {"P1": HERE.parent / "part1" / "p1_scores", "P2": HERE.parent / "part2" / "p2_scores",
              "P3": HERE / "p3_scores"}
ROPE = 0.01      # as in P1/P2
DECIDE = 0.95


def scores(name, score="accuracies"):
    """seeds x folds array. name: 'P1:mlp_tfidf', 'P2:lstm_ft' or a P3 name."""
    part, n = name.split(":") if ":" in name else ("P3", name)
    data = json.load(open(SCORE_DIRS[part] / f"{n}.json"))
    return np.array([[run[score][str(f)] for f in range(len(run[score]))] for run in data])


def compare(a, b, score="accuracies", rope=ROPE, seeds=None):
    """Both systems must have the same seeds/folds. Returns mean diff (b - a) and P(a wins), P(tie), P(b wins).
    seeds: number of leading seeds to use (e.g. 1 to compare a seed-0-only system with a 3-seed one; seeds are stored
    in the order 0, 1, 2 in P1/P2/P3 score files)."""
    A, B = scores(a, score), scores(b, score)
    if seeds is not None:
        A, B = A[:seeds], B[:seeds]
    assert A.shape == B.shape, (a, A.shape, b, B.shape)
    post = part1.analysis.BenavoliCorrelatedT(A.flatten(), B.flatten(), runs=A.shape[0], names=[a, b])
    p_a, p_tie, p_b = post.probs(rope)
    probs = {"A": p_a, "tie": p_tie, "B": p_b}
    best = max(probs, key=probs.get)
    verdict = {"A": f"{a} better", "tie": "tie", "B": f"{b} better"}[best] if probs[best] >= DECIDE else "undecided"
    return {"A": a, "B": b, "level": "phrases" if score == "accuracies" else "sentences",
            "mean A": A.mean(), "mean B": B.mean(), "diff (B-A)": post.mean_diff,
            "P(A better)": p_a, "P(tie)": p_tie, "P(B better)": p_b, "verdict": verdict}


def table(pairs, score="accuracies"):
    return pd.DataFrame([compare(a, b, score) for a, b in pairs]).round(4)


def summary(names, score="sentence_accuracies"):
    rows = []
    for n in names:
        a = scores(n, score)
        rows.append({"system": n, "mean": a.mean(), "fold sd": a.std(axis=1, ddof=1).mean() if a.shape[1] > 1 else np.nan,
                     "min fold": a.min(), "max fold": a.max(), "seeds": a.shape[0]})
    return pd.DataFrame(rows).round(4)


def paired_bootstrap(correct_a, correct_b, n=10000, seed=0):
    """95% interval of acc(b) - acc(a) on the same items (held-out set)."""
    rng = np.random.default_rng(seed)
    ca, cb = np.asarray(correct_a, float), np.asarray(correct_b, float)
    idx = rng.integers(0, len(ca), size=(n, len(ca)))
    d = cb[idx].mean(1) - ca[idx].mean(1)
    return cb.mean() - ca.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


# ------------------------------------------------------------------------------------------------ item-level tools
def two_level_bootstrap(correct_a, correct_b, n=10000, seed=0):
    """correct_x: runs x items booleans (runs = seeds / demonstration draws; 1 row for a deterministic system).
    Each replicate resamples the runs of each system (with replacement) and then the items (shared, i.e. paired across
    systems). Returns (diff b - a of the mean accuracy, 2.5%, 97.5%)."""
    rng = np.random.default_rng(seed)
    A, B = np.atleast_2d(np.asarray(correct_a, float)), np.atleast_2d(np.asarray(correct_b, float))
    n_items = A.shape[1]
    d = np.empty(n)
    for i in range(n):
        ra = A[rng.integers(0, len(A), len(A))].mean(0)
        rb = B[rng.integers(0, len(B), len(B))].mean(0)
        idx = rng.integers(0, n_items, n_items)
        d[i] = rb[idx].mean() - ra[idx].mean()
    return B.mean() - A.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def did_bootstrap(base_a, shift_a, base_b, shift_b, paired_sets, n=10000, seed=0):
    """Difference in differences of the accuracy drop: (acc_b(shift) - acc_b(base)) - (acc_a(shift) - acc_a(base)).
    Inputs are runs x items booleans; run i of base and run i of shift are the same model (seed / adapter /
    demonstration draw), so one run resample per system is applied to both. paired_sets=True: base and shift have the
    same items (paraphrases, typos), one item resample is shared by all four; False (OOD sets): base items and shift
    items are resampled independently (each still paired across the two systems). Returns (did, 2.5%, 97.5%)."""
    rng = np.random.default_rng(seed)
    ba, sa, bb, sb = [np.atleast_2d(np.asarray(x, float)) for x in (base_a, shift_a, base_b, shift_b)]
    assert len(ba) == len(sa) and len(bb) == len(sb)
    nb, ns = ba.shape[1], sa.shape[1]
    out = np.empty(n)
    for i in range(n):
        ra, rb = rng.integers(0, len(ba), len(ba)), rng.integers(0, len(bb), len(bb))
        ib = rng.integers(0, nb, nb)
        is_ = ib if paired_sets else rng.integers(0, ns, ns)
        out[i] = ((sb[rb].mean(0)[is_].mean() - bb[rb].mean(0)[ib].mean())
                  - (sa[ra].mean(0)[is_].mean() - ba[ra].mean(0)[ib].mean()))
    point = (sb.mean() - bb.mean()) - (sa.mean() - ba.mean())
    return point, np.percentile(out, 2.5), np.percentile(out, 97.5)


def auroc_diff_bootstrap(conf_a, corr_a, conf_b, corr_b, n=2000, seed=0):
    """Error-detection AUROC (confidence -> correct) of b minus a, on the same items: runs x items arrays per system
    (runs pooled), items resampled jointly. Returns (diff, 2.5%, 97.5%)."""
    rng = np.random.default_rng(seed)
    ca, ka = np.atleast_2d(conf_a), np.atleast_2d(corr_a).astype(int)
    cb, kb = np.atleast_2d(conf_b), np.atleast_2d(corr_b).astype(int)
    n_items = ca.shape[1]
    f = lambda c, k, idx: auc(c[:, idx].ravel(), k[:, idx].ravel())
    allidx = np.arange(n_items)
    d = [f(cb, kb, idx) - f(ca, ka, idx) for idx in (rng.integers(0, n_items, n_items) for _ in range(n))]
    return f(cb, kb, allidx) - f(ca, ka, allidx), np.percentile(d, 2.5), np.percentile(d, 97.5)


def risk_coverage(conf, correct):
    """Accuracy of the answered items when answering the most confident first: (coverage grid, accuracy, AURC),
    AURC = area under the risk (error rate) - coverage curve (lower is better)."""
    order = np.argsort(-np.asarray(conf), kind="stable")
    c = np.asarray(correct, float)[order]
    cov = np.arange(1, len(c) + 1) / len(c)
    acc = np.cumsum(c) / np.arange(1, len(c) + 1)
    return cov, acc, float(np.mean(1 - acc))


def item_bootstrap_compare(correct_a, correct_b, groups=None, n=10000, seed=0, rope=ROPE):
    """For deterministic systems on the same items: bootstrap over items (or over sentence groups, so that phrases of
    the same sentence are resampled together). Returns diff b - a, 95% interval, P(b - a > rope), P(|b - a| <= rope)."""
    rng = np.random.default_rng(seed)
    ca, cb = np.asarray(correct_a, float), np.asarray(correct_b, float)
    if groups is None:
        units = [np.array([i]) for i in range(len(ca))]
    else:
        g = {}
        for i, x in enumerate(groups):
            g.setdefault(x, []).append(i)
        units = [np.array(v) for v in g.values()]
    sa = np.array([ca[u].sum() for u in units]); sb = np.array([cb[u].sum() for u in units])
    sz = np.array([len(u) for u in units])
    d = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(units), len(units))
        d[i] = (sb[idx].sum() - sa[idx].sum()) / sz[idx].sum()
    return {"diff (B-A)": cb.mean() - ca.mean(), "95% low": np.percentile(d, 2.5), "95% high": np.percentile(d, 97.5),
            "P(B better by > ROPE)": (d > rope).mean(), "P(tie within ROPE)": (np.abs(d) <= rope).mean(),
            "P(A better by > ROPE)": (d < -rope).mean()}


def auc(score_pos, gold):
    """ROC AUC of a score for the positive class (Mann-Whitney, ties count 1/2)."""
    from scipy.stats import rankdata
    s, g = np.asarray(score_pos, float), np.asarray(gold)
    r = rankdata(s)
    n1, n0 = (g == 1).sum(), (g == 0).sum()
    return (r[g == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cv_threshold_accuracy(margin, gold, fold_of):
    """Accuracy when the decision threshold on the margin (logp_pos - logp_neg) of fold f is fitted on the other folds
    (the accuracy-maximising threshold), i.e. a calibration that never sees the fold it is applied to."""
    margin, gold, fold_of = map(np.asarray, (margin, gold, fold_of))
    correct = np.zeros(len(margin), bool)
    thresholds = {}
    for f in np.unique(fold_of):
        tr, te = fold_of != f, fold_of == f
        cand = np.unique(np.quantile(margin[tr], np.linspace(0, 1, 401)))
        accs = [((margin[tr] > t) == gold[tr]).mean() for t in cand]
        t = cand[int(np.argmax(accs))]
        thresholds[int(f)] = float(t)
        correct[te] = (margin[te] > t) == gold[te]
    return correct.mean(), thresholds
