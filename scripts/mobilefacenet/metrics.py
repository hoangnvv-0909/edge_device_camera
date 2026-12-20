"""Verification metrics.

The headline number is the standard 10-fold verification accuracy: for each fold, the
squared-L2 threshold is chosen on the other 9 folds and applied to it.
Source: again/training/train.py:verify_10fold (thresholds 0 to 4, step 0.01).

For access control a false accept matters more than a false reject, so the true-accept
rate at a fixed false-accept rate (TAR@FAR) and the equal error rate are reported too.
Scores are cosine similarities; on unit vectors squared L2 = 2 - 2 * cosine.
"""
import numpy as np


def pair_scores(embs, pairs):
    return np.sum(embs[pairs[:, 0]] * embs[pairs[:, 1]], axis=1)


def verify_10fold(cos, issame):
    dist = 2.0 - 2.0 * cos
    folds = np.array_split(np.arange(len(issame)), 10)
    thresholds = np.arange(0, 4, 0.01)
    accs, best = [], []
    for k in range(10):
        test = folds[k]
        train = np.concatenate([folds[j] for j in range(10) if j != k])
        train_acc = [np.mean((dist[train] < t) == issame[train]) for t in thresholds]
        t = thresholds[int(np.argmax(train_acc))]
        best.append(t)
        accs.append(np.mean((dist[test] < t) == issame[test]))
    return float(np.mean(accs)), float(np.std(accs)), float(1 - np.mean(best) / 2)


def roc(cos, issame):
    """FAR and TAR at every distinct threshold, highest threshold first."""
    order = np.argsort(-cos)
    s = issame[order]
    tar = np.cumsum(s) / max(s.sum(), 1)
    far = np.cumsum(~s) / max((~s).sum(), 1)
    return far, tar, cos[order]


def tar_at_far(cos, issame, far_target):
    """Largest TAR with FAR <= far_target, and the cosine threshold that gives it."""
    far, tar, thr = roc(cos, issame)
    ok = np.where(far <= far_target)[0]
    if len(ok) == 0:
        return 0.0, None
    i = ok[-1]
    return float(tar[i]), float(thr[i])


def eer(cos, issame):
    far, tar, _ = roc(cos, issame)
    frr = 1 - tar
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2)


def evaluate(cos, issame):
    acc, std, thr = verify_10fold(cos, issame)
    out = {"acc": round(acc, 4), "std": round(std, 4),
           "mean_cosine_threshold": round(thr, 4),
           "eer": round(eer(cos, issame), 4),
           "n_pairs": int(len(issame)), "n_same": int(issame.sum())}
    for far in (1e-2, 1e-3):
        tar, t = tar_at_far(cos, issame, far)
        out[f"tar_at_far_{far:g}"] = round(tar, 4)
        out[f"threshold_at_far_{far:g}"] = None if t is None else round(t, 4)
    out["genuine_cosine_mean"] = round(float(cos[issame].mean()), 4)
    out["impostor_cosine_mean"] = round(float(cos[~issame].mean()), 4)
    return out
