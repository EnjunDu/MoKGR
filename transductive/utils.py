import numpy as np


def cal_ranks(scores, labels, filters):
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    rows, cols = np.nonzero(labels)
    ranks = np.empty(len(rows), dtype=np.float64)
    for row in np.unique(rows):
        selected = rows == row
        targets = scores[row, cols[selected]]
        negatives = scores[row, ~(filters[row].astype(bool) | labels[row].astype(bool))]
        if len(targets) == 1:
            higher = np.count_nonzero(negatives > targets[0])
            equal = np.count_nonzero(negatives == targets[0])
            ranks[selected] = 1 + higher + equal / 2
            continue
        negatives.sort()
        left = negatives.searchsorted(targets, side="left")
        right = negatives.searchsorted(targets, side="right")
        ranks[selected] = 1 + len(negatives) - (left + right) / 2      # get the ranks of multiple answering entities simultaneously
    return list(ranks)


def cal_performance(ranks):
    mrr = (1. / ranks).sum() / len(ranks)
    h_1 = sum(ranks<=1) * 1.0 / len(ranks)
    h_10 = sum(ranks<=10) * 1.0 / len(ranks)
    return mrr, h_1, h_10


