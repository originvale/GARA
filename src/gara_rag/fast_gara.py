"""Optional Numba traversal of the complete frozen GARA estimator."""
import numpy as np
from numba import njit


@njit(cache=False, fastmath=False)
def _traverse(state, roots, feature, threshold, left, right, leaf):
    result = np.zeros(7, np.float64)
    for root in roots:
        node = root
        while left[node] != -1:
            node = left[node] if state[feature[node]] <= threshold[node] else right[node]
        for k in range(7):
            result[k] += leaf[node, k]
    return result/len(roots)


class CompiledGARA:
    def __init__(self, estimator):
        self.estimator = estimator
        roots, features, thresholds, left, right = [], [], [], [], []
        offset = 0
        for tree in estimator.forest.estimators_:
            t = tree.tree_
            roots.append(offset)
            features.append(t.feature)
            thresholds.append(t.threshold)
            left.append(np.where(t.children_left < 0, -1, t.children_left+offset))
            right.append(np.where(t.children_right < 0, -1, t.children_right+offset))
            offset += t.node_count
        self.args = (np.asarray(roots, np.int64), np.concatenate(features),
            np.concatenate(thresholds), np.concatenate(left), np.concatenate(right),
            np.concatenate(estimator.tables))

    def predict_one(self, state):
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (32,) or not np.isfinite(state).all():
            raise ValueError("expected one finite 32-dimensional state")
        statistics = _traverse(state.astype(np.float32), *self.args).reshape(1, 7)
        return float(self.estimator.correct(state.reshape(1, 32), statistics)[0])
