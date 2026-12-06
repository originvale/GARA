"""Final GARA: forest-anchored structured correction and listwise fitting.

Training consumes development outcomes only. Prediction consumes the 32 numeric
pre-action features; it does not read answer quality or observed gains.
"""
from __future__ import annotations

import hashlib
import heapq
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .config import PAPER_SEED, REVISION_PROFILE, forest_parameters
from .features import FEATURE_NAMES

FOLD_NAMESPACE = "gara-learning-refit-20261031"


def feature_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    x = np.asarray([[float(row[k]) for k in FEATURE_NAMES] for row in rows], dtype=np.float64)
    if x.shape != (len(rows), 32) or not np.isfinite(x).all():
        raise ValueError("expected finite 32-dimensional pre-action states")
    return x


def ordered_actions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda r: (str(r["dataset"]), str(r["query_id"]), int(float(r["depth"]))))
    keys = [(str(r["dataset"]), str(r["query_id"]), int(float(r["depth"]))) for r in ordered]
    if len(ordered) % 2 or len(set(keys)) != len(keys):
        raise ValueError("expected unique pairs of actions")
    for i in range(0, len(keys), 2):
        if keys[i][:2] != keys[i+1][:2] or (keys[i][2], keys[i+1][2]) != (1, 2):
            raise ValueError("each query must contain depth 1 and depth 2")
    return ordered


def query_folds(rows: list[dict[str, Any]]) -> np.ndarray:
    """Fixed, dataset-stratified query folds, keeping both actions together."""
    ordered = ordered_actions(rows)
    queries = ordered[::2]
    folds = np.empty(len(queries), dtype=np.int64)
    for domain in sorted({str(r["dataset"]) for r in queries}):
        ids = [i for i, r in enumerate(queries) if str(r["dataset"]) == domain]
        ids.sort(key=lambda i: hashlib.sha256(
            f"{FOLD_NAMESPACE}::{domain}::{queries[i]['query_id']}".encode()).hexdigest())
        for rank, i in enumerate(ids):
            folds[i] = rank % 5
    return folds


def make_forest(
    seed: int = PAPER_SEED, n_jobs: int = 1, *, profile: str = REVISION_PROFILE
) -> ExtraTreesRegressor:
    return ExtraTreesRegressor(**forest_parameters(profile, seed, n_jobs))


def forest_parts(model, xtrain, ytrain, xeval):
    """Statistics of the original training leaves, with no extra predictors."""
    lt, le = model.apply(xtrain), model.apply(xeval)
    n = len(xeval)
    probability = np.zeros((n, 3), np.float64)
    contribution = np.zeros((n, 2), np.float64)
    second, inverse, value = (np.zeros(n, np.float64) for _ in range(3))
    for j, tree in enumerate(model.estimators_):
        count = np.bincount(lt[:, j], minlength=tree.tree_.node_count)
        leaves = le[:, j]
        denominator = count[leaves]
        if np.any(denominator == 0):
            raise ValueError("empty training leaf")
        for c, mask in enumerate((ytrain < 0, ytrain == 0, ytrain > 0)):
            mass = np.bincount(lt[:, j], weights=mask, minlength=len(count))
            probability[:, c] += mass[leaves] / denominator
        for c, target in enumerate((np.maximum(ytrain, 0), np.maximum(-ytrain, 0))):
            total = np.bincount(lt[:, j], weights=target, minlength=len(count))
            contribution[:, c] += total[leaves] / denominator
        total = np.bincount(lt[:, j], weights=ytrain**2, minlength=len(count))
        second += total[leaves] / denominator
        inverse += 1 / denominator
        value += tree.tree_.value[leaves, 0, 0]
    nt = len(model.estimators_)
    probability /= nt
    contribution /= nt
    second /= nt
    inverse /= nt
    value /= nt
    magnitude = np.column_stack([
        np.divide(contribution[:, 0], probability[:, 2], out=np.full(n, .5), where=probability[:, 2] > 0),
        np.divide(contribution[:, 1], probability[:, 0], out=np.full(n, .5), where=probability[:, 0] > 0)])
    magnitude = np.clip(magnitude, 0, 1)
    std = np.sqrt(np.maximum(second - value**2, 0))
    return np.column_stack([value, probability, magnitude, std, contribution, inverse])


def descriptor(x, base):
    return np.column_stack([np.sign(x)*np.log1p(np.abs(x)),
        base[:, 1:4], base[:, 4:6], base[:, 0], base[:, 6]])


def schedule(scores):
    """Lexical query rank is the tie key; a successor enters after its parent."""
    n = len(scores)
    heap = [(-float(scores[i, 0]), i, 0) for i in range(n)]
    heapq.heapify(heap)
    order = []
    for _ in range(n):
        _, i, depth = heapq.heappop(heap)
        order.append((i, depth))
        if depth == 0:
            heapq.heappush(heap, (-float(scores[i, 1]), i, 1))
    return np.asarray(order, dtype=np.int64)


def legal_snapshots(folds, scores):
    """Ten complete legal sets per fold, frozen after the initial fitting."""
    sets, raw_weights = [], []
    for pool in range(5):
        ids = np.flatnonzero(folds == pool)
        n = len(ids)
        if n < 10 or n % 10:
            raise ValueError("each query fold must be a positive multiple of ten")
        order = schedule(scores[ids])
        depth = np.zeros(n, np.int64)
        for k in range(n):
            if k in range(0, n, n // 10):
                alive = np.flatnonzero(depth < 2)
                sets.append(2*ids[alive] + depth[alive])
                raw_weights.append(n-k-.5)
            i, d = order[k]
            if depth[i] != d:
                raise ValueError("invalid prefix state")
            depth[i] += 1
    index = np.zeros((len(sets), max(map(len, sets))), np.int64)
    mask = np.zeros_like(index, bool)
    for i, actions in enumerate(sets):
        index[i, :len(actions)] = actions
        mask[i, :len(actions)] = True
    weight = np.asarray(raw_weights, dtype=np.float64)
    weight /= weight.mean()
    return index, mask, weight


def fit_correction(x, y, base, folds):
    """300 pointwise steps, then 100 jointly supervised steps; CPU float64."""
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    desc = descriptor(x, base)
    mean, scale = desc.mean(0), np.maximum(desc.std(0), 1e-6)
    xt = torch.tensor(np.clip((desc-mean)/scale, -6, 6), dtype=torch.float64)
    bt, yt = torch.tensor(base, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    head = nn.Linear(39, 5, dtype=torch.float64)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)

    def forward():
        bounded = torch.tanh(head(xt))
        p0 = bt[:, 1:4]
        initial_p = p0/p0.sum(1, keepdim=True)
        p = p0*torch.exp(.5*bounded[:, :3])
        p = p/p.sum(1, keepdim=True)
        m0 = torch.clamp(bt[:, 4:6], 0, 1)
        m = torch.clamp(m0+.1*bounded[:, 3:], 0, 1)
        product = p[:, 2]*m[:, 0]-p[:, 0]*m[:, 1]
        initial = initial_p[:, 2]*m0[:, 0]-initial_p[:, 0]*m0[:, 1]
        value = torch.clamp(bt[:, 0]+(product-initial), -1, 1)
        return value, p, m, bounded

    def fitting(output):
        value, p, m, bounded = output
        label = torch.where(yt < 0, 0, torch.where(yt > 0, 2, 1)).long()
        event = -torch.log(torch.clamp(p[torch.arange(len(yt)), label], min=1e-12)).mean()
        magnitude = (((yt > 0)*(m[:, 0]-yt).square())+
                     ((yt < 0)*(m[:, 1]+yt).square())).mean()
        mse = (value-yt).square().mean()
        anchor = .01*bounded.square().sum(1).mean()
        return event+magnitude+mse+anchor

    def optimizer(lr):
        return torch.optim.AdamW([
            dict(params=[head.weight], weight_decay=.001),
            dict(params=[head.bias], weight_decay=0.)], lr=lr)

    opt = optimizer(.01)
    for _ in range(300):
        opt.zero_grad(set_to_none=True)
        loss = fitting(forward())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5.)
        opt.step()
    with torch.no_grad():
        vref, pref = [v.detach().clone() for v in forward()[:2]]
    arrays = legal_snapshots(folds, vref.numpy().reshape(-1, 2))
    index, mask, positional = [torch.tensor(a) for a in arrays]
    teacher_log = torch.log_softmax((yt[index]/.2).masked_fill(~mask, -1e9), dim=1)
    teacher = teacher_log.exp()
    opt = optimizer(.001)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        output = forward()
        value, probability = output[:2]
        logp = torch.log_softmax((value[index]/.2).masked_fill(~mask, -1e9), dim=1)
        rank = ((teacher*(teacher_log-logp)).sum(1)*positional).mean()
        reference = (pref*(pref.clamp(min=1e-12).log()-probability.clamp(min=1e-12).log())).sum(1).mean()
        reference = reference+((value-vref)/.2).square().mean()
        loss = fitting(output)+rank+reference
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5.)
        opt.step()
    return dict(mean=mean, scale=scale, weight=head.weight.detach().numpy().copy(),
        bias=head.bias.detach().numpy().copy(), snapshots=arrays)


@dataclass
class GARAEstimator:
    """Frozen deployment estimator; its 200 correction parameters use NumPy."""
    forest: Any
    tables: list[np.ndarray]
    mean: np.ndarray
    scale: np.ndarray
    weight: np.ndarray
    bias: np.ndarray

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 32 or not np.isfinite(x).all():
            raise ValueError("expected finite states with shape (n, 32)")
        reached = self.forest.apply(x)
        statistics = np.zeros((len(x), 7))
        for j, table in enumerate(self.tables):
            statistics += table[reached[:, j]]
        return self.correct(x, statistics/len(self.tables))

    def correct(self, x, statistics):
        value, p0 = statistics[:, 0], statistics[:, 1:4]
        m0 = np.column_stack((
            np.divide(statistics[:, 4], p0[:, 2], out=np.full(len(x), .5), where=p0[:, 2] > 0),
            np.divide(statistics[:, 5], p0[:, 0], out=np.full(len(x), .5), where=p0[:, 0] > 0)))
        m0 = np.clip(m0, 0, 1)
        std = np.sqrt(np.maximum(statistics[:, 6]-value*value, 0))
        desc = np.column_stack((np.sign(x)*np.log1p(abs(x)), p0, m0, value, std))
        z = np.clip((desc-self.mean)/self.scale, -6, 6)
        delta = np.tanh(z@self.weight.T+self.bias)
        initial = p0/p0.sum(1, keepdims=True)
        p = p0*np.exp(.5*delta[:, :3])
        p /= p.sum(1, keepdims=True)
        m = np.clip(m0+.1*delta[:, 3:], 0, 1)
        product = p[:, 2]*m[:, 0]-p[:, 0]*m[:, 1]
        original = initial[:, 2]*m0[:, 0]-initial[:, 0]*m0[:, 1]
        return np.clip(value+(product-original), -1, 1)


def leaf_tables(forest, x, y):
    reached = forest.apply(x)
    tables = []
    for j, estimator in enumerate(forest.estimators_):
        t = estimator.tree_
        count = np.bincount(reached[:, j], minlength=t.node_count)
        table = np.zeros((t.node_count, 7))
        table[:, 0] = t.value[:, 0, 0]
        for k, target in enumerate((y < 0, y == 0, y > 0,
                np.maximum(y, 0), np.maximum(-y, 0), y*y), 1):
            total = np.bincount(reached[:, j], weights=target, minlength=t.node_count)
            np.divide(total, count, out=table[:, k], where=count > 0)
        tables.append(table)
    return tables


def fit_gara(rows, seed=PAPER_SEED, n_jobs=1, progress=None, *, profile=REVISION_PROFILE):
    rows = ordered_actions(rows)
    x = feature_matrix(rows)
    y = np.asarray([float(r["observed_delta"]) for r in rows], dtype=np.float64)
    if not np.isfinite(y).all() or np.any(abs(y) > 1):
        raise ValueError("expected signed F1 changes on [-1, 1]")
    folds = query_folds(rows)
    af = np.repeat(folds, 2)
    base = np.empty((len(rows), 10), dtype=np.float64)
    for fold in range(5):
        train, held = np.flatnonzero(af != fold), np.flatnonzero(af == fold)
        forest = make_forest(seed, n_jobs, profile=profile).fit(x[train], y[train])
        base[held] = forest_parts(forest, x[train], y[train], x[held])
        base[held, 0] = forest.predict(x[held])
        if progress:
            progress(f"Cross-fitted forest {fold+1}/5 complete")
    head = fit_correction(x, y, base, folds)
    forest = make_forest(seed, n_jobs, profile=profile).fit(x, y)
    estimator = GARAEstimator(forest, leaf_tables(forest, x, y),
        head["mean"], head["scale"], head["weight"], head["bias"])
    if progress:
        progress("Final 350-tree forest and 200-parameter correction complete")
    return estimator


def predict_gara(model, rows):
    return model.predict(feature_matrix(rows))
