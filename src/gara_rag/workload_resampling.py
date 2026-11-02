"""Fixed-model workload replay using an indexed maximum heap."""
import numpy as np
from numba import njit


@njit(cache=True)
def sift_down(heap, depth, score, pos, size):
    while 2*pos+1 < size:
        child = 2*pos+1
        if child+1 < size:
            left, right = heap[child], heap[child+1]
            lv, rv = score[left, depth[left]], score[right, depth[right]]
            if rv > lv or (rv == lv and right < left):
                child += 1
        a, b = heap[pos], heap[child]
        av, bv = score[a, depth[a]], score[b, depth[b]]
        if av > bv or (av == bv and a < b):
            break
        heap[pos], heap[child] = heap[child], heap[pos]
        pos = child


@njit(cache=True)
def values(score, quality):
    n = len(quality)
    heap, depth = np.arange(n), np.zeros(n, np.int64)
    size = n
    for pos in range(n//2-1, -1, -1):
        sift_down(heap, depth, score, pos, size)
    current = 100*np.mean(quality[:, 0])
    area = 0.
    out = np.empty(4, np.float64)
    for step in range(1, n+1):
        i = heap[0]
        d = depth[i]
        after = current+100*(quality[i, d+1]-quality[i, d])/n
        area += .5*(current+after)/n
        current = after
        if step == n//5:
            out[1] = current
        if step == n//2:
            out[2] = current
        if step == n:
            out[3] = current
        depth[i] += 1
        if depth[i] == 2:
            size -= 1
            heap[0] = heap[size]
        if size:
            sift_down(heap, depth, score, 0, size)
    out[0] = area
    return out


@njit(cache=True)
def resample(predictions, quality, indices):
    draws, arms, seeds = len(indices), len(predictions), predictions.shape[1]
    out = np.zeros((draws, arms, 4), np.float64)
    for b in range(draws):
        ids = indices[b]
        q = quality[ids]
        for a in range(arms):
            for seed in range(seeds):
                out[b, a] += values(predictions[a, seed][ids], q)/seeds
        if (b+1) % 500 == 0:
            print("Paired workload replay", b+1, "/", draws)
    return out
