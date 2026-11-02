#!/usr/bin/env python
"""Calculate paired workload intervals from user-supplied local predictions."""
import argparse
from pathlib import Path

import numpy as np

from gara_rag.io import write_csv, write_json
from gara_rag.workload_resampling import resample, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261029)
    args = parser.parse_args()
    if args.draws < 1:
        raise ValueError("draws must be positive")
    with np.load(args.input, allow_pickle=False) as bundle:
        prediction = np.asarray(bundle["prediction"], dtype=float)
        quality = np.asarray(bundle["quality"], dtype=float)
        domains, names = bundle["domains"], bundle["names"].tolist()
    if quality.ndim != 2 or quality.shape[1] != 3 or len(quality) == 0 or len(quality) % 10:
        raise ValueError("quality must have shape [N, 3], with N positive and divisible by 10")
    if prediction.ndim != 4 or prediction.shape[2:] != (len(quality), 2) or prediction.shape[0] < 2 or prediction.shape[1] < 1:
        raise ValueError("prediction must have shape [methods>=2, seeds>=1, N, 2]")
    if len(names) != prediction.shape[0] or len(set(names)) != len(names) or domains.shape != (len(quality),):
        raise ValueError("method names and domains must match the supplied arrays")
    if not np.isfinite(prediction).all() or not np.isfinite(quality).all() or np.any((quality < 0) | (quality > 1)):
        raise ValueError("predictions must be finite and F1 must be on the [0, 1] scale")
    rng = np.random.default_rng(args.seed)
    groups = [np.flatnonzero(domains == domain) for domain in np.unique(domains)]
    indices = np.array([np.sort(np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])) for _ in range(args.draws)])
    samples = resample(prediction, quality, indices)
    points = np.asarray([np.mean([values(seed_scores, quality) for seed_scores in method], axis=0) for method in prediction])
    rows = []
    comparisons = len(names)-1
    for j, name in enumerate(names[1:], 1):
        contrast = samples[:, 0, 0]-samples[:, j, 0]
        lo, hi = np.quantile(contrast, [.025, .975])
        alo, ahi = np.quantile(contrast, [.025/comparisons, 1-.025/comparisons])
        rows.append(dict(a=names[0], b=name, metric="AUBPC",
            difference=float(points[0, 0]-points[j, 0]), lower95=float(lo), upper95=float(hi),
            adjusted_level=1-.05/comparisons, adjusted_lower=float(alo), adjusted_upper=float(ahi)))
    write_csv(args.out/"contrasts.csv", rows)
    write_json(args.out/"resampling_summary.json", dict(draws=args.draws, seed=args.seed,
        methods=names, model_seeds=prediction.shape[1], queries=len(quality)))
    print(f"Completed {args.draws} paired workload replays")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
