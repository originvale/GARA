#!/usr/bin/env python
"""Replay dynamic and static allocation from a user-supplied scored action table."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from gara_rag.allocation import action_curve, dynamic_order, static_path_order, summarize
from gara_rag.io import group_actions, read_csv, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--score-field", default="gara_value")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    actions = read_csv(args.actions)
    grouped = group_actions(actions)
    if not grouped:
        raise ValueError("action table must not be empty")
    for depths in grouped.values():
        if float(depths[1]["initial_f1"]) != float(depths[2]["initial_f1"]):
            raise ValueError("initial_f1 must agree across a query's two actions")
        quality = float(depths[1]["initial_f1"])
        if not math.isfinite(quality) or not 0 <= quality <= 1:
            raise ValueError("initial_f1 must be on the [0, 1] scale")
        for depth in (1, 2):
            row = depths[depth]
            score, delta = float(row[args.score_field]), float(row["observed_delta"])
            if not math.isfinite(score) or not math.isfinite(delta):
                raise ValueError("scores and gains must be finite")
            quality += delta
            if not -1e-9 <= quality <= 1+1e-9:
                raise ValueError("action gains must reconstruct F1 on the [0, 1] scale")
    rows = []
    for name, order in (("dynamic", dynamic_order(actions, args.score_field)),
                        ("static", static_path_order(actions, args.score_field))):
        rows.append(dict(policy=name, **summarize(order)))
        curve, _ = action_curve(order)
        write_csv(args.out/f"{name}_curve.csv", curve)
    write_csv(args.out/"metrics.csv", rows)
    for row in rows:
        print(f"{row['policy']}: AUBPC={row['AUBPC_0_50_pp']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
