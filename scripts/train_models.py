#!/usr/bin/env python
"""Fit GARA or a comparator from user-supplied local development actions."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np

from gara_rag.allocation import dynamic_order, static_path_order, summarize
from gara_rag.config import FOREST_PROFILES, PAPER_SEED, REVISION_PROFILE
from gara_rag.gara import feature_matrix, fit_gara, ordered_actions, predict_gara
from gara_rag.io import read_csv, write_csv, write_json
from gara_rag.model import (fit_direct_gain, fit_dynamic_benefit, fit_ridge,
                           predict_direct_gain, predict_dynamic_benefit, predict_ridge)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--learner", choices=["gara", "direct-gain", "dbp", "ridge"], default="gara")
    parser.add_argument("--profile", choices=FOREST_PROFILES,
                        help="forest settings (default: revision for all forest learners)")
    parser.add_argument("--seed", type=int,
                        help=f"forest random seed (default: {PAPER_SEED})")
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--verify-compiled", action="store_true")
    args = parser.parse_args()
    if args.verify_compiled and (args.learner != "gara" or args.evaluation is None):
        parser.error("--verify-compiled requires GARA and --evaluation")
    if args.learner == "ridge" and (args.profile is not None or args.seed is not None):
        parser.error("--profile and --seed apply to forest learners")
    development = ordered_actions(read_csv(args.development))
    if not development:
        raise ValueError("development actions must not be empty")
    feature_matrix(development)
    outcomes = np.asarray([float(r["observed_delta"]) for r in development])
    if not np.isfinite(outcomes).all() or np.any(np.abs(outcomes) > 1):
        raise ValueError("observed_delta must be finite and in [-1, 1]")
    if args.learner == "gara":
        domains = {str(r["dataset"]) for r in development}
        if any(sum(str(r["dataset"]) == d for r in development[::2]) < 5 for d in domains):
            raise ValueError("five-fold GARA fitting requires at least five queries per dataset")
    evaluation = None
    if args.evaluation is not None:
        evaluation = ordered_actions(read_csv(args.evaluation))
        if not evaluation:
            raise ValueError("evaluation actions must not be empty")
        feature_matrix(evaluation)
        dev_ids = {(str(r["dataset"]).strip().lower(), str(r["query_id"]).strip()) for r in development}
        eval_ids = {(str(r["dataset"]).strip().lower(), str(r["query_id"]).strip()) for r in evaluation}
        if dev_ids & eval_ids:
            raise ValueError("development and evaluation query IDs overlap")
    profile = args.profile or REVISION_PROFILE
    seed = PAPER_SEED if args.seed is None else args.seed
    if args.learner == "gara":
        model = fit_gara(development, seed=seed, n_jobs=args.n_jobs, profile=profile,
                         progress=lambda message: print(message, flush=True))
        predict = predict_gara
    elif args.learner == "direct-gain":
        model = fit_direct_gain(development, n_jobs=args.n_jobs, seed=seed, profile=profile)
        predict = predict_direct_gain
    elif args.learner == "dbp":
        model = fit_dynamic_benefit(development, n_jobs=args.n_jobs, seed=seed, profile=profile)
        predict = predict_dynamic_benefit
    else:
        model, predict = fit_ridge(development, alpha=args.ridge_alpha), predict_ridge
    report = dict(learner=args.learner, development_queries=len(development)//2)
    if args.learner != "ridge":
        forest = model.forest if args.learner == "gara" else model
        report["forest_profile"] = profile
        report["forest_parameters"] = forest.get_params(deep=False)
    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.out/"model.joblib")
    if evaluation is not None:
        scores = np.asarray(predict(model, evaluation), dtype=float)
        actions = [dict(r, gara_value=float(s)) for r, s in zip(evaluation, scores)]
        write_csv(args.out/"scored_actions.csv", actions)
        report["evaluation_queries"] = len(evaluation)//2
        if all(r.get("initial_f1", "") != "" and r.get("observed_delta", "") != "" for r in actions):
            report["replay"] = {
                "dynamic": summarize(dynamic_order(actions, "gara_value")),
                "static": summarize(static_path_order(actions, "gara_value")),
            }
        if args.verify_compiled:
            from gara_rag.fast_gara import CompiledGARA
            compiled = CompiledGARA(model)
            fast_scores = np.asarray([compiled.predict_one(x) for x in feature_matrix(evaluation)])
            error = float(np.max(np.abs(fast_scores-scores)))
            fast_actions = [dict(r, gara_value=float(s)) for r, s in zip(evaluation, fast_scores)]
            key = lambda r: (r["dataset"], r["query_id"], int(float(r["depth"])))
            same_order = [key(r) for r in dynamic_order(actions, "gara_value")] == [key(r) for r in dynamic_order(fast_actions, "gara_value")]
            if error > 1e-10 or not same_order:
                raise ValueError("compiled inference differs from ordinary inference")
            report["compiled_max_abs_error"] = error
            report["compiled_full_order_matches"] = same_order
    write_json(args.out/"training_summary.json", report)
    print(f"Saved {args.learner} model and local outputs to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
