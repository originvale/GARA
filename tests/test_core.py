"""Constructed examples only; no study records are used by these tests."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from gara_rag.allocation import action_curve, dynamic_order, precedence_ok, static_path_order, summarize
from gara_rag import gara
from gara_rag import model as comparators
from gara_rag.features import FEATURE_NAMES
from gara_rag.io import group_actions, read_csv, write_csv


def synthetic_actions():
    rows = []
    for query, initial, deltas, scores in (("synthetic-a", .2, (.2, -.1), (.8, .99)),
                                           ("synthetic-b", .4, (.3, 0.), (.7, .6))):
        for depth in (1, 2):
            rows.append(dict(dataset="synthetic", query_id=query, depth=depth,
                             initial_f1=initial, observed_delta=deltas[depth-1], gara_value=scores[depth-1]))
    return rows


class CoreInvariants(unittest.TestCase):
    def test_feature_dimension(self):
        self.assertEqual(len(FEATURE_NAMES), 32)
        self.assertEqual(len(set(FEATURE_NAMES)), 32)

    def test_hidden_successor_and_quota(self):
        rows = synthetic_actions()
        order = dynamic_order(rows, "gara_value")
        self.assertEqual([(r["query_id"], r["depth"]) for r in order],
                         [("synthetic-a", 1), ("synthetic-a", 2), ("synthetic-b", 1), ("synthetic-b", 2)])
        self.assertTrue(precedence_ok(order))
        self.assertEqual(len(order), len(rows))
        self.assertTrue(all("group" not in r for r in rows))

    def test_dynamic_updates_and_static_path(self):
        rows = synthetic_actions()
        rows[1]["gara_value"] = .1
        dynamic = dynamic_order(rows, "gara_value")
        static = static_path_order(rows, "gara_value")
        self.assertEqual([r["query_id"] for r in dynamic[:2]], ["synthetic-a", "synthetic-b"])
        self.assertEqual([r["query_id"] for r in static[:2]], ["synthetic-a", "synthetic-a"])
        self.assertTrue(precedence_ok(dynamic))
        self.assertTrue(precedence_ok(static))

    def test_hand_calculated_signed_curve(self):
        order = dynamic_order(synthetic_actions(), "gara_value")
        curve, area = action_curve(order)
        self.assertEqual([round(r["mean_f1_pp"], 8) for r in curve], [30., 40., 35.])
        self.assertAlmostEqual(area, 36.25)
        metrics = summarize(order)
        self.assertAlmostEqual(metrics["F1_at_10_pp"], 34.)
        self.assertAlmostEqual(metrics["F1_at_25_pp"], 40.)
        self.assertAlmostEqual(metrics["F1_at_50_pp"], 35.)

    def test_reject_incomplete_or_duplicate_pairs(self):
        rows = synthetic_actions()
        with self.assertRaises(ValueError):
            group_actions(rows[:-1])
        with self.assertRaises(ValueError):
            group_actions(rows + [rows[0]])

    def test_replay_cli_with_local_csv(self):
        path = Path(__file__).resolve().parents[1]/"scripts/reproduce_gara.py"
        spec = importlib.util.spec_from_file_location("local_replay", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_csv(root/"input.csv", synthetic_actions())
            with patch("sys.argv", [str(path), "--actions", str(root/"input.csv"), "--out", str(root/"output")]):
                self.assertEqual(module.main(), 0)
            metrics = read_csv(root/"output/metrics.csv")
            self.assertEqual(len(metrics), 2)
            self.assertAlmostEqual(float(metrics[0]["AUBPC_0_50_pp"]), 36.25)

    def test_gara_uses_one_profile_for_all_six_forests(self):
        rows = [dict.fromkeys(FEATURE_NAMES, 0.) |
                dict(dataset="synthetic", query_id=f"query-{i}", depth=d, observed_delta=.1)
                for i in range(5) for d in (1, 2)]
        fitted = []

        def record_fit(forest, x, y):
            fitted.append((forest.get_params(), len(x)))
            return forest

        def fake_parts(forest, xtrain, ytrain, held):
            return np.zeros((len(held), 10))

        head = dict(mean=np.zeros(39), scale=np.ones(39),
                    weight=np.zeros((5, 39)), bias=np.zeros(5))
        for profile, features, leaf in (("revision", .5, 5), ("submitted", 1., 10)):
            with self.subTest(profile=profile):
                fitted.clear()
                with (
                    patch.object(gara.ExtraTreesRegressor, "fit", autospec=True, side_effect=record_fit),
                    patch.object(gara.ExtraTreesRegressor, "predict", autospec=True,
                                 side_effect=lambda forest, x: np.zeros(len(x))),
                    patch.object(gara, "forest_parts", side_effect=fake_parts),
                    patch.object(gara, "fit_correction", return_value=head),
                    patch.object(gara, "leaf_tables", return_value=[]),
                ):
                    gara.fit_gara(rows, seed=20260830, profile=profile)
                self.assertEqual([n for _, n in fitted], [8] * 5 + [10])
                for params, _ in fitted:
                    self.assertEqual((params["max_features"], params["min_samples_leaf"]), (features, leaf))
                    self.assertEqual(params["n_estimators"], 350)
                    self.assertEqual(params["random_state"], 20260830)
                    self.assertFalse(params["bootstrap"])

    def test_training_cli_accepts_unlabelled_evaluation(self):
        path = Path(__file__).resolve().parents[1]/"scripts/train_models.py"
        spec = importlib.util.spec_from_file_location("local_training", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        development, evaluation = [], []
        for depth in (1, 2):
            row = dict.fromkeys(FEATURE_NAMES, 0.)
            row.update(dataset="synthetic", query_id="synthetic-dev", depth=depth, observed_delta=.1)
            development.append(row)
            row = dict.fromkeys(FEATURE_NAMES, 0.)
            row.update(dataset="synthetic", query_id="synthetic-eval", depth=depth)
            evaluation.append(row)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_csv(root/"dev.csv", development)
            write_csv(root/"eval.csv", evaluation)
            argv = [str(path), "--development", str(root/"dev.csv"), "--evaluation", str(root/"eval.csv"),
                    "--learner", "direct-gain", "--out", str(root/"output")]
            with patch("sys.argv", argv), patch.object(module, "fit_direct_gain") as fit, \
                    patch.object(module, "predict_direct_gain", return_value=np.zeros(2)) as predict, \
                    patch.object(module.joblib, "dump"):
                fit.return_value.get_params.return_value = {"min_samples_leaf": 5, "max_features": 0.5}
                self.assertEqual(module.main(), 0)
                self.assertEqual(fit.call_args.args[0][0]["query_id"], "synthetic-dev")
                self.assertEqual(fit.call_args.kwargs["profile"], "revision")
                self.assertEqual(fit.call_args.kwargs["seed"], 20260829)
                self.assertNotIn("observed_delta", predict.call_args.args[1][0])
            self.assertTrue((root/"output/scored_actions.csv").is_file())
            report = json.loads((root/"output/training_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(report["forest_profile"], "revision")
            self.assertEqual(report["forest_parameters"]["min_samples_leaf"], 5)
            with (
                patch("sys.argv", argv + ["--profile", "submitted", "--seed", "20260831"]),
                patch.object(module, "fit_direct_gain") as fit,
                patch.object(module, "predict_direct_gain", return_value=np.zeros(2)),
                patch.object(module.joblib, "dump"),
            ):
                fit.return_value.get_params.return_value = {"min_samples_leaf": 10, "max_features": 1.0}
                self.assertEqual(module.main(), 0)
                self.assertEqual(fit.call_args.kwargs["profile"], "submitted")
                self.assertEqual(fit.call_args.kwargs["seed"], 20260831)
            write_csv(root/"eval.csv", development)
            with patch("sys.argv", argv), patch.object(module, "fit_direct_gain") as fit:
                with self.assertRaisesRegex(ValueError, "overlap"):
                    module.main()
                fit.assert_not_called()

    def test_dbp_api_defaults_to_revision_and_retains_submitted_profile(self):
        rows = [dict.fromkeys(FEATURE_NAMES, 0.) |
                dict(dataset="synthetic", query_id="query-a", depth=d, observed_delta=.1)
                for d in (1, 2)]
        for kwargs, features, leaf in (({}, .5, 5), ({"profile": "submitted"}, 1., 10)):
            with self.subTest(kwargs=kwargs), patch.object(
                comparators.ExtraTreesClassifier, "fit", autospec=True,
                side_effect=lambda forest, x, y: forest,
            ):
                forest = comparators.fit_dynamic_benefit(rows, **kwargs)
                self.assertEqual((forest.max_features, forest.min_samples_leaf), (features, leaf))
                self.assertEqual(forest.n_estimators, 350)
                self.assertEqual(forest.random_state, 20260829)
                self.assertFalse(forest.bootstrap)

    def test_dbp_cli_resolves_default_and_explicit_profiles(self):
        path = Path(__file__).resolve().parents[1]/"scripts/train_models.py"
        spec = importlib.util.spec_from_file_location("local_dbp_training", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        rows = [dict.fromkeys(FEATURE_NAMES, 0.) |
                dict(dataset="synthetic", query_id="query-a", depth=d, observed_delta=.1)
                for d in (1, 2)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_csv(root/"dev.csv", rows)
            argv = [str(path), "--development", str(root/"dev.csv"),
                    "--learner", "dbp", "--out", str(root/"output")]
            for extra, expected in (([], "revision"), (["--profile", "submitted"], "submitted")):
                with self.subTest(profile=expected), patch("sys.argv", argv + extra), \
                        patch.object(module, "fit_dynamic_benefit") as fit, \
                        patch.object(module.joblib, "dump"):
                    fit.return_value.get_params.return_value = {"profile": expected}
                    self.assertEqual(module.main(), 0)
                    self.assertEqual(fit.call_args.kwargs["profile"], expected)
                    self.assertEqual(fit.call_args.kwargs["seed"], 20260829)
                report = json.loads((root/"output/training_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(report["forest_profile"], expected)

    def test_resampling_cli_averages_all_model_seeds(self):
        path = Path(__file__).resolve().parents[1]/"scripts/reproduce_workload_intervals.py"
        spec = importlib.util.spec_from_file_location("local_intervals", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        prediction = np.zeros((2, 2, 10, 2))
        prediction[0, 1] = 1.
        samples = np.zeros((3, 2, 4))
        samples[:, 0, 0] = 10.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            np.savez(root/"synthetic.npz", prediction=prediction, quality=np.zeros((10, 3)),
                     domains=np.zeros(10, dtype=int), names=np.array(["synthetic-a", "synthetic-b"]))
            argv = [str(path), "--input", str(root/"synthetic.npz"), "--out", str(root/"output"), "--draws", "3"]
            with patch("sys.argv", argv), patch.object(module, "resample", return_value=samples), \
                    patch.object(module, "values", side_effect=lambda score, quality: np.array([score.sum(), 0., 0., 0.])):
                self.assertEqual(module.main(), 0)
            contrast = read_csv(root/"output/contrasts.csv")[0]
            self.assertEqual(float(contrast["difference"]), 10.)
            self.assertEqual(float(contrast["lower95"]), 10.)


if __name__ == "__main__":
    unittest.main()
