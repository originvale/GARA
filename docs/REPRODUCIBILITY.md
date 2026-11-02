# Running the implementation

The release provides algorithms and configuration. To reproduce measurements,
prepare local development and evaluation inputs using [the documented schema](DATA.md).
No Reader service or retrieval index is contacted by these offline scripts.

## GARA training

`scripts/train_models.py` fits the final estimator using development outcomes.
The implementation uses:

- 32 pre-action features and observed signed F1 gains;
- five dataset-stratified folds grouped by query;
- 350 ExtraTrees with a minimum leaf size of 10;
- a 39-dimensional correction input and 200 correction parameters;
- 300 pointwise fitting steps followed by 100 joint steps;
- 50 fixed legal sets for budget-weighted listwise supervision.

These settings are listed in `configs/paper_main.yaml`. The training implementation
defines the corresponding constants; the YAML file records the configuration
and is not an automatic override interface.

```bash
python scripts/train_models.py --development /path/to/development.csv --out /path/to/local_model
```

The optional `--evaluation` argument writes evaluation predictions without
using evaluation labels for fitting. If the evaluation table also includes
`initial_f1` and `observed_delta`, the script writes replay metrics. The
`--verify-compiled` option compares ordinary and compiled GARA inference on
those user-supplied states.

`--learner direct-gain` fits a scalar ExtraTrees regressor, `--learner dbp`
fits a positive-gain probability classifier, and `--learner ridge` fits a
standardized Ridge regressor. All comparators consume the same feature schema.
Ridge scaling is fitted on development inputs only. Its default alpha is 10;
choose alpha on development validation data when using a new dataset.

## Allocation replay

```bash
python scripts/reproduce_gara.py --actions /path/to/scored_actions.csv --out /path/to/local_replay
```

The output includes dynamic and static metrics and their budget curves.
AUBPC is the trapezoidal mean F1 over 0–50% of the two-action capacity.
Both policies use identical supplied scores and observations.

## Optional paired workload resampling

```bash
python scripts/reproduce_workload_intervals.py --input /path/to/workload.npz --out /path/to/local_intervals --draws 2000
```

Sampling is stratified by dataset, and every method receives the same sampled
query indices. The first method in `names` is compared with all others using
paired AUBPC differences and a Bonferroni adjustment over those contrasts.

## Code checks

```bash
python -m unittest discover -s tests -v
python scripts/check_release.py
```

Tests construct synthetic states and action pools. The release check rejects
data files, model weights, private directories, and unexpected file types.
