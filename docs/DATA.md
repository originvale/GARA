# Local input formats

Prepare inputs outside this repository. No experiment records or trained
weights are included in the release.

## Development action CSV

Each query has two rows, with `depth` equal to 1 and 2. Required fields:

| Field | Meaning |
| --- | --- |
| `dataset` | Dataset identifier |
| `query_id` | Query identifier, unique within a dataset |
| `depth` | Follow-up action depth: 1 or 2 |
| All names in `gara_rag.features.FEATURE_NAMES` | 32 finite numeric pre-action features |
| `observed_delta` | F1 after this action minus F1 before it, on the [0, 1] scale |

For example, inspect the required feature names with:

```bash
python -c "from gara_rag.features import FEATURE_NAMES; print('\n'.join(FEATURE_NAMES))"
```

GARA keeps the two actions together in deterministic, dataset-stratified query
folds. Supply at least five queries per dataset for five-fold training.
Evaluation query identifiers must not overlap development identifiers.

## Evaluation and scored-action CSV

Prediction requires `dataset`, `query_id`, `depth`, and the same 32 features.
Quality labels are not used by prediction.

Replay additionally requires:

| Field | Meaning |
| --- | --- |
| `initial_f1` | The query's initial F1, repeated on both rows, on the [0, 1] scale |
| `observed_delta` | Observed action-level signed F1 change |
| `gara_value` | Predicted action value; `--score-field` can select another column |

The optional `group` field defaults to `dataset::query_id`. Use one consistent
group per query. Replay exposes the second action only after the first executes.
The budget is one action per query on average, or 50% of the two-action capacity.
Metrics are reported on the 0–100 scale. Fractional checkpoints for small input
pools are linearly interpolated along the action curve.

## Workload-resampling NPZ

The optional resampling script accepts a locally prepared NumPy archive:

| Array | Shape and meaning |
| --- | --- |
| `prediction` | `[methods, seeds, queries, 2]`, predicted action values |
| `quality` | `[queries, 3]`, observed F1 at R0, R1, and R2 |
| `domains` | `[queries]`, dataset identifiers for stratification |
| `names` | `[methods]`, unique method names; the first is the reference method |

Rows must use the same query order in every array, with the intended deterministic
tie order. All methods share the same quality array. Each resampled workload is
reallocated independently. The script reports mean contrasts across supplied
model seeds; it does not fit models. The compiled resampling interface requires
a query count divisible by 10 so its 10% and 25% checkpoints are exact integers.
