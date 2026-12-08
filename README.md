# GARA

Reference implementation for **State-Aware Dynamic Retrieval Allocation for
Resource-Constrained Multi-Hop Question Answering**.

GARA allocates a shared follow-up retrieval budget across independent queries.
It estimates the signed value of each next legal action from a 32-dimensional
pre-action state, combining a forest estimator with probability–magnitude
correction and budget-weighted listwise learning. After an action executes,
only the selected query's successor is updated in the priority queue.

![GARA architecture](docs/assets/gara_architecture.png)

## Installation

Use Python 3.12:

```bash
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
```

## Train on your own inputs

Prepare a development action table following [the input schema](docs/DATA.md).
Both actions of a query must stay in the same development or evaluation split.

GARA, direct-gain regression, and DBP use the revision forest by default.
Use `--profile submitted` for the original submission settings.
Use `--seed` to select a training seed. See the
[settings and defaults](docs/REPRODUCIBILITY.md#gara-training).

```bash
python scripts/train_models.py --development /path/to/development.csv --out /path/to/local_model
```

To also predict evaluation actions and calculate replay metrics:

```bash
python scripts/train_models.py --development /path/to/development.csv --evaluation /path/to/evaluation.csv --out /path/to/local_model --verify-compiled
```

The training script also accepts `--learner direct-gain`, `--learner dbp`, or
`--learner ridge`. The Ridge parameter is supplied with `--ridge-alpha`;
hyperparameters should be selected using development data.

## Replay scored actions

```bash
python scripts/reproduce_gara.py --actions /path/to/scored_actions.csv --score-field gara_value --out /path/to/local_replay
```

This evaluates dynamic allocation and static path commitment using the same
input scores. See [the running guide](docs/REPRODUCIBILITY.md) for the training
settings and optional workload resampling.

## Source layout

| Path | Contents |
| --- | --- |
| `src/gara_rag/features.py` | Construction of the 32-dimensional state |
| `src/gara_rag/gara.py` | Cross-fitting, structured correction, and listwise training |
| `src/gara_rag/allocation.py` | Prefix-legal allocation and budget-curve metrics |
| `src/gara_rag/fast_gara.py` | Compiled single-state inference |
| `src/gara_rag/model.py` | Direct-gain, probability, and Ridge comparators |
| `src/gara_rag/workload_resampling.py` | Paired workload resampling |
| `configs/paper_main.yaml` | Revision training settings |
| `configs/paper_submitted.yaml` | Original submission training settings |

## Data and license

This repository distributes source code, configuration, and documentation.
Experiment records, query lists, features, predictions, trajectories, logs,
and trained weights are not distributed here. Obtain the benchmark datasets from
their original sources: [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop),
[HotpotQA](https://hotpotqa.github.io/), and [MuSiQue](https://github.com/StonyBrookNLP/musique).
Supply local inputs through the documented interfaces. Tests use constructed examples only.

The evaluation data for Tables 2 and 3 of the original submission are available in [GARA Main Experiment Data](https://github.com/originvale/GARA-Main-Experiment-Data).

The source code is licensed under [Apache-2.0](LICENSE).
