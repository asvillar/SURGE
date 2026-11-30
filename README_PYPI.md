# SURGE — Surrogate Unified Robust Generation Engine

SURGE is a surrogate modeling framework for scientific workflows that
integrates Scientific Machine Learning (SciML) and AutoML features,
uncertainty quantification (UQ), and MLOps-style provenance in a single
declarative pipeline. One YAML spec (or Python API) covers
**load → schema → split → train → HPO → metrics → UQ → artifacts → figures**,
backed by an extensible registry of 50 model adapters across scikit-learn,
PyTorch, TensorFlow/Keras, and Gaussian-process backends — with every run
reproducible from its own `runs/<tag>/` directory.

**v0.1.0** · License: BSD-3-Clause · [DOE CODE 179819](https://www.osti.gov/doecode/biblio/179819) · DOI [10.11578/dc.20260422.5](https://doi.org/10.11578/dc.20260422.5)

![SURGE architecture: ingest & characterize, model & optimize, evaluate & quantify, report & deploy](https://raw.githubusercontent.com/asvillar/SURGE/v0.1.0/docs/assets/readme/architecture.png)

**Built on**

[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)](https://numpy.org) [![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat&logo=scipy&logoColor=white)](https://scipy.org) [![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org) [![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)](https://scikit-learn.org) [![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org) [![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)](https://www.tensorflow.org) [![Optuna](https://img.shields.io/badge/Optuna-002C76?style=flat&logo=optuna&logoColor=white)](https://optuna.org) [![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat&logo=mlflow&logoColor=white)](https://mlflow.org) [![ONNX](https://img.shields.io/badge/ONNX-005CED?style=flat&logo=onnx&logoColor=white)](https://onnx.ai)

Names and logos are trademarks of their respective projects; they appear here to state a dependency and do not imply endorsement of SURGE by those projects.


## Install

```bash
pip install surge-ml
```

| Extra | Adds | Install |
|-------|------|---------|
| *(base)* | sklearn, pandas, Optuna, plotting | `pip install surge-ml` |
| `torch` | PyTorch model families | `pip install "surge-ml[torch]"` |
| `onnx` | ONNX export + runtime parity tests | `pip install "surge-ml[onnx]"` |
| `benchmarks` | h5py for the benchmark suite | `pip install "surge-ml[benchmarks]"` |
| `tensorflow` | TF ≥ 2.21 + tf-keras → `keras.mlp` adapter | `pip install "surge-ml[tensorflow]"` |
| `gpflow` | TF stack for GPflow GPs — finish with `pip install gpflow --no-deps` (its published metadata pins numpy<2, unresolvable next to the TF floor above, though GPflow itself runs fine on NumPy 2.x) | `pip install "surge-ml[gpflow]"` |
| `all` | torch + onnx + shap + mlflow + benchmarks + tensorflow (not gpflow — see the no-deps note above) | `pip install "surge-ml[all]"` |

Requires Python 3.10 to 3.13.

From source — clone the repository and run it:

```bash
git clone https://github.com/asvillar/SURGE.git && cd SURGE
python3 -m venv .venv && source .venv/bin/activate                     # needs Python 3.10 to 3.13
pip install -e .                                                       # add ".[torch]" for the neural models
surge version && surge models                                          # check the install
python -m examples.quickstart --dataset diabetes --model rf --infer    # 5 s smoke run -> runs/diabetes_rf/
```

## Quickstart

Your own table, three commands:

```bash
surge init --data my_data.csv --target y --yes --out spec.yaml   # inspect the data, write a commented spec
surge validate spec.yaml                                         # schema-check it
surge run spec.yaml                                               # train, tune, evaluate -> runs/<tag>/
```

A fusion surrogate end to end — QLKNN turbulent transport with an Optuna
HPO campaign, live monitoring and the mission-control dashboard:

```bash
pip install "surge-ml[torch]" fusion_surrogates
surge data export plasma.qlknn_transport qlknn.csv          # 10 gyrokinetic inputs -> efeITG
surge init --data qlknn.csv --target efeITG --goal accuracy --budget standard --yes --out qlknn.yaml
surge run qlknn.yaml                                        # RF + residual MLP, 10-trial search
surge monitor runs/qlknn --watch 30                         # second terminal
surge viz runs/qlknn --units gB                             # mission control, HPO, training, parity
surge bench -b plasma.qlknn_transport -m all --seeds 3      # leaderboard against the published gate
surge report --out leaderboard.html                         # self-contained HTML dashboard
```

Every run writes `metrics.json`, trained models, scalers, per-split
predictions and model cards to `runs/<tag>/`; `surge models` lists the
registered adapters.

![SURGE mission control for a 200-trial Optuna campaign on QLKNN transport: per-trial validation curves, search convergence with the best trial starred, run summary, best-trial training curves and parameter sensitivity](https://raw.githubusercontent.com/asvillar/SURGE/v0.1.0/docs/assets/readme/mission_control.png)

`surge viz runs/<tag>` draws this mission-control dashboard for any run with a search, next to the parity, convergence and training-curve figures.

## Benchmarks

SURGE is built for the fusion energy sciences community: its benchmark
suite leads with public fusion datasets (QLKNN10D turbulent transport,
ConStellaration stellarator equilibria, SOLPS-NN divertor exhaust, the
C-Mod density-limit database), followed by operator-learning fields
(PDEBench, TheWell) and a tutorial tier of general tabular and vision
datasets (California housing, superconductor critical temperature,
MNIST/CIFAR-10, …) you can pull and run in a minute. Every benchmark has a
citation, a published pass threshold and machine-readable `result.json`
artifacts. Headline numbers from the fusion benchmarks:

- **QLKNN10D plasma transport** — R² 0.989 on 200k held-out QuaLiKiz ITG
  fluxes, reproduced end-to-end from public data (gate R² ≥ 0.95).
- **ConStellaration stellarator design** — mean R² 0.916 across 8 VMEC++
  equilibrium metrics (gate R² ≥ 0.85).
- **C-Mod density-limit precursor detection** — discharge-grouped split of the
  MIT-PSFC open database on the natural 1.4 % imbalance: random forest AUROC
  0.9999 against 0.973 for the Greenwald-fraction scaling (gate AUROC ≥ 0.99).
- **SOLPS-NN divertor exhaust** (in progress) — an in-context tabular
  foundation model (`kumo.tabular_regressor`) reaches 8.4 % median relative
  error on the peak target heat flux with no training, against the
  published 13 % from tuned five-fold networks.

Full ledger with per-benchmark status: [docs/benchmarks/README.md](https://github.com/asvillar/SURGE/blob/v0.1.0/docs/benchmarks/README.md).

![QLKNN10D reproduction: residual MLP R2 0.989 on held-out QuaLiKiz ITG fluxes, parity density plot](https://raw.githubusercontent.com/asvillar/SURGE/v0.1.0/docs/assets/readme/qlknn10d.png)

## Learn more

- [Full README](https://github.com/asvillar/SURGE/blob/v0.1.0/README.md) — architecture, highlights, visualization system, all 50 model adapters
- [Getting started](https://github.com/asvillar/SURGE/blob/v0.1.0/docs/GETTING_STARTED.md)
- [Benchmark ledger](https://github.com/asvillar/SURGE/blob/v0.1.0/docs/benchmarks/README.md) — status, gates and data citations per benchmark
- [References](https://github.com/asvillar/SURGE/blob/v0.1.0/README.md#references) — the datasets, architectures and software behind the suite
- [Changelog](https://github.com/asvillar/SURGE/blob/v0.1.0/CHANGELOG.md)
- [Citation](https://github.com/asvillar/SURGE/blob/v0.1.0/CITATION.cff) — DOE CODE 179819, DOI [10.11578/dc.20260422.5](https://doi.org/10.11578/dc.20260422.5)

## License

BSD-3-Clause — see [LICENSE](https://github.com/asvillar/SURGE/blob/v0.1.0/LICENSE) and [NOTICE](https://github.com/asvillar/SURGE/blob/v0.1.0/NOTICE).
