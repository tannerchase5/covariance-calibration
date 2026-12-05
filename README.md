# EKF Covariance Calibration

**Size:** the dataset download is about 0.3 GB (0.75 GB of CSVs on disk). Expanding it with the default `fields.json` writes about 2.7 GB more.

## Setup

Repo setup & fetch dataset:

```
git submodule update --init
```

Python packages (Python 3.12):

```
pip install -r requirements.txt
```


## Expand the dataset

- `expand_dataset` runs the filters over `dataset/` and writes `dataset/<filter>/<scenario>/filter.npz`.
- `fields.json` selects which fields are written.
- optional arguments: `[dataset dir] [fields.json]`

**Windows (x64):** run `expand_dataset.exe` from the repo root. If SmartScreen blocks it, choose **More info → Run anyway**.

**Other platforms, or to build it yourself:** requires CMake 3.16+ and a C++17 compiler.

```
cmake -S . -B build
cmake --build build --config Release
```

Then run the built `expand_dataset` from the repo root .

## Training notebooks

1. `01_regression_all_inputs`: regression model, all inputs
2. `02_regression_reduced`: regression model, reduced inputs
3. `03_sequence_gru`: sequence model, GRU
4. `04_sequence_cnn`: sequence model, CNN
5. `05_sequence_cnn_gru`: sequence model, CNN + GRU
6. `06_comparison`: comparison of all models
