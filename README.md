# EKF Covariance Calibration

**Size:** the dataset download is about 0.3 GB (0.75 GB of CSVs on disk). Expanding it with the default `fields.json` writes about 2.7 GB more.

## Setup

Repo setup & fetch dataset:

```
git submodule update --init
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
