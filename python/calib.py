from keras.callbacks import ReduceLROnPlateau
from keras.callbacks import EarlyStopping
from scipy.stats import chi2
from keras import ops
import pandas as pd
import numpy as np
import keras

DATASET = "../dataset"
FILTERS = ["ball1d", "singer9d", "attitude", "angrate"]
SCENARIOS = ["nominal", "noise_mismatch", "unmodeled", "nongaussian", "timing", "mixed"]
ALL_INPUTS = ["x_post", "P_prior", "P_post", "K", "S", "R", "y", "Qd"]
REDUCED_INPUTS = ["x_post", "y", "S", "P_post"]
COVARIANCES = ["P_prior", "P_post", "S", "R", "Qd"]

# Build full symmetric matrices from upper triangles
def full_matrix(upper, n):
    matrix = np.zeros((len(upper), n, n))
    rows, cols = np.triu_indices(n)
    matrix[:, rows, cols] = upper
    matrix[:, cols, rows] = upper
    return matrix

# Convert covariances to log variances and correlations
def covariance_features(upper):
    n = int((np.sqrt(8 * upper.shape[1] + 1) - 1) / 2)
    P = full_matrix(upper, n)

    variances = np.diagonal(P, axis1=1, axis2=2)
    std = np.sqrt(variances)
    rows, cols = np.triu_indices(n, 1)
    correlations = P[:, rows, cols] / (std[:, rows] * std[:, cols])

    return np.concatenate([np.log(variances), correlations], axis=1)

# Build input features for each update
def input_features(data, inputs, keep):
    features = []
    # Loop through inputs
    for field in inputs:
        values = data[field][keep]
        # Convert covariances
        if field in COVARIANCES:
            values = covariance_features(values)
        features.append(values.reshape(len(values), -1))
    return np.concatenate(features, axis=1)

# Build targets the loss needs for each update
def loss_targets(e, P_post):
    n = e.shape[1]
    L = np.linalg.cholesky(full_matrix(P_post, n))
    L_inv = np.linalg.inv(L).reshape(len(L), n * n)
    logdet = 2 * np.log(np.diagonal(L, axis1=1, axis2=2)).sum(axis=1)
    mask = np.ones(len(L))
    return np.column_stack([e, L_inv, logdet, mask])

# Load/split/standardize all scenarios of a filter
def load(filter_name, inputs, scenarios=SCENARIOS, max_runs=None):
    X, T, run, scenario = [], [], [], []

    # Loop through scenarios
    for name in scenarios:
        data = np.load(f"{DATASET}/{filter_name}/{name}/filter.npz")
        n = data["e_post"].shape[1]
        keep = slice(None)
        # Keep only first runs
        if max_runs:
            keep = data["run_id"] < max_runs

        X.append(input_features(data, inputs, keep))
        T.append(loss_targets(data["e_post"][keep], data["P_post"][keep]))
        run.append(data["run_id"][keep] + 100000 * SCENARIOS.index(name))
        scenario.append(np.full(len(run[-1]), name))

    X = np.concatenate(X)
    T = np.concatenate(T).astype(np.float32)
    run = np.concatenate(run)
    scenario = np.concatenate(scenario)

    split = np.full(len(run), "test", dtype="<U5")
    split[run % 10 < 8] = "train"
    split[run % 10 == 8] = "val"

    mean = X[split == "train"].mean(axis=0)
    std = X[split == "train"].std(axis=0)
    std[std < 1e-8 * np.maximum(np.abs(mean), 1)] = 1
    X = np.clip((X - mean) / std, -10, 10).astype(np.float32)

    print(f"{filter_name}: {n} states, {X.shape[1]} inputs, {len(X)} updates")
    return {"name": filter_name, "n": n, "n_out": n * n,
            "X": X, "T": T, "run": run, "scenario": scenario, "split": split}

# Group updates into padded runs
def sequences(data, split):
    rows = np.flatnonzero(data["split"] == split)
    starts = np.flatnonzero(np.diff(data["run"][rows], prepend=-1) != 0)
    ends = np.append(starts[1:], len(rows))
    length = max(ends - starts)

    X = np.zeros((len(starts), length, data["X"].shape[1]), np.float32)
    T = np.zeros((len(starts), length, data["T"].shape[1]), np.float32)
    row_index = np.full((len(starts), length), -1)
    # Loop through runs
    for i in range(len(starts)):
        run_rows = rows[starts[i]:ends[i]]
        X[i, :len(run_rows)] = data["X"][run_rows]
        T[i, :len(run_rows)] = data["T"][run_rows]
        row_index[i, :len(run_rows)] = run_rows

    return X, T, row_index

# Build correction matrix from model outputs
def calibration_matrix(output):
    n = int(np.sqrt(output.shape[-1]))
    output = ops.reshape(output, (-1, n, n))
    log_diagonal = ops.clip(ops.diagonal(output, axis1=1, axis2=2), -15, 15)
    C = ops.tril(output, -1) + ops.exp(log_diagonal)[:, :, None] * ops.eye(n)
    return C, log_diagonal

# Compute NLL and NEES
def nll_and_nees(targets, output):
    C, log_diagonal = calibration_matrix(output)
    n = C.shape[-1]
    e = targets[:, :n, None]
    L_inv = ops.reshape(targets[:, n:n + n * n], (-1, n, n))
    logdet_P = targets[:, n + n * n]

    w = ops.matmul(L_inv, ops.solve_triangular(C, e, lower=True))
    nees = ops.sum(w ** 2, axis=(1, 2))

    logdet = logdet_P + 2 * ops.sum(log_diagonal, axis=1)
    return logdet + nees, nees

# Average NLL over non-padded updates
def nll_loss(y_true, y_pred):
    targets = ops.reshape(y_true, (-1, y_true.shape[-1]))
    output = ops.reshape(y_pred, (-1, y_pred.shape[-1]))
    nll, _ = nll_and_nees(targets, output)

    mask = targets[:, -1]
    return ops.sum(nll * mask) / ops.sum(mask)

# Score model and uncorrected filter per scenario
def score(data, pred, rows, name):
    results = []
    bound = chi2.ppf(0.95, data["n"])
    scenario = data["scenario"][rows]

    # Loop through model
    for model, output in [(name, pred), ("C = I", np.zeros_like(pred))]:
        nll, nees = nll_and_nees(data["T"][rows], output.astype(np.float32))
        nll = ops.convert_to_numpy(nll)
        nees = ops.convert_to_numpy(nees)

        # Loop through scenarios
        for s in SCENARIOS:
            m = scenario == s
            # Skip missing scenarios
            if not m.any():
                continue
            results.append({"Model": model, "Filter": data["name"], "Scenario": s,
                            "NLL": nll[m].mean(), "NLL median": np.median(nll[m]),
                            "NEES mean": nees[m].mean(), "NEES median": np.median(nees[m]),
                            "In 95%": np.mean(nees[m] <= bound)})

    return results

# Fit static correction matrix to data
def constant_baseline(data):
    train = data["split"] == "train"
    val = data["split"] == "val"
    test = data["split"] == "test"
    ones = np.ones((len(data["X"]), 1), np.float32)

    model = keras.Sequential()
    model.add(keras.Input(shape=(1,)))
    model.add(keras.layers.Dense(data["n_out"], use_bias=False, kernel_initializer="zeros"))
    model.compile(loss=nll_loss, optimizer=keras.optimizers.Adam(0.01))

    early_stop = EarlyStopping(patience=4, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-5)
    model.fit(ones[train], data["T"][train], validation_data=(ones[val], data["T"][val]),
              epochs=30, batch_size=16384, callbacks=[early_stop, reduce_lr], verbose=0)

    pred = model.predict(ones[test], batch_size=65536, verbose=0)
    scores = pd.DataFrame(score(data, pred, test, "Constant C"))
    return scores[scores["Model"] == "Constant C"]
