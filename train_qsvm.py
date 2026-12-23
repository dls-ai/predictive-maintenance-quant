"""Train a Quantum SVM on motor_130_dataset.csv and compare it with a classical SVM (UC-061).

Run inside the venv:  .venv\\Scripts\\python train_qsvm.py [dataset.csv]
Writes qsvm_model.joblib and confusion_matrix.png (with the dataset's suffix, e.g. _100k).
"""
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qiskit.circuit.library import z_feature_map, zz_feature_map
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score, recall_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

CSV = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".csv") else "motor_130_dataset.csv"
TAG = CSV.removeprefix("motor_130_dataset").removesuffix(".csv")  # "" for the original data
MODEL = f"qsvm_model{TAG}.joblib"
SENSORS = ["temperature_c", "vibration_g", "current_a", "rpm"]  # one qubit each
STATES = ["Normal", "Warning", "Critical"]
WINDOW = 30  # seconds
CS = [0.1, 1, 10, 100, 1000]


def make_windows(df):
    """Fill gaps from past readings only, then average each sensor over 30 s windows."""
    df = df.copy()
    df[SENSORS] = df.groupby("run_id")[SENSORS].ffill()
    df["label"] = df["condition"].map(STATES.index)
    g = df.groupby(["run_id", df["t_s"] // WINDOW])
    full = g["t_s"].transform("size") == WINDOW  # drop a run's last partial window
    g = df[full].groupby(["run_id", df["t_s"][full] // WINDOW])
    X, y = g[SENSORS].mean(), g["label"].median().astype(int)
    assert not X.isna().any().any()
    return X.to_numpy(), y.to_numpy(), X.index.get_level_values("run_id").to_numpy()


def make_kernel(name, reps):
    n = len(SENSORS)
    fmap = (z_feature_map(n, reps=reps) if name == "Z"
            else zz_feature_map(n, reps=reps, entanglement="linear"))
    return FidelityStatevectorKernel(feature_map=fmap)


def svc(kernel, C, **kw):
    return SVC(kernel=kernel, C=C, class_weight="balanced", **kw)


def macro_f1(y, p):
    return f1_score(y, p, average="macro")


def predict(bundle, X):
    """X: rows of [temperature, vibration, current, rpm] window averages."""
    kernel = make_kernel(bundle["map"], bundle["reps"])
    return bundle["svc"].predict(kernel.evaluate(bundle["scaler"].transform(X), bundle["X_fit"]))


def main():
    X, y, run = make_windows(pd.read_csv(CSV))
    # Split whole runs. Fault types cycle every 4 runs, so each split gets every type.
    block = (run - 1) // 4 % 5
    tr, va, te = block < 3, block == 3, block == 4
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert not set(run[a]) & set(run[b])
    print(f"windows: train {tr.sum()}, validation {va.sum()}, test {te.sum()}")

    # Pick settings on the validation runs. The test runs are not touched here.
    q, c = [], []
    for top in (0.5, 1.0, 2.0, np.pi):
        s = MinMaxScaler((0, top)).fit(X[tr])
        A, B = s.transform(X[tr]), s.transform(X[va])
        for name in ("Z", "ZZ"):
            for reps in (1, 2):
                k = make_kernel(name, reps)
                Ktr, Kva = k.evaluate(A), k.evaluate(B, A)
                q += [(macro_f1(y[va], svc("precomputed", C).fit(Ktr, y[tr]).predict(Kva)),
                       name, reps, top, C) for C in CS]
    s = MinMaxScaler().fit(X[tr])
    for gamma in (0.1, 0.3, 1, 3, 10, 30):
        for C in CS:
            m = svc("rbf", C, gamma=gamma).fit(s.transform(X[tr]), y[tr])
            c.append((macro_f1(y[va], m.predict(s.transform(X[va]))), gamma, C))

    print("\nbest validation macro F1 per quantum feature map:")
    for name in ("Z", "ZZ"):
        for reps in (1, 2):
            b = max((r for r in q if r[1:3] == (name, reps)), key=lambda r: r[0])
            print(f"  {name:2s} reps={reps}  F1={b[0]:.3f}  scale=0..{b[3]:.2f}  C={b[4]}")
    best_q, best_c = max(q, key=lambda r: r[0]), max(c, key=lambda r: r[0])
    print("chosen quantum  :", best_q)
    print("chosen classical:", best_c)

    # Refit both on train + validation, then score once on the unseen test runs.
    fit = tr | va
    _, name, reps, top, C = best_q
    scaler = MinMaxScaler((0, top)).fit(X[fit])
    X_fit = scaler.transform(X[fit])
    model = svc("precomputed", C).fit(make_kernel(name, reps).evaluate(X_fit), y[fit])
    joblib.dump({"map": name, "reps": reps, "scaler": scaler, "svc": model, "X_fit": X_fit}, MODEL)
    bundle = joblib.load(MODEL)  # score the saved file, not the in-memory model
    pq = predict(bundle, X[te])

    s = MinMaxScaler().fit(X[fit])
    rbf = svc("rbf", best_c[2], gamma=best_c[1]).fit(s.transform(X[fit]), y[fit])
    pc = rbf.predict(s.transform(X[te]))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, title, p in zip(axes, ("Quantum SVM", "Classical RBF SVM"), (pq, pc)):
        print(f"\n=== {title} on unseen test runs ===")
        print(classification_report(y[te], p, target_names=STATES, digits=3))
        d = ConfusionMatrixDisplay.from_predictions(
            y[te], p, display_labels=STATES, cmap="Blues", colorbar=False, ax=ax)
        print(d.confusion_matrix)
        ax.set_title(f"{title} (macro F1 {macro_f1(y[te], p):.3f})")
    fig.tight_layout()
    fig.savefig(f"confusion_matrix{TAG}.png", dpi=150)

    # Uncertainty: windows in a run are related, so resample whole runs.
    rng, runs = np.random.default_rng(0), np.unique(run[te])
    idx = {r: np.flatnonzero(run[te] == r) for r in runs}
    diff = []
    for _ in range(2000):
        i = np.concatenate([idx[r] for r in rng.choice(runs, len(runs))])
        diff.append(macro_f1(y[te][i], pq[i]) - macro_f1(y[te][i], pc[i]))
    print("\nquantum - classical macro F1, 95% interval:", np.percentile(diff, [2.5, 97.5]).round(3))

    t = time.perf_counter()
    predict(bundle, X[te][:1])
    print(f"one live prediction: {time.perf_counter() - t:.2f} s")
    assert recall_score(y[te], pq, average="macro") > 0.6, "quantum model barely learned"


if __name__ == "__main__":
    main()
