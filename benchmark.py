"""Quantum vs classical benchmarks for the UC-061 report.

Run inside the venv:  .venv\\Scripts\\python benchmark.py [dataset.csv]  -> writes benchmark_results[_suffix].json
Uses the settings train_qsvm.py picked on validation runs; scores on the same unseen test runs.
"""
import json
import time

import numpy as np
import pandas as pd
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector
from sklearn.metrics import f1_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from train_qsvm import CSV, TAG, make_kernel, make_windows

# name: (kind, feature map, reps, scale top, C, gamma), as train_qsvm.py tuned them on each dataset
TUNED = {
    "": {"Quantum Z (chosen)": ("q", "Z", 1, np.pi, 10, None),
         "Quantum ZZ (entangled)": ("q", "ZZ", 1, 0.5, 100, None),
         "Classical RBF SVM": ("c", None, None, 1.0, 10, 10)},
    "_100k": {"Quantum Z": ("q", "Z", 1, np.pi, 10, None),
              "Quantum ZZ (entangled, chosen)": ("q", "ZZ", 1, 1.0, 100, None),
              "Classical RBF SVM": ("c", None, None, 1.0, 100, 3)},
}
MODELS = TUNED[TAG]
SIZES, REPEATS = [30, 60, 120, 240, 480, 960], 5


def fit_predict(spec, Xa, ya, Xb):
    kind, fmap, reps, top, C, gamma = spec
    s = MinMaxScaler((0, top)).fit(Xa)
    A, B = s.transform(Xa), s.transform(Xb)
    t0 = time.perf_counter()
    if kind == "q":
        k = make_kernel(fmap, reps)
        m = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(k.evaluate(A), ya)
        t1 = time.perf_counter()
        p = m.predict(k.evaluate(B, A))
    else:
        m = SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced").fit(A, ya)
        t1 = time.perf_counter()
        p = m.predict(B)
    return p, t1 - t0, (time.perf_counter() - t1) / len(Xb)


def main():
    X, y, run = make_windows(pd.read_csv(CSV))
    block = (run - 1) // 4 % 5
    fit, te = block < 4, block == 4
    Xf, yf = X[fit], y[fit]
    sizes = sorted({n for n in SIZES if n < len(Xf)} | {len(Xf)})
    print(CSV, 'windows: fit', len(Xf), 'test', te.sum())
    out = {"accuracy_by_size": [], "timing": [], "qubits": []}

    # 1. Macro F1 on unseen test runs as the training set grows (random subsets, 5 repeats).
    rng = np.random.default_rng(0)
    for n in sizes:
        picks = [np.arange(len(Xf))] if n == len(Xf) else \
                [rng.choice(len(Xf), n, replace=False) for _ in range(REPEATS)]
        for name, spec in MODELS.items():
            f1 = []
            for i in picks:
                if len(set(yf[i])) < 3:
                    continue
                p, _, _ = fit_predict(spec, Xf[i], yf[i], X[te])
                f1.append(f1_score(y[te], p, average="macro"))
            r = {"model": name, "n": n, "f1": round(float(np.mean(f1)), 4),
                 "lo": round(float(np.min(f1)), 4), "hi": round(float(np.max(f1)), 4)}
            out["accuracy_by_size"].append(r)
            print(r)

    # 2. Time on this laptop, full training set (median of 3 runs).
    for name, spec in MODELS.items():
        runs = [fit_predict(spec, Xf, yf, X[te]) for _ in range(3)]
        r = {"model": name, "train_s": round(float(np.median([t for _, t, _ in runs])), 4),
             "predict_ms": round(float(np.median([q for _, _, q in runs])) * 1000, 4),
             "f1": round(f1_score(y[te], runs[0][0], average="macro"), 4)}
        out["timing"].append(r)
        print(r)

    # 3. Cost of simulating a quantum state on a classical computer, per extra qubit.
    for q in [4, 8, 12, 16, 18, 20, 22, 24]:
        circ = zz_feature_map(q, reps=1, entanglement="linear")
        x = np.random.default_rng(q).uniform(0, 1, circ.num_parameters)
        t0 = time.perf_counter()
        Statevector(circ.assign_parameters(x))
        r = {"qubits": q, "sim_s": round(time.perf_counter() - t0, 5),
             "memory_mb": round(2 ** q * 16 / 1e6, 3)}
        out["qubits"].append(r)
        print(r)

    # 4. Circuit runs needed on real quantum hardware (counts, not times).
    n_train = int(fit.sum())
    out["hardware"] = {"train_windows": n_train, "train_circuits": n_train * (n_train - 1) // 2,
                       "shots_per_circuit": 1024}
    print(out["hardware"])
    json.dump(out, open(f"benchmark_results{TAG}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
