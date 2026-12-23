"""Simulated 1 Hz sensor telemetry for a 130-size brushed DC motor (UC-061).

SYNTHETIC data: use it to build and test the pipeline, then replace it with ESP32 recordings.
Run: python make_dataset.py                -> 60 runs x 600 s = 36,000 rows, motor_130_dataset.csv
     python make_dataset.py 200 500 FILE   -> 200 runs x 500 s = 100,000 rows into FILE
"""
import csv
import sys

import numpy as np

RUNS, SECONDS, SEED = 60, 600, 61
OUT = "motor_130_dataset.csv"
if len(sys.argv) == 4:
    RUNS, SECONDS, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
FAULTS = ["healthy", "overload", "bearing_wear", "imbalance"]
STATES = ["Normal", "Warning", "Critical"]

# Published (Pololu 1117, at 6 V): 11500 rpm free-run, 70 mA free-run, 800 mA stall.
V, RPM0, I0, I_STALL = 6.0, 11500, 0.070, 0.800
R = V / I_STALL                  # 7.5 ohm
KE = (V - I0 * R) / RPM0         # back-EMF, volts per rpm

# ASSUMED, not from a datasheet. Calibrate these against your own motor (Phase 6).
R_TH, TAU = 35.0, 280.0          # case-to-air K/W, thermal time constant s
VIB0 = 0.25                      # healthy vibration, g RMS at free-run speed
WARN, CRIT = 1 / 3, 2 / 3        # label boundaries on injected fault severity
# Effect at severity 1.0: (extra current A, extra vibration g RMS)
EFFECT = {"healthy": (0, 0), "overload": (0.30, 0.10),
          "bearing_wear": (0.12, 1.00), "imbalance": (0.03, 1.80)}
MISSING = 0.003                  # fraction of blank cells per sensor


def simulate(run, rng):
    fault = FAULTS[run % 4]
    t = np.arange(SECONDS)
    # Fault grows linearly from a random onset to a random final severity.
    onset, final = rng.uniform(30, 200), rng.uniform(0.85, 1.0)
    sev = np.clip((t - onset) / (SECONDS - onset), 0, 1) * final * (fault != "healthy")
    d_amp, d_vib = EFFECT[fault]

    ambient = rng.uniform(24, 33)
    volts = V * rng.uniform(0.97, 1.03) + 0.03 * np.sin(t / rng.uniform(40, 90))
    load = rng.uniform(0.03, 0.08) * (1 + 0.1 * np.sin(t / rng.uniform(15, 60)))
    amps = I0 + load + d_amp * sev

    temp, rpm = np.empty(SECONDS), np.empty(SECONDS)
    T = ambient + rng.uniform(0, 12)                    # cold or warm start
    for k in t:
        r = R * (1 + 0.0039 * (T - 25))                 # copper resistance rises with heat
        rpm[k] = (volts[k] - amps[k] * r) / KE
        heat = amps[k] ** 2 * r + I0 * KE * rpm[k]      # copper + friction loss, W
        T += (ambient + R_TH * heat - T) / TAU
        temp[k] = T
    vib = (VIB0 * rng.uniform(0.8, 1.2) + d_vib * sev) * (rpm / RPM0) ** 2

    # What the sensors would report.
    temp = np.round((temp + rng.uniform(-.5, .5)) / 0.0625) * 0.0625   # DS18B20, 12-bit
    amps = amps + rng.uniform(-.01, .01) + rng.normal(0, .006, SECONDS)  # ACS712, 1 s mean
    rpm = np.round(rpm * rng.normal(1, .004, SECONDS) / 60) * 60       # 1 pulse/rev, 1 s gate
    vib = np.abs(vib * rng.normal(1, .06, SECONDS) + rng.normal(0, .01, SECONDS))

    x = np.column_stack([temp, vib, amps, rpm])
    x[rng.random(x.shape) < MISSING] = np.nan
    return fault, x, np.digitize(sev, [WARN, CRIT])


def write():
    rng = np.random.default_rng(SEED)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "t_s", "temperature_c", "vibration_g", "current_a", "rpm",
                    "fault_type", "condition"])
        for run in range(RUNS):
            fault, x, y = simulate(run, rng)
            for k in range(SECONDS):
                cells = ["" if np.isnan(v) else s % v
                         for v, s in zip(x[k], ("%.4f", "%.3f", "%.3f", "%.0f"))]
                w.writerow([run + 1, k, *cells, fault, STATES[y[k]]])


def check():
    rows = list(csv.DictReader(open(OUT, newline="")))
    cols = ["temperature_c", "vibration_g", "current_a", "rpm"]
    x = np.array([[float(r[c] or "nan") for c in cols] for r in rows])
    y = np.array([STATES.index(r["condition"]) for r in rows])
    fault = np.array([r["fault_type"] for r in rows])
    assert len(rows) == RUNS * SECONDS
    assert 0 < np.isnan(x).mean() < 0.01

    # Physics: published free-run point is reproduced, readings stay in motor/sensor range.
    assert abs((V - I0 * R) / KE - RPM0) < 1
    lo, hi = np.nanmin(x, 0), np.nanmax(x, 0)
    assert lo[0] > 20 and hi[0] < 125 and hi[1] < 16        # DS18B20, MPU6050 limits
    assert lo[2] > 0 and hi[2] < I_STALL and lo[3] > 0 and hi[3] < RPM0 * 1.05
    m = {(f, s): np.nanmean(x[(fault == f) & (y == s)], 0) for f in FAULTS[1:] for s in (0, 2)}
    assert m["overload", 2][2] > 2 * m["overload", 0][2]    # more load: more amps,
    assert m["overload", 2][3] < 0.85 * m["overload", 0][3]  # fewer rpm,
    assert m["overload", 2][0] > m["overload", 0][0] + 5    # hotter
    assert m["imbalance", 2][1] > 3 * m["imbalance", 0][1]

    print(f"{len(rows)} rows")
    for c, a, b in zip(cols, lo, hi):
        print(f"  {c:14s} {a:9.3f} .. {b:9.3f}")
    for s, name in enumerate(STATES):
        print(f"  {name:9s}{(y == s).mean():6.1%}  mean", np.round(np.nanmean(x[y == s], 0), 3))

    # Learnability: 30 s windows, 5-NN, test on runs never seen in training.
    W = 30
    k = SECONDS // W * W  # drop each run's last partial window
    xw = x.reshape(RUNS, SECONDS, 4)[:, :k].reshape(-1, W, 4)
    yw = y.reshape(RUNS, SECONDS)[:, :k].reshape(-1, W)
    feat = np.hstack([np.nanmean(xw, 1), np.nanstd(xw, 1)])
    lab = np.median(yw, 1).astype(int)
    run = np.repeat(np.arange(RUNS), SECONDS // W)
    test = run // 4 % 4 == 3
    mu, sd = feat[~test].mean(0), feat[~test].std(0)
    z = (feat - mu) / sd
    d = ((z[test][:, None] - z[~test][None]) ** 2).sum(2)
    near = lab[~test][np.argsort(d, 1)[:, :5]]
    pred = np.array([np.bincount(n, minlength=3).argmax() for n in near])
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (lab[test], pred), 1)
    f1 = 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))
    print(f"windows: {(~test).sum()} train / {test.sum()} test")
    print("confusion (rows = true):\n", cm, "\nF1", f1.round(3), "macro", f1.mean().round(3))
    assert f1.mean() > 0.6
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    write()
    check()
