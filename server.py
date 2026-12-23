"""UC-061 light server: the website sends sensor readings, the quantum model picks a state,
and the ESP32 polls /led to glow red (Critical), blue (Warning) or green (Normal).

Run inside the venv:  .venv\\Scripts\\python -m uvicorn server:app --host 0.0.0.0 --port 8000
Open http://localhost:8000 on this PC, or http://<this PC's IP>:8000 from a phone on the same Wi-Fi.
"""
import time

import joblib
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import numpy as np

from train_qsvm import STATES, make_kernel

BUNDLE = joblib.load("qsvm_model_100k.joblib")  # same ZZ model the page runs in the browser
KERNEL = make_kernel(BUNDLE["map"], BUNDLE["reps"])
SV = BUNDLE["svc"].support_


def predict(x):
    """Same answer as train_qsvm.predict, but only simulates against the support vectors
    (the SVM gives every other training window zero weight): about 100x faster."""
    K = np.zeros((1, len(BUNDLE["X_fit"])))
    K[:, SV] = KERNEL.evaluate(BUNDLE["scaler"].transform(x), BUNDLE["X_fit"][SV])
    return BUNDLE["svc"].predict(K)


COLOR = {"Normal": "green", "Warning": "blue", "Critical": "red"}
now = {"state": None, "esp32_seen": 0.0}

app = FastAPI(title="UC-061 motor lights")


class Reading(BaseModel):  # 30 s averages; limits reject typos, not unusual motors
    temperature_c: float = Field(ge=-40, le=150)
    vibration_g: float = Field(ge=0, le=16)
    current_a: float = Field(ge=0, le=5)
    rpm: float = Field(ge=0, le=20000)


@app.post("/api/predict")
def classify(r: Reading):
    x = [[r.temperature_c, r.vibration_g, r.current_a, r.rpm]]
    now["state"] = STATES[int(predict(x)[0])]
    return status()


@app.get("/api/status")
def status():
    seen = now["esp32_seen"]
    return {"state": now["state"], "color": COLOR.get(now["state"]),
            "esp32_seconds_ago": round(time.time() - seen, 1) if seen else None}


@app.get("/led", response_class=PlainTextResponse)
def led():
    """Polled by the ESP32. Plain text so the sketch needs no JSON library."""
    now["esp32_seen"] = time.time()
    return COLOR.get(now["state"], "off")


app.mount("/", StaticFiles(directory="demo", html=True), name="site")


if __name__ == "__main__":  # self-check: fault patterns light the right colour
    import json
    import train_qsvm
    C = json.load(open("demo/check.json"))  # same inputs the browser check uses
    xs = np.array(C["x"][::25])
    assert all(predict(x[None])[0] == y for x, y in zip(xs, train_qsvm.predict(BUNDLE, xs)))
    assert led() == "off"
    for x, want in [((40.0, 0.205, 0.131, 10451), "green"), ((42.3, 0.503, 0.185, 9467), "blue"),
                    ((51.9, 0.098, 0.355, 6378), "red")]:
        r = classify(Reading(**dict(zip(Reading.model_fields, x))))
        print(x, "->", r["state"], r["color"])
        assert r["color"] == want and led() == want
    try:
        Reading(temperature_c=999, vibration_g=0, current_a=0, rpm=0)
        raise AssertionError("bad reading accepted")
    except ValueError:
        pass
    assert status()["esp32_seconds_ago"] is not None
    print("ALL CHECKS PASSED")
