# QpulsE: quantum predictive maintenance for a DC motor (UC-061)

A 4-qubit quantum SVM classifies a small 6 V, 130-size DC motor as **Normal**, **Warning** or **Critical** from four sensors (temperature, vibration, current, rpm). A web interface runs the model live, and an ESP32 lights a green, blue or red LED (plus a buzzer on Warning) to match.

## Results (unseen test runs, 640 windows)

| Model | Accuracy | Macro F1 | Critical caught |
|---|---|---|---|
| Quantum SVM (ZZ feature map, 4 qubits) | 93.8% | 0.919 | 86 / 90 |
| Classical RBF SVM | 93.6% | 0.913 | 85 / 90 |

The two are statistically tied (95% interval of the F1 gap: −0.016 to +0.027), and the quantum kernel costs far more to compute. Full write-up: `UC-061_Quantum_vs_Classical_Report.pdf`.

The dataset is **synthetic**, generated from the motor's published specifications with realistic noise. Retrain on real recordings before trusting it on a real motor.

## Files

| File | What it does |
|---|---|
| `make_dataset.py` | Generates the synthetic sensor dataset (`motor_130_dataset*.csv`) |
| `train_qsvm.py` | Trains the quantum SVM and the classical baseline, writes `qsvm_model*.joblib` |
| `benchmark.py` | Learning curves, speed and qubit-scaling benchmarks |
| `export_demo.py` | Exports the trained model to `demo/model.js` so the browser runs it |
| `server.py` | FastAPI server: serves the web interface and tells the ESP32 which light to show |
| `demo/` | Web interface: live motor simulator with auto-shutdown, manual sliders, results |
| `esp32_lights/` | ESP32 firmware, MicroPython (`main.py`) or Arduino (`esp32_lights.ino`) |

## Run it

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python server.py                     # self-check, should end with ALL CHECKS PASSED
.venv\Scripts\python -m uvicorn server:app --host 0.0.0.0 --port 8000
```

Then open http://localhost:8000.

## ESP32 hardware

| Part | ESP32 pin |
|---|---|
| Red LED (Critical) | GPIO 25, through 220 Ω |
| Blue LED (Warning) | GPIO 26, through 220 Ω |
| Green LED (Normal) | GPIO 27, through 220 Ω |
| Active buzzer (beeps on Warning) | GPIO 33 |
| All LED and buzzer negatives | GND |

Copy `esp32_lights/wifi_config.example.py` to `wifi_config.py` (or `.example.h` to `.h` for Arduino) and fill in your Wi-Fi details and the PC's IP. Both files are gitignored. For MicroPython, upload with:

```powershell
.venv\Scripts\python -m mpremote connect COM5 fs cp esp32_lights\wifi_config.py :wifi_config.py + fs cp esp32_lights\main.py :main.py + reset
```
