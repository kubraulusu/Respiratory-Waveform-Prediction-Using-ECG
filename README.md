# Respiratory Waveform Prediction Using ECG (TU Berlin — MLBSA)

End-to-end data acquisition, signal validation, and preprocessing pipeline for simultaneous **ECG (AD8232)** and **3-axis IMU (MPU6050)** respiratory monitoring on an **ESP32-S3** microcontroller.

---

## Project Structure

```text
.
├── config.json                       # Centralized session, hardware, and preprocessing configuration
├── platformio.ini                    # PlatformIO environment and library configuration (ESP32-S3)
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation and usage guide
├── src/
│   └── main.cpp                      # ESP32-S3 firmware acquiring AD8232 ECG and MPU6050 IMU over serial
├── scripts/
│   ├── record_session.py             # Serial acquisition script (writes CSV + JSON metadata)
│   └── preprocess_and_validate.py    # Validation, filtering, PCA, segmentation, and plot generation
├── include/                          # PlatformIO header files (template)
├── lib/                              # PlatformIO private/local libraries (template)
├── test/                             # PlatformIO unit tests (template)
├── recordings/                       # Raw session CSVs and JSON metadata
├── processed/                        # Processed .npz arrays, window_features.csv, and summary.json
└── plots/                            # 15-second signal blocks, 50 Hz PSD & timing, and phase feature plots
```

---

## Hardware & Acquisition Setup

- **Microcontroller:** ESP32-S3 streaming unified frames over USB Serial at **921,600 baud** (`250 Hz` nominal sampling rate).
- **ECG Sensor:** AD8232 placed at `mid_sternum` (`seated_upright` posture), including hardware `lead_off` detection.
- **IMU Sensor:** MPU6050 (`±2g` range, `21 Hz` DLPF) secured on the torso/belt to capture chest-wall respiratory motion.
- **Safety & Noise Control:** Recordings are collected strictly on **battery power** (laptop unplugged from AC mains) with sensor cables secured to minimize motion artifacts and 50 Hz powerline coupling.

---

## Installation

1. Create and activate a 64-bit Python virtual environment (`Python >= 3.10` recommended):
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

2. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

---

## Configuration (`config.json`)

All recording parameters are managed centrally in `config.json`:

- `serial.port` / `serial.baud`: Serial port (e.g., `"COM5"` or `"/dev/ttyACM0"`) and baud rate (`921600`).
- `session.subject_id`: Pseudonymized participant identifier (e.g., `"S01"`).
- `session.day`: Session day number (`1`, `2`, ...).
- `session.duration_sec`: Total recording duration in seconds.
- `session.placement` / `session.posture`: Controlled experimental conditions (`"mid_sternum"`, `"seated_upright"`).
- `phases`: Protocol time intervals (e.g., `setup`, `free_breathing_test`).

---

## Usage

### 1. Record a Session
Ensure the ESP32-S3 is connected and `config.json` is updated, then run:
```bash
python scripts/record_session.py
```
Outputs saved to `recordings/`:
- `<subject_id>_day<day>_<placement>_<timestamp>.csv`
- `<subject_id>_day<day>_<placement>_<timestamp>.json`

### 2. Preprocess, Validate & Generate Plots
Run the validation and preprocessing pipeline on the latest recording (or filter by `TARGET_DAY` inside the script):
```bash
python scripts/preprocess_and_validate.py
```

This step performs:
1. **Timing & Jitter Validation:** Computes achieved sampling rate, `median_dt_ms`, `std_dt_ms`, `p95`/`p99`, gaps `> 6 ms`, and estimated missing sample percentage (`<= 1%` rule).
2. **Data Quality & Powerline Check:** Computes `lead_off == 0` usable sample ratio and Welch PSD `50 Hz` / `100 Hz` interference metrics.
3. **IMU Respiratory Extraction:** Zero-phase Butterworth band-pass filtering (`0.1–0.5 Hz`) at `250 Hz`, downsampling to `10 Hz`, and `PCA` extraction (`PC1` explained variance ratio).
4. **ECG R-Peak & Plausibility Check:** Band-pass filtering (`0.5–30 Hz`), R-peak detection, mean RR/HR physiological bounds check, and optional `NeuroKit2` quality scoring.
5. **Sliding-Window Segmentation:** `10 s` windows with `5 s` step (`50%` overlap) exported to `processed/<recording>/window_features.csv` and `processed_signals.npz`.
6. **Diagnostic & Summary Plots:** Saved under `plots/<recording>/` (`15 s` signal blocks, `50 Hz` PSD & `dt` timing histogram, and window features across phases).

---

## Data Privacy Note

Before pushing to a public repository, ensure all participant IDs are pseudonymized (`S01`, `S02`, ...) and avoid committing raw personal recordings unless explicitly cleared for sharing.