# Respiratory Waveform Prediction Using ECG (TU Berlin — MLBSA)

End-to-end data acquisition, signal validation, and preprocessing pipeline for simultaneous **ECG (AD8232)** and **3-axis IMU (MPU6050)** respiratory monitoring on an **ESP32-S3** microcontroller.

---

## Project Structure

```text
.
├── config_30s.json                   # Short test protocol
├── config_600s.json                  # Ten-minute protocol
├── config.json                       # Centralized session, hardware, and preprocessing configuration
├── platformio.ini                    # PlatformIO environment and library configuration (ESP32-S3)
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation and usage guide
├── src/
│   └── main.cpp                      # ESP32-S3 firmware acquiring AD8232 ECG and MPU6050 IMU over serial
├── scripts/
│   ├── acquisition.py             # Serial acquisition script (writes CSV + JSON metadata)
│   ├── breathing_cue.py              # Standalone breathing cue preview and integrated GUI
│   └── preprocessing.py    # Validation, filtering, PCA, segmentation, and plot generation
├── include/                          # PlatformIO header files (template)
├── lib/                              # PlatformIO private/local libraries (template)
├── test/                             # PlatformIO unit tests (template)
├── recordings/                       # Raw session CSVs and JSON metadata
├── recordings_test/                  # Bench and pilot recordings
├── processed/                        # Per-recording results and optional plots
└── plots/                            # Plot documentation (README.md)
```

---

## Hardware & Acquisition Setup

- **Microcontroller:** ESP32-S3 streaming unified frames over USB Serial at **921,600 baud** (`250 Hz` nominal sampling rate).
- **ECG Sensor:** AD8232 placed at `mid_sternum` (`seated_upright` posture), including hardware `lead_off` detection.
- **IMU Sensor:** MPU6050 (`±2g` range, `21 Hz` DLPF) connected over I²C at 100 kHz in the current working firmware and secured on the torso/belt to capture chest-wall respiratory motion.
- **Safety & Noise Control:** Recordings are collected strictly on **battery power** (laptop unplugged from AC mains) with sensor cables secured to minimize motion artifacts and 50 Hz powerline coupling.

Battery-only operation is not certified medical isolation. Follow the approved experimental protocol and obtain consent. Disconnect electrode leads before changing wiring, flashing or resetting the board. Do not connect mains-powered equipment while electrodes are attached.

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
   python -m pip install -r requirements.txt
   ```

---

## Configuration (`config.json`)

All recording parameters are managed centrally in `config.json`:

- `serial.port` / `serial.baud`: Serial port (e.g., `"COM5"` or `"/dev/ttyACM0"`) and baud rate (`921600`).
- `session.subject_id`: Pseudonymized participant identifier (e.g., `"S01"`).
- `session.day`: Session day number (`1`, `2`, ...).
- `session.duration_sec`: Total recording duration in seconds.
- `session.placement` / `session.posture`: Controlled experimental conditions (`"mid_sternum"`, `"seated_upright"`).
- `session.out_dir`: Output directory, e.g. `recordings_test` or `recordings`.
- `acquisition.fs_hz`: Nominal sampling frequency (250 Hz).
- `phases`: Ordered, contiguous intervals with `start_s`, `end_s`, `name`, and `bpm` (null for natural breathing). They must cover exactly `session.duration_sec`.

---

## Usage

Run all commands from the repository root with `.venv` activated. The actual script names are `acquisition.py`, `breathing_cue.py` and `preprocessing.py`.

### 1. Select a protocol

```bash
# Short hardware/pilot test
cp config_30s.json config.json
# OR ten-minute physiological recording
cp config_600s.json config.json
cat config.json
```

Check participant ID, placement, posture, serial port, output directory and duration before recording. Copying a template overwrites the active configuration. The ten-minute example uses five 120-second phases: natural, 10, 12, 15 breaths/min, natural. Use only the approved protocol.

### 2. Preview the breathing GUI (`breathing_cue.py`)

```bash
python scripts/breathing_cue.py
```

Reads `config.json` and previews the configured breathing instructions without opening the serial port or collecting sensor data. Follow inhale/exhale instructions comfortably; natural phases are self-paced. Press Esc or close the window to stop. Close the preview before starting acquisition; acquisition launches its own synchronized GUI.

### 3. Record ECG and IMU (`acquisition.py`)

Close the serial monitor, check the battery-only setup and sensor connections, then run:

```bash
python scripts/acquisition.py
# macOS alternative: prevent idle sleep during acquisition
caffeinate -di python scripts/acquisition.py
```

The script synchronizes host and device clocks, presents a preparation countdown, records ECG and IMU together with cue information, stops at the configured duration and performs a final synchronization. Esc allows early termination. Stop if uncomfortable. At 250 Hz, 30 s corresponds to 7,500 samples and 600 s to 150,000 samples.

Outputs under `session.out_dir`:

- `<recording>.csv`: sample index, device timestamp, elapsed time, phase, ECG mV, ax/ay/az, lead-off and cue fields.
- `<recording>.json`: metadata, row counts, clock synchronization and stop reason.
- `cue_logs/<recording>_cue.csv`: GUI callback timestamps and cue values (not physical display timestamps).

### 4. Preprocess and validate (`preprocessing.py`)

```bash
# Automatically select a recording from recordings/ (not recordings_test/)
python scripts/preprocessing.py

# Explicit recording, recommended for reproducibility
python scripts/preprocessing.py recordings_test/S02_day1_mid_sternum_20261213_235812.csv

# Generate all 15-second blocks and summary plots
python scripts/preprocessing.py recordings_test/S02_day1_mid_sternum_20261213_235812.csv --plots

# Choose a separate output directory
python scripts/preprocessing.py recordings_test/S02_day1_mid_sternum_20261213_235812.csv --plots --output processed_review
```

Check `python scripts/preprocessing.py --help` for supported options. If the file is missing, use `find . -name "*235812*"` and substitute the actual path. Automatic selection uses filename ordering and optional `TARGET_DAY`, so explicit paths are safer.

#### Plot only a selected 15-second interval (optional local patch)

The previously proposed `--start` / `--duration` patch must be installed first; these options are **not present in the supplied base script**. If both appear in `--help`, use:

```bash
python scripts/preprocessing.py recordings_test/S02_day1_mid_sternum_20261213_235812.csv --plots --start 150 --duration 15
```

This selects 150–165 s for visualization, not for preprocessing. Summary plots still cover the whole recording; existing PNGs are not removed. Suggested start times: 0, 150, 270, 390, 510 s. Without the patch, generate all plots and open the desired block.

### 5. Processing pipeline and outputs

- Timing: achieved rate, interval jitter, missing/duplicate indices and gaps.
- Quality: lead-off, basic validity masks, powerline PSD at 50/100 Hz. Invalid or discontinuous recordings may stop processing rather than silently delete rows.
- ECG: 0.5–30 Hz R-peak branch, separate 0.1–0.5 Hz baseline branch, candidate R amplitudes and RR intervals.
- IMU: 0.1–0.5 Hz SOS bandpass, three PCA components at 250 Hz and anti-aliased 10 Hz output. No accelerometer calibration applied.
- Windows: 10 s with 5 s step; phase-specific analysis uses longer Welch segments (up to 60 s).

Results under `processed/<recording>/` (or `--output` directory):

| File | Purpose |
|---|---|
| `processed_signals.npz` | Raw and derived arrays, timestamps, PCA components, ECG features and masks |
| `summary.json` | Timing, quality, PSD, physiological checks and PCA summary |
| `phase_analysis.csv` | Per-phase respiratory frequency, amplitude and cue correlation |
| `window_features.csv` | Overlapping window features |
| `plots/` | Optional 15-second and summary PNGs |

Raw CSVs are never overwritten by preprocessing. Downsampling reduces sample count, not necessarily respiratory information. Read [the plot interpretation guide](plots/README.md) for axes, expected patterns and limitations.

### Troubleshooting

| Symptom | Action |
|---|---|
| `ModuleNotFoundError` | Activate `.venv`; run `python -m pip install -r requirements.txt` |
| `FileNotFoundError` | Check `pwd`, `ls recordings_test` and the explicit CSV path |
| Serial port busy | Close PlatformIO monitor and other acquisition processes |
| IMU all zero or I²C errors | Stop recording; disconnect electrode leads and power before checking hardware |
| Phase duration mismatch | Make phases contiguous and match `session.duration_sec` |
| Unrecognized `--start` | Install the optional plotting patch or use `--plots` alone |

---

## Data Privacy Note

Before pushing to a public repository, ensure all participant IDs are pseudonymized (`S01`, `S02`, ...) and avoid committing raw personal recordings unless explicitly cleared for sharing.
Keep raw recordings, cue logs and derived participant data out of public Git history unless explicitly approved. IMU PC1 is a candidate respiratory reference, not validated airflow or lung volume. This research setup is not a clinical diagnostic device.
