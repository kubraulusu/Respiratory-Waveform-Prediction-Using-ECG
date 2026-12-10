from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import serial

CONFIG_PATH = Path("config.json")


def load_config(path: Path = CONFIG_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path.resolve()}")
    return json.loads(path.read_text(encoding="utf-8"))


def get_phase(elapsed_s: float, phases: list[dict]) -> str:
    for p in phases:
        if float(p["start_s"]) <= elapsed_s < float(p["end_s"]):
            return str(p["name"])
    return "post_session"


def main() -> None:
    cfg = load_config()

    port = str(cfg["serial"]["port"])
    baud = int(cfg["serial"]["baud"])

    sess = cfg["session"]
    subject_id = str(sess["subject_id"])
    day_num = int(sess["day"])
    duration_sec = float(sess["duration_sec"])
    placement = str(sess["placement"])
    posture = str(sess["posture"])
    out_dir = Path(sess["out_dir"])

    acq = cfg["acquisition"]
    phases = cfg["phases"]

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{subject_id}_day{day_num}_{placement}_{stamp_str}"
    csv_path = out_dir / f"{base_name}.csv"
    json_path = out_dir / f"{base_name}.json"

    start_wall = datetime.now(timezone.utc).isoformat()
    header_seen = False
    rows_written = 0
    lead_off_rows = 0
    t0_mono: float | None = None
    last_phase: str | None = None

    print(
        f"Opening {port} at {baud} baud | Subject: {subject_id} | Day: {day_num} | "
        f"Placement: {placement} | Posture: {posture} | Duration: {duration_sec:.0f}s"
    )

    with serial.Serial(port, baud, timeout=1.0) as ser, open(
        csv_path, "w", newline="", encoding="utf-8"
    ) as f_csv:
        writer = csv.writer(f_csv)
        ser.reset_input_buffer()

        while True:
            raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw_line:
                if t0_mono is not None and (time.monotonic() - t0_mono) >= duration_sec:
                    break
                continue

            if raw_line.startswith("#"):
                print(raw_line)
                continue

            if raw_line.startswith("sample_idx,"):
                if not header_seen:
                    writer.writerow([
                        "sample_idx", "timestamp_us", "elapsed_s", "phase",
                        "ecg_mv", "ax", "ay", "az", "lead_off"
                    ])
                    header_seen = True
                continue

            parts = raw_line.split(",")
            if len(parts) != 7:
                continue

            if t0_mono is None:
                t0_mono = time.monotonic()
                print(f"Recording started ({duration_sec:.0f}s) -> {csv_path}")

            elapsed_s = time.monotonic() - t0_mono
            if elapsed_s > duration_sec:
                break

            if not header_seen:
                writer.writerow([
                    "sample_idx", "timestamp_us", "elapsed_s", "phase",
                    "ecg_mv", "ax", "ay", "az", "lead_off"
                ])
                header_seen = True

            phase = get_phase(elapsed_s, phases)
            if phase != last_phase:
                print(f"[{elapsed_s:6.1f}s] Phase -> {phase}")
                last_phase = phase

            lead_off_val = parts[6].strip()
            if lead_off_val not in ("0", "0.0"):
                lead_off_rows += 1

            writer.writerow([
                parts[0].strip(),
                parts[1].strip(),
                f"{elapsed_s:.6f}",
                phase,
                parts[2].strip(),
                parts[3].strip(),
                parts[4].strip(),
                parts[5].strip(),
                lead_off_val,
            ])
            rows_written += 1

    usable_rows = max(0, rows_written - lead_off_rows)
    usable_ratio = float(usable_rows / rows_written) if rows_written > 0 else 0.0

    metadata = {
        "subject_id": subject_id,
        "day": day_num,
        "placement": placement,
        "posture": posture,
        "serial_port": port,
        "baud_rate": baud,
        "fs_hz": int(acq["fs_hz"]),
        "imu_range_g": int(acq["imu_range_g"]),
        "imu_dlpf_hz": int(acq["imu_dlpf_hz"]),
        "duration_target_s": duration_sec,
        "rows_written": rows_written,
        "lead_off_rows": lead_off_rows,
        "usable_ratio": round(usable_ratio, 6),
        "start_utc": start_wall,
        "phases": phases,
        "csv_file": csv_path.name,
    }
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"Done. Rows written: {rows_written} | Usable ratio: {usable_ratio:.4f} | "
        f"Metadata saved: {json_path}"
    )


if __name__ == "__main__":
    main()