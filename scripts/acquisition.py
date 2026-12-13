
from __future__ import annotations

import csv
import json
import time
import threading
import math
from datetime import datetime, timezone, timedelta
from pathlib import Path

import serial
from serial.tools import list_ports
from breathing_cue import get_cue, preview_cue


CONFIG_PATH = Path("config.json")


# ============================================================
# 1. CONFIGURATION
# ============================================================

def load_config(path: Path = CONFIG_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path.resolve()}"
        )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


# ============================================================
# 2. SERIAL PORT DETECTION
# ============================================================

def detect_serial_port() -> str:
    ports = list_ports.comports()

    print("Available serial ports:")

    for port in ports:
        print(f"  {port.device}: {port.description}")

    usb_ports = [
        port.device
        for port in ports
        if port.vid is not None
    ]

    if len(usb_ports) == 1:
        return usb_ports[0]

    if not usb_ports:
        raise RuntimeError(
            "No USB serial device found."
        )

    raise RuntimeError(
        f"Multiple USB serial devices found: {usb_ports}"
    )


# ============================================================
# 3. CLOCK SYNCHRONIZATION
# ============================================================

def drain_serial(ser, duration_s=2.0):
    """
    Continuously consume incoming serial data
    to prevent startup buffer accumulation.
    """

    deadline = time.monotonic() + duration_s

    while time.monotonic() < deadline:
        ser.readline()


def synchronize_clock(ser, attempts=20):
    """
    Synchronize the ESP32 clock with the host
    monotonic clock using minimum RTT estimation.
    """

    measurements = []

    print("Draining startup data...")

    drain_serial(ser, duration_s=2.0)

    print("Synchronizing clocks...")

    for attempt in range(attempts):

        t_send = time.monotonic()

        ser.write(b"S")
        ser.flush()

        deadline = t_send + 2.0

        while time.monotonic() < deadline:

            raw = ser.readline()

            t_receive = time.monotonic()

            line = raw.decode(
                "utf-8", errors="ignore"
            ).strip()

            if not line.startswith("#SYNC,"):
                continue

            try:
                device_us = int(line.split(",")[1])

            except (ValueError, IndexError):
                continue

            device_s = device_us / 1_000_000

            rtt_s = t_receive - t_send

            host_midpoint_s = (
                t_send + t_receive
            ) / 2

            offset_s = (
                host_midpoint_s - device_s
            )

            measurements.append(
                (rtt_s, offset_s, host_midpoint_s)
            )

            print(
                f"Sync {attempt + 1:02d}/{attempts} | "
                f"RTT: {rtt_s * 1000:.3f} ms | "
                f"Offset: {offset_s:.6f} s"
            )

            break

        else:
            raise RuntimeError(
                "ESP32 synchronization request timed out."
            )

        # Prevent buffering between measurements
        drain_serial(ser, duration_s=0.1)

    if not measurements:
        raise RuntimeError(
            "ESP32 clock synchronization failed."
        )

    best_rtt, best_offset, best_sync_time = min(
        measurements,
        key=lambda item: item[0]
    )

    mean_rtt = sum(
        item[0] for item in measurements
    ) / len(measurements)

    print("\nSynchronization completed.")

    print(
        f"Successful attempts: "
        f"{len(measurements)}/{attempts}"
    )

    print(
        f"Minimum RTT: "
        f"{best_rtt * 1000:.3f} ms"
    )

    print(
        f"Mean RTT: "
        f"{mean_rtt * 1000:.3f} ms"
    )

    print(
        f"Best clock offset: "
        f"{best_offset:.6f} s"
    )

    print(
        f"Half RTT: "
        f"{best_rtt * 500:.3f} ms"
    )

    return best_offset, best_rtt, best_sync_time


def debug_timing(label, experiment_end_s):
    now = time.monotonic()
    relative = "not_started" if experiment_end_s is None else f"{now - experiment_end_s:+.3f}s"

    print(
        f"[TIMING] {label} | "
        f"monotonic={now:.6f} | "
        f"relative_to_end={relative}",
        flush=True
    )

# ============================================================
# 4. MAIN ACQUISITION
# ============================================================

def main() -> None:

    cfg = load_config()

    port = str(cfg["serial"]["port"])
    baud = int(cfg["serial"]["baud"])

    if port == "auto":
        port = detect_serial_port()

    print(f"Selected serial port: {port}")

    # Session configuration

    sess = cfg["session"]

    subject_id = str(sess["subject_id"])
    day_num = int(sess["day"])
    duration_sec = float(sess["duration_sec"])
    placement = str(sess["placement"])
    posture = str(sess["posture"])
    out_dir = Path(sess["out_dir"])

    acq = cfg["acquisition"]
    phases = cfg["phases"]
    if not math.isfinite(duration_sec) or duration_sec <= 0:
        raise ValueError("duration_sec must be positive and finite")
    cursor = 0.0
    for phase in phases:
        start, end = phase["start_s"], phase["end_s"]
        bpm = phase.get("bpm")
        if not (math.isfinite(start) and math.isfinite(end) and start == cursor and end > start):
            raise ValueError("Phases must be contiguous, ordered and positive in duration")
        if bpm is not None and (not math.isfinite(bpm) or bpm <= 0):
            raise ValueError("BPM must be positive")
        cursor = end
    if cursor != duration_sec:
        raise ValueError("Phases must cover exactly duration_sec")

    # Output files

    out_dir.mkdir(parents=True, exist_ok=True)

    stamp_str = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    base_name = (
        f"{subject_id}_day{day_num}_"
        f"{placement}_{stamp_str}"
    )

    csv_path = out_dir / f"{base_name}.csv"
    json_path = out_dir / f"{base_name}.json"
    cue_dir = out_dir / "cue_logs"
    cue_dir.mkdir(exist_ok=True)
    cue_path = cue_dir / f"{base_name}_cue.csv"
    stop_event = threading.Event()
    worker_done = threading.Event()
    frame_rows = []
    worker_error = None
    gui_error = None

    # Recording state

    rows_written = 0
    lead_off_rows = 0
    last_phase: str | None = None

    # NEW: Recording status

    stop_reason = "timeout"
    last_device_timestamp_us = None
    last_elapsed_s = None

    print(
        f"Opening {port} at {baud} baud | "
        f"Subject: {subject_id} | "
        f"Day: {day_num} | "
        f"Placement: {placement} | "
        f"Posture: {posture} | "
        f"Duration: {duration_sec:.0f}s"
    )

    with serial.Serial(
        port, baud, timeout=0.05
    ) as ser, open(
        csv_path, "w",
        newline="",
        encoding="utf-8"
    ) as f_csv:

        writer = csv.writer(f_csv)

        # ====================================================
        # 5. CSV HEADER
        # ====================================================

        # UPDATED: Write the header only once

        writer.writerow([
            "sample_idx",
            "timestamp_us",
            "elapsed_s",
            "phase",
            "ecg_mv",
            "ax",
            "ay",
            "az",
            "lead_off",

            # NEW: Breathing cue information

            "target_bpm",
            "cue_amplitude",
            "cue_instruction",
            "host_receive_time_s"
        ])

        # ====================================================
        # 6. SYNCHRONIZE CLOCKS
        # ====================================================


        print("Synchronizing ESP32 and host clocks...")

        clock_offset_s, sync_rtt_s, sync_start_time_s = (
            synchronize_clock(ser)
        )

        # Post-recording synchronization state

        final_clock_offset_s = None
        final_sync_rtt_s = None
        sync_end_time_s = None

        sync_interval_s = None
        clock_offset_change_ms = None
        clock_drift_ppm = None
        estimated_recording_drift_ms = None
        drift_uncertainty_ms = None

        drift_measurement_error = None

        print(
            f"Clock offset: "
            f"{clock_offset_s:.6f} s"
        )

        print(
            f"Sync RTT: "
            f"{sync_rtt_s * 1000:.3f} ms"
        )

        countdown_sec = 5.0
        experiment_start_s = None
        experiment_end_s = None
        start_wall = None
        drain_timeout_s = 1.0

        def start_experiment():
            nonlocal experiment_start_s, experiment_end_s, start_wall
            experiment_start_s = time.monotonic() + countdown_sec
            experiment_end_s = experiment_start_s + duration_sec
            start_wall = (datetime.now(timezone.utc) + timedelta(
                seconds=experiment_start_s - time.monotonic())).isoformat()
            worker.start()
            return experiment_start_s

        # ====================================================
        # 7. DATA ACQUISITION LOOP
        # ====================================================

        def record_worker():
            nonlocal rows_written, lead_off_rows, last_phase, stop_reason
            nonlocal last_device_timestamp_us, last_elapsed_s, worker_error
            try:

                while True:
                    if stop_event.is_set():
                        stop_reason = "manual_stop"
                        break

                    # NEW: Automatic stopping condition

                    if time.monotonic() >= (
                        experiment_end_s + drain_timeout_s
                    ):
                        stop_reason = "receive_timeout"
                        break

                    raw = ser.readline()
                    host_receive_time_s = time.monotonic()
                    raw_line = raw.decode("utf-8", errors="ignore").strip()

                    # NEW: Host receive timestamp

                    if not raw_line:
                        continue

                    # Ignore firmware status messages

                    if raw_line.startswith("#"):
                        print(raw_line)
                        continue

                    # Ignore firmware CSV header

                    if raw_line.startswith("sample_idx,"):
                        continue

                    parts = raw_line.split(",")

                    if len(parts) != 7:
                        continue

                    # =================================================
                    # 8. SYNCHRONIZED TIMESTAMP CALCULATION
                    # =================================================

                    try:
                        sample_idx = int(parts[0])
                        device_timestamp_us = int(parts[1])
                        ecg_mv = float(parts[2])
                        ax = float(parts[3])
                        ay = float(parts[4])
                        az = float(parts[5])
                        lead_off_val = int(float(parts[6]))

                    except ValueError:
                        continue

                    # Detect possible ESP32 restart

                    if (
                        last_device_timestamp_us is not None
                        and device_timestamp_us
                        < last_device_timestamp_us
                    ):
                        stop_reason = "device_clock_reset"
                        print("ERROR: Device clock reset detected.")
                        break

                    last_device_timestamp_us = (
                        device_timestamp_us
                    )

                    # NEW: Convert ESP32 time to experiment time

                    elapsed_s = (
                        device_timestamp_us / 1_000_000
                        + clock_offset_s
                        - experiment_start_s
                    )

                    # Ignore samples during countdown

                    if elapsed_s < 0:
                        continue

                    # Stop after the configured duration

                    if elapsed_s >= duration_sec:
                        stop_reason = "completed"
                        break

                    # =================================================
                    # 9. BREATHING CUE CALCULATION
                    # =================================================

                    cue = get_cue(elapsed_s, phases)

                    phase = cue["phase"]

                    if phase != last_phase:

                        print(
                            f"[{elapsed_s:6.1f}s] "
                            f"Phase -> {phase}"
                        )

                        last_phase = phase

                    # =================================================
                    # 10. LEAD-OFF VALIDATION
                    # =================================================

                    if lead_off_val != 0:
                        lead_off_rows += 1

                    # =================================================
                    # 11. CSV DATA STORAGE
                    # =================================================

                    writer.writerow([
                        sample_idx,
                        device_timestamp_us,
                        f"{elapsed_s:.6f}",
                        phase,
                        ecg_mv,
                        ax,
                        ay,
                        az,
                        lead_off_val,

                        # NEW: Breathing cue values

                        cue["bpm"],
                        cue["amplitude"],
                        cue["instruction"],

                        f"{host_receive_time_s:.6f}"
                    ])

                    rows_written += 1
                    last_elapsed_s = elapsed_s

                    # Periodically save buffered data

                    if rows_written % 250 == 0:
                        f_csv.flush()

            except KeyboardInterrupt:

                stop_reason = "manual_stop"

                print(
                    "\nRecording stopped by user."
                )

            except serial.SerialException as exc:

                stop_reason = "serial_error"

                print(f"\nSerial error: {exc}")

            except Exception as exc:
                worker_error = repr(exc)
                stop_reason = "worker_error"
            finally:
                try:
                    f_csv.flush()
                finally:
                    worker_done.set()
                    debug_timing("W: Worker completion signaled", experiment_end_s)

        worker = threading.Thread(target=record_worker, name="sensor-acquisition")
        try:
            preview_cue(phases, duration_sec, start_experiment=start_experiment,
                        stop_event=stop_event, worker_done=worker_done,
                        frame_rows=frame_rows)
            debug_timing(
                "A: Matplotlib returned",
                experiment_end_s
            )
        except KeyboardInterrupt:
            stop_event.set()
        except Exception as exc:
            gui_error = repr(exc)
            stop_event.set()
        finally:
            if worker.ident is not None:
                if not worker_done.is_set():
                    stop_event.set()
                debug_timing(
                    "B: Before worker.join",
                    experiment_end_s
                )

                worker.join()

                debug_timing(
                    "C: After worker.join",
                    experiment_end_s
                )
            else:
                stop_reason = "not_started"
            if gui_error is not None:
                stop_reason = "gui_error"

        # ====================================================
        # POST-RECORDING CLOCK SYNCHRONIZATION
        # ====================================================

        if rows_written > 0 and stop_reason in (
            "completed", "manual_stop"
        ):
            try:
                print("\nMeasuring final clock offset...")
                debug_timing(
                    "D: Before final synchronization",
                    experiment_end_s
                )

                (
                    final_clock_offset_s,
                    final_sync_rtt_s,
                    sync_end_time_s
                ) = synchronize_clock(ser)

                debug_timing(
                    "E: After final synchronization",
                    experiment_end_s
                )

                # Actual interval between synchronization
                # measurements

                sync_interval_s = (
                    sync_end_time_s - sync_start_time_s
                )

                if sync_interval_s <= 0:
                    raise ValueError(
                        "Invalid synchronization interval"
                    )

                # Difference between the two clock offsets

                offset_change_s = (
                    final_clock_offset_s - clock_offset_s
                )

                clock_offset_change_ms = (
                    offset_change_s * 1000
                )

                # Relative offset drift in ppm

                clock_drift_ppm = (
                    offset_change_s / sync_interval_s
                ) * 1_000_000

                # Estimated drift during the recorded period

                estimated_recording_drift_ms = (
                    clock_drift_ppm
                    * last_elapsed_s
                    / 1000
                )

                # Conservative midpoint timing uncertainty

                drift_uncertainty_ms = (
                    sync_rtt_s + final_sync_rtt_s
                ) * 500

                print("\nCLOCK DRIFT RESULTS")

                print(
                    f"Initial offset: "
                    f"{clock_offset_s:.9f} s"
                )

                print(
                    f"Final offset: "
                    f"{final_clock_offset_s:.9f} s"
                )

                print(
                    f"Sync interval: "
                    f"{sync_interval_s:.3f} s"
                )

                print(
                    f"Offset change: "
                    f"{clock_offset_change_ms:.3f} ms"
                )

                print(
                    f"Relative drift: "
                    f"{clock_drift_ppm:.3f} ppm"
                )

                print(
                    f"Estimated recording drift: "
                    f"{estimated_recording_drift_ms:.3f} ms"
                )

                print(
                    f"Offset change uncertainty: "
                    f"+/- {drift_uncertainty_ms:.3f} ms"
                )

            except Exception as exc:
                drift_measurement_error = repr(exc)

                print(
                    f"Final synchronization failed: "
                    f"{drift_measurement_error}"
                )

    with cue_path.open("w", newline="", encoding="utf-8") as f:
        cue_writer = csv.writer(f)
        cue_writer.writerow(["host_callback_mono_s", "elapsed_s", "phase",
                             "target_bpm", "cue_amplitude", "cue_instruction"])
        cue_writer.writerows(frame_rows)

    # ========================================================
    # 12. DATA QUALITY
    # ========================================================

    usable_rows = max(
        0, rows_written - lead_off_rows
    )

    usable_ratio = (
        float(usable_rows / rows_written)
        if rows_written > 0
        else 0.0
    )

    expected_samples = int(
        duration_sec * acq["fs_hz"]
    )

    # ========================================================
    # 13. SESSION METADATA
    # ========================================================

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
        "last_sample_elapsed_s": last_elapsed_s,
        "expected_samples": expected_samples,
        "rows_written": rows_written,
        "lead_off_rows": lead_off_rows,
        "usable_ratio": round(usable_ratio, 6),

        "start_utc": start_wall,
        "phases": phases,
        "csv_file": csv_path.name,

        # SYNCHRONIZATION METADATA
        "clock_offset_s": clock_offset_s,
        "sync_rtt_ms": sync_rtt_s * 1000,

        # NEW
        "sync_half_rtt_ms": sync_rtt_s * 500,
        "sync_attempts": 20,
        "sync_method": "minimum_rtt_midpoint",

        # Clock drift measurement

        "sync_start_time_s": sync_start_time_s,
        "sync_end_time_s": sync_end_time_s,
        "sync_interval_s": sync_interval_s,

        "final_clock_offset_s": final_clock_offset_s,

        "final_sync_rtt_ms": (
            final_sync_rtt_s * 1000
            if final_sync_rtt_s is not None
            else None
        ),

        "clock_offset_change_ms": clock_offset_change_ms,
        "clock_drift_ppm": clock_drift_ppm,

        "estimated_recording_drift_ms":
            estimated_recording_drift_ms,

        "drift_uncertainty_ms": drift_uncertainty_ms,

        "drift_measurement_error": drift_measurement_error,

        "experiment_start_mono_s": experiment_start_s,
        "experiment_end_mono_s": experiment_end_s,
        "timestamp_method": "device_clock_offset",
        "cue_log_file": str(cue_path.relative_to(out_dir)),
        "cue_callback_rows": len(frame_rows),
        "cue_timing_method": "matplotlib_callback_not_physical_display",
        "worker_error": worker_error,
        "gui_error": gui_error,
        "stop_reason": stop_reason
    }
    json_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    debug_timing(
        "F: Metadata saved",
        experiment_end_s
    )
    
    print("\n" + "=" * 50)
    print("RECORDING FINISHED")
    print("=" * 50)

    print(f"Stop reason: {stop_reason}")
    print(f"Expected samples: {expected_samples}")
    print(f"Recorded samples: {rows_written}")
    print(f"Usable ratio: {usable_ratio:.4f}")
    print(f"CSV saved: {csv_path}")
    print(f"Metadata saved: {json_path}")
    print(f"Cue log saved: {cue_path}")
    if worker_error or gui_error:
        raise RuntimeError(worker_error or gui_error)


if __name__ == "__main__":
    main()
