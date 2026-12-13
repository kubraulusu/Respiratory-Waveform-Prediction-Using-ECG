
import serial
import time
import statistics

PORT = "/dev/cu.usbserial-110"
BAUD = 921600

ATTEMPTS = 20
TIMEOUT_S = 2.0


def drain_serial(ser, duration_s=2.0):

    deadline = time.monotonic() + duration_s

    while time.monotonic() < deadline:
        ser.readline()


with serial.Serial(
    PORT,
    BAUD,
    timeout=0.05
) as ser:

    print("Serial connection opened.")

    # Continuously consume incoming data
    # instead of using time.sleep(2).

    print("Draining startup data...")

    drain_serial(ser, duration_s=2.0)

    measurements = []

    print("\nStarting synchronization tests...\n")

    for attempt in range(ATTEMPTS):

        t_send = time.monotonic()

        ser.write(b"S")
        ser.flush()

        deadline = t_send + TIMEOUT_S

        while time.monotonic() < deadline:

            raw = ser.readline()

            # Capture receive time immediately
            t_receive = time.monotonic()

            line = raw.decode(
                "utf-8",
                errors="ignore"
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

            measurements.append({
                "attempt": attempt + 1,
                "rtt_s": rtt_s,
                "offset_s": offset_s
            })

            print(
                f"Attempt {attempt + 1:02d} | "
                f"RTT: {rtt_s * 1000:8.3f} ms | "
                f"Offset: {offset_s:.6f} s"
            )

            break

        else:

            print(
                f"Attempt {attempt + 1:02d} | TIMEOUT"
            )

            # Stop to avoid confusing a late response
            # with the next synchronization request.
            break

        # Consume incoming data between measurements
        drain_serial(ser, duration_s=0.1)


if not measurements:
    raise RuntimeError("No valid synchronization measurements.")


rtts_ms = [
    m["rtt_s"] * 1000
    for m in measurements
]

best = min(
    measurements,
    key=lambda m: m["rtt_s"]
)

print("\n" + "=" * 50)
print("SYNCHRONIZATION SUMMARY")
print("=" * 50)

print(f"Successful attempts: {len(measurements)}/{ATTEMPTS}")

print(f"Minimum RTT: {min(rtts_ms):.3f} ms")
print(f"Maximum RTT: {max(rtts_ms):.3f} ms")
print(f"Mean RTT: {statistics.mean(rtts_ms):.3f} ms")
print(f"Median RTT: {statistics.median(rtts_ms):.3f} ms")
print(f"RTT std dev: {statistics.pstdev(rtts_ms):.3f} ms")

print(f"Best attempt: {best['attempt']}")
print(f"Best offset: {best['offset_s']:.6f} s")

print(
    f"Best half RTT: "
    f"{best['rtt_s'] * 500:.3f} ms"
)
