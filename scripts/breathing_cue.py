import math

import json
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Circle



def get_cue(elapsed_s: float, phases: list[dict]) -> dict:

    for phase in phases:

        if phase["start_s"] <= elapsed_s < phase["end_s"]:

            bpm = phase.get("bpm")
            local_t = elapsed_s - phase["start_s"]

            if bpm is None:
                return {
                    "phase": phase["name"],
                    "bpm": None,
                    "amplitude": None,
                    "instruction": "natural"
                }

            period = 60.0 / bpm
            cycle = (local_t % period) / period

            amplitude = (
                1 - math.cos(2 * math.pi * cycle)
            ) / 2

            instruction = (
                "inhale" if cycle < 0.5 else "exhale"
            )

            return {
                "phase": phase["name"],
                "bpm": bpm,
                "amplitude": amplitude,
                "instruction": instruction
            }

    return {
        "phase": "completed",
        "bpm": None,
        "amplitude": None,
        "instruction": "stop"
    }

def preview_cue(phases, duration, *, start_experiment=None,
                stop_event=None, worker_done=None, frame_rows=None):

    fig, ax = plt.subplots(figsize=(8, 8))

    fig.patch.set_facecolor("#101b2c")
    ax.set_facecolor("#101b2c")

    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.set_aspect("equal")
    ax.axis("off")

    circle = Circle(
        (0, 0),
        radius=0.5,
        color="#67d5cc"
    )

    ax.add_patch(circle)

    instruction_text = ax.text(
        0, -1.4, "Ready",
        ha="center",
        color="white",
        fontsize=26
    )

    timer_text = ax.text(
        0, 1.7, "",
        ha="center",
        color="white",
        fontsize=30
    )

    phase_text = ax.text(
        0, 1.3, "",
        ha="center",
        color="white",
        fontsize=14
    )

    integrated = start_experiment is not None
    start_time = None
    timer = fig.canvas.new_timer(interval=33)
    finished = False
    end_seen = False
    worker_seen = False
    print(f"Matplotlib backend: {matplotlib.get_backend()}", flush=True)

    def gui_timing(label):
        now = time.monotonic()
        relative = "not_started" if start_time is None else f"{now - start_time - duration:+.3f}s"
        print(f"[GUI TIMING] {label} | monotonic={now:.6f} | relative_to_end={relative}", flush=True)

    def finish_gui():
        gui_timing("G3: Before timer.stop")
        timer.stop()
        gui_timing("G3b: After timer.stop")
        if integrated:
            gui_timing("G4: Before plt.close")
            plt.close(fig)
            gui_timing("G6: After plt.close")


    def update():
        nonlocal start_time, finished, end_seen, worker_seen
        if start_time is None:
            start_time = (start_experiment() if integrated
                          else time.monotonic() + 5.0)
        now = time.monotonic()
        elapsed = now - start_time
        if integrated and worker_done.is_set() and not worker_seen:
            worker_seen = True
            gui_timing("G2: GUI observed worker_done")
        if integrated and worker_done.is_set() and elapsed < duration:
            finished = True
            finish_gui()
            return
        if elapsed < 0:
            instruction_text.set_text(f"Starting in {math.ceil(-elapsed)}")
            timer_text.set_text("Get ready")
        elif elapsed >= duration:
            if not end_seen:
                end_seen = True
                gui_timing("G1: First callback at recording end")
            timer_text.set_text("00:00")
            instruction_text.set_text("Completed" if not integrated else "Saving recording...")
            if not integrated or worker_done.is_set():
                finished = True
                finish_gui()
                if integrated:
                    return
        else:
            cue = get_cue(elapsed, phases)
            amplitude = cue["amplitude"]
            if amplitude is None:
                circle.set_radius(0.8)
                instruction_text.set_text("Breathe naturally")
            else:
                circle.set_radius(0.5 + 0.7 * amplitude)
                instruction_text.set_text("Breathe in" if cue["instruction"] == "inhale" else "Breathe out")
            minutes, seconds = divmod(math.ceil(duration - elapsed), 60)
            timer_text.set_text(f"{minutes:02d}:{seconds:02d}")
            phase_text.set_text(cue["phase"].replace("_", " "))
            if frame_rows is not None:
                frame_rows.append((f"{now:.9f}", f"{elapsed:.9f}", cue["phase"],
                                   cue["bpm"], amplitude, cue["instruction"]))
        fig.canvas.draw_idle()

    timer.add_callback(update)

    def on_close(event):
        gui_timing("G5: close_event entered")
        timer.stop()
        gui_timing("G5b: close_event timer stopped")
        if integrated and not finished and not worker_done.is_set():
            stop_event.set()

    fig.canvas.mpl_connect("close_event", on_close)

    def on_key(event):
        if event.key == "escape":
            plt.close(fig)

    fig.canvas.mpl_connect(
        "key_press_event", on_key
    )

    timer.start()
    try:
        plt.show(block=False)
        gui_timing("G0: Non-blocking plt.show returned")
        while plt.fignum_exists(fig.number) and not (integrated and finished):
            fig.canvas.flush_events()
            time.sleep(0.005)
        gui_timing("G7: Non-blocking GUI loop exited")
    finally:
        timer.stop()
        if integrated and not finished and not worker_done.is_set():
            stop_event.set()
        if plt.fignum_exists(fig.number):
            plt.close(fig)
        gui_timing("G8: Final GUI cleanup returned")


if __name__ == "__main__":

    config = json.loads(
        Path("config.json").read_text()
    )

    preview_cue(
        config["phases"],
        config["session"]["duration_sec"]
    )