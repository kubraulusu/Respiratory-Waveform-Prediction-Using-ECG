from __future__ import annotations

import json
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, welch
from sklearn.decomposition import PCA

TARGET_DAY: int | None = None


def bandpass_zero_phase(
    x: np.ndarray, low_hz: float, high_hz: float, fs: float, order: int = 2
) -> np.ndarray:
    nyq = 0.5 * fs
    b, a = butter(order, [low_hz / nyq, high_hz / nyq], btype="band")
    return filtfilt(b, a, x, padlen=min(3 * max(len(a), len(b)), len(x) - 1))


def check_timing(df: pd.DataFrame, nominal_fs: float = 250.0) -> dict:
    expected_dt_ms = 1000.0 / nominal_fs
    ts_us = df["timestamp_us"].to_numpy(dtype=np.int64)
    dt_ms = np.diff(ts_us) / 1000.0 if len(ts_us) > 1 else np.array([], dtype=float)

    if len(dt_ms) == 0:
        return {
            "n_rows": len(df),
            "nominal_fs_hz": nominal_fs,
            "achieved_fs_hz": np.nan,
            "median_dt_ms": np.nan,
            "std_dt_ms": np.nan,
            "p95_dt_ms": np.nan,
            "p99_dt_ms": np.nan,
            "gaps_gt_6ms": 0,
            "est_missing_samples": 0,
            "est_missing_pct": 0.0,
            "passes_1pct_rule": True,
        }

    gaps_gt_6ms = int(np.sum(dt_ms > 6.0))
    est_missing = int(np.sum(np.maximum(0.0, np.round(dt_ms / expected_dt_ms) - 1.0)))
    total_expected = max(1, len(df) + est_missing)
    missing_pct = 100.0 * est_missing / total_expected

    median_dt = float(np.median(dt_ms))
    achieved_fs = float(1000.0 / median_dt) if median_dt > 0 else np.nan

    return {
        "n_rows": len(df),
        "nominal_fs_hz": nominal_fs,
        "achieved_fs_hz": round(achieved_fs, 3) if not np.isnan(achieved_fs) else np.nan,
        "median_dt_ms": round(median_dt, 4),
        "std_dt_ms": round(float(np.std(dt_ms, ddof=1)) if len(dt_ms) > 1 else 0.0, 4),
        "p95_dt_ms": round(float(np.percentile(dt_ms, 95)), 4),
        "p99_dt_ms": round(float(np.percentile(dt_ms, 99)), 4),
        "gaps_gt_6ms": gaps_gt_6ms,
        "est_missing_samples": est_missing,
        "est_missing_pct": round(float(missing_pct), 4),
        "passes_1pct_rule": bool(missing_pct <= 1.0),
    }


def check_data_quality(df: pd.DataFrame) -> dict:
    n_rows = len(df)
    if n_rows == 0 or "lead_off" not in df.columns:
        return {
            "lead_off_samples": 0,
            "usable_samples": n_rows,
            "usable_ratio": 1.0 if n_rows > 0 else 0.0,
            "usable_pct": 100.0 if n_rows > 0 else 0.0,
        }

    lead_off_vals = pd.to_numeric(df["lead_off"], errors="coerce").fillna(1).to_numpy()
    lead_off_mask = lead_off_vals != 0
    lead_off_samples = int(np.sum(lead_off_mask))
    usable_samples = int(n_rows - lead_off_samples)
    usable_ratio = float(usable_samples / n_rows)

    return {
        "lead_off_samples": lead_off_samples,
        "usable_samples": usable_samples,
        "usable_ratio": round(usable_ratio, 6),
        "usable_pct": round(100.0 * usable_ratio, 2),
    }


def _band_power_metrics(
    freqs: np.ndarray, psd: np.ndarray, target_hz: float, half_bw_hz: float = 0.5
) -> dict:
    nyq = float(freqs[-1]) if len(freqs) else 0.0
    if target_hz >= nyq or len(freqs) < 4:
        return {"power": np.nan, "neighbor_bg_power": np.nan, "ratio_vs_bg": np.nan, "snr_db": np.nan}

    target_mask = (freqs >= target_hz - half_bw_hz) & (freqs <= target_hz + half_bw_hz)
    low_bg = (freqs >= target_hz - 4.0) & (freqs < target_hz - 1.5)
    high_bg = (freqs > target_hz + 1.5) & (freqs <= target_hz + 4.0)
    bg_mask = low_bg | high_bg

    if not np.any(target_mask) or not np.any(bg_mask):
        return {"power": np.nan, "neighbor_bg_power": np.nan, "ratio_vs_bg": np.nan, "snr_db": np.nan}

    p_target = float(np.mean(psd[target_mask]))
    p_bg = float(np.mean(psd[bg_mask]))
    ratio = float(p_target / p_bg) if p_bg > 0 else np.nan
    snr_db = float(10.0 * np.log10(ratio)) if ratio and ratio > 0 else np.nan

    return {
        "power": p_target,
        "neighbor_bg_power": p_bg,
        "ratio_vs_bg": round(ratio, 3) if not np.isnan(ratio) else np.nan,
        "snr_db": round(snr_db, 2) if not np.isnan(snr_db) else np.nan,
    }


def check_powerline_50hz_psd(sig: np.ndarray, fs: float = 250.0) -> dict:
    clean_sig = np.asarray(sig, dtype=float)
    clean_sig = clean_sig[np.isfinite(clean_sig)]
    if len(clean_sig) < int(2 * fs):
        return {
            "f50_ratio_vs_bg": np.nan,
            "f50_snr_db": np.nan,
            "f100_harmonic_ratio_vs_bg": np.nan,
            "f100_harmonic_snr_db": np.nan,
        }

    nperseg = min(len(clean_sig), int(4 * fs))
    freqs, psd = welch(clean_sig - np.mean(clean_sig), fs=fs, nperseg=nperseg)

    m50 = _band_power_metrics(freqs, psd, target_hz=50.0, half_bw_hz=0.5)
    m100 = _band_power_metrics(freqs, psd, target_hz=100.0, half_bw_hz=0.5)

    return {
        "f50_ratio_vs_bg": m50["ratio_vs_bg"],
        "f50_snr_db": m50["snr_db"],
        "f100_harmonic_ratio_vs_bg": m100["ratio_vs_bg"],
        "f100_harmonic_snr_db": m100["snr_db"],
    }


def dominant_freq_hz(sig: np.ndarray, fs: float, fmin: float = 0.05, fmax: float = 1.0) -> float:
    nperseg = min(len(sig), int(20 * fs))
    if nperseg < int(4 * fs):
        return np.nan
    freqs, psd = welch(sig, fs=fs, nperseg=nperseg)
    mask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(mask):
        return np.nan
    return float(freqs[mask][np.argmax(psd[mask])])


def extract_ecg_r_peaks(
    ecg_mv: np.ndarray, fs: float = 250.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nyq = 0.5 * fs
    b_hp, a_hp = butter(2, 0.5 / nyq, btype="high")
    ecg_hp = filtfilt(b_hp, a_hp, ecg_mv)

    b_lp, a_lp = butter(3, 30.0 / nyq, btype="low")
    ecg_clean = filtfilt(b_lp, a_lp, ecg_hp)

    min_dist = int(0.35 * fs)
    max_val = float(np.max(ecg_clean)) if len(ecg_clean) else 0.0
    prominence = max(1.5 * float(np.std(ecg_clean)), 0.35 * max_val)
    peaks, _ = find_peaks(ecg_clean, distance=min_dist, prominence=prominence)
    rr_sec = np.diff(peaks) / fs
    return ecg_clean, peaks, rr_sec


def check_physiological_plausibility(
    rr_sec: np.ndarray,
    dom_resp_hz: float,
    ecg_clean: np.ndarray | None = None,
    fs_ecg: float = 250.0,
) -> dict:
    valid_rr = rr_sec[(rr_sec > 0.25) & (rr_sec < 2.0)]
    mean_hr_bpm = float(60.0 / np.mean(valid_rr)) if len(valid_rr) > 0 else np.nan
    hr_plausible = bool(not np.isnan(mean_hr_bpm) and (35.0 <= mean_hr_bpm <= 220.0))
    resp_plausible = bool(not np.isnan(dom_resp_hz) and (0.05 <= dom_resp_hz <= 0.80))

    nk_quality_mean = np.nan
    if ecg_clean is not None and len(ecg_clean) >= int(2 * fs_ecg):
        try:
            import neurokit2 as nk  # type: ignore

            q_arr = nk.ecg_quality(ecg_clean, sampling_rate=int(fs_ecg), method="zhao2018")
            q_num = pd.to_numeric(pd.Series(q_arr), errors="coerce").to_numpy(dtype=float)
            if np.any(np.isfinite(q_num)):
                nk_quality_mean = round(float(np.nanmean(q_num)), 4)
        except Exception:
            nk_quality_mean = np.nan

    return {
        "mean_hr_bpm": round(mean_hr_bpm, 2) if not np.isnan(mean_hr_bpm) else np.nan,
        "hr_plausible": hr_plausible,
        "resp_plausible": resp_plausible,
        "nk_ecg_quality_mean": nk_quality_mean,
    }


def preprocess_imu_pca(
    raw_ax: np.ndarray,
    raw_ay: np.ndarray,
    raw_az: np.ndarray,
    fs_raw: float = 250.0,
    fs_down: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    imu_bp_250 = np.column_stack([
        bandpass_zero_phase(raw_ax, 0.1, 0.5, fs_raw, order=2),
        bandpass_zero_phase(raw_ay, 0.1, 0.5, fs_raw, order=2),
        bandpass_zero_phase(raw_az, 0.1, 0.5, fs_raw, order=2),
    ])
    step = max(1, int(round(fs_raw / fs_down)))
    imu_10hz = imu_bp_250[::step]

    pca = PCA(n_components=1)
    pc1_10hz = pca.fit_transform(imu_10hz).ravel()
    explained_var_ratio = float(pca.explained_variance_ratio_[0])
    return imu_bp_250, pc1_10hz, explained_var_ratio, step


def segment_windows(
    t_10hz: np.ndarray,
    pc1_10hz: np.ndarray,
    phase_10hz: np.ndarray,
    fs_down: float = 10.0,
    window_sec: float = 10.0,
    step_sec: float = 5.0,
) -> tuple[np.ndarray, pd.DataFrame]:
    win_samples = max(1, int(round(window_sec * fs_down)))
    step_samples = max(1, int(round(step_sec * fs_down)))

    n_total = len(pc1_10hz)
    segments: list[np.ndarray] = []
    rows: list[dict] = []

    win_idx = 0
    for start_idx in range(0, max(0, n_total - win_samples + 1), step_samples):
        end_idx = start_idx + win_samples
        seg = pc1_10hz[start_idx:end_idx]
        t_seg = t_10hz[start_idx:end_idx]
        p_seg = phase_10hz[start_idx:end_idx]

        phases_uniq, counts = np.unique(p_seg, return_counts=True)
        dom_phase = str(phases_uniq[int(np.argmax(counts))]) if len(phases_uniq) else "unknown"

        segments.append(seg)
        rows.append({
            "window_idx": win_idx,
            "t_start_s": round(float(t_seg[0]), 3),
            "t_end_s": round(float(t_seg[-1]), 3),
            "phase": dom_phase,
            "pc1_mean": round(float(np.mean(seg)), 6),
            "pc1_std": round(float(np.std(seg, ddof=1)) if len(seg) > 1 else 0.0, 6),
            "pc1_ptp": round(float(np.ptp(seg)), 6),
            "dom_freq_hz": round(dominant_freq_hz(seg, fs=fs_down, fmin=0.05, fmax=0.8), 4),
        })
        win_idx += 1

    seg_array = np.array(segments, dtype=float) if segments else np.empty((0, win_samples), dtype=float)
    return seg_array, pd.DataFrame(rows)


def process_recording(
    csv_path: str | Path,
    fs_raw: float = 250.0,
    fs_imu_down: float = 10.0,
    window_sec: float = 10.0,
    step_sec: float = 5.0,
) -> dict:
    df = pd.read_csv(csv_path)
    timing = check_timing(df, nominal_fs=fs_raw)
    quality = check_data_quality(df)

    ts_us = df["timestamp_us"].to_numpy(dtype=np.int64)
    dt_ms = np.diff(ts_us) / 1000.0 if len(ts_us) > 1 else np.array([], dtype=float)

    raw_ecg = df["ecg_mv"].to_numpy(dtype=float)
    raw_ax = df["ax"].to_numpy(dtype=float)
    raw_ay = df["ay"].to_numpy(dtype=float)
    raw_az = df["az"].to_numpy(dtype=float)

    psd_50hz = {
        "ecg": check_powerline_50hz_psd(raw_ecg, fs=fs_raw),
        "ax": check_powerline_50hz_psd(raw_ax, fs=fs_raw),
    }

    imu_bp_250, pc1_10hz, explained_var_ratio, step = preprocess_imu_pca(
        raw_ax, raw_ay, raw_az, fs_raw=fs_raw, fs_down=fs_imu_down
    )
    t_250hz = df["elapsed_s"].to_numpy(dtype=float)
    t_10hz = t_250hz[::step]
    phase_10hz = df["phase"].to_numpy()[::step]

    ecg_clean_250hz, r_peaks, rr_sec = extract_ecg_r_peaks(raw_ecg, fs=fs_raw)
    dom_freq = dominant_freq_hz(pc1_10hz, fs=fs_imu_down, fmin=0.05, fmax=0.8)
    physio = check_physiological_plausibility(
        rr_sec, dom_freq, ecg_clean=ecg_clean_250hz, fs_ecg=fs_raw
    )
    seg_10hz, win_features_df = segment_windows(
        t_10hz, pc1_10hz, phase_10hz, fs_down=fs_imu_down, window_sec=window_sec, step_sec=step_sec
    )

    return {
        "source_csv": str(Path(csv_path).name),
        "fs_raw": fs_raw,
        "dt_ms": dt_ms,
        "timing": timing,
        "quality": quality,
        "psd_50hz": psd_50hz,
        "physio": physio,
        "pca_pc1_explained_variance_ratio": explained_var_ratio,
        "dominant_resp_hz": dom_freq,
        "n_r_peaks": int(len(r_peaks)),
        "mean_rr_s": float(np.mean(rr_sec)) if len(rr_sec) else np.nan,
        "t_250hz": t_250hz,
        "raw_ecg": raw_ecg,
        "raw_ax": raw_ax,
        "bp_ax_250hz": imu_bp_250[:, 0],
        "t_10hz": t_10hz,
        "pc1_10hz": pc1_10hz,
        "phase_10hz": phase_10hz,
        "ecg_clean_250hz": ecg_clean_250hz,
        "r_peaks_250hz": r_peaks,
        "seg_10hz": seg_10hz,
        "win_features_df": win_features_df,
    }


def save_processed_outputs(res: dict, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = out_dir / "processed_signals.npz"
    np.savez_compressed(
        npz_path,
        t_250hz=res["t_250hz"],
        bp_ax_250hz=res["bp_ax_250hz"],
        ecg_clean_250hz=res["ecg_clean_250hz"],
        r_peaks_250hz=res["r_peaks_250hz"],
        t_10hz=res["t_10hz"],
        pc1_10hz=res["pc1_10hz"],
        seg_10hz=res["seg_10hz"],
    )

    win_csv_path = out_dir / "window_features.csv"
    res["win_features_df"].to_csv(win_csv_path, index=False)

    summary_payload = {
        "source_csv": res["source_csv"],
        "timing": res["timing"],
        "quality": res["quality"],
        "psd_50hz": res["psd_50hz"],
        "physio": res["physio"],
        "pca_pc1_explained_variance_ratio": round(float(res["pca_pc1_explained_variance_ratio"]), 6),
        "dominant_resp_hz": round(float(res["dominant_resp_hz"]), 4)
        if not np.isnan(res["dominant_resp_hz"])
        else None,
        "n_r_peaks": res["n_r_peaks"],
        "mean_rr_s": round(float(res["mean_rr_s"]), 4) if not np.isnan(res["mean_rr_s"]) else None,
        "n_windows": int(len(res["win_features_df"])),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return {
        "npz": npz_path,
        "window_features": win_csv_path,
        "summary": summary_path,
    }


def save_15s_blocks(res: dict, out_dir: Path, block_sec: float = 15.0) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    t250 = res["t_250hz"]
    t10 = res["t_10hz"]
    ecg_clean = res["ecg_clean_250hz"]
    peaks = res["r_peaks_250hz"]
    raw_ax_centered = res["raw_ax"] - np.mean(res["raw_ax"])
    bp_ax = res["bp_ax_250hz"]
    pc1 = res["pc1_10hz"]

    total_dur = float(t250[-1]) if len(t250) else 0.0
    n_blocks = max(1, int(math.ceil(total_dur / block_sec)))

    for idx in range(n_blocks):
        t0 = idx * block_sec
        t1 = min(total_dur, t0 + block_sec) if total_dur > 0 else t0 + block_sec
        if t1 <= t0:
            continue

        m250 = (t250 >= t0) & (t250 <= t1)
        m10 = (t10 >= t0) & (t10 <= t1)
        if not np.any(m250) and not np.any(m10):
            continue

        peaks_w = peaks[(t250[peaks] >= t0) & (t250[peaks] <= t1)]

        fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=False)

        if np.any(m250):
            axes[0].plot(t250[m250], ecg_clean[m250], color="tab:green", linewidth=0.9, label="Filtered ECG")
            if len(peaks_w):
                axes[0].plot(t250[peaks_w], ecg_clean[peaks_w], "rx", label="R-peaks")
        axes[0].set_title(f"Filtered ECG & R-Peaks ({t0:.0f}–{t1:.0f} s)")
        axes[0].set_ylabel("mV (AC)")
        axes[0].set_xlim(t0, t1)
        axes[0].grid(True, linestyle=":", alpha=0.5)
        axes[0].legend(loc="upper right")

        if np.any(m250):
            axes[1].plot(t250[m250], raw_ax_centered[m250], color="gray", alpha=0.45, linewidth=0.7, label="Raw ax (centered)")
            axes[1].plot(t250[m250], bp_ax[m250], color="tab:blue", linewidth=1.3, label="BP ax 0.1–0.5 Hz")
        axes[1].set_title(f"IMU ax Raw vs. 0.1–0.5 Hz ({t0:.0f}–{t1:.0f} s)")
        axes[1].set_ylabel("m/s^2")
        axes[1].set_xlim(t0, t1)
        axes[1].grid(True, linestyle=":", alpha=0.5)
        axes[1].legend(loc="upper right")

        if np.any(m10):
            axes[2].plot(t10[m10], pc1[m10], color="tab:orange", marker="o", markersize=2.5, linewidth=1.4, label="PCA PC1 (10 Hz)")
        axes[2].set_title(
            f"PCA PC1 at 10 Hz ({t0:.0f}–{t1:.0f} s) | Var: {res['pca_pc1_explained_variance_ratio']:.2f}"
        )
        axes[2].set_ylabel("a.u.")
        axes[2].set_xlabel("Time (s)")
        axes[2].set_xlim(t0, t1)
        axes[2].grid(True, linestyle=":", alpha=0.5)
        axes[2].legend(loc="upper right")

        plt.tight_layout()
        p_block = out_dir / f"01_block_{idx:02d}_{int(t0):03d}_{int(math.ceil(t1)):03d}s.png"
        fig.savefig(p_block, dpi=150)
        plt.close(fig)
        saved.append(p_block)

    return saved


def save_milestone2_summary_plots(res: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Raw ECG 50 Hz PSD + Timing Jitter distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    raw_ecg = res["raw_ecg"]
    fs_raw = float(res["fs_raw"])
    if len(raw_ecg) >= int(2 * fs_raw):
        nperseg = min(len(raw_ecg), int(4 * fs_raw))
        freqs, psd = welch(raw_ecg - np.mean(raw_ecg), fs=fs_raw, nperseg=nperseg)
        axes[0].semilogy(freqs, psd + 1e-12, color="tab:purple", linewidth=1.0)
        axes[0].axvline(50.0, color="tab:red", linestyle="--", linewidth=1.2, label="50 Hz")
        axes[0].axvline(100.0, color="tab:orange", linestyle=":", linewidth=1.1, label="100 Hz")
        axes[0].set_xlim(0, min(125.0, fs_raw / 2.0))
        axes[0].legend(loc="upper right")
    axes[0].set_title(f"Raw ECG PSD (50 Hz SNR: {res['psd_50hz']['ecg']['f50_snr_db']} dB)")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("PSD")
    axes[0].grid(True, linestyle=":", alpha=0.5)

    dt_ms = res["dt_ms"]
    if len(dt_ms) > 0:
        clipped = np.clip(dt_ms, 0.0, 20.0)
        axes[1].hist(clipped, bins=40, color="tab:cyan", edgecolor="black", linewidth=0.4)
        axes[1].axvline(4.0, color="tab:green", linestyle="--", linewidth=1.2, label="Nominal 4 ms")
        axes[1].legend(loc="upper right")
    axes[1].set_title(
        f"Sample Interval dt (std: {res['timing']['std_dt_ms']} ms, >6ms: {res['timing']['gaps_gt_6ms']})"
    )
    axes[1].set_xlabel("dt (ms, clipped at 20 ms)")
    axes[1].set_ylabel("Count")
    axes[1].grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    p2 = out_dir / "02_psd_50hz_and_timing.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 2. Window-level breathing frequency & PC1 amplitude across phases
    win_df = res["win_features_df"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), sharex=True)
    if len(win_df) > 0:
        phases_unique = list(win_df["phase"].unique())
        cmap = plt.get_cmap("tab10")
        color_map = {ph: cmap(i % 10) for i, ph in enumerate(phases_unique)}

        for ph in phases_unique:
            sub = win_df[win_df["phase"] == ph]
            axes[0].scatter(sub["t_start_s"], sub["dom_freq_hz"], color=color_map[ph], label=ph, s=28)
            axes[1].scatter(sub["t_start_s"], sub["pc1_ptp"], color=color_map[ph], label=ph, s=28)

        axes[0].plot(win_df["t_start_s"], win_df["dom_freq_hz"], color="gray", alpha=0.5, linewidth=0.9)
        axes[1].plot(win_df["t_start_s"], win_df["pc1_ptp"], color="gray", alpha=0.5, linewidth=0.9)
        axes[0].legend(loc="upper right", title="Phase")
        axes[1].legend(loc="upper right", title="Phase")

    axes[0].set_title("Window Dominant Breathing Frequency (0.05–0.8 Hz)")
    axes[0].set_ylabel("Freq (Hz)")
    axes[0].grid(True, linestyle=":", alpha=0.5)

    axes[1].set_title("Window PCA PC1 Peak-to-Peak Amplitude")
    axes[1].set_ylabel("PC1 PtP (a.u.)")
    axes[1].set_xlabel("Window Start Time (s)")
    axes[1].grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    p3 = out_dir / "03_window_features_by_phase.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    return saved


def summarize_recordings(rec_dir: Path, out_json: Path) -> list[dict]:
    csv_files = sorted(rec_dir.glob("*.csv"))
    rows: list[dict] = []
    for csv_p in csv_files:
        r = process_recording(csv_p)
        rows.append({
            "csv_file": r["source_csv"],
            "n_rows": r["timing"]["n_rows"],
            "achieved_fs_hz": r["timing"]["achieved_fs_hz"],
            "std_dt_ms": r["timing"]["std_dt_ms"],
            "gaps_gt_6ms": r["timing"]["gaps_gt_6ms"],
            "usable_pct": r["quality"]["usable_pct"],
            "f50_snr_db": r["psd_50hz"]["ecg"]["f50_snr_db"],
            "mean_hr_bpm": r["physio"]["mean_hr_bpm"],
            "dominant_resp_hz": round(float(r["dominant_resp_hz"]), 4)
            if not np.isnan(r["dominant_resp_hz"])
            else None,
            "pc1_var": round(float(r["pca_pc1_explained_variance_ratio"]), 4),
        })
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def select_target_csv(rec_dir: Path, target_day: int | None = TARGET_DAY) -> Path:
    rec_files = sorted(rec_dir.glob("*.csv"))
    if not rec_files:
        raise FileNotFoundError("No CSV files found in recordings/. Run record_session.py first.")
    if target_day is None:
        return rec_files[-1]

    day_tag = f"_day{target_day}_"
    matching = [p for p in rec_files if day_tag in p.stem]
    if not matching:
        raise FileNotFoundError(f"No CSV files matching '{day_tag}' found in {rec_dir}/.")
    return matching[-1]


if __name__ == "__main__":
    rec_dir = Path("recordings")
    latest_csv = select_target_csv(rec_dir, target_day=TARGET_DAY)
    print(f"Processing: {latest_csv}")
    res = process_recording(latest_csv, window_sec=10.0, step_sec=5.0)

    print("Timing & Jitter:", res["timing"])
    print("Data Quality:", res["quality"])
    print("50 Hz & 100 Hz PSD:", res["psd_50hz"])
    print("Physiological Plausibility:", res["physio"])
    print("PC1 explained variance ratio:", round(res["pca_pc1_explained_variance_ratio"], 4))
    print("Dominant breathing freq (Hz):", round(res["dominant_resp_hz"], 3))
    print("R peaks:", res["n_r_peaks"], "| Mean RR (s):", round(res["mean_rr_s"], 4))

    proc_dir = Path("processed") / latest_csv.stem
    saved_outputs = save_processed_outputs(res, proc_dir)
    print("Saved processed outputs:", {k: str(v) for k, v in saved_outputs.items()})

    plots_dir = Path("plots") / latest_csv.stem
    block_plots = save_15s_blocks(res, plots_dir, block_sec=15.0)
    summary_plots = save_milestone2_summary_plots(res, plots_dir)
    print(f"Saved {len(block_plots) + len(summary_plots)} plot images to: {plots_dir}")

    all_files = sorted(rec_dir.glob("*.csv"))
    if len(all_files) >= 2:
        rep_path = Path("processed") / "repeatability_summary.json"
        summarize_recordings(rec_dir, rep_path)
        print(f"Updated multi-recording summary: {rep_path}")