"""Offline ECG engineering quality plots; not a diagnostic tool."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, find_peaks, welch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv', type=Path)
    p.add_argument('--zoom', type=float, default=5, help='QRS zoom duration in seconds')
    p.add_argument('--start', type=float, default=0, help='QRS zoom start in seconds')
    p.add_argument('--low', type=float, default=0, help='ADC lower limit in mV')
    p.add_argument('--high', type=float, default=3100, help='Approximate ADC upper limit in mV; verify firmware')
    p.add_argument('--margin', type=float, default=20, help='Near-rail threshold in mV')
    p.add_argument('--save', type=Path, help='Save PNG dashboard')
    p.add_argument('--no-show', action='store_true')
    a = p.parse_args()
    d = pd.read_csv(a.csv)
    t = d.elapsed_s.to_numpy(float)
    x = d.ecg_mv.to_numpy(float)
    dt = np.diff(d.timestamp_us.to_numpy(float)) / 1e6
    gaps = np.diff(d.sample_idx.to_numpy(int))
    if len(x)<500 or not np.isfinite(x).all() or not np.isfinite(t).all() or np.any(dt<=0) or np.any(np.diff(t)<=0) or np.any(gaps!=1):
        raise ValueError('Need at least 500 finite, consecutive, time-ordered samples; inspect gaps before filtering.')
    fs = 1/np.median(dt)
    if fs <= 100: raise ValueError('Sampling rate too low for 40 Hz noise analysis.')
    off = d.lead_off.to_numpy()!=0
    def filt(cut, kind):
        return sosfiltfilt(butter(3, cut, btype=kind, fs=fs, output='sos'), x)
    baseline = filt(.5, 'lowpass')
    ecg = filt([.5,40], 'bandpass')
    noise = filt(40, 'highpass')
    qrs = filt([5,20], 'bandpass')
    # Heuristic candidate detection, supports inverted QRS; visually verify.
    envelope = np.abs(qrs)
    candidates, _ = find_peaks(envelope, distance=int(.30*fs), prominence=max(1, .35*np.percentile(envelope,95)))
    peaks = []
    for i in candidates:
        lo, hi = max(0,i-int(.06*fs)), min(len(x),i+int(.06*fs)+1)
        j = lo+np.argmax(np.abs(ecg[lo:hi]))
        if not off[max(0,j-int(.15*fs)):min(len(x),j+int(.15*fs)+1)].any(): peaks.append(j)
    peaks = np.unique(peaks).astype(int)
    rr = np.diff(t[peaks]); valid = np.array([not off[l:r+1].any() for l,r in zip(peaks[:-1],peaks[1:])],dtype=bool)
    rr[~valid] = np.nan
    hr = 60/rr
    rail = (x<=a.low+a.margin)|(x>=a.high-a.margin)
    f, psd = welch(x,fs=fs,nperseg=min(len(x),int(fs*4)))
    fig, axes = plt.subplots(6, 1, figsize=(20, 18), constrained_layout=True)
    ax=axes.ravel()
    ax[0].plot(t,ecg,lw=.8); ax[0].scatter(t[peaks],ecg[peaks],s=18,color='red',label='QRS candidates'); ax[0].set_xlim(a.start,a.start+a.zoom); ax[0].set(title='QRS visibility (0.5–40 Hz)',ylabel='Output mV'); ax[0].legend()
    ax[1].plot(t,x,alpha=.45,label='Raw'); ax[1].plot(t,baseline,label='Baseline <0.5 Hz'); ax[1].set(title='Baseline wander',ylabel='Output mV'); ax[1].legend()
    ax[2].plot(t,noise,lw=.6); ax[2].set(title='High-frequency residual (>40 Hz)',ylabel='Output mV')
    ax[3].plot(t,x,lw=.6); ax[3].scatter(t[rail],x[rail],s=8,color='red'); ax[3].axhline(a.low+a.margin,ls='--'); ax[3].axhline(a.high-a.margin,ls='--'); ax[3].set(title='Near ADC rails (screening only)',ylabel='Output mV')
    ax[4].plot(t[peaks[1:]],rr*1000,'o-'); ax[4].set(title='Candidate RR intervals',ylabel='ms'); twin=ax[4].twinx(); twin.plot(t[peaks[1:]],hr,'.--',color='tab:orange'); twin.set_ylabel('Heart rate (bpm)',color='tab:orange')
    ax[5].semilogy(f,np.maximum(psd,1e-20)); ax[5].axvline(50,ls='--',color='gray'); ax[5].set(title='Raw ECG power spectrum',xlabel='Frequency (Hz)',ylabel='mV²/Hz')
    for z in ax[:5]: z.set_xlabel('Elapsed time (s)')
    for z in ax: z.grid(alpha=.2)
    fig.suptitle(a.csv.stem)
    print(f'Samples: {len(x)} | Mean sampling rate: {1/dt.mean():.6f} Hz | Jitter SD: {dt.std()*1e6:.3f} us')
    print(f'Lead-off: {off.sum()} | Raw range: {x.min():.1f}–{x.max():.1f} mV | Near rails: {rail.sum()}')
    print(f'Baseline peak-to-peak: {np.ptp(baseline):.2f} mV | High-frequency RMS: {np.sqrt(np.mean(noise**2)):.2f} mV')
    print(f'QRS candidates: {len(peaks)} | Median candidate HR: {np.nanmedian(hr):.2f} bpm' if np.isfinite(hr).any() else f'QRS candidates: {len(peaks)} | No valid RR intervals')
    if a.save: fig.savefig(a.save,dpi=160)
    if not a.no_show: plt.show()
    plt.close(fig)

if __name__ == '__main__': main()


# python scripts/ecg_quality.py \
#   recordings_test/S02_day1_mid_sternum_20261213_223843.csv \
#   --low 0 --high 3300 --margin 20 \
#   --start 0 --zoom 5