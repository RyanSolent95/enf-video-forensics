"""Analyse an ENF audio recording: is there a coherent, drifting mains line?

Reuses the validated extract_enf engine. Reports prominence + drift at the
50 Hz fundamental and the 100 Hz 2nd harmonic (the harmonic is usually the
cleaner mains-locked line), and saves a narrowband spectrogram so you can SEE
the drifting line (the gold-standard forensic test).

Self-contained: only needs numpy/scipy + src.enf_extraction (NO PyAV / video
deps), so it runs anywhere the basic scientific stack is present.

  python analyze_enf.py outputs/enf_recordings/enf_YYYYmmdd_HHMMSSZ.wav
  python analyze_enf.py myfile.wav --grid 60     # 60 Hz region
"""
import argparse, os, sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, welch, spectrogram

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.enf_extraction import extract_enf       # numpy/scipy only, no av


def band_prominence(sig, fs, center, bw=2.0):
    """Peak power in [center±bw] over the median power in 40-400 Hz."""
    f, p = welch(sig - sig.mean(), fs, nperseg=min(len(sig), fs * 16))
    band = (f >= center - bw) & (f <= center + bw)
    if not band.any():
        return 0.0
    return float(p[band].max() / (np.median(p[(f >= 40) & (f <= 400)]) + 1e-20))


def narrowband_spectrogram(sig, fs, center, halfband=1.5, win_s=16, hop_s=1):
    f, t, S = spectrogram(sig - sig.mean(), fs, nperseg=int(win_s * fs),
                          noverlap=int((win_s - hop_s) * fs))
    m = (f >= center - halfband) & (f <= center + halfband)
    return f[m], t, 10 * np.log10(S[m] + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--grid", type=float, default=50.0, help="nominal grid Hz (50 UK)")
    args = ap.parse_args()

    if not os.path.exists(args.wav):
        print(f"!! file not found: {args.wav}\n   (pass the WAV path, e.g. "
              f"python analyze_enf.py outputs/enf_recordings/enf_....wav)")
        return

    sr, x = wavfile.read(args.wav)
    x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x -= x.mean()
    rms_db = 20 * np.log10(np.sqrt(np.mean(x ** 2)) / 32768 + 1e-12)
    print(f"{os.path.basename(args.wav)}: {len(x)/sr:.1f}s  ({sr} Hz)  level ~{rms_db:.0f} dBFS")
    if rms_db < -80:
        print("  !! this recording is essentially SILENT - no signal was captured.")
        print("     Re-record near the hum source with the right --device (see below).")

    g = np.gcd(int(sr), 1000)
    x1 = resample_poly(x, 1000 // g, sr // g); fs = 1000
    secs = len(x1) / fs

    fr = float(min(16.0, max(4.0, secs / 6)))
    found = False
    for k, lab in [(1, f"{args.grid:g} Hz fundamental"), (2, f"{2*args.grid:g} Hz 2nd-harm")]:
        center = args.grid * k
        prom = band_prominence(x1, fs, center)
        try:
            _, enf = extract_enf(x1, fs, args.grid, harmonic=k, frame_sec=fr, hop_sec=1.0)
            drift = float(np.std(enf)); mean_hz = float(np.mean(enf)); off = mean_hz - args.grid
            on_nominal = abs(off) < 0.2          # real grid sits within ~0.2 Hz of nominal
            coherent = prom > 5 and 0.001 < drift < 0.06
            if coherent and on_nominal:
                note = "  <-- GRID line"; found = True
            elif coherent:
                note = f"  <-- coherent but OFF-nominal ({off:+.2f} Hz = mechanical/motor, not grid)"
            else:
                note = ""
            print(f"  {lab:20s}: line={mean_hz*k:8.3f} Hz  prominence={prom:9.1f}x  "
                  f"drift={drift*1000:6.1f} mHz  n={len(enf)}{note}")
        except Exception as e:
            print(f"  {lab:20s}: extract failed ({e})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ws = float(min(16.0, max(4.0, secs / 8)))
    for j, k in enumerate([1, 2]):
        center = args.grid * k
        f, t, S = narrowband_spectrogram(x1, fs, center, halfband=1.0, win_s=ws, hop_s=1)
        ax[j].pcolormesh(t, f, S, shading="auto")
        ax[j].axhline(center, color="r", lw=.4, ls=":")
        ax[j].set_title(f"around {center:g} Hz"); ax[j].set_ylabel("Hz"); ax[j].set_xlabel("s")
    out = args.wav.replace(".wav", "_enf.png")
    plt.tight_layout(); plt.savefig(out, dpi=130)
    print(f"figure: {out}")
    print("VERDICT:", "coherent ENF line present (real grid signal captured)"
          if found else "no clear coherent line - louder/closer hum source or check the mic")


if __name__ == "__main__":
    main()
