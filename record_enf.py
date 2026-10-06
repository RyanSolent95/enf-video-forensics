"""Record audio for ENF capture, with a precise UTC timestamp.

AC-AC reference: point a mic at a loud mains-locked hum source
(freezer compressor, fluorescent ballast, transformer, server/PSU) and record.
The acoustic 50/100 Hz hum is grid-locked, so its ENF matches the National Grid
(NESO data) and any video filmed on the same grid at the same time.

Usage:
  python record_enf.py --list                 # list input devices, pick one
  python record_enf.py --device 11 --seconds 300
  python record_enf.py --device 11 --seconds 0    # until Ctrl+C
Then:
  python analyze_enf.py outputs/enf_recordings/enf_YYYYmmdd_HHMMSSZ.wav

Keep the PC clock auto-synced (Windows time) so the timestamp aligns with NESO
1-second data to the second.
"""
import argparse, json, os, time
from datetime import datetime, timezone
import numpy as np
import sounddevice as sd
from scipy.io import wavfile


def list_devices():
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            name = d["name"].encode("ascii", "replace").decode()
            print(f"  [{i}] {name}  in_ch={d['max_input_channels']}  "
                  f"sr={int(d['default_samplerate'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="list input devices and exit")
    ap.add_argument("--device", type=int, default=None, help="input device index (see --list)")
    ap.add_argument("--seconds", type=float, default=300.0, help="duration; 0 = until Ctrl+C")
    ap.add_argument("--sr", type=int, default=44100)
    ap.add_argument("--out", default=os.path.join("outputs", "enf_recordings"))
    ap.add_argument("--selftest", action="store_true", help="3 s test record")
    ap.add_argument("--scan", action="store_true",
                    help="record ~1.5 s from every input device and report its level "
                         "(find which mic actually hears the hum)")
    args = ap.parse_args()

    if args.list:
        list_devices(); return

    if args.scan:
        print("Scanning input devices (~1.5 s each). Tap/talk near the mic, or sit by the hum.")
        print("Look for a level well above -70 dBFS:")
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] <= 0:
                continue
            name = d["name"].encode("ascii", "replace").decode()
            try:
                rec = sd.rec(int(1.5 * 44100), samplerate=44100, channels=1,
                             device=i, dtype="float32")
                sd.wait()
                db = 20 * np.log10(float(np.sqrt(np.mean(rec ** 2)) + 1e-9))
                flag = "   <-- SIGNAL" if db > -70 else ""
                print(f"  [{i:2d}] {db:6.1f} dBFS  {name}{flag}")
            except Exception as e:
                print(f"  [{i:2d}]   ----    {name}  (open failed: {type(e).__name__})")
        return

    secs = 3.0 if args.selftest else args.seconds
    os.makedirs(args.out, exist_ok=True)
    sr = args.sr
    frames = []

    def cb(indata, n, t, status):
        if status:
            pass
        frames.append(indata.copy())

    start = datetime.now(timezone.utc)
    print(f"Recording START (UTC): {start.isoformat()}")
    print(f"  device={args.device}  sr={sr}  "
          + ("until Ctrl+C" if secs == 0 else f"{secs:.0f}s"))
    print("  -> hold the mic near the hum source; watch the level bar")
    try:
        with sd.InputStream(samplerate=sr, device=args.device, channels=1,
                            dtype="float32", callback=cb):
            t0 = time.time(); last = 0.0; warned = False
            while secs == 0 or time.time() - t0 < secs:
                time.sleep(0.2)
                if frames and time.time() - last > 1.0:
                    last = time.time()
                    recent = np.concatenate(frames[-10:])
                    rms = float(np.sqrt(np.mean(recent ** 2)) + 1e-9)
                    db = 20 * np.log10(rms)
                    bar = "#" * int(max(0, min(40, (db + 60) * 40 / 60)))
                    print(f"  t={time.time()-t0:5.1f}s  {db:6.1f} dBFS |{bar}", flush=True)
                    if db < -80 and not warned and time.time() - t0 > 4:
                        warned = True
                        print("  !! near-SILENT - wrong/muted device? Stop (Ctrl+C), then run "
                              "`python record_enf.py --list` and pass --device <index>, and "
                              "check Windows mic isn't muted / privacy-blocked.", flush=True)
    except KeyboardInterrupt:
        print("  stopped early (Ctrl+C)")
    end = datetime.now(timezone.utc)

    if not frames:
        print("!! no audio captured (check --device with --list)"); return
    x = np.concatenate(frames, axis=0)[:, 0]
    xi = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    stamp = start.strftime("%Y%m%d_%H%M%SZ")
    wavp = os.path.join(args.out, f"enf_{stamp}.wav")
    wavfile.write(wavp, sr, xi)
    meta = dict(start_utc=start.isoformat(), end_utc=end.isoformat(), sr=sr,
                device=args.device, n_samples=int(len(x)), seconds=float(len(x) / sr))
    with open(wavp.replace(".wav", ".json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"saved {wavp}  ({len(x)/sr:.1f}s) + sidecar .json")
    print(f"next: python analyze_enf.py \"{wavp}\"")


if __name__ == "__main__":
    main()
