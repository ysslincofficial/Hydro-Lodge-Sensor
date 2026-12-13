"""Take ONE full EIT scan (504 readings for 24 electrodes) at a chosen excitation frequency and save it. No reconstruction.

Run it once per state you want to compare, then build the 3D image with cn0565_recon_vtk.py:
  time-difference (same frequency, before / after the object goes in):
    python cn0565_measure.py --freq 10000 --label baseline
    python cn0565_measure.py --freq 10000 --label sample
  frequency-difference (same pot, two frequencies):
    python cn0565_measure.py --freq 10000 --label pot
    python cn0565_measure.py --freq 80000 --label pot

Outputs (in --outdir, default eit_lab_out):
  <label>_<freq>Hz_<YYYYmmdd_HHMMSS>.npy          complex readings in protocol order (pot positions, --wiring already applied),
                                                   averaged over --repeat scans
  <label>_<freq>Hz_<YYYYmmdd_HHMMSS>.json         settings used (frequency, amplitude, wiring, geometry), read by cn0565_recon_vtk.py
  <label>_<freq>Hz_<YYYYmmdd_HHMMSS>_repeats.npy  every individual scan, only when --repeat > 1
"""
import argparse, json, os, sys, time
from datetime import datetime
import numpy as np
import cn0565_eit_runexample as E
import cn0565_scan504 as S
from cn0565_eit import connect, scan_chunked


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freq", type=int, required=True, help="excitation frequency, Hz (ADI's script suggests 10000 to 80000)")
    ap.add_argument("--amp", type=int, default=100, help="excitation amplitude, mV (default %(default)s)")
    ap.add_argument("--label", default="scan", help="name at the start of the output files, e.g. baseline, sample, wet_soil (default %(default)s)")
    ap.add_argument("--outdir", default=E.OUT, help="folder for the output files (default %(default)s)")
    ap.add_argument("--uri", default="serial:/dev/cu.usbmodem11302,230400,8n1n")
    ap.add_argument("--repeat", type=int, default=1, help="scans to take and average (default %(default)s)")
    ap.add_argument("--wiring", nargs="+", type=int, metavar="B", help="board electrode number wired to each pot position")
    ap.add_argument("--fast", action="store_true", help="write only the switches that changed between readings (far faster scans)")
    ap.add_argument("--chunk", type=int, default=168, help="measurements per board reset: pauses and asks you to press RESET on the ADICUP3029 "
                    "(the board hangs after ~174; default %(default)s = 3 chunks per 504-reading scan). 0 = serial-break reset instead")
    ap.add_argument("--reconnect-every", type=int, default=S.RECONNECT_EVERY, dest="reconnect_every", help="with --chunk 0 only: reopen the connection after this many reads (0 = never)")
    g = ap.add_argument_group("geometry (sets the number of electrodes; saved with the scan so the reconstruction uses the same layout)")
    g.add_argument("--radius", type=float); g.add_argument("--height", type=float); g.add_argument("--ring-z", nargs="+", type=float, dest="ring_z")
    g.add_argument("--per-ring", type=int, dest="per_ring"); g.add_argument("--angle0", type=float); g.add_argument("--clockwise", action="store_true")
    a = ap.parse_args()

    if a.freq <= 0: sys.exit("--freq must be a positive number of Hz.")
    if not 10000 <= a.freq <= 80000:
        print(f"note: {a.freq} Hz is outside the 10 kHz to 80 kHz range suggested in ADI's setup script; readings may be noisier or less accurate.")
    if a.repeat < 1: sys.exit("--repeat must be at least 1.")
    S.FAST = a.fast; S.RECONNECT_EVERY = a.reconnect_every
    if a.chunk: S.RESET_EVERY = 0; S.RECONNECT_EVERY = 0            # chunked mode resets with the button instead
    E.set_geometry(a.radius, a.height, a.ring_z, a.per_ring, a.angle0, True if a.clockwise else None)
    S.N_EL = E.N_EL
    if a.wiring and len(a.wiring) != E.N_EL: sys.exit(f"--wiring needs {E.N_EL} numbers (one per position), got {len(a.wiring)}")

    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"; os.makedirs(a.outdir, exist_ok=True)
    base = os.path.join(a.outdir, f"{a.label}_{a.freq}Hz_{stamp}")
    n_read = len(S.protocol())

    holder = [None]; st = {"used": 0}; connect(holder, a, st)
    print(f"connected. {a.amp} mV at {a.freq} Hz, {a.repeat} scan(s) of {n_read} readings.")
    if a.chunk:
        n = a.repeat * n_read
        print(f"chunked: you will be asked to press RESET on the board every {a.chunk} measurements (about {max(0, -(-n // a.chunk) - 1)} times). "
              "Pressing it does not disturb the pot.")
    try:
        input("\nMake sure the board was reset or powered up since its last scan, set up the pot, then press Enter to scan... ")
    except (EOFError, KeyboardInterrupt):
        sys.exit("\nstopped.")

    scans = []; t0 = time.time()
    for k in range(a.repeat):
        print(f"scan {k + 1}/{a.repeat}")
        if a.chunk:
            out = scan_chunked(holder, a, st, f"scan {k + 1}/{a.repeat}")
        else:
            out, holder[0] = S.scan_dev(holder[0], lambda: S.make_device(a.uri, a.amp, a.freq), wiring=a.wiring, stop_nonfinite=True)
        scans.append(out)
    S.release(holder[0]); holder[0] = None

    mean = np.mean(scans, axis=0)
    if not np.all(np.isfinite(mean)):
        sys.exit(f"{int(np.sum(~np.isfinite(mean)))} readings are not finite numbers (open circuit or overload). Nothing saved; fix the connections and run again.")
    np.save(base + ".npy", mean)
    meta = dict(freq_hz=a.freq, amp_mv=a.amp, label=a.label, time=stamp, repeat=a.repeat, n_readings=n_read, wiring=a.wiring,
                geometry=dict(radius=E.R, height=E.H, ring_z=E.RING_Z, per_ring=E.N_PER_RING, angle0_deg=float(np.degrees(E.ANGLE0)),
                              clockwise=E.CLOCKWISE),
                scan_seconds=round(time.time() - t0, 1))
    if a.repeat > 1:
        np.save(base + "_repeats.npy", np.array(scans))
        x = np.array([s.real for s in scans]); rel = np.std(x, axis=0, ddof=1) / np.maximum(np.abs(np.mean(x, axis=0)), 1e-12)
        meta["median_scatter_pct"] = round(100 * float(np.median(rel)), 4)
        print(f"scatter between repeated scans: median {meta['median_scatter_pct']:.2f}% of each reading (real part)")
    with open(base + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nsaved {base}.npy and {os.path.basename(base)}.json" + (f" and {os.path.basename(base)}_repeats.npy" if a.repeat > 1 else ""))


if __name__ == "__main__":
    main()
