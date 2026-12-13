import argparse, gc, sys, time
from datetime import datetime
import numpy as np
import cn0565_eit_runexample as E
import cn0565_scan504 as S

def pick(v, part):
    return {"real": v.real, "abs": np.abs(v), "imag": v.imag}[part]

def scan_sigma(lab, model, scan, part):
    """Average conductivity of the whole pot for ONE scan: the scan's readings are fitted to a simulated uniform pot (sigma = 1) and
    readings scale as 1/sigma, so sigma = 1/scale. Mesh lengths are in cm, so the result is in S/cm (x100 for S/m)."""
    scale = E.baseline_scale(lab, model, pick(np.asarray(scan, dtype=complex), part))[0]
    return 1.0 / scale

def connect(holder, a, st):
    """Open a fresh connection (setup_device runs again). st["used"] restarts at 0: the board has just been reset."""
    for k in range(3):
        try:
            holder[0] = S.make_device(a.uri, a.amp, a.freq); st["used"] = 0; return
        except Exception as e:
            print(f"  ! connect {k + 1}/3 failed: {e}", flush=True); time.sleep(3)
    sys.exit("Could not connect. Unplug USB (and any external power), wait 15 s, plug back in and run again.")

def reset_board(holder, a, st, why, prompt="press Enter to continue... "):
    """The board hangs after ~174 measurements per power-up and the serial-break reset does not clear that, so ask for the RESET button.
    The port is closed first so the board can restart cleanly, then reopened."""
    if holder[0] is not None:
        S.release(holder[0]); holder[0] = None; gc.collect()
    print(f"\n== {why}")
    try: input("== Press RESET on the ADICUP3029, wait ~5 s for it to restart, then " + prompt)
    except (EOFError, KeyboardInterrupt): sys.exit("\nstopped.")
    connect(holder, a, st)

def scan_chunked(holder, a, st, label):
    """One full scan that never makes more than a.chunk measurements between board resets (st["used"] carries across scans).
    If the board hangs anyway, it asks for RESET and retries the same reading."""
    pairs = S.protocol(); out = np.zeros(len(pairs), dtype=complex); t0 = time.time()
    for i, (p, m) in enumerate(pairs):
        fails = 0
        while True:
            if st["used"] >= a.chunk:
                reset_board(holder, a, st, f"{st['used']} measurements since the last reset ({label}: {i}/{len(pairs)} readings done, nothing is lost).")
            st["used"] += 1
            try:
                out[i] = S.one_reading(holder[0], p, m, a.wiring); break
            except (TimeoutError, OSError) as e:
                fails += 1
                print(f"  ! {type(e).__name__}: {e} at reading {i + 1}, {st['used']} measurements since the last reset", flush=True)
                if fails > 2:
                    sys.exit(f"Reading {i + 1} keeps failing even right after a reset: check that electrode's wiring, then run again.")
                reset_board(holder, a, st, f"the board stopped answering (try --chunk lower than {a.chunk} if this keeps happening). Retrying reading {i + 1}.")
        S.check_finite(out[i], i, p, m, a.wiring)       # stop at the first non-finite reading instead of finishing the scan
        if i % 42 == 0 or i == len(pairs) - 1:
            print(f"  {i + 1:3d}/{len(pairs)}  ({time.time() - t0:.0f}s, {st['used']} since reset)", flush=True)
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uri", default="serial:/dev/cu.usbmodem11302,230400,8n1n"); ap.add_argument("--out", default="run")
    ap.add_argument("--amp", type=int, default=100); ap.add_argument("--freq", type=int, default=10000); ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--wiring", nargs="+", type=int, metavar="B"); ap.add_argument("--offline", nargs=2, metavar=("BASELINE", "SAMPLE"))
    ap.add_argument("--electrode", default="point", choices=list(E.MODELS)); ap.add_argument("--prior", default="kotre", choices=["tikhonov", "kotre", "gaussian"])
    ap.add_argument("--p", type=float, default=0.5); ap.add_argument("--ell", type=float, default=2.0); ap.add_argument("--alpha", type=float, default=1e-2)
    ap.add_argument("--auto", action="store_true"); ap.add_argument("--part", default="real", choices=["real", "abs", "imag"])
    ap.add_argument("--radius", type=float); ap.add_argument("--height", type=float); ap.add_argument("--ring-z", nargs="+", type=float, dest="ring_z")
    ap.add_argument("--per-ring", type=int, dest="per_ring"); ap.add_argument("--angle0", type=float); ap.add_argument("--clockwise", action="store_true")
    ap.add_argument("--within-ring", action="store_true", dest="within_ring", help="use only readings that stay inside one ring (per-ring fallback)")
    ap.add_argument("--lim", type=float, default=None, help="color scale limit shared by the object image and the noise-floor image")
    ap.add_argument("--remove-global", action="store_true", dest="remove_global", help="remove the uniform shift of the whole pot, keeping root-versus-soil contrast")
    ap.add_argument("--fast", action="store_true", help="write only the switches that changed between readings (about 50x fewer serial writes, far faster scans)")
    ap.add_argument("--reconnect-every", type=int, default=S.RECONNECT_EVERY, dest="reconnect_every", help="with --chunk 0 only: reopen the connection after this many reads (0 = never)")
    ap.add_argument("--chunk", type=int, default=168, help="measurements per board reset: pauses and asks you to press RESET on the ADICUP3029 "
                    "(the board hangs after ~174; default %(default)s = 3 chunks per 504-reading scan). 0 = old behaviour (serial-break reset every 151, which does not clear the limit)")
    a = ap.parse_args(); a.out = f"{a.out}_{datetime.now():%Y%m%d_%H%M%S}"   # timestamp every output file
    S.FAST = a.fast; S.RECONNECT_EVERY = a.reconnect_every
    if a.chunk: S.RESET_EVERY = 0; S.RECONNECT_EVERY = 0     # chunked mode resets with the button instead
    E.set_geometry(a.radius, a.height, a.ring_z, a.per_ring, a.angle0, True if a.clockwise else None)
    S.N_EL = E.N_EL                                  # the scan uses the same number of electrodes as the geometry (for example 8 for a single ring)
    if a.wiring and len(a.wiring) != E.N_EL: sys.exit(f"--wiring needs {E.N_EL} numbers (one per position), got {len(a.wiring)}")

    null_pair = None
    if a.offline:
        base, samp = [E.load_scan(f, a.wiring) for f in a.offline]
    else:
        holder = [None]; st = {"used": 0}; connect(holder, a, st); reconnect = lambda: S.make_device(a.uri, a.amp, a.freq)
        print(f"connected. {a.amp} mV at {a.freq} Hz, {a.repeat} scan(s) per state, each scan = {len(S.protocol())} readings.")
        if a.chunk:
            n = 2 * a.repeat * len(S.protocol())
            print(f"chunked: you will be asked to press RESET on the board every {a.chunk} measurements (about {max(0, -(-n // a.chunk) - 1)} times in total). "
                  "Pressing it does not disturb the pot.")
        states = {}; lab_live = E.Lab(); sig_log = []
        for name, prompt in (("baseline", "Set the pot to the BASELINE state (soil, no object)" + (". Make sure the board was reset or powered up since its last scan" if a.chunk else "") + ". Press Enter to scan... "),
                             ("sample", "Now place the object in the pot. Do not touch the wires. Press Enter to scan... ")):
            if a.chunk and st["used"]:       # reset now, while the user is at the pot anyway, so the scan starts with a full chunk
                reset_board(holder, a, st, f"{name} scan next.", "place the object in the pot (do not touch the wires) and press Enter to scan... ")
            else:
                input("\n" + prompt)
            scans = []
            for k in range(a.repeat):
                print(f"{name} scan {k + 1}/{a.repeat}")
                if a.chunk: out = scan_chunked(holder, a, st, f"{name} scan {k + 1}/{a.repeat}")
                else: out, holder[0] = S.scan_dev(holder[0], reconnect, wiring=a.wiring, stop_nonfinite=True)
                scans.append(out)
                sg = scan_sigma(lab_live, a.electrode, out, a.part); sig_log.append((name, k + 1, sg))
                print(f"{name} scan {k + 1}/{a.repeat}: average conductivity {sg:.4g} S/cm ({100 * sg:.4g} S/m)")
            states[name] = scans; m = np.mean(scans, axis=0); np.save(E.outpath(f"{a.out}_{name}.npy"), m)
            bad = int(np.sum(~np.isfinite(m)))
            if bad: sys.exit(f"{bad} readings in the {name} scan are not finite numbers (open circuit or overload). Fix the connections and run again.")
            if a.repeat > 1:
                x = np.array([pick(s, a.part) for s in states[name]]); rel = np.std(x, axis=0, ddof=1) / np.maximum(np.abs(np.mean(x, axis=0)), 1e-12)
                print(f"{name}: scatter between repeated scans, median {100 * np.median(rel):.2f}% of each reading (use this as NOISE in eit_lab.py simulations; per-scan noise)")
        with open(E.outpath(f"{a.out}_conductivity.csv"), "w") as f:
            f.write("state,scan,conductivity_S_per_cm\n"); f.writelines(f"{n},{i},{g:.6g}\n" for n, i, g in sig_log)
        base, samp = np.mean(states["baseline"], axis=0), np.mean(states["sample"], axis=0)
        if a.repeat >= 2:      # two halves of the SAME unchanged baseline: reconstructing their difference shows the noise floor
            h = a.repeat // 2; null_pair = (np.mean(states["baseline"][:h], axis=0), np.mean(states["baseline"][h:2 * h], axis=0))
        print(f"\nsaved {E.OUT}/{a.out}_baseline.npy and {a.out}_sample.npy")

    if len(base) != len(samp) or len(base) != len(S.protocol()):
        sys.exit(f"expected {len(S.protocol())} readings per scan, got {len(base)} and {len(samp)}")
    if not (np.all(np.isfinite(base)) and np.all(np.isfinite(samp))):
        sys.exit("The scans contain values that are not finite numbers. Fix the connections and rescan.")
    lab = E.Lab(); v0, v1 = pick(np.asarray(base, dtype=complex), a.part), pick(np.asarray(samp, dtype=complex), a.part)
    rows = E.within_ring_mask(lab.pairs) if a.within_ring else None
    r = E.reconstruct_measured(lab, a.electrode, v0, v1, a.prior, a.p, a.ell, a.alpha, a.auto, a.remove_global, rows)
    lim = a.lim if a.lim else float(np.percentile(np.abs(r["ds"]), 99))
    E.report_and_save(lab, r, a.electrode, a.prior, a.out, vtk=True, lim=lim)
    if null_pair is not None:
        r0 = E.reconstruct_measured(lab, a.electrode, pick(np.asarray(null_pair[0], dtype=complex), a.part), pick(np.asarray(null_pair[1], dtype=complex), a.part),
                                    a.prior, a.p, a.ell, r["alpha"], False, a.remove_global, rows)
        print("\nNOISE-FLOOR IMAGE: two halves of the unchanged baseline, same settings and color scale. Nothing changed, so anything it shows is noise or artifact.")
        E.report_and_save(lab, r0, a.electrode, a.prior, a.out + "_noisefloor", vtk=True, lim=lim)
        f0, f1 = float(np.max(np.abs(r0["ds"]))), float(np.max(np.abs(r["ds"])))
        print(f"strongest change: noise-floor image {f0:.3f}, object image {f1:.3f}  ->  object/noise = {f1 / max(f0, 1e-12):.1f}")
        print("Believe a feature only if it stands well above the noise-floor image. (The floor uses half as many scans per side, so it slightly overstates the noise.)")

if __name__ == "__main__":
    main() 