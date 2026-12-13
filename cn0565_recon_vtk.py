"""Build a 3D conductivity-change heatmap (.vtk, for ParaView) from TWO saved scans. Talks to no hardware.

The image is the relative conductivity change of SCAN_B against the reference SCAN_A, per mesh cell (field delta_sigma_rel;
0.5 = +50 %, -0.3 = -30 %). The two scans can be:
  time-difference       same frequency, before (A) and after (B) a change, e.g. no root vs root
  frequency-difference  same pot at two frequencies, e.g. A = 10 kHz, B = 80 kHz (shows where conductivity depends on frequency;
                        --remove-global is usually worth adding because the whole pot shifts with frequency)
The script picks the mode from the scans' .json files (written by cn0565_measure.py) and refuses scans that cannot be compared.

Examples:
  python cn0565_recon_vtk.py eit_lab_out/baseline_10000Hz_20261202_101500.npy eit_lab_out/sample_10000Hz_20261202_103000.npy
  python cn0565_recon_vtk.py eit_lab_out/pot_10000Hz_*.npy eit_lab_out/pot_80000Hz_*.npy --remove-global --out eit_lab_out/freqdiff
  python cn0565_recon_vtk.py eit_lab_out/dry_soil_edge/run_20261130_155254_baseline.npy eit_lab_out/dry_soil_edge/run_20261130_155254_sample.npy

Outputs:
  <out>_recon.vtk       tetrahedral mesh with delta_sigma_rel per cell (open in ParaView, or render with cn0565_render3d.py <out>_recon.vtk)
  <out>_electrodes.vtk  electrode positions with their numbers
Default <out>: <SCAN_B without .npy>_vs_<SCAN_A name>, next to SCAN_B.
"""
import argparse, json, os, sys
import numpy as np
import cn0565_eit_runexample as E

GEOM_KEYS = ("radius", "height", "ring_z", "per_ring", "angle0_deg", "clockwise")


def load(path):
    """Readings (complex) and the settings saved next to them (None for scans taken before cn0565_measure.py existed)."""
    if not os.path.exists(path): sys.exit(f"{path} not found.")
    v = np.asarray(np.load(path) if path.endswith(".npy") else np.loadtxt(path, delimiter=","), dtype=complex).ravel()
    js = os.path.splitext(path)[0] + ".json"; meta = None
    if os.path.exists(js):
        with open(js) as f: meta = json.load(f)
    return v, meta


def check_pair(ma, mb):
    """Compare the two scans' settings. Returns the mode name. Exits on mismatches that make the comparison meaningless."""
    if ma is None or mb is None:
        print("note: one or both scans have no .json settings file, so frequency, amplitude, wiring and geometry cannot be checked. "
              "Make sure both were taken with the same settings (and pass the geometry options if the pot is not the default).")
        return "unknown (no settings files)"
    if ma["geometry"] != mb["geometry"]:
        sys.exit(f"the scans were taken with different electrode geometry:\n  A {ma['geometry']}\n  B {mb['geometry']}")
    if ma.get("wiring") != mb.get("wiring"):
        sys.exit(f"the scans were taken with different --wiring (A {ma.get('wiring')}, B {mb.get('wiring')}); the readings do not line up.")
    if ma["amp_mv"] != mb["amp_mv"]:
        print(f"WARNING: excitation amplitude differs (A {ma['amp_mv']} mV, B {mb['amp_mv']} mV). Impedance readings should not depend on it, "
              "but any nonlinearity will show up as a change.")
    fa, fb = ma["freq_hz"], mb["freq_hz"]
    return f"time-difference at {fa} Hz" if fa == fb else f"frequency-difference, {fb} Hz relative to {fa} Hz"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan_a", help="reference scan (.npy): the baseline, or the first frequency")
    ap.add_argument("scan_b", help="scan to compare against it (.npy): the sample, or the second frequency")
    ap.add_argument("--out", help="output path without extension (default: <SCAN_B>_vs_<SCAN_A name>)")
    ap.add_argument("--electrode", default="point", choices=list(E.MODELS)); ap.add_argument("--prior", default="kotre", choices=["tikhonov", "kotre", "gaussian"])
    ap.add_argument("--p", type=float, default=0.5); ap.add_argument("--ell", type=float, default=2.0); ap.add_argument("--alpha", type=float, default=1e-2)
    ap.add_argument("--auto", action="store_true", help="pick the regularization strength automatically instead of --alpha")
    ap.add_argument("--part", default="real", choices=["real", "abs", "imag"], help="which part of the complex readings to use (default %(default)s)")
    ap.add_argument("--remove-global", action="store_true", dest="remove_global", help="remove the uniform shift of the whole pot, keeping root-versus-soil contrast")
    ap.add_argument("--refine", type=int, default=2, help="reconstruction mesh refinement: 1 = original coarse mesh (~4.4k cells), "
                    "2 = half the cell size (~27k cells), 3 = a third (~88k cells; slower, and the gaussian prior gets slow). Default %(default)s")
    ap.add_argument("--within-ring", action="store_true", dest="within_ring", help="use only readings that stay inside one ring")
    g = ap.add_argument_group("geometry (only needed for scans without a .json file; otherwise read from it)")
    g.add_argument("--radius", type=float); g.add_argument("--height", type=float); g.add_argument("--ring-z", nargs="+", type=float, dest="ring_z")
    g.add_argument("--per-ring", type=int, dest="per_ring"); g.add_argument("--angle0", type=float); g.add_argument("--clockwise", action="store_true")
    a = ap.parse_args()

    va, ma = load(a.scan_a); vb, mb = load(a.scan_b)
    mode = check_pair(ma, mb)
    gm = (ma or mb or {}).get("geometry")
    cli = (a.radius, a.height, a.ring_z, a.per_ring, a.angle0, True if a.clockwise else None)
    if gm and any(c is not None for c in cli):
        print("note: geometry options given on the command line override the geometry saved with the scans.")
    if gm:
        E.set_geometry(*(c if c is not None else gm[k] for c, k in zip(cli, GEOM_KEYS)))
    else:
        E.set_geometry(*cli)

    lab = E.Lab(refine=a.refine); n = len(lab.pairs)
    if len(va) != n or len(vb) != n:
        sys.exit(f"expected {n} readings per scan for {E.N_EL} electrodes, got {len(va)} (A) and {len(vb)} (B). Is this a raw scan, not a reconstruction?")
    if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb))):
        sys.exit("one of the scans contains values that are not finite numbers. Fix the connections and rescan.")
    print(f"mode: {mode}")

    v0 = {"real": va.real, "abs": np.abs(va), "imag": va.imag}[a.part]
    v1 = {"real": vb.real, "abs": np.abs(vb), "imag": vb.imag}[a.part]
    rows = E.within_ring_mask(lab.pairs) if a.within_ring else None
    r = E.reconstruct_measured(lab, a.electrode, v0, v1, a.prior, a.p, a.ell, a.alpha, a.auto, a.remove_global, rows)
    ds = r["ds"]; cc = lab.coarse["cen"]

    print(f"reference check: correlation with a uniform-pot simulation {r['corr']:.3f} (R^2 {r['r2']:.3f})")
    if abs(r["corr"]) < 0.9:
        print("WARNING: scan A does not look like a uniform pot with this electrode layout. Check --wiring, the geometry and the electrode model; "
              "the image may be meaningless.")
    if r.get("uniform") is not None:
        print(f"uniform part removed: {100 * r['uniform']:+.2f}% (overall shift of the whole pot); the image shows contrast only")
    k = int(np.argmax(np.abs(ds)))
    print(f"strength {r['alpha']:.2e}. Strongest change {ds[k]:+.3f} at x={cc[k, 0]:.1f}, y={cc[k, 1]:.1f}, z={cc[k, 2]:.1f} cm; "
          f"range {ds.min():+.3f} to {ds.max():+.3f}")

    out = a.out or os.path.splitext(a.scan_b)[0] + "_vs_" + os.path.splitext(os.path.basename(a.scan_a))[0]
    if os.path.dirname(out): os.makedirs(os.path.dirname(out), exist_ok=True)
    E.write_vtk(out + "_recon.vtk", lab.coarse, {"delta_sigma_rel": ds}, title=f"EIT {mode}"[:250])
    E.write_electrodes_vtk(out + "_electrodes.vtk", lab.coarse)
    print(f"saved {out}_recon.vtk and {os.path.basename(out)}_electrodes.vtk (open both in ParaView, colour by delta_sigma_rel)")


if __name__ == "__main__":
    main()
