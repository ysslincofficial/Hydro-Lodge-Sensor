import argparse, gc, time
import numpy as np

N_EL = 24

def protocol():
    """Same order as eit_lab.py: drive pair p -> electrodes (p, p+1); measure pairs m -> (m, m+1), skipping those touching the drive."""
    return [(p, m) for p in range(N_EL) for m in range(N_EL) if m not in ((p - 1) % N_EL, p, (p + 1) % N_EL)]

def setup_device(dev, amp=100, freq=10000):
    """Setup lines copied from ADI's cn0565_prod_tst.py. Use the same amp/freq for baseline and sample."""
    dev.gpio1_toggle = True            # resets the crosspoint switch
    dev.excitation_amplitude = amp     # mV
    dev.excitation_frequency = freq    # Hz (ADI's script comment: set between 10 kHz and 80 kHz)
    dev.magnitude_mode = False
    dev.impedance_mode = True
    dev.immediate = True               # apply each switch change right away
    dev.add(0x71)                      # I2C addresses of the two ADG2128 crosspoint switches
    dev.add(0x70)

FAST = False   # True: write only the switches that changed since the last reading (a few writes) instead of open_all() (192 writes, one serial round trip each)
GAP = 0.05   # seconds to pause after setting the switches, before each read (lets the board settle between measurements)
RECONNECT_EVERY = 0     # close and reopen the connection (no board reset) after this many reads on it; 0 = never (the hardware reset below already reopens it)
RESET_EVERY = 151       # hardware-reset the ADICUP3029 and reconnect after this many reads since the last reset (the board stops answering after 174); 0 = never
RESET_BOOT = 5.0        # seconds to wait after the reset for the firmware to boot before reconnecting
CHUNK = 0               # >0: after this many measurements since the last reset, pause and ask for the RESET button (the board hangs after ~174
                        # per power-up and the serial-break reset does not clear it). Off here so importers keep their behaviour; main() turns it on.

def set_switches(dev, targets):
    """targets[y] = the one electrode that must be closed on line y (y = 0..3 = force+, sense+, sense-, force-).
    Compares with the switch state the library already tracks and writes only the difference. The writes are queued and loaded together by the
    last one (the same mechanism open_all uses), so the board never sees a half-changed configuration.
    If the state is unknown (first use, or an earlier write failed) it does one full open_all() first."""
    if getattr(dev, "_sw_dirty", True):
        dev.open_all(); dev._sw_dirty = False
    ops = []
    for y, want in enumerate(targets):
        ops += [(x, y, False) for x in range(dev._xmax) if x != want and dev[x][y]]
    for y, want in enumerate(targets):
        if not dev[want][y]: ops.append((want, y, True))
    if not ops: return
    dev._sw_dirty = True                          # stays set unless every write below succeeds
    try:
        for k, (x, y, v) in enumerate(ops):
            dev.immediate = (k == len(ops) - 1)   # only the last write loads the queued changes
            dev[x][y] = v
    finally:
        dev.immediate = True
    dev._sw_dirty = False

def one_reading(dev, p, m, wiring=None):
    """p, m are positions in the pot (0..23). wiring[i] = the board electrode number wired to position i (default: the same number)."""
    b = wiring if wiring is not None else list(range(N_EL))
    f_pos, f_neg = b[p], b[(p + 1) % N_EL]
    s_pos, s_neg = b[m], b[(m + 1) % N_EL]
    if FAST:
        set_switches(dev, [f_pos, s_pos, s_neg, f_neg])
    else:
        dev.open_all()
        dev[f_pos][0] = True      # row 0: force+
        dev[s_pos][1] = True      # row 1: sense+
        dev[s_neg][2] = True      # row 2: sense-
        dev[f_neg][3] = True      # row 3: force-
    if GAP: time.sleep(GAP)       # brief pause between measurements
    return dev.channel["voltage0"].raw          # complex impedance in ohms (the production test script reads it this way)

def make_device(uri, amp, freq, settle=2.0):
    import adi
    dev = adi.cn0565(uri=uri); setup_device(dev, amp, freq); dev._uri = uri   # remembered so hard_reset can find the serial port
    time.sleep(settle)                 # a read straight after connecting can time out; 2 s matches what scan_resume.py needed
    return dev

def release(dev):
    """Close the board's connection NOW so the serial port is free again.
    libiio only closes the port when its Context object is destroyed, and the code that called scan_dev still holds its own reference to the
    device, so just dropping ours never frees it and the next connect fails with 'No device found'. Destroy the context explicitly.
    (Context.__del__ checks _context before freeing, so clearing it makes a later garbage-collection pass a no-op.)"""
    ctx = getattr(dev, "_ctx", None)
    gc.collect()                       # free any buffers that depend on the context first
    if ctx is not None:
        try:
            ctx.__del__(); ctx._context = None
        except Exception as e:
            print(f"  ! could not close the old connection cleanly ({e!r}); trying anyway", flush=True)

def reopen(holder, reconnect, wait=5.0, tries=3):
    """Replace holder[0] with a fresh connection: release the old one, wait, reconnect. Returns True on success."""
    since_reset = getattr(holder[0], "_since_reset", 0)   # a plain reconnect does not reset the board, so keep counting toward RESET_EVERY
    release(holder[0]); holder[0] = None; gc.collect()
    for k in range(tries):
        time.sleep(wait)
        try:
            holder[0] = reconnect(); holder[0]._since_reset = since_reset; return True
        except Exception as e:
            print(f"  ! reconnect {k + 1}/{tries} failed: {e}", flush=True)
    return False

def send_reset(uri, duration=0.25):
    """Hardware-reset the ADICUP3029's processor by sending a serial BREAK on its USB port. The board's on-board debugger (DAPLink)
    resets the target when it sees a break; the USB port itself stays up. The libiio connection must already be released."""
    if not uri or not uri.startswith("serial:"):
        print(f"  ! hardware reset needs a serial: uri (got {uri!r}); only reconnecting", flush=True); return False
    port, *rest = uri[len("serial:"):].split(",")
    try:
        import serial                                  # pyserial
        with serial.Serial(port, int(rest[0]) if rest and rest[0] else 115200, timeout=1) as sp:
            sp.send_break(duration)
        return True
    except Exception as e:
        print(f"  ! could not send the reset break on {port} ({e!r}); only reconnecting", flush=True); return False

def hard_reset(holder, reconnect, boot=None):
    """Release the connection, hardware-reset the board, wait for it to boot, reconnect (setup_device runs again on the fresh device)."""
    uri = getattr(holder[0], "_uri", None)
    release(holder[0]); holder[0] = None; gc.collect()
    if send_reset(uri): print(f"  ~ reset sent, waiting {RESET_BOOT if boot is None else boot:.0f}s for the board to boot", flush=True)
    return reopen(holder, reconnect, wait=RESET_BOOT if boot is None else boot)

def button_reset(holder, reconnect, why):
    """Close the port, ask the user to press RESET on the ADICUP3029, reconnect (setup_device runs again). Measurement count restarts at 0."""
    release(holder[0]); holder[0] = None; gc.collect()
    print(f"\n== {why}", flush=True)
    try: input("== Press RESET on the ADICUP3029, wait ~5 s for it to restart, then press Enter... ")
    except (EOFError, KeyboardInterrupt): raise SystemExit("\nstopped.")
    if not reopen(holder, reconnect, wait=1.0):
        raise SystemExit("Could not reconnect after the reset. Unplug USB (and any external power), wait 15 s, plug back in and run again.")
    holder[0]._reads = 0; holder[0]._since_reset = 0

def before_read(holder, reconnect):
    """Call once before EVERY read attempt (failed attempts count too). Counts reads since the last hardware reset and on the current
    connection. Once RESET_EVERY reads have been made since the last reset, hardware-resets the board and reconnects; otherwise, once
    RECONNECT_EVERY reads have been made on this connection, just closes and reopens it. Both happen BEFORE the board's limit is hit.
    A fresh connection starts at 0 and does a full switch reset on its first reading (set_switches treats a new device as unknown state).
    Without a reconnect function it only counts."""
    n = getattr(holder[0], "_reads", 0); r = getattr(holder[0], "_since_reset", 0)
    if CHUNK and reconnect and r >= CHUNK:
        button_reset(holder, reconnect, f"{r} measurements since the last reset (limit per chunk {CHUNK}, set with --chunk). Nothing is lost.")
        n = r = 0
    elif RESET_EVERY and reconnect and r >= RESET_EVERY:
        print(f"  ~ {r} reads since the last reset: scheduled hardware reset (every {RESET_EVERY}, set with --reset-every)", flush=True)
        if not hard_reset(holder, reconnect):
            raise SystemExit("Board did not come back after the scheduled hardware reset. Unplug USB, press reset on the ADICUP3029, wait 15 s and run again.")
        n = r = 0
    elif RECONNECT_EVERY and reconnect and n >= RECONNECT_EVERY:
        print(f"  ~ {n} reads on this connection: scheduled reconnect (limit {RECONNECT_EVERY}, set with --reconnect-every)", flush=True)
        if not reopen(holder, reconnect):
            raise SystemExit("Scheduled reconnect failed. Unplug USB, press reset on the ADICUP3029, wait 15 s and run again.")
        n = 0
    holder[0]._reads = n + 1; holder[0]._since_reset = r + 1

def check_finite(v, i, p, m, wiring=None):
    """Stop the program with an error naming the electrodes if reading v (number i, drive pair p, measure pair m) is not a finite number."""
    if np.isfinite(v): return
    b = wiring if wiring is not None else list(range(N_EL))
    raise SystemExit(f"\nERROR: reading {i + 1} is not a finite number ({v}). Drive positions {p}->{(p + 1) % N_EL} (board {b[p]}->{b[(p + 1) % N_EL]}), "
                     f"measure positions {m}->{(m + 1) % N_EL} (board {b[m]}->{b[(m + 1) % N_EL]}). "
                     "This usually means an open circuit or overload: check those electrodes' wires and contact with the soil, then run again.")

def scan_dev(dev, reconnect=None, progress=True, wiring=None, stop_nonfinite=False):
    """One full scan. A serial timeout is retried; after repeated failures the board is reconnected (if reconnect is given).
    stop_nonfinite=True stops the program at the first reading that is not a finite number.
    Returns (readings, device) because the device may have been replaced by a reconnect."""
    pairs = protocol(); out = np.zeros(len(pairs), dtype=complex); t0 = time.time(); holder = [dev]
    for i, (p, m) in enumerate(pairs):
        for attempt in range(6):
            before_read(holder, reconnect)
            try:
                out[i] = one_reading(holder[0], p, m, wiring); break
            except (TimeoutError, OSError) as e:
                if CHUNK and reconnect:                              # chunked mode: the fix for a hang is the RESET button
                    used = getattr(holder[0], "_since_reset", 0)
                    print(f"  ! {type(e).__name__}: {e} at reading {i + 1}, {used} measurements since the last reset", flush=True)
                    if attempt == 2:
                        raise SystemExit(f"Reading {i + 1} keeps failing even right after a reset: check that electrode's wiring, then run again.")
                    button_reset(holder, reconnect, f"the board stopped answering (try --chunk lower than {CHUNK} if this keeps happening). Retrying reading {i + 1}.")
                    continue
                if attempt == 5:
                    raise SystemExit("The board stopped answering. Press reset on the ADICUP3029 (or replug it) and run again.")
                print(f"  ! {type(e).__name__}: {e} at reading {i + 1} (attempt {attempt + 1}/6)", flush=True); time.sleep(0.5)
                if reconnect and attempt in (1, 3):                  # one plain retry first, then close and reopen the connection
                    print("  ! closing the connection and reopening it...", flush=True)
                    if reopen(holder, reconnect): print("  ! reconnected, retrying the same reading", flush=True)
                    else: raise SystemExit("Could not reopen the board. Unplug USB, press reset on the ADICUP3029, wait 15 s and run again.")
        if stop_nonfinite: check_finite(out[i], i, p, m, wiring)
        if progress and (i % 42 == 0 or i == len(pairs) - 1):
            print(f"  {i + 1:3d}/{len(pairs)}  ({time.time() - t0:.0f}s)", flush=True)
    return out, holder[0]

def scan(dev, reconnect=None, progress=True, wiring=None):
    return scan_dev(dev, reconnect, progress, wiring)[0]

def main():
    global FAST, RECONNECT_EVERY, RESET_EVERY, GAP, CHUNK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uri", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=1, help="scans to average (reduces noise, takes longer)")
    ap.add_argument("--amp", type=int, default=100, help="excitation amplitude, mV"); ap.add_argument("--freq", type=int, default=10000, help="Hz")
    ap.add_argument("--freqs", nargs="+", type=int, help="frequency sweep in ONE session: one scan file per frequency, named OUT_f<freq>.npy")
    ap.add_argument("--wiring", nargs=N_EL, type=int, metavar="B", help="24 board electrode numbers: the board electrode wired to pot position 0, 1, 2, ... (default 0..23)")
    ap.add_argument("--fast", action="store_true", help="change only the switches that differ between readings (about 50x fewer serial writes); run 'cn0565_probe.py verify --fast' first")
    ap.add_argument("--reconnect-every", type=int, default=RECONNECT_EVERY, dest="reconnect_every", help="reopen the connection (no reset) after this many reads on it (0 = never)")
    ap.add_argument("--reset-every", type=int, default=RESET_EVERY, dest="reset_every", help="hardware-reset the board and reconnect after this many reads, before it stops answering (default %(default)s; 0 = never)")
    ap.add_argument("--gap", type=float, default=GAP, help="seconds to pause before each read (default %(default)s; 0 = none)")
    ap.add_argument("--chunk", type=int, default=168, help="measurements per board reset: pauses and asks you to press RESET on the ADICUP3029 "
                    "(the board hangs after ~174; default %(default)s = 3 chunks per 504-reading scan). 0 = off, use --reset-every/--reconnect-every instead")
    a = ap.parse_args()
    FAST = a.fast; RECONNECT_EVERY = a.reconnect_every; RESET_EVERY = a.reset_every; GAP = a.gap; CHUNK = a.chunk
    if CHUNK:
        RESET_EVERY = 0; RECONNECT_EVERY = 0                 # the button press replaces both
        print(f"chunked: you will be asked to press RESET on the board every {CHUNK} measurements. Start from a freshly reset board.")
    dev = make_device(a.uri, a.amp, a.freq); print(f"excitation {a.amp} mV at {a.freq} Hz" + ("  [fast switching]" if FAST else ""))
    reconnect = lambda: make_device(a.uri, a.amp, a.freq)
    plan = [(a.freq, a.out)] if not a.freqs else [(f, (a.out[:-4] if a.out.endswith(".npy") else a.out) + f"_f{f}.npy") for f in a.freqs]
    for f, path in plan:
        if a.freqs:
            dev.excitation_frequency = f; time.sleep(0.5); print(f"--- {f} Hz ---")
            reconnect = lambda f=f: (lambda d: (setattr(d, "excitation_frequency", f), d)[1])(make_device(a.uri, a.amp, a.freq))
        scans = []
        for k in range(a.repeat):
            print(f"scan {k + 1}/{a.repeat}"); out, dev = scan_dev(dev, reconnect, wiring=a.wiring); scans.append(out)
        s = np.mean(scans, axis=0); np.save(path, s)
        bad = int(np.sum(~np.isfinite(s)))
        print(f"saved {path}: {len(s)} complex readings, {bad} not finite (open circuit or overload).")
        if bad < len(s):
            fin = np.where(np.isfinite(s), s.real, np.nan); print(f"Real parts of the finite readings range {np.nanmin(fin):.1f} to {np.nanmax(fin):.1f} ohm.")
        if a.repeat > 1:
            sd = np.std(scans, axis=0, ddof=1); print(f"repeatability across scans: median {np.nanmedian(np.abs(sd) / np.abs(s)) * 100:.3f}% of reading")

if __name__ == "__main__":
    main()
