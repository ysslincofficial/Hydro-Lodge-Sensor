import argparse, csv, math, os, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import Delaunay, cKDTree
from scipy.interpolate import griddata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================== settings ===============================
R, H = 7.6, 15.0                  # pot radius and soil height, cm (6 inch diameter)
RING_Z = [3.0, 7.5, 12.0]         # heights of the three electrode rings, cm
N_PER_RING = 8
N_EL = len(RING_Z) * N_PER_RING   # 24
DEPTH_STEP, MAX_DEPTH = 0.6, 4.8  # nail chain nodes every 0.6 cm up to 4.8 cm into the soil
NOISE = 0.001                     # relative noise on every simulated reading
SEED = 1
OUT = "eit_lab_out"

# Electrode models. depth = how far a nail reaches into the soil (cm, 0 = wall only).
# width/height = size of a flat plate on the wall (cm; 0 = none). All nodes of one electrode are
# forced to the same potential (a perfect conductor).
MODELS = {
    "point":      dict(depth=0.0, width=0.0, height=0.0),
    "face":       dict(depth=0.0, width=4.0, height=3.0),
    "nail_short": dict(depth=1.2, width=0.0, height=0.0),
    "nail_long":  dict(depth=3.6, width=0.0, height=0.0),
    # Complete electrode model: a real surface on the wall WITH a contact impedance zc (in cm of
    # equivalent soil: 0.2 means the contact layer resists like 0.2 cm of soil). Not a perfect conductor.
    "cem_small":  dict(depth=0.0, width=1.5, height=1.5, zc=0.2),
    "cem_plate":  dict(depth=0.0, width=4.0, height=3.0, zc=0.2),
}

ANGLE0 = 0.0            # angle of electrode 0 in each ring, radians, counterclockwise from +x seen from above
CLOCKWISE = False       # True if the electrode numbers run clockwise seen from above

def set_geometry(radius=None, height=None, ring_z=None, per_ring=None, angle0_deg=None, clockwise=None):
    """Describe the real pot and electrode rings. Call before building the meshes. Heights are cm above the bottom of the soil."""
    global R, H, RING_Z, N_PER_RING, N_EL, ANGLE0, CLOCKWISE
    if radius is not None: R = float(radius)
    if height is not None: H = float(height)
    if ring_z is not None: RING_Z = [float(z) for z in ring_z]
    if per_ring is not None: N_PER_RING = int(per_ring)
    if angle0_deg is not None: ANGLE0 = math.radians(float(angle0_deg))
    if clockwise is not None: CLOCKWISE = bool(clockwise)
    N_EL = len(RING_Z) * N_PER_RING
    if N_EL > 24: raise SystemExit(f"{len(RING_Z)} rings x {N_PER_RING} electrodes = {N_EL}; the CN0565 has 24 channels.")
    if min(RING_Z) < 0.5 or max(RING_Z) > H - 0.5: raise SystemExit(f"ring heights {RING_Z} must lie inside the soil height (0.5 to {H - 0.5:g} cm).")

def say(*a):
    print(*a, flush=True)

# =============================== mesh ===============================
def electrode_centers():
    sgn = -1.0 if CLOCKWISE else 1.0
    return [(ANGLE0 + sgn * 2 * np.pi * k / N_PER_RING, z) for z in RING_Z for k in range(N_PER_RING)]

def build_mesh(dz, radii_frac, counts, seed=0):
    """Cylinder of points (layers x rings) plus a radial chain of nodes under every electrode,
    then Delaunay tetrahedra. Electrode wall nodes sit exactly at the electrode angle and height."""
    rng = np.random.default_rng(seed)
    zs = np.round(np.arange(0, H + 1e-9, dz), 6)
    pts = []
    for z in zs:
        for rf, n in zip(radii_frac, counts):
            if n == 1:
                pts.append([0.0, 0.0, z]); continue
            a = 2 * np.pi * np.arange(n) / n
            pts += [[rf * R * np.cos(t), rf * R * np.sin(t), z] for t in a]
    pts = np.array(pts)
    inner = np.hypot(pts[:, 0], pts[:, 1]) < R * 0.999
    pts[inner, 0:2] += rng.normal(0, 0.04 * dz, (inner.sum(), 2))
    mid = inner & (pts[:, 2] > 1e-9) & (pts[:, 2] < H - 1e-9)
    pts[mid, 2] += rng.normal(0, 0.04 * dz, mid.sum())

    tree = cKDTree(pts)
    extra, chain, chain_depth = [], [], []
    n_base = len(pts)
    for th, z in electrode_centers():
        d0, wall = tree.query([R * np.cos(th), R * np.sin(th), z])
        if d0 > 0.2:                                   # no boundary node close to the requested electrode position: add one exactly there
            extra.append(np.array([R * np.cos(th), R * np.sin(th), z])); wall = n_base + len(extra) - 1
        nodes, depths = [int(wall)], [0.0]
        for d in np.arange(DEPTH_STEP, MAX_DEPTH + 1e-9, DEPTH_STEP):
            target = np.array([(R - d) * np.cos(th), (R - d) * np.sin(th), z])
            dist, idx = tree.query(target)
            if dist < 0.35 and idx not in nodes:
                nodes.append(int(idx))                      # reuse a nearby existing node
            else:
                extra.append(target); nodes.append(n_base + len(extra) - 1)
            depths.append(float(d))
        chain.append(nodes); chain_depth.append(depths)
    if extra:
        pts = np.vstack([pts, np.array(extra)])

    tets = Delaunay(pts).simplices
    p = pts[tets]
    vol = np.abs(np.linalg.det(p[:, 1:] - p[:, :1])) / 6.0
    keep = vol > 1e-6
    tets, vol = tets[keep], vol[keep]
    p = pts[tets]
    M = np.concatenate([np.ones((len(tets), 4, 1)), p], axis=2)
    B = np.linalg.inv(M)[:, 1:, :]
    wall_idx = np.where(np.hypot(pts[:, 0], pts[:, 1]) > R * 0.999)[0]
    return dict(pts=pts, tets=tets, vol=vol, B=B, cen=p.mean(axis=1), chain=chain,
                chain_depth=chain_depth, wall_idx=wall_idx, el_center=np.array(electrode_centers()))

def electrode_nodes(mesh, e, model):
    """Node set of electrode e for a given electrode model."""
    nodes = set(n for n, d in zip(mesh["chain"][e], mesh["chain_depth"][e]) if d <= model["depth"] + 1e-9)
    if model["width"] > 0 and model["height"] > 0:
        th, z0 = mesh["el_center"][e]
        bm = mesh["wall_idx"]; pts = mesh["pts"]
        ang = np.arctan2(pts[bm, 1], pts[bm, 0])
        arc = R * np.abs((ang - th + np.pi) % (2 * np.pi) - np.pi)
        sel = (arc <= model["width"] / 2 + 1e-9) & (np.abs(pts[bm, 2] - z0) <= model["height"] / 2 + 1e-9)
        nodes.update(bm[sel].tolist())
    return sorted(nodes)

def boundary_faces(mesh):
    if "bfaces" not in mesh:
        t = mesh["tets"]
        f = np.sort(t[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3), axis=1)
        u, cnt = np.unique(f, axis=0, return_counts=True)
        mesh["bfaces"] = u[cnt == 1]
    return mesh["bfaces"]

def make_cem_setup(mesh, model, zc_scale=None):
    """Complete electrode model: each electrode is a patch of wall triangles with contact impedance zc."""
    pts = mesh["pts"]; nn = len(pts); zc_scale = np.ones(N_EL) if zc_scale is None else np.asarray(zc_scale, float)
    bf = boundary_faces(mesh)
    bf = bf[np.all(np.hypot(pts[bf][:, :, 0], pts[bf][:, :, 1]) > R * 0.999, axis=1)]      # side-wall triangles only
    tri = pts[bf]; cen = tri.mean(axis=1)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    ang = np.arctan2(cen[:, 1], cen[:, 0])
    mr, mc, mv, br, bc, bv = [], [], [], [], [], []; Ae = np.zeros(N_EL); nfaces = []
    for e in range(N_EL):
        th, z0 = mesh["el_center"][e]
        arc = R * np.abs((ang - th + np.pi) % (2 * np.pi) - np.pi)
        sel = (arc <= model["width"] / 2 + 1e-9) & (np.abs(cen[:, 2] - z0) <= model["height"] / 2 + 1e-9)
        if not sel.any():
            sel[np.argmin(arc + np.abs(cen[:, 2] - z0))] = True
        ze = model["zc"] * zc_scale[e]; nfaces.append(int(sel.sum()))
        for fi in np.where(sel)[0]:
            nd, A = bf[fi], area[fi]
            for i in range(3):
                for j in range(3):
                    mr.append(nd[i]); mc.append(nd[j]); mv.append(A / 12 * (1 + (i == j)) / ze)
                br.append(nd[i]); bc.append(e); bv.append(-A / 3 / ze)
            Ae[e] += A
    Ms = sp.coo_matrix((mv, (mr, mc)), shape=(nn, nn)).tocsr()
    Bc = sp.coo_matrix((bv, (br, bc)), shape=(nn, N_EL)).tocsr()
    Dc = sp.diags(Ae / (model["zc"] * zc_scale))
    ground = int(np.argmin(np.linalg.norm(pts - np.array([0, 0, 0]), axis=1)))
    return dict(mesh=mesh, cem=(Ms, Bc, Dc), ground=ground, n_nodes=nfaces, model=model, areas=Ae)

def make_setup(mesh, model, zc_scale=None):
    """Merge each electrode's nodes into one potential (perfect conductor electrode)."""
    if "zc" in model:
        return make_cem_setup(mesh, model, zc_scale)
    n = len(mesh["pts"])
    sets = [electrode_nodes(mesh, e, model) for e in range(N_EL)]
    seen = set()
    for s in sets:
        assert not (seen & set(s)), "electrodes overlap: shrink the plate or nail size"
        seen |= set(s)
    master = np.arange(n)
    for s in sets:
        master[s] = s[0]
    uniq, inv = np.unique(master, return_inverse=True)
    P = sp.coo_matrix((np.ones(n), (np.arange(n), inv)), shape=(n, len(uniq))).tocsr()
    ground = int(np.argmin(np.linalg.norm(mesh["pts"] - np.array([0, 0, 0]), axis=1)))
    return dict(mesh=mesh, P=P, el_ref=np.array([s[0] for s in sets]), el_dof=np.array([inv[s[0]] for s in sets]),
                ground_dof=int(inv[ground]), n_nodes=[len(s) for s in sets], model=model)

# =============================== forward model + Jacobian ===============================
def solve_all(setup, sigma, drives=None):
    """Unit current between electrode i and i+1 (index order), for all 24 pairs.
    drives = optional list of (electrode_a, electrode_b) pairs to use instead of the 24 adjacent pairs.
    Returns an array whose first len(pts) rows are node potentials and last N_EL rows are electrode voltages."""
    drives = [(p, (p + 1) % N_EL) for p in range(N_EL)] if drives is None else list(drives); nd = len(drives)
    mesh = setup["mesh"]; tets, vol, B = mesh["tets"], mesh["vol"], mesh["B"]
    nn = len(mesh["pts"])
    Ke = (vol * sigma)[:, None, None] * (B.transpose(0, 2, 1) @ B)
    I = np.repeat(tets[:, :, None], 4, axis=2).ravel()
    J = np.repeat(tets[:, None, :], 4, axis=1).ravel()
    K = sp.coo_matrix((Ke.ravel(), (I, J)), shape=(nn, nn)).tocsr()
    if "cem" in setup:
        Ms, Bc, Dc = setup["cem"]
        Ka = sp.bmat([[K + Ms, Bc], [Bc.T, Dc]], format="csr"); m = nn + N_EL
        free = np.array([i for i in range(m) if i != setup["ground"]])
        rhs = np.zeros((m, nd))
        for k, (ea, eb) in enumerate(drives):
            rhs[nn + ea, k] += 1.0; rhs[nn + eb, k] -= 1.0
        sol = np.zeros((m, nd)); sol[free] = spla.splu(Ka[free][:, free].tocsc()).solve(rhs[free])
        return sol
    P = setup["P"]
    Kr = (P.T @ K @ P).tocsr(); m = Kr.shape[0]
    free = np.array([i for i in range(m) if i != setup["ground_dof"]])
    lu = spla.splu(Kr[free][:, free].tocsc())
    rhs = np.zeros((m, nd))
    for k, (ea, eb) in enumerate(drives):
        rhs[setup["el_dof"][ea], k] += 1.0
        rhs[setup["el_dof"][eb], k] -= 1.0
    Ur = np.zeros((m, nd)); Ur[free] = lu.solve(rhs[free])
    U = P @ Ur
    return np.vstack([U, U[setup["el_ref"], :]])

def protocol():
    """Adjacent drive in index order; measure the 21 adjacent pairs not touching the drive pair."""
    return np.array([(p, m) for p in range(N_EL) for m in range(N_EL)
                     if m not in ((p - 1) % N_EL, p, (p + 1) % N_EL)])

def readings(setup, U, pairs):
    V = U[len(setup["mesh"]["pts"]):, :]
    return np.array([V[m, p] - V[(m + 1) % N_EL, p] for p, m in pairs])

def jacobian(setup, U, pairs):
    mesh = setup["mesh"]
    G = np.einsum("eij,ejp->pei", mesh["B"], U[mesh["tets"], :])
    return -np.array([mesh["vol"] * np.sum(G[p] * G[m], axis=1) for p, m in pairs])

# =============================== phantoms ===============================
def cyl_mask(cen, xy, rad, z0, z1):
    m = (np.hypot(cen[:, 0] - xy[0], cen[:, 1] - xy[1]) < rad) & (cen[:, 2] > z0) & (cen[:, 2] < z1)
    if not m.any():                                    # object smaller than a cell: use the nearest cell
        d = np.hypot(cen[:, 0] - xy[0], cen[:, 1] - xy[1]) + np.abs(cen[:, 2] - 0.5 * (z0 + z1)) * 0.3
        m[np.argmin(d)] = True
    return m

def phantom(mesh, kind, xy, rad, z0, z1):
    sig = np.ones(len(mesh["cen"]))
    m = cyl_mask(mesh["cen"], xy, rad, z0, z1)
    sig[m] = {"rod": 0.05, "nail": 100.0, "sphere": 0.05}[kind]
    return sig, m

def object_mask(cen, shape, xy, rad, zc, length):
    """shape 'sphere' (radius rad) or 'cylinder' (vertical, radius rad, total length 'length'), centered at (xy, zc)."""
    if shape == "sphere":
        d = np.linalg.norm(cen - np.array([xy[0], xy[1], zc]), axis=1)
        m = d < rad
        if not m.any(): m[np.argmin(d)] = True
        return m
    return cyl_mask(cen, xy, rad, zc - length / 2, zc + length / 2)

def phantom_ratio(mesh, shape, xy, rad, zc, length, ratio):
    """Soil = 1, the object = 'ratio' times the soil's conductivity (ratio 0.1 = a tenth, 10 = ten times)."""
    sig = np.ones(len(mesh["cen"])); m = object_mask(mesh["cen"], shape, xy, rad, zc, length); sig[m] = ratio
    return sig, m

def score3d(ds, cen, center, truth_vec, sign):
    """Position error (cm) of the half-maximum region (cells above half the peak), correlation with the truth, and the peak change.
    Using only the half-maximum region keeps faint background artifacts from dragging the estimate toward the center."""
    pos = np.clip(sign * ds, 0, None)
    if pos.max() <= 0:
        return dict(horiz=float("nan"), vert=float("nan"), corr=0.0, peak=0.0)
    keep = pos >= 0.5 * pos.max(); w_ = pos * keep
    est = (w_[:, None] * cen).sum(0) / w_.sum()
    corr = float(np.corrcoef(ds, truth_vec)[0, 1]) if truth_vec.std() > 0 and ds.std() > 0 else 0.0
    return dict(horiz=float(np.hypot(est[0] - center[0], est[1] - center[1])), vert=float(abs(est[2] - center[2])),
                corr=corr, peak=float(np.max(sign * ds)))

def write_vtk(path, mesh, cell_data, title="EIT reconstruction"):
    """Legacy ASCII VTK unstructured grid (tetrahedra) with one value per cell. Opens in ParaView."""
    pts, tets = mesh["pts"], mesh["tets"]
    with open(path, "w") as f:
        f.write(f"# vtk DataFile Version 3.0\n{title}\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {len(pts)} float\n")
        for q in pts: f.write(f"{q[0]:.6g} {q[1]:.6g} {q[2]:.6g}\n")
        f.write(f"CELLS {len(tets)} {5 * len(tets)}\n")
        for t in tets: f.write(f"4 {t[0]} {t[1]} {t[2]} {t[3]}\n")
        f.write(f"CELL_TYPES {len(tets)}\n" + "10\n" * len(tets))
        f.write(f"CELL_DATA {len(tets)}\n")
        for name, vals in cell_data.items():
            f.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n")
            for v in vals: f.write(f"{float(v):.6g}\n")

def write_electrodes_vtk(path, mesh):
    """The 24 electrode positions as points (legacy ASCII VTK polydata) with the electrode number as a value."""
    pos = np.array([mesh["pts"][mesh["chain"][e][0]] for e in range(N_EL)])
    with open(path, "w") as f:
        f.write("# vtk DataFile Version 3.0\nelectrodes\nASCII\nDATASET POLYDATA\n")
        f.write(f"POINTS {N_EL} float\n")
        for q in pos: f.write(f"{q[0]:.6g} {q[1]:.6g} {q[2]:.6g}\n")
        f.write(f"VERTICES {N_EL} {2 * N_EL}\n")
        for e in range(N_EL): f.write(f"1 {e}\n")
        f.write(f"POINT_DATA {N_EL}\nSCALARS electrode_id int 1\nLOOKUP_TABLE default\n")
        for e in range(N_EL): f.write(f"{e}\n")

def gcv_alpha_eig(w, Q, dv, alphas, tr):
    """GCV strength from a precomputed eigen-decomposition (fast enough for large sweeps)."""
    w = np.clip(w, 0, None); q = Q.T @ dv; n = len(dv); best, bg = alphas[0], np.inf
    for al in alphas:
        lam = al * tr; f = lam / (w + lam); r2 = np.sum(f ** 2 * q ** 2); g = n * r2 / np.sum(f) ** 2
        if g < bg: bg, best = g, al
    return best

# =============================== regularization ===============================
def make_prior(Jc, cen, name, p=0.5, ell=2.0):
    """Returns ('diag', c) or ('gauss', (cen, ell)): the prior covariance used in the solve.
    The Gaussian covariance is never stored as a full cells x cells matrix (that is ~5 GB on a refined mesh); it is applied in blocks."""
    if name == "tikhonov":
        return "diag", np.ones(Jc.shape[1])
    if name == "kotre":
        return "diag", 1.0 / np.sum(Jc ** 2, axis=0) ** p
    if name == "gaussian":
        return "gauss", (np.asarray(cen, float), float(ell))
    raise ValueError(name)

def apply_prior(prior, X):
    """C @ X for the prior covariance C (X has one row per cell)."""
    kind, C = prior
    if kind == "diag":
        return C[:, None] * X if X.ndim == 2 else C * X
    from scipy.spatial.distance import cdist
    cen, ell = C; out = np.empty_like(X, dtype=float); step = max(1, 4_000_000 // len(cen))
    for i in range(0, len(cen), step):
        out[i:i + step] = np.exp(-cdist(cen[i:i + step], cen, "sqeuclidean") / (2 * ell ** 2)) @ X
    return out

def system_matrix(Jc, prior):
    kind, C = prior
    return (Jc * C) @ Jc.T if kind == "diag" else Jc @ apply_prior(prior, Jc.T)

def solve_prior(Jc, prior, dv, alpha, A=None):
    A = system_matrix(Jc, prior) if A is None else A
    lam = alpha * np.trace(A) / len(dv)
    y = np.linalg.solve(A + lam * np.eye(len(dv)), dv)
    return apply_prior(prior, Jc.T @ y)

def alpha_picks(A, dv, alphas):
    """Objective strength choices: GCV minimum and L-curve corner (max curvature)."""
    w, Q = np.linalg.eigh(A); w = np.clip(w, 0, None)
    q = Q.T @ dv; n = len(dv); tr = np.trace(A) / n
    gcv, res, sol = [], [], []
    for a in alphas:
        lam = a * tr
        f = lam / (w + lam)
        r2 = np.sum(f ** 2 * q ** 2)
        gcv.append(n * r2 / np.sum(f) ** 2)
        res.append(np.sqrt(r2)); sol.append(np.sqrt(np.sum(w * q ** 2 / (w + lam) ** 2)))
    x, y = np.log(np.array(res) + 1e-300), np.log(np.array(sol) + 1e-300)
    t = np.log(alphas)
    dx, dy = np.gradient(x, t), np.gradient(y, t)
    ddx, ddy = np.gradient(dx, t), np.gradient(dy, t)
    curv = np.abs(dx * ddy - dy * ddx) / (dx ** 2 + dy ** 2 + 1e-30) ** 1.5
    k = int(np.argmax(curv[1:-1])) + 1
    return alphas[int(np.argmin(gcv))], alphas[k], gcv, res, sol

# =============================== experiment helpers ===============================
class Lab:
    """Holds the coarse (reconstruction) and fine (data) meshes so they are built once."""
    def __init__(self, refine=1):
        """refine: reconstruction-mesh refinement level. 1 = original coarse mesh (1.5 cm layers, 4 radial rings, ~4.4k cells);
        2 halves the cell size (~27k cells), 3 divides it by three (~88k cells). The solve runs in measurement space (504 x 504),
        so finer meshes cost mainly the forward solve / Jacobian, not the inversion. Smaller cells do not add information the
        24 electrodes cannot see: they give a smoother, less blocky image, not a sharper one."""
        t = time.time(); f = int(refine)
        if f < 1: raise ValueError("refine must be >= 1")
        n = 4 * f                                            # radial rings; 6 points per ring step keeps cells roughly equal-sided
        self.coarse = build_mesh(1.5 / f, [k / n for k in range(n, -1, -1)], [max(6 * k, 1) for k in range(n, -1, -1)], seed=SEED)
        self.fine = build_mesh(0.75, [1, .875, .75, .625, .5, .375, .25, .125, 0],
                               [24, 21, 18, 15, 12, 9, 6, 3, 1], seed=SEED + 1)
        self.pairs = protocol(); self._setups = {}; self._jac = {}; self._base = {}
        say(f"meshes: coarse {len(self.coarse['pts'])} nodes / {len(self.coarse['tets'])} cells, "
            f"fine {len(self.fine['pts'])} nodes / {len(self.fine['tets'])} cells  ({time.time()-t:.1f}s)")
    def setup(self, which, model):
        key = (which, model)
        if key not in self._setups:
            self._setups[key] = make_setup(self.coarse if which == "coarse" else self.fine, MODELS[model])
        return self._setups[key]
    def J(self, model):
        if model not in self._jac:
            s = self.setup("coarse", model)
            U = solve_all(s, np.ones(len(self.coarse["tets"])))
            self._jac[model] = jacobian(s, U, self.pairs)
        return self._jac[model]
    def baseline(self, model):
        if model not in self._base:
            s = self.setup("fine", model)
            self._base[model] = readings(s, solve_all(s, np.ones(len(self.fine["tets"]))), self.pairs)
        return self._base[model]
    def clean(self, model, sigma):
        """Noise-free baseline and sample readings on the fine mesh."""
        st = self.setup("fine", model)
        return self.baseline(model), readings(st, solve_all(st, sigma), self.pairs)
    @staticmethod
    def noisy(v0, v1, seed=SEED, noise=None):
        """Add relative noise. Returns dv, signal norm, noise norm."""
        noise = NOISE if noise is None else noise
        rng = np.random.default_rng(seed)
        n0 = noise * np.abs(v0) * rng.standard_normal(len(v0)); n1 = noise * np.abs(v1) * rng.standard_normal(len(v1))
        return (v1 + n1) - (v0 + n0), np.linalg.norm(v1 - v0), noise * np.sqrt(2) * np.linalg.norm(v0)
    def data(self, model, sigma, seed=SEED, noise=None):
        v0, v1 = self.clean(model, sigma); dv, sn, nn = self.noisy(v0, v1, seed, noise)
        return dv, v0, sn, nn

def truth_on_coarse(lab, xy, rad, z0, z1, sign):
    cc = lab.coarse["cen"]
    m = (np.hypot(cc[:, 0] - xy[0], cc[:, 1] - xy[1]) < max(rad * 1.3, 1.2)) & (cc[:, 2] > z0) & (cc[:, 2] < z1)
    return sign * m.astype(float)

def score(ds, cen, xy, truth_vec, sign):
    pos = np.clip(sign * ds, 0, None)
    if pos.sum() <= 0:
        return np.nan, 0.0
    est = (pos[:, None] * cen[:, :2]).sum(0) / pos.sum()
    corr = np.corrcoef(ds, truth_vec)[0, 1] if truth_vec.std() > 0 and ds.std() > 0 else 0.0
    return float(np.hypot(est[0] - xy[0], est[1] - xy[1])), float(corr)

def slices(ax_row, cen, vals, zs, title="", lim=None, mark=None):
    gx, gy = np.meshgrid(np.linspace(-R, R, 110), np.linspace(-R, R, 110)); inside = np.hypot(gx, gy) <= R
    lim = np.percentile(np.abs(vals), 99) if lim is None else lim
    for ax, z0 in zip(ax_row, zs):
        sel = np.abs(cen[:, 2] - z0) < 1.6
        g = griddata(cen[sel, :2], vals[sel], (gx, gy), method="linear"); g = np.where(inside, g, np.nan)
        ax.imshow(g, extent=[-R, R, -R, R], origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
        a = np.array([th for th, zz in electrode_centers() if abs(zz - z0) < 1.6]) if any(abs(zz - z0) < 1.6 for _, zz in electrode_centers()) else np.array([])
        if len(a): ax.plot(R * np.cos(a), R * np.sin(a), "o", color="#333", ms=3)
        if mark is not None:
            ax.add_patch(plt.Circle(mark[0], mark[1], fill=False, ls="--", color="k", lw=1))
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
        ax.set_title(f"{title} z={z0:g}", fontsize=8)

def outpath(name):
    os.makedirs(OUT, exist_ok=True); return os.path.join(OUT, name)

# =============================== commands ===============================
def cmd_sens(a):
    """Sensitivity vs location and the penalty weights each regularizer assigns."""
    lab = Lab(); cc = lab.coarse["cen"]; rr = np.hypot(cc[:, 0], cc[:, 1]); vol = lab.coarse["vol"]
    edges = np.array([0, 1, 2, 3, 4, 5, 6, 6.8, 7.7]); centers = 0.5 * (edges[:-1] + edges[1:])
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4)); prof = {}; pen = {}
    def band(v):
        return np.array([np.median(v[(rr >= lo) & (rr < hi)]) if ((rr >= lo) & (rr < hi)).any() else np.nan
                         for lo, hi in zip(edges[:-1], edges[1:])])
    for model in a.models:
        J = lab.J(model)
        prof[model] = band(np.sum((J / vol) ** 2, axis=0))      # sensitivity per unit volume: independent of cell size
        pen[model] = band(np.sum(J ** 2, axis=0))               # per-cell value: what the Kotre penalty actually uses
        axs[0].semilogy(centers, prof[model] / np.nanmedian(prof[model][2:4]), "o-", label=model)
    axs[0].set_xlabel("distance from center (cm)"); axs[0].set_ylabel("sensitivity per unit volume (relative to 2-4 cm)")
    axs[0].set_title("Sensitivity vs. location, by electrode model"); axs[0].legend(); axs[0].grid(alpha=.3)
    m0 = a.models[0]; s0 = pen[m0] / np.nanmedian(pen[m0][2:4])
    for p in (0.0, 0.5, 1.0):
        axs[1].semilogy(centers, s0 ** p, "o-", label=f"Kotre p={p:g}")
    axs[1].set_xlabel("distance from center (cm)"); axs[1].set_ylabel("penalty weight (relative)")
    axs[1].set_title(f"Penalty each prior assigns ({m0} electrodes)"); axs[1].legend(); axs[1].grid(alpha=.3)
    sv = np.sum((lab.J(m0) / vol) ** 2, axis=0); zb = np.linspace(0, H, 11); rb = np.linspace(0, R, 9)
    heat = np.full((len(zb) - 1, len(rb) - 1), np.nan)
    for i in range(len(zb) - 1):
        for j in range(len(rb) - 1):
            m = (cc[:, 2] >= zb[i]) & (cc[:, 2] < zb[i + 1]) & (rr >= rb[j]) & (rr < rb[j + 1])
            if m.any(): heat[i, j] = np.median(sv[m])
    im = axs[2].imshow(np.log10(heat), origin="lower", extent=[0, R, 0, H], aspect="auto", cmap="viridis")
    for z in RING_Z: axs[2].axhline(z, color="w", ls=":", lw=.8)
    axs[2].set_xlabel("distance from center (cm)"); axs[2].set_ylabel("height (cm)")
    axs[2].set_title(f"log10 sensitivity per volume ({m0}); dotted = rings"); fig.colorbar(im, ax=axs[2])
    fig.tight_layout(); fig.savefig(outpath("sensitivity_map.png"), dpi=140)
    with open(outpath("sensitivity_vs_radius.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["radius_cm"] + [f"sens_per_volume_{m}" for m in a.models] + ["penalty_p0.5_" + m0, "penalty_p1_" + m0])
        for i, c in enumerate(centers):
            w.writerow([f"{c:.2f}"] + [f"{prof[m][i]:.4g}" for m in a.models] + [f"{s0[i]**0.5:.3g}", f"{s0[i]:.3g}"])
    say("\nsensitivity per unit volume, relative to the 2-4 cm band")
    say("radius  | " + " | ".join(f"{m:>10s}" for m in a.models))
    for i, c in enumerate(centers):
        say(f"{c:5.2f}   | " + " | ".join(f"{prof[m][i]/np.nanmedian(prof[m][2:4]):10.2f}" for m in a.models))
    say(f"\nsaved {OUT}/sensitivity_map.png and sensitivity_vs_radius.csv")

def cmd_grid(a):
    """Small object at many spots: what do we recover?"""
    lab = Lab(); model = a.electrode
    radii = [0.0, 3.0, 5.5, 6.8] if a.quick else [0.0, 1.9, 3.8, 5.7, 6.8]
    angles = [0.0] if a.quick else [0.0, 22.5]
    zs = [7.5] if a.quick else RING_Z
    Jc = lab.J(model); cc = lab.coarse["cen"]; prior = make_prior(Jc, cc, a.prior, a.p, a.ell); A = system_matrix(Jc, prior)
    rows = []
    for z in zs:
        for r in radii:
            for ang in angles:
                if r == 0 and ang != 0: continue
                xy = (r * np.cos(np.radians(ang)), r * np.sin(np.radians(ang)))
                sig, m = phantom(lab.fine, "sphere", xy, 1.2, z - 1.2, z + 1.2)
                dv, v0, sn, nn = lab.data(model, sig)
                ds = solve_prior(Jc, prior, dv, a.alpha, A)
                tv = truth_on_coarse(lab, xy, 1.2, z - 1.2, z + 1.2, -1)
                err, corr = score(ds, cc, xy, tv, -1)
                rows.append((z, r, ang, sn / nn, err, corr, float(-ds.min())))
                say(f"z={z:4.1f} r={r:3.1f} ang={ang:4.1f}  SNR={sn/nn:7.1f}  pos err={err:4.2f} cm  corr={corr:5.2f}  peak={-ds.min():.3f}")
    with open(outpath("location_grid.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["z_cm", "radius_cm", "angle_deg", "snr", "position_error_cm", "correlation", "peak"]); w.writerows(rows)
    arr = np.array(rows); fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, name in ((axs[0], 4, "position error (cm)"), (axs[1], 5, "correlation with truth")):
        for z in zs:
            sel = (arr[:, 0] == z) & (arr[:, 2] == 0)
            ax.plot(arr[sel, 1], arr[sel, col], "o-", label=f"z={z:g}")
        ax.set_xlabel("object distance from center (cm)"); ax.set_ylabel(name); ax.grid(alpha=.3); ax.legend()
    fig.suptitle(f"Test grid, {model} electrodes, {a.prior} prior, strength {a.alpha:g} (simulation)", fontsize=9)
    fig.tight_layout(); fig.savefig(outpath("location_grid.png"), dpi=140)
    say(f"\nsaved {OUT}/location_grid.csv and location_grid.png")

def cmd_nail(a):
    """Can we see a metal nail standing in the soil?"""
    lab = Lab(); model = a.electrode; Jc = lab.J(model); cc = lab.coarse["cen"]
    prior = make_prior(Jc, cc, a.prior, a.p, a.ell); A = system_matrix(Jc, prior)
    xy = (a.nail_x, a.nail_y); say(f"\nnail at {xy}, z {a.nail_z0}-{a.nail_z1} cm, conductivity 100x soil (stand-in for steel)")
    say("effective radius | cells in fine mesh | SNR | detected (SNR>3)? | position err | corr")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6)); best = None
    for rad in (0.3, 0.6, 0.9, 1.2):
        sig, m = phantom(lab.fine, "nail", xy, rad, a.nail_z0, a.nail_z1)
        dv, v0, sn, nn = lab.data(model, sig)
        ds = solve_prior(Jc, prior, dv, a.alpha, A)
        tv = truth_on_coarse(lab, xy, rad, a.nail_z0, a.nail_z1, +1); err, corr = score(ds, cc, xy, tv, +1)
        say(f"     {rad:4.1f} cm     |       {int(m.sum()):4d}         | {sn/nn:6.1f} | {'yes' if sn/nn > 3 else 'NO ':>3s}               |  {err:5.2f} cm   | {corr:5.2f}")
        if abs(rad - 0.9) < 1e-6: best = ds
    say("\nNOTE: a real 3 mm nail is far smaller than the mesh cells. The radii above are EFFECTIVE sizes.")
    say("A nail is a good detection/localization test, not a measurement of its true diameter.")
    say("Correlation is low because a 100x conductivity jump breaks the linear (one-step) model; read SNR and position, not amplitude.")
    if best is not None:
        slices(axs, cc, best, RING_Z, "recon", mark=(xy, 0.9))
    fig.suptitle(f"Reconstruction of a conductive nail (effective radius 0.9 cm), {model} electrodes, {a.prior} prior (simulation)", fontsize=8)
    fig.tight_layout(); fig.savefig(outpath("nail_test.png"), dpi=140); say(f"saved {OUT}/nail_test.png")

def cmd_compare(a):
    """Electrode model comparison, including 'true electrodes differ from the model we assume'."""
    lab = Lab(); names = list(MODELS); xy = (2.5, 0.0); cc = lab.coarse["cen"]; rr = np.hypot(cc[:, 0], cc[:, 1])
    say("\nsensitivity ratio (center band 0-2 cm / edge band 6-7.7 cm; per unit volume) and nodes per electrode (coarse mesh)")
    for m in names:
        sv = np.sum((lab.J(m) / lab.coarse["vol"]) ** 2, axis=0)
        say(f"  {m:11s} center/edge = {np.median(sv[rr < 2]) / np.median(sv[rr > 6]):.4f}   nodes/electrode ~ {int(np.mean(lab.setup('coarse', m)['n_nodes']))}")
    say(f"\nposition error (cm), insulating rod at (2.5, 0), mean over {a.seeds} noise draws")
    say("rows = TRUE electrodes (data), columns = ASSUMED electrodes (reconstruction)")
    say(" " * 12 + "".join(f"{n:>12s}" for n in names))
    sig, _ = phantom(lab.fine, "rod", xy, 1.2, 1.5, 13.5); tv = truth_on_coarse(lab, xy, 1.2, 1.5, 13.5, -1)
    priors = {r: make_prior(lab.J(r), cc, a.prior, a.p, a.ell) for r in names}
    As = {r: system_matrix(lab.J(r), priors[r]) for r in names}
    table = {}
    for t in names:
        v0, v1 = lab.clean(t, sig); row = []
        for r in names:
            es, cs = [], []
            for sd in range(a.seeds):
                dv, _, _ = lab.noisy(v0, v1, seed=SEED + sd)
                ds = solve_prior(lab.J(r), priors[r], dv, a.alpha, As[r]); e, c = score(ds, cc, xy, tv, -1); es.append(e); cs.append(c)
            table[(t, r)] = (np.nanmean(es), np.mean(cs)); row.append(np.nanmean(es))
        say(f"{t:12s}" + "".join(f"{e:12.2f}" for e in row))
    say("\ncorrelation with truth (same layout)")
    for t in names:
        say(f"{t:12s}" + "".join(f"{table[(t, r)][1]:12.2f}" for r in names))
    with open(outpath("electrode_mismatch.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["true_electrode", "assumed_electrode", "position_error_cm", "correlation"])
        for (t, r), (e, c) in table.items(): w.writerow([t, r, f"{e:.3f}", f"{c:.3f}"])
    say(f"\nsaved {OUT}/electrode_mismatch.csv. Diagonal = model matches the hardware; off-diagonal = it does not.")
    say("Differences smaller than about 0.3 cm are within the noise of this test.")

def cmd_sweep(a):
    """Regularization sweep with GCV and L-curve choices, averaged over noise draws."""
    lab = Lab(); model = a.electrode; Jc = lab.J(model); cc = lab.coarse["cen"]; xy = (2.5, 0.0)
    sig, _ = phantom(lab.fine, "rod", xy, 1.2, 1.5, 13.5); tv = truth_on_coarse(lab, xy, 1.2, 1.5, 13.5, -1)
    v0, v1 = lab.clean(model, sig); dvs = [Lab.noisy(v0, v1, seed=SEED + k)[0] for k in range(a.seeds)]
    _, sn, nn = Lab.noisy(v0, v1); say(f"rod phantom, simulated SNR = {sn/nn:.1f}, averaged over {a.seeds} noise draws")
    alphas = np.logspace(-5, 0, 26)
    priors = [("tikhonov", dict()), ("kotre p=0.5", dict(p=0.5)), ("kotre p=1", dict(p=1.0)), ("gaussian ell=2", dict(ell=2.0))]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4)); rows = []; picks = {}
    for label, kw in priors:
        name = label.split()[0]
        prior = make_prior(Jc, cc, name, kw.get("p", 0.5), kw.get("ell", 2.0)); A = system_matrix(Jc, prior)
        E = np.zeros((len(alphas), len(dvs))); C = np.zeros_like(E); g_list, l_list = [], []
        for k, dv in enumerate(dvs):
            for i, al in enumerate(alphas):
                ds = solve_prior(Jc, prior, dv, al, A); E[i, k], C[i, k] = score(ds, cc, xy, tv, -1)
            g, l, gcv, res, sol = alpha_picks(A, dv, alphas); g_list.append(g); l_list.append(l)
        e_m, c_m = np.nanmean(E, axis=1), C.mean(axis=1)
        g_al, l_al = float(np.median(g_list)), float(np.median(l_list)); picks[label] = (g_al, prior, A)
        axs[0].semilogx(alphas, c_m, label=label); axs[1].semilogx(alphas, e_m, label=label); axs[2].loglog(res, sol, label=label)
        for al, e, c in zip(alphas, e_m, c_m): rows.append((label, al, e, c))
        gi = int(np.argmin(np.abs(np.log(alphas / g_al)))); li = int(np.argmin(np.abs(np.log(alphas / l_al)))); bi = int(np.argmax(c_m))
        say(f"{label:16s} GCV {g_al:8.2e} (corr {c_m[gi]:.2f}, err {e_m[gi]:.2f} cm) | L-curve {l_al:8.2e} (corr {c_m[li]:.2f}, err {e_m[li]:.2f} cm) | best corr {c_m[bi]:.2f} at {alphas[bi]:.1e}")
    axs[0].set_title("correlation with truth vs. strength"); axs[1].set_title("position error (cm) vs. strength")
    axs[2].set_title("L-curve, one noise draw"); axs[2].set_xlabel("residual norm"); axs[2].set_ylabel("solution norm")
    for ax in axs[:2]: ax.set_xlabel("regularization strength (relative)"); ax.grid(alpha=.3)
    axs[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(outpath("sweep_curves.png"), dpi=140)
    fig2, ax2 = plt.subplots(len(priors), 3, figsize=(8.5, 2.7 * len(priors)))
    for i, (label, kw) in enumerate(priors):
        g_al, prior, A = picks[label]
        slices(ax2[i], cc, solve_prior(Jc, prior, dvs[0], g_al, A), RING_Z, label + " GCV", mark=(xy, 1.2))
    fig2.tight_layout(); fig2.savefig(outpath("sweep_slices.png"), dpi=130)
    with open(outpath("sweep.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["prior", "strength", "position_error_cm", "correlation"]); w.writerows(rows)
    say(f"\nsaved sweep_curves.png, sweep_slices.png, sweep.csv in {OUT}/")
    say("GCV and L-curve need no truth, so they work on real data. 'best corr' needs a known phantom (use it to calibrate on the rod).")

def cmd_contact(a):
    """Complete electrode model: how much does contact impedance matter? (the four-wire argument, simulated)"""
    lab = Lab(); name = a.electrode if a.electrode.startswith("cem") else "cem_plate"; base = MODELS[name]
    fine = lab.fine; nn = len(fine["pts"]); ones = np.ones(len(fine["tets"])); cc = lab.coarse["cen"]
    say(f"\nelectrode model {name}: {base}")
    say("\nA) Raise every electrode's contact impedance 4x with the soil unchanged. Reading changes:")
    out = {}
    for k in (1.0, 4.0):
        st = make_setup(fine, dict(base, zc=base["zc"] * k)); V = solve_all(st, ones)[nn:, :]; p = 8
        out[k] = (V[p, p] - V[(p + 1) % N_EL, p], V[(p + 3) % N_EL, p] - V[(p + 4) % N_EL, p])
    say(f"   two-electrode reading (same electrodes push and measure): {100 * (out[4.0][0] / out[1.0][0] - 1):+6.1f}%")
    say(f"   four-wire-style reading (neighbors that carry no current): {100 * (out[4.0][1] / out[1.0][1] - 1):+6.1f}%")
    say("\nB) ONE electrode's contact changes between baseline and sample; the soil does NOT change.")
    say("   How big is the fake 'soil change' compared with a real insulating rod (radius 1.2 cm)?")
    Jc = lab.J(name); prior = make_prior(Jc, cc, a.prior, a.p, a.ell); A = system_matrix(Jc, prior)
    st0 = make_setup(fine, base); v0 = readings(st0, solve_all(st0, ones), lab.pairs)
    rod, _ = phantom(fine, "rod", (2.5, 0.0), 1.2, 1.5, 13.5)
    ds_rod = solve_prior(Jc, prior, readings(st0, solve_all(st0, rod), lab.pairs) - v0, a.alpha, A); ref = np.abs(ds_rod).max()
    k_el = 11; th, z0 = lab.coarse["el_center"][k_el]; epos = np.array([R * np.cos(th), R * np.sin(th), z0])
    say("   contact change at electrode 11 | readings that moved >0.1% | fake signal / rod signal | artifact peak distance from that electrode")
    for f in (1.5, 3.0, 10.0, 0.3):
        sc = np.ones(N_EL); sc[k_el] = f
        st1 = make_setup(fine, base, zc_scale=sc); v1 = readings(st1, solve_all(st1, ones), lab.pairs)
        moved = int(np.sum(np.abs(v1 - v0) > 1e-3 * np.abs(v0)))
        ds = solve_prior(Jc, prior, v1 - v0, a.alpha, A); pk = int(np.argmax(np.abs(ds)))
        say(f"        x{f:<5g}                    |        {moved:4d} of {len(v0)}        |        {np.abs(ds).max() / ref:5.2f}         |   {np.linalg.norm(cc[pk] - epos):4.1f} cm")
    say("\nReading: contact that stays the same between scans cancels in the difference image. Contact that changes at ONE electrode")
    say("creates a fake change. 'fake signal / rod signal' near 1 means it looks like a real object. Boyle et al. (EIT 2010) report such")
    say("artifacts near the changed electrode; here the peak distance is printed so you can check (electrode spacing in a ring is about 6 cm).")

def cmd_reference(a):
    """Predicted four-wire transfer impedance in a uniform medium, on BOTH meshes (a mesh test), in ohms.
    Compare with the CN0565 in a saline tank, or with an Ansys/COMSOL/EIDORS model of the same pot."""
    lab = Lab(); fp, fm, sp_, sm = a.electrodes
    say(f"\nuniform medium, conductivity {a.sigma:g} S/m, electrode model {a.electrode}")
    say(f"force electrodes {fp} -> {fm}, sense electrodes {sp_} - {sm}   (the same four numbers you give cn0565_example_single.py)")
    res = {}
    for which in ("coarse", "fine"):
        st = lab.setup(which, a.electrode); mesh = st["mesh"]; nn = len(mesh["pts"])
        V = solve_all(st, np.ones(len(mesh["tets"])), drives=[(fp, fm)])[nn:, 0]
        four = (V[sp_] - V[sm]) * 100.0 / a.sigma; two = (V[fp] - V[fm]) * 100.0 / a.sigma
        res[which] = (four, two)
        say(f"  {which:6s} mesh ({len(mesh['tets'])} cells): sense/force = {four:9.2f} ohm   two-electrode (across the force pair) = {two:9.2f} ohm")
    d = abs(res["fine"][0] - res["coarse"][0]) / max(abs(res["fine"][0]), 1e-12) * 100
    say(f"  coarse vs fine differ by {d:.1f}%  (a large gap means the mesh is too coarse for this electrode pair)")
    say("  Units: lengths in cm and conductivity in S/m are converted to ohms. Perfect-conductor electrodes unless a cem_ model is chosen.")

def header_to_python(e):
    """Datasheet label E<e> -> the electrode number the Python scripts use (a 12 offset, from the team's pin survey of the P1 header)."""
    return (e + 12) % 24

def header_place(e):
    """Row and column of datasheet electrode E<e> on the 2 x 15 header as drawn in the team's survey (GND in columns 1, 8 and 15)."""
    col = 2 + e // 2 if e < 12 else 9 + (e - 12) // 2
    return ("bottom row" if e % 2 == 0 else "top row"), col

def cmd_wiring(a):
    """Which header pin goes to which pot position, and the --wiring list the scan scripts need."""
    if N_EL != 24: say("WARNING: the 12-channel offset below is for the full 24-channel board; check it for this geometry.")
    cen = electrode_centers(); rows = []
    for i in range(N_EL):
        if a.scheme == "header":      # position i is wired to the header pin labelled E<i>
            e = i; py = header_to_python(e)
        else:                         # position i uses Python electrode i, so wire it to the header pin labelled E<(i+12) mod 24>
            py = i; e = header_to_python(i)
        row, col = header_place(e); th, z = cen[i]
        rows.append((i, i // N_PER_RING + 1, math.degrees(th) % 360, z, f"E{e}", row, col, py))
    say(f"\nscheme '{a.scheme}': " + ("position i is wired to the header pin labelled E<i>" if a.scheme == "header" else "position i uses Python electrode i (identity wiring)"))
    say(f"{'position':>8} {'ring':>5} {'angle':>7} {'height':>7} | {'header label':>12} {'header place':>16} | {'Python electrode':>16}")
    for r in rows: say(f"{r[0]:8d} {r[1]:5d} {r[2]:7.1f} {r[3]:7.1f} | {r[4]:>12s} {r[5] + ', col ' + str(r[6]):>16s} | {r[7]:16d}")
    wl = " ".join(str(r[7]) for r in rows)
    say("\nwiring list for the scan scripts:  --wiring " + wl + ("   (this is the same as the default, so you can leave it out)" if a.scheme == "python" else ""))
    with open(outpath("wiring_map.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["position", "ring", "angle_deg", "height_cm", "header_label", "header_place", "header_column", "python_electrode"])
        w.writerows([[r[0], r[1], f"{r[2]:.1f}", f"{r[3]:.1f}", r[4], r[5], r[6], r[7]] for r in rows])
    say(f"saved {OUT}/wiring_map.csv. Header columns 1, 8 and 15 are GND on both rows: do not use them as electrodes.")
    say("This map comes from the team's pin survey (it also matches the ADI forum answer that E0-E11 and E12-E23 sit on the two switches in reversed order). Verify two channels on the bench before trusting it.")

def cmd_buildsheet(a):
    """Table to place and cut real nails, plus a top-view layout figure."""
    m = MODELS[a.electrode]; rows = []
    for e, (th, z) in enumerate(electrode_centers()):
        ring = e // N_PER_RING + 1
        cut = m["depth"] + a.wall + a.protrude
        rows.append((e, ring, np.degrees(th), z, m["depth"], m["width"], m["height"], cut))
    with open(outpath("electrode_buildsheet.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["electrode", "ring", "angle_deg", "height_cm", "soil_depth_cm", "plate_width_cm", "plate_height_cm", "cut_length_cm"])
        w.writerows([[r[0], r[1], f"{r[2]:.1f}", f"{r[3]:.1f}", f"{r[4]:.1f}", f"{r[5]:.1f}", f"{r[6]:.1f}", f"{r[7]:.1f}"] for r in rows])
    say(f"\nelectrode model '{a.electrode}': {m}")
    say(f"cut length = soil depth {m['depth']} + wall {a.wall} + lead protrusion {a.protrude} = {m['depth'] + a.wall + a.protrude:.1f} cm")
    say("electrode | ring | angle | height | cut length"); 
    for r in rows: say(f"   {r[0]:2d}     |  {r[1]}   | {r[2]:5.1f} | {r[3]:5.1f}  | {r[7]:5.1f} cm")
    fig, axs = plt.subplots(1, len(MODELS), figsize=(3.2 * len(MODELS), 3.4))
    for ax, (name, mm) in zip(axs, MODELS.items()):
        ax.add_patch(plt.Circle((0, 0), R, fill=False, lw=2))
        for k in range(N_PER_RING):
            th = 2 * np.pi * k / N_PER_RING
            ax.plot([R * np.cos(th), (R - mm["depth"]) * np.cos(th)], [R * np.sin(th), (R - mm["depth"]) * np.sin(th)], "-", color="C1", lw=3)
            ax.plot(R * np.cos(th), R * np.sin(th), "o", color="k", ms=4)
        ax.set_aspect("equal"); ax.set_xlim(-R - 1, R + 1); ax.set_ylim(-R - 1, R + 1); ax.axis("off"); ax.set_title(f"{name}\n(top view, one ring)", fontsize=8)
    fig.tight_layout(); fig.savefig(outpath("electrode_layout.png"), dpi=140)
    say(f"\nsaved {OUT}/electrode_buildsheet.csv and electrode_layout.png")
    say("If the real hardware cannot match a model, add that geometry to MODELS and rerun 'compare' to see how much it matters.")

def cmd_bridge(a):
    r1, r2, r3, r4 = a.R
    s = r1 + r2 + r3 + r4
    z = (r2 * r3 - r1 * r4) / s
    say("\nWheatstone bridge as a 4-terminal phantom")
    say("  corners: A (top), B (left), C (bottom), D (right);  R1=A-B, R2=B-C, R3=A-D, R4=D-C")
    say("  force A->C (F+ at A, F- at C), sense B->D (S+ at B, S- at D)")
    say(f"  R1={r1:g} R2={r2:g} R3={r3:g} R4={r4:g} ohm")
    say(f"  expected sense/force ratio  V(B-D)/I = (R2*R3 - R1*R4)/(R1+R2+R3+R4) = {z:.4g} ohm")
    say(f"  two-terminal A-C resistance = {(r1 + r2) * (r3 + r4) / s:.4g} ohm   (what a 2-wire reading across A and C would see)")
    say("  swap S+ and S- and the sign should flip. The board's own sign convention decides which sign you see.")

def load_vec(path, part="real"):
    v = np.load(path) if path.endswith(".npy") else np.loadtxt(path, delimiter=",")
    v = np.asarray(v, dtype=complex).ravel()
    return {"real": v.real, "abs": np.abs(v), "imag": v.imag}[part]

def within_ring_mask(pairs):
    """True for the readings whose drive pair AND measurement pair all sit in one ring (a per-ring, 2D-style subset of the scan)."""
    ring = lambda e: e // N_PER_RING
    return np.array([ring(p) == ring((p + 1) % N_EL) == ring(m) == ring((m + 1) % N_EL) for p, m in pairs])

def baseline_scale(lab, model, v0_meas, rows=None):
    """Scale between the measured baseline and a simulated uniform pot (absorbs units, soil conductivity and a common gain error).
    The correlation tells you whether reading order and geometry match the model: it should be high."""
    st = lab.setup("coarse", model); U = solve_all(st, np.ones(len(lab.coarse["tets"])))
    v_sim = readings(st, U, lab.pairs)
    if rows is not None: v_sim = v_sim[rows]
    scale = float(np.dot(v0_meas, v_sim) / np.dot(v_sim, v_sim))
    r2 = 1 - float(np.sum((v0_meas - scale * v_sim) ** 2) / np.sum((v0_meas - v0_meas.mean()) ** 2))
    return scale, r2, float(np.corrcoef(v0_meas, v_sim)[0, 1])

def reconstruct_measured(lab, model, v0, v1, prior_name, p, ell, alpha, auto=False, remove_global=False, rows=None):
    """Difference reconstruction from two measured scans. Returns the relative conductivity change per coarse cell (0.5 = +50%).
    remove_global=True first removes the part of the change that looks like a uniform shift of the whole pot (a global gain or calibration
    difference, or an overall moisture change). A uniform conductivity change multiplies every reading by the same factor, so that part is the
    reading pattern itself; removing it keeps the contrast between regions (roots versus soil) and drops the overall level."""
    if rows is not None: v0, v1 = v0[rows], v1[rows]          # rows: use only these readings (for example the within-ring subset)
    scale, r2, corr = baseline_scale(lab, model, v0, rows)
    Jc = (lab.J(model) if rows is None else lab.J(model)[rows]) * scale; cc = lab.coarse["cen"]
    dv = v1 - v0; uniform = None
    if remove_global:
        k = float(np.dot(dv, v0) / np.dot(v0, v0)); dv = dv - k * v0; uniform = -k       # uniform relative conductivity change (v scales as 1/sigma)
    prior = make_prior(Jc, cc, prior_name, p, ell); A = system_matrix(Jc, prior)
    al = alpha
    if auto: al = alpha_picks(A, dv, np.logspace(-5, 0, 26))[0]
    return dict(ds=solve_prior(Jc, prior, dv, al, A), alpha=al, scale=scale, r2=r2, corr=corr, dv=dv, uniform=uniform)

def report_and_save(lab, r, model, prior_name, tag, vtk=True, lim=None):
    cc = lab.coarse["cen"]; ds = r["ds"]
    say(f"baseline check: scale {r['scale']:.4g}, correlation with a uniform-pot simulation {r['corr']:.3f} (R^2 {r['r2']:.3f})")
    if r["corr"] < 0:
        say("(the board's sign convention is opposite to the simulation's; that is absorbed automatically by the scale)")
    if abs(r["corr"]) < 0.9:
        say("WARNING: the baseline does not look like a uniform pot with this electrode layout. Check the reading order, which board electrode is")
        say("wired to which position (--wiring), the electrode model, and that nothing reads nan or the empty value. The image below may be meaningless.")
    if r.get("uniform") is not None:
        say(f"uniform part removed: {100 * r['uniform']:+.2f}% (an overall shift of the whole pot, such as a gain or calibration difference); the image shows contrast only")
    k = int(np.argmax(np.abs(ds)))
    say(f"strength used {r['alpha']:.2e}. Strongest change {ds[k]:+.3f} (relative conductivity change) at x={cc[k, 0]:.1f}, y={cc[k, 1]:.1f}, z={cc[k, 2]:.1f} cm")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6)); slices(axs, cc, ds, RING_Z, "recon", lim=lim)
    fig.suptitle(f"Measured difference reconstruction, {model} electrodes, {prior_name}, strength {r['alpha']:.1e}", fontsize=8)
    fig.tight_layout(); fig.savefig(outpath(tag + ".png"), dpi=140); np.save(outpath(tag + ".npy"), ds)
    say(f"saved {OUT}/{tag}.png and {tag}.npy")
    if vtk:
        write_vtk(outpath(tag + "_recon.vtk"), lab.coarse, {"delta_sigma_rel": ds}); write_electrodes_vtk(outpath(tag + "_electrodes.vtk"), lab.coarse)
        say(f"saved {OUT}/{tag}_recon.vtk and {tag}_electrodes.vtk (open both in ParaView)")

def cmd_recon(a):
    """Reconstruct two measured scans (504 values each, same order as protocol()), e.g. from scan504.py."""
    lab = Lab(); model = a.electrode
    v0, v1 = load_vec(a.baseline, a.part), load_vec(a.sample, a.part)
    assert len(v0) == len(v1) == len(lab.pairs), f"expected {len(lab.pairs)} values, got {len(v0)} and {len(v1)}"
    r = reconstruct_measured(lab, model, v0, v1, a.prior, a.p, a.ell, a.alpha, a.auto, a.remove_global)
    report_and_save(lab, r, model, a.prior, a.tag, vtk=True, lim=a.lim)

def cmd_demo3d(a):
    """One simulated object, reconstructed, with .vtk files for ParaView (truth and reconstruction)."""
    lab = Lab(); model = a.electrode; cc = lab.coarse["cen"]
    rad, ang = a.diam / 2, math.radians(a.angle); xy = (a.offset * math.cos(ang), a.offset * math.sin(ang)); zc = H - a.depth
    if a.offset + rad > R - 0.3 or zc - rad < 0.3 or zc + rad > H - 0.3:
        sys.exit("That object does not fit inside the pot (radius 7.6 cm, height 15 cm). Reduce the diameter or offset, or change the depth.")
    sig, m = phantom_ratio(lab.fine, a.shape, xy, rad, zc, a.length, a.ratio)
    v0, v1 = lab.clean(model, sig); dv, sn, nn = Lab.noisy(v0, v1, SEED, a.noise)
    Jc = lab.J(model); prior = make_prior(Jc, cc, a.prior, a.p, a.ell); A = system_matrix(Jc, prior)
    al = alpha_picks(A, dv, np.logspace(-5, 0, 26))[0] if (a.auto and a.noise > 0) else a.alpha
    ds = solve_prior(Jc, prior, dv, al, A); sign = 1 if a.ratio > 1 else -1
    tv = sign * object_mask(cc, a.shape, xy, rad, zc, a.length).astype(float)
    sc = score3d(ds, cc, (xy[0], xy[1], zc), tv, sign)
    say(f"\n{a.shape}, diameter {a.diam:g} cm, offset {a.offset:g} cm at {a.angle:g} deg, depth {a.depth:g} cm below the surface (z = {zc:g}), conductivity x{a.ratio:g}, noise {a.noise:g}")
    say(f"signal/noise = {sn / nn if nn > 0 else float('inf'):.1f};  horizontal error {sc['horiz']:.2f} cm, vertical error {sc['vert']:.2f} cm, correlation {sc['corr']:.2f}, peak change {sc['peak']:.3f} (true {abs(a.ratio - 1):g})")
    write_vtk(outpath("demo3d_recon.vtk"), lab.coarse, {"delta_sigma_rel": ds, "truth": tv}); write_electrodes_vtk(outpath("demo3d_electrodes.vtk"), lab.coarse)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6)); slices(axs, cc, ds, RING_Z, "recon", mark=(xy, rad))
    fig.suptitle(f"{a.shape} x{a.ratio:g}, diameter {a.diam:g} cm, offset {a.offset:g} cm, depth {a.depth:g} cm, noise {a.noise:g} (simulation)", fontsize=8)
    fig.tight_layout(); fig.savefig(outpath("demo3d.png"), dpi=140)
    say(f"saved {OUT}/demo3d_recon.vtk, demo3d_electrodes.vtk and demo3d.png. In ParaView open both .vtk files, click Apply, color by delta_sigma_rel.")

def cmd_batch(a):
    """Sweep the test parameters from the advisor's list and save a table and summary plots."""
    if a.quick:
        a.diam, a.offset, a.angle, a.depth, a.ratio, a.noise, a.seeds = [3.0], [0.0, 4.5], [0.0], [7.5], [0.1, 10.0], [0.0, 0.01], 2
    lab = Lab(); model = a.electrode; Jc = lab.J(model); cc = lab.coarse["cen"]
    prior = make_prior(Jc, cc, a.prior, a.p, a.ell); A = system_matrix(Jc, prior); tr = np.trace(A) / len(lab.pairs)
    w, Q = np.linalg.eigh(A); alphas = np.logspace(-5, 0, 26)
    cases = [(d, o, g, dp, r) for d in a.diam for o in a.offset for g in a.angle for dp in a.depth for r in a.ratio]
    rows, skipped, t0 = [], 0, time.time()
    for ci, (d, off, ang, dep, ratio) in enumerate(cases):
        rad, zc = d / 2, H - dep
        if off + rad > R - 0.3 or zc - rad < 0.3 or zc + rad > H - 0.3 or (off == 0 and ang != a.angle[0]):
            skipped += 1; continue
        xy = (off * math.cos(math.radians(ang)), off * math.sin(math.radians(ang)))
        sig, m = phantom_ratio(lab.fine, a.shape, xy, rad, zc, a.length, ratio); v0, v1 = lab.clean(model, sig)
        sign = 1 if ratio > 1 else -1; tv = sign * object_mask(cc, a.shape, xy, rad, zc, a.length).astype(float)
        for nz in a.noise:
            res = []
            for sd in range(a.seeds if nz > 0 else 1):
                dv, sn, nn = Lab.noisy(v0, v1, seed=SEED + sd, noise=nz)
                al = gcv_alpha_eig(w, Q, dv, alphas, tr) if (a.auto and nz > 0) else a.alpha
                sc = score3d(solve_prior(Jc, prior, dv, al, A), cc, (xy[0], xy[1], zc), tv, sign)
                res.append((sc["horiz"], sc["vert"], sc["corr"], sc["peak"] / abs(ratio - 1), sn / nn if nn > 0 else float("inf")))
            arr = np.array(res, dtype=float)
            rows.append([d, off, ang, dep, ratio, nz] + [float(np.nanmean(arr[:, k])) for k in range(5)] + [float(np.mean(arr[:, 4] > a.snr_min))])
        if (ci + 1) % 10 == 0: say(f"  {ci + 1}/{len(cases)} cases ({time.time() - t0:.0f}s)")
    head = ["diameter_cm", "offset_cm", "angle_deg", "depth_cm", "ratio", "noise", "horiz_err_cm", "vert_err_cm", "corr", "peak_recovered_fraction", "snr", "detected_fraction"]
    with open(outpath("batch_results.csv"), "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(head); wr.writerows([[f"{v:.6g}" for v in r] for r in rows])
    R_ = np.array(rows, dtype=float); say(f"\n{len(rows)} result rows from {len(cases) - skipped} objects ({skipped} skipped because they do not fit in the pot), {time.time() - t0:.0f}s")
    col = {n: i for i, n in enumerate(head)}
    say("\nsummary: mean over all other settings   (detected = signal/noise above %g)" % a.snr_min)
    say(f"{'ratio':>7} {'noise':>7} | {'horiz err (cm)':>15} {'vert err (cm)':>14} {'corr':>6} {'detected':>9}")
    for r_ in sorted(set(R_[:, col['ratio']])):
        for nz in sorted(set(R_[:, col['noise']])):
            sel = (R_[:, col['ratio']] == r_) & (R_[:, col['noise']] == nz)
            if sel.any(): say(f"{r_:7g} {nz:7g} | {np.nanmean(R_[sel, col['horiz_err_cm']]):15.2f} {np.nanmean(R_[sel, col['vert_err_cm']]):14.2f} {np.nanmean(R_[sel, col['corr']]):6.2f} {np.mean(R_[sel, col['detected_fraction']]):9.2f}")
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for nz in sorted(set(R_[:, col['noise']])):
        rr = sorted(set(R_[:, col['ratio']])); y = [np.nanmean(R_[(R_[:, col['ratio']] == r_) & (R_[:, col['noise']] == nz), col['corr']]) for r_ in rr]
        axs[0].semilogx(rr, y, "o-", label=f"noise {nz:g}")
        dd = sorted(set(R_[:, col['diameter_cm']])); y2 = [np.mean(R_[(R_[:, col['diameter_cm']] == d_) & (R_[:, col['noise']] == nz), col['detected_fraction']]) for d_ in dd]
        axs[1].plot(dd, y2, "o-", label=f"noise {nz:g}")
    axs[0].set_xlabel("conductivity ratio (object / soil)"); axs[0].set_ylabel("correlation with truth"); axs[0].legend(fontsize=8); axs[0].grid(alpha=.3)
    axs[1].set_xlabel("object diameter (cm)"); axs[1].set_ylabel("fraction detected"); axs[1].legend(fontsize=8); axs[1].grid(alpha=.3)
    nzs = [n for n in sorted(set(R_[:, col['noise']])) if n > 0] or [0.0]; nz0 = nzs[0]
    for dp in sorted(set(R_[:, col['depth_cm']])):
        oo = sorted(set(R_[:, col['offset_cm']])); y3 = [np.nanmean(R_[(R_[:, col['offset_cm']] == o_) & (R_[:, col['depth_cm']] == dp) & (R_[:, col['noise']] == nz0), col['horiz_err_cm']]) for o_ in oo]
        axs[2].plot(oo, y3, "o-", label=f"depth {dp:g} cm")
    axs[2].set_xlabel("object offset from the center (cm)"); axs[2].set_ylabel(f"horizontal position error (cm), noise {nz0:g}"); axs[2].legend(fontsize=8); axs[2].grid(alpha=.3)
    fig.suptitle(f"Simulated sweep: {a.shape}, {model} electrodes, {a.prior} prior", fontsize=9); fig.tight_layout(); fig.savefig(outpath("batch_summary.png"), dpi=140)
    say(f"\nsaved {OUT}/batch_results.csv and batch_summary.png")

def cmd_pyeit(a):
    """UNTESTED cross-check with pyEIT on the same mesh, point electrodes, adjacent protocol."""
    try:
        import pyeit
        from pyeit.mesh.wrapper import PyEITMesh
        from pyeit.eit.protocol import create as create_protocol
        from pyeit.eit.jac import JAC
    except Exception as e:
        say("pyEIT import failed:", repr(e)); say("Install with:  python -m pip install pyeit   (API names differ between versions)"); return
    say("pyEIT version:", getattr(pyeit, "__version__", "unknown"))
    lab = Lab(); model = "point"; s = lab.setup("coarse", model); mesh = lab.coarse; cc = mesh["cen"]
    xy = (2.5, 0.0); sig_f, _ = phantom(lab.fine, "rod", xy, 1.2, 1.5, 13.5)
    dv_np, v0, sn, nn = lab.data(model, sig_f)
    try:
        pm = PyEITMesh(node=mesh["pts"], element=mesh["tets"], perm=np.ones(len(mesh["tets"])), el_pos=s["el_ref"], ref_node=0)
        proto = create_protocol(N_EL, dist_exc=1, step_meas=1, parser_meas="std")
        eit = JAC(pm, proto)
        Jc = lab.J(model); prior = make_prior(Jc, cc, "kotre", a.p); A = system_matrix(Jc, prior); lam = a.alpha * np.trace(A) / len(dv_np)
        eit.setup(p=a.p, lamb=lam, method="kotre")
        mm = np.asarray(proto.meas_mat)       # expected columns: N, M, excitation index
        # fine-mesh simulated readings as a dictionary, then ordered the way pyEIT orders them
        sf = lab.setup("fine", model)
        V0 = {(p, m): v0[i] for i, (p, m) in enumerate(lab.pairs)}
        v1 = readings(sf, solve_all(sf, sig_f), lab.pairs); V1 = {(p, m): v1[i] for i, (p, m) in enumerate(lab.pairs)}
        def order(V):
            out = []
            for N, M, ex in mm[:, :3].astype(int):
                out.append(V[(ex, N)] if M == (N + 1) % N_EL else -V[(ex, M)])
            return np.array(out)
        ds_py = eit.solve(order(V1), order(V0), normalize=False)
        ds_np = solve_prior(Jc, prior, dv_np, a.alpha, A)
        say(f"pyEIT vs. numpy reconstruction (same mesh, kotre p={a.p}, lambda={lam:.3e}): correlation = {np.corrcoef(np.ravel(ds_py), ds_np)[0, 1]:.3f}")
        say("A correlation near +1 or -1 means both engines agree (a sign flip means a polarity convention differs).")
    except Exception as e:
        import traceback; traceback.print_exc()
        say("\npyEIT call failed. Send me the traceback and your pyEIT version; the mesh/protocol API differs between releases.")

def cmd_device(a):
    """UNTESTED: list what pyadi-iio exposes on the CN0565."""
    import adi
    dev = adi.cn0565(uri=a.uri)
    names = [n for n in dir(dev) if not n.startswith("_")]
    say("attributes:", names)
    for n in ("electrode_count", "electrode_count_available", "force_distance", "sense_distance"):
        if hasattr(dev, n): say(f"  {n} = {getattr(dev, n)!r}")
    if hasattr(dev, "all_voltages"):
        v = np.asarray(dev.all_voltages); say("all_voltages shape/dtype:", v.shape, v.dtype); np.save(outpath("device_all_voltages.npy"), v)
        say(f"saved a raw copy to {OUT}/device_all_voltages.npy. Compare its length/order to protocol() before using it in 'recon'.")

# =============================== CLI ===============================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    geom = argparse.ArgumentParser(add_help=False)
    geom.add_argument("--radius", type=float, help="pot inner radius, cm (default 7.6)"); geom.add_argument("--height", type=float, help="soil height, cm (default 15)")
    geom.add_argument("--ring-z", nargs="+", type=float, dest="ring_z", help="height of each electrode ring above the bottom of the soil, cm (default 3 7.5 12)")
    geom.add_argument("--per-ring", type=int, dest="per_ring", help="electrodes per ring, evenly spaced (default 8); rings x per-ring must be 24 or fewer")
    geom.add_argument("--angle0", type=float, help="angle of electrode 0 in each ring, degrees counterclockwise from +x seen from above (default 0)")
    geom.add_argument("--clockwise", action="store_true", help="electrode numbers run clockwise seen from above")
    sub = ap.add_subparsers(dest="cmd", required=True)
    def common(sp_, models=False):
        sp_.add_argument("--electrode", default="point", choices=list(MODELS), help="electrode model for data and reconstruction")
        sp_.add_argument("--prior", default="kotre", choices=["tikhonov", "kotre", "gaussian"])
        sp_.add_argument("--p", type=float, default=0.5, help="Kotre exponent (0 = Tikhonov-like, 1 = NOSER-like)")
        sp_.add_argument("--ell", type=float, default=2.0, help="Gaussian prior correlation length, cm")
        sp_.add_argument("--alpha", type=float, default=1e-2, help="regularization strength, relative to the data-space matrix scale")
    s = sub.add_parser("sens", parents=[geom]); s.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS)); s.set_defaults(f=cmd_sens)
    s = sub.add_parser("grid", parents=[geom]); common(s); s.add_argument("--quick", action="store_true"); s.set_defaults(f=cmd_grid)
    s = sub.add_parser("nail", parents=[geom]); common(s)
    s.add_argument("--nail-x", type=float, default=3.0); s.add_argument("--nail-y", type=float, default=0.0)
    s.add_argument("--nail-z0", type=float, default=1.0); s.add_argument("--nail-z1", type=float, default=14.0); s.set_defaults(f=cmd_nail)
    s = sub.add_parser("compare", parents=[geom]); common(s); s.add_argument("--seeds", type=int, default=6); s.set_defaults(f=cmd_compare)
    s = sub.add_parser("sweep", parents=[geom]); common(s); s.add_argument("--seeds", type=int, default=6); s.set_defaults(f=cmd_sweep)
    s = sub.add_parser("contact", parents=[geom]); common(s); s.set_defaults(f=cmd_contact)
    s = sub.add_parser("reference", parents=[geom]); s.add_argument("electrodes", nargs=4, type=int, metavar=("F+", "F-", "S+", "S-"))
    s.add_argument("--sigma", type=float, default=0.1, help="medium conductivity, S/m"); s.add_argument("--electrode", default="point", choices=list(MODELS)); s.set_defaults(f=cmd_reference)
    s = sub.add_parser("wiring", parents=[geom]); s.add_argument("--scheme", default="header", choices=["header", "python"], help="header: position i on header pin E<i>; python: position i uses Python electrode i"); s.set_defaults(f=cmd_wiring)
    s = sub.add_parser("buildsheet", parents=[geom]); common(s); s.add_argument("--wall", type=float, default=0.5, help="pot wall thickness, cm")
    s.add_argument("--protrude", type=float, default=1.5, help="nail length left outside for the lead, cm"); s.set_defaults(f=cmd_buildsheet)
    s = sub.add_parser("bridge", parents=[geom]); s.add_argument("R", nargs=4, type=float, metavar=("R1", "R2", "R3", "R4")); s.set_defaults(f=cmd_bridge)
    s = sub.add_parser("recon", parents=[geom]); common(s); s.add_argument("baseline"); s.add_argument("sample"); s.add_argument("--auto", action="store_true", help="pick strength by GCV")
    s.add_argument("--part", default="real", choices=["real", "abs", "imag"], help="which part of the measured impedance to use")
    s.add_argument("--tag", default="recon_measured", help="name for the output files")
    s.add_argument("--lim", type=float, default=None, help="color scale limit (relative change); use the same value for every image you want to compare")
    s.add_argument("--remove-global", action="store_true", dest="remove_global", help="remove the uniform shift of the whole pot (keeps root-versus-soil contrast)"); s.set_defaults(f=cmd_recon)
    def objargs(sp_):
        sp_.add_argument("--shape", default="sphere", choices=["sphere", "cylinder"]); sp_.add_argument("--length", type=float, default=4.0, help="cylinder length, cm")
        sp_.add_argument("--auto", action="store_true", help="pick the regularization strength by GCV (when noise > 0)")
    s = sub.add_parser("demo3d", parents=[geom]); common(s); objargs(s)
    s.add_argument("--diam", type=float, default=3.0, help="object diameter, cm"); s.add_argument("--offset", type=float, default=3.0, help="distance of the object from the pot center, cm")
    s.add_argument("--angle", type=float, default=0.0, help="angle of the offset, degrees"); s.add_argument("--depth", type=float, default=7.5, help="depth below the soil surface, cm")
    s.add_argument("--ratio", type=float, default=0.1, help="object conductivity / soil conductivity (0.1 = a tenth, 10 = ten times)")
    s.add_argument("--noise", type=float, default=0.01, help="relative noise on each reading"); s.set_defaults(f=cmd_demo3d)
    s = sub.add_parser("batch", parents=[geom]); common(s); objargs(s)
    s.add_argument("--diam", nargs="+", type=float, default=[1.5, 3.0]); s.add_argument("--offset", nargs="+", type=float, default=[0.0, 3.0, 5.5])
    s.add_argument("--angle", nargs="+", type=float, default=[0.0]); s.add_argument("--depth", nargs="+", type=float, default=[3.0, 7.5, 12.0])
    s.add_argument("--ratio", nargs="+", type=float, default=[0.1, 0.5, 2.0, 10.0]); s.add_argument("--noise", nargs="+", type=float, default=[0.0, 0.001, 0.01, 0.05])
    s.add_argument("--seeds", type=int, default=3); s.add_argument("--snr-min", type=float, default=3.0, dest="snr_min"); s.add_argument("--quick", action="store_true"); s.set_defaults(f=cmd_batch)
    s = sub.add_parser("pyeit", parents=[geom]); common(s); s.set_defaults(f=cmd_pyeit)
    s = sub.add_parser("device", parents=[geom]); s.add_argument("--uri", required=True, help="e.g. serial:/dev/tty.usbmodem11302,230400,8n1n"); s.set_defaults(f=cmd_device)
    a = ap.parse_args()
    set_geometry(getattr(a, "radius", None), getattr(a, "height", None), getattr(a, "ring_z", None), getattr(a, "per_ring", None),
                 getattr(a, "angle0", None), True if getattr(a, "clockwise", False) else None)
    a.f(a)

if __name__ == "__main__":
    main()