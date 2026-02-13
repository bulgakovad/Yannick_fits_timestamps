import numpy as np
import time
import os
import json
from math import sqrt
from math import isfinite
from iminuit import Minuit
import F2_interface as F2model  # f2py-compiled Fortran
import matplotlib.pyplot as plt

# Change working-directory to where input-files are stored
os.chdir("/home/yannick/Incl_CS_ANL-Osaka_Fits")

#----------------------------------------------------
# Some global tuning-knobs:
USE_SYS_ERRORS = True
W_CUTOFF = 2.0 # Cutoff in CMS energy W, up to which are fitted 
# ---------------------------------------------------
# Anchor normalization
ANCHOR_Q2 = 2.774     # GeV^2  (ANL-Osaka anchor)
TINY_F2   = 1e-12     # guard to avoid division by ~0 in F2( Q0^2, W )
# ---------------------------------------------------
# Knobs to tune global minimum-search
N_SAMPLING = 100000
N_SIMPLEX  = 3000
N_MIGRAD   = 15
# IntC1    = [-5000.0,5000.0]
IntR1    = [-100.0,100.0]
IntR2    = [-100.0,100.0]
# IntCP1   = [-5000.0,5000.0]
IntRP1   = [-100.0,100.0]
IntRP2   = [-100.0,100.0]
# ---------------------------------------------------
# Plot sampling controls (global "knobs")
RES_N = 350           # number of equidistant sample points on each axis
Q2_MIN, Q2_MAX = 2.5, 10.0   # plotting range for Q2
W_MIN,  W_MAX  = 1.08, 2.0  # plotting range for W
# ---------------------------------------------------
Q2_PRED = [11.25,12.0,14.0,16.0,18.0,20.0,22.5,25.0,30.0] # Q2-array fro sampling of model-function for "predictive" plots
# ---------------------------------------------------

# --- Load experimental data ---
exp_data = np.loadtxt("exp_data/Incl_CS_AllData.dat")
# columns: Q2, W, eps, CS, CS_stat, CS_sys
Q2_exp   = exp_data[:,0]
W_exp    = exp_data[:,1]
CS_exp   = exp_data[:,3]
CS_stat  = exp_data[:,4]
CS_sys   = exp_data[:,5]
if USE_SYS_ERRORS:
    CS_tot_err = np.sqrt(CS_stat**2 + CS_sys**2)
else:
    CS_tot_err = CS_stat

# --- Unit rescale: bring experimental CS and errors to ANL-Osaka units ---
SCALE = 1e-3  # multiply data and errors by 10^(-3)
CS_exp     = CS_exp * SCALE
CS_stat    = CS_stat * SCALE
CS_sys     = CS_sys * SCALE
CS_tot_err = CS_tot_err * SCALE

# Keep only data with W <= W_CUTOFF
mask_cut = (W_exp <= W_CUTOFF)
Q2_exp   = Q2_exp[mask_cut]
W_exp    = W_exp[mask_cut]
CS_exp   = CS_exp[mask_cut]
CS_tot_err = CS_tot_err[mask_cut]

# --- Load ANL-Osaka (anchor and other-) data ---
ANL_data    = np.loadtxt("xsecs_tables/ANL_xsecs_tables/xsecs_for_Q2=2.774_E=10.6_clip.txt")
ANL_data_E2 = np.loadtxt("xsecs_tables/ANL_xsecs_tables/xsecs_for_Q2=2.774_E=15.0_clip.txt")
ANL_data_E3 = np.loadtxt("xsecs_tables/ANL_xsecs_tables/xsecs_for_Q2=2.774_E=22.0_clip.txt")

# unpack columns
W_anchor          = ANL_data[:, 0]
sigma_1Pi_anchor  = ANL_data[:, 2]
sigma_full_anchor = ANL_data[:, 1]
sigma_2Pi_anchor  = sigma_full_anchor - sigma_1Pi_anchor

# unpack columns(E2)
W_E2          = ANL_data_E2[:, 0]
sigma_1Pi_E2  = ANL_data_E2[:, 2]
sigma_full_E2 = ANL_data_E2[:, 1]
sigma_2Pi_E2  = sigma_full_E2 - sigma_1Pi_E2

# unpack columns(E3)
W_E3          = ANL_data_E3[:, 0]
sigma_1Pi_E3  = ANL_data_E3[:, 2]
sigma_full_E3 = ANL_data_E3[:, 1]
sigma_2Pi_E3  = sigma_full_E3 - sigma_1Pi_E3

# sort by W (important for np.interp)
order = np.argsort(W_anchor)
W_anchor         = W_anchor[order]
sigma_1Pi_anchor = sigma_1Pi_anchor[order]
sigma_2Pi_anchor = sigma_2Pi_anchor[order]

order_E2 = np.argsort(W_E2)
W_E2         = W_E2[order_E2]
sigma_1Pi_E2 = sigma_1Pi_E2[order_E2]
sigma_2Pi_E2 = sigma_2Pi_E2[order_E2]

order_E3 = np.argsort(W_E3)
W_E3         = W_E3[order_E3]
sigma_1Pi_E3 = sigma_1Pi_E3[order_E3]
sigma_2Pi_E3 = sigma_2Pi_E3[order_E3]

# --- PDF prediction tables (for predictive plots) ---
# Each entry: Q2_value : list of (Ee_in_GeV (float), relative_path)
PDF_CURVE_FILES = {
    2.774: [(10.6, "pdf_xsecs_Q2=2.774_E=10.6.dat")],
    3.244: [(10.6, "pdf_xsecs_Q2=3.244_E=10.6.dat")],
    3.793: [(10.6, "pdf_xsecs_Q2=3.793_E=10.6.dat")],
    4.435: [(10.6, "pdf_xsecs_Q2=4.435_E=10.6.dat")],
    5.187: [(10.6, "pdf_xsecs_Q2=5.187_E=10.6.dat")],
    6.065: [(10.6, "pdf_xsecs_Q2=6.065_E=10.6.dat")],
    7.093: [(10.6, "pdf_xsecs_Q2=7.093_E=10.6.dat")],
    8.294: [(10.6, "pdf_xsecs_Q2=8.294_E=10.6.dat")],
    9.699: [(10.6, "pdf_xsecs_Q2=9.699_E=10.6.dat")],
    12.0: [(10.6, "pdf_xsecs_Q2=12_E=10.6.dat"),
           (15.0, "pdf_xsecs_Q2=12_E=15.dat")],
    14.0: [(10.6, "pdf_xsecs_Q2=14_E=10.6.dat"),
           (15.0, "pdf_xsecs_Q2=14_E=15.dat")],
    16.0: [(10.6, "pdf_xsecs_Q2=16_E=10.6.dat"),
           (22.0, "pdf_xsecs_Q2=16_E=22.dat")],
    18.0: [(10.6, "pdf_xsecs_Q2=18_E=10.6.dat"),
           (22.0, "pdf_xsecs_Q2=18_E=22.dat")],
    }

def _ensure_parent_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def _load_pdf_curves_for_q2(q2_val: float, wmax: float, wmin: float):
    q2_key = float(f"{q2_val:.3f}")
    curves = []

    # find files for this Q2 (tolerant match)
    if q2_key in PDF_CURVE_FILES:
        files = PDF_CURVE_FILES[q2_key]
    else:
        tol = 5e-3
        matches = [k for k in PDF_CURVE_FILES if abs(k - float(q2_val)) <= tol]
        if not matches:
            return []
        key = min(matches, key=lambda k: abs(k - float(q2_val)))
        files = PDF_CURVE_FILES[key]

    # make sure we read from the right directory
    base_dir = "xsecs_tables/pdf_xsecs_tables"

    # robust bounds (tiny epsilon to catch float-edge cases)
    wmin_f = float(wmin)
    wmax_f = float(wmax)
    eps = 1e-9

    for (Ee, relpath) in files:
        try:
            path = os.path.join(base_dir, relpath)
            arr = np.loadtxt(path, skiprows=1, usecols=(1, 2))

            if arr.ndim == 1:
                Wtab = np.array([float(arr[0])], dtype=float)
                XStab = np.array([float(arr[1])], dtype=float)
            else:
                Wtab = arr[:, 0].astype(float)
                XStab = arr[:, 1].astype(float)

            # sort, then cut to [wmin, wmax] with epsilon
            idx = np.argsort(Wtab)
            Wtab = Wtab[idx]; XStab = XStab[idx]
            m = (Wtab >= wmin_f - eps) & (Wtab <= wmax_f + eps) & np.isfinite(XStab)
            Wtab = Wtab[m]; XStab = XStab[m]

            if Wtab.size:
                curves.append((Wtab, XStab, float(Ee)))
        except Exception as e:
            print(f"[warn] Could not read PDF table '{relpath}': {e}")
    return curves

# Utilities for global minimum-search:
# Pack bounds and parameter order once (new names)
PAR_ORDER = ["r1", "r2", "rp1", "rp2"]
PAR_BOUNDS = {
    "r1"  : tuple(IntR1),   # reuse existing ranges
    "r2"  : tuple(IntR2),
    "rp1" : tuple(IntRP1),
    "rp2" : tuple(IntRP2),
}
# Distinctness control for step (3): minimal normalized distance in parameter space
DIST_MIN_FRAC = 0.01  # 15% of each parameter's range (tweak if needed)


def _lhs_uniform(nsamples, bounds_dict):
    """
    Very small Latin-hypercube-ish sampler using only numpy.
    Returns ndarray shape (nsamples, ndim) in PAR_ORDER.
    """
    rng = np.random.default_rng()
    ndim = len(PAR_ORDER)
    # Stratify per-dimension
    cut = np.linspace(0, 1, nsamples+1)
    u = rng.random((nsamples, ndim))
    pts = (cut[:-1, None] + u) / nsamples  # nsamples x 1 + nsamples x ndim -> nsamples x ndim
    # independent random permutation in each dimension
    for j in range(ndim):
        rng.shuffle(pts[:, j])
    # map to bounds
    out = np.empty_like(pts)
    for j, name in enumerate(PAR_ORDER):
        a, b = bounds_dict[name]
        out[:, j] = a + pts[:, j]*(b - a)
    return out

def _chi2_only(theta):
    """Convenience wrapper for one-shot chi2 eval (no Minuit creation)."""
    return chi2(theta, Q2_exp, W_exp, CS_exp, CS_tot_err)

def _normalized_distance(p, q):
    """Euclidean distance after normalizing each coord to its [min,max]."""
    s = 0.0
    for j, name in enumerate(PAR_ORDER):
        a, b = PAR_BOUNDS[name]
        rng = (b - a) if (b > a) else 1.0
        s += ((p[j] - q[j]) / rng) ** 2
    return sqrt(s)

def _distinct_top_k(cand_list, k):
    """
    cand_list: list of dicts each with keys {"chi2","params": np.array([...])}
    Keep best-by-chi2 while ensuring mutual distance >= DIST_MIN_FRAC*sqrt(ndim).
    """
    cand_list = sorted(cand_list, key=lambda d: d["chi2"])
    picked = []
    min_dist = DIST_MIN_FRAC * sqrt(len(PAR_ORDER))
    for c in cand_list:
        p = c["params"]
        if all(_normalized_distance(p, d["params"]) >= min_dist for d in picked):
            picked.append(c)
            if len(picked) >= k:
                break
    return picked

# Helpers for cleaner json-meta-data output:
def _clean_num(x):
    try:
        xf = float(x)
        if np.isfinite(xf):
            return xf
        return None
    except Exception:
        return None

def _clean_mapping(d):
    return {k: _clean_num(v) for k, v in d.items()}

def _matrix_to_list(mat):
    try:
        return np.asarray(mat).tolist()
    except Exception:
        return None


# ---------------------------------------------------
# Utility: model cross section (version normalized at anchor-point)
def sigma_model(Q2, W, r1, r2, rp1, rp2):
    """
    Evaluate sigma = [F2(Q2)/F2(Q0^2)]*sigma_ANL_1pi + [F2'(Q2)/F2'(Q0^2)]*sigma_ANL_2pi
    using the batched Fortran wrapper. This enforces F2(...)=1 at Q2=ANCHOR_Q2.
    """
    Q2arr = np.atleast_1d(Q2).astype(float)
    Warr  = np.atleast_1d(W).astype(float)
    N     = len(Q2arr)

    # F2 at Q^2
    F2_1_Q, F2_2_Q = F2model.f2_norm_eval_both_batch(
        N, Q2arr, Warr,
        np.array([r1,r2], dtype=float),
        np.array([rp1,rp2], dtype=float),
        2
    )
    # F2 at anchor Q0^2 (same W grid)
    Q2_anchor = np.full(N, float(ANCHOR_Q2), dtype=float)
    F2_1_Q0, F2_2_Q0 = F2model.f2_norm_eval_both_batch(
        N, Q2_anchor, Warr,
        np.array([r1,r2], dtype=float),
        np.array([rp1,rp2], dtype=float),
        2
    )
    # guard against tiny denominators
    F2_1_Q0 = np.where(np.abs(F2_1_Q0) < TINY_F2, TINY_F2, F2_1_Q0)
    F2_2_Q0 = np.where(np.abs(F2_2_Q0) < TINY_F2, TINY_F2, F2_2_Q0)

    F2_1_norm = (F2_1_Q / F2_1_Q0)
    F2_2_norm = (F2_2_Q / F2_2_Q0)

    # Interpolate anchor σ at requested W
    sig1Pi = np.interp(Warr, W_anchor, sigma_1Pi_anchor)
    sig2Pi = np.interp(Warr, W_anchor, sigma_2Pi_anchor)

    return F2_1_norm * sig1Pi + F2_2_norm * sig2Pi


# Utility: break model cross-section up into 1-Pion and 2-Pion components (parametrization normalized at anchor-point)
def sigma_components(Q2, W, r1, r2, rp1, rp2):
    """
    Return (1π term, 2π term, total) with F2 factors normalized at Q2=ANCHOR_Q2.
    """
    Q2arr = np.atleast_1d(Q2).astype(float)
    Warr  = np.atleast_1d(W).astype(float)
    N     = len(Q2arr)

    # F2 at Q^2
    F2_1_Q, F2_2_Q = F2model.f2_norm_eval_both_batch(
        N, Q2arr, Warr,
        np.array([r1,r2], dtype=float),
        np.array([rp1,rp2], dtype=float),
        2
    )
    # F2 at anchor
    Q2_anchor = np.full(N, float(ANCHOR_Q2), dtype=float)
    F2_1_Q0, F2_2_Q0 = F2model.f2_norm_eval_both_batch(
        N, Q2_anchor, Warr,
        np.array([r1,r2], dtype=float),
        np.array([rp1,rp2], dtype=float),
        2
    )
    F2_1_Q0 = np.where(np.abs(F2_1_Q0) < TINY_F2, TINY_F2, F2_1_Q0)
    F2_2_Q0 = np.where(np.abs(F2_2_Q0) < TINY_F2, TINY_F2, F2_2_Q0)

    F2_1_norm = (F2_1_Q / F2_1_Q0)
    F2_2_norm = (F2_2_Q / F2_2_Q0)

    sig1Pi = np.interp(Warr, W_anchor, sigma_1Pi_anchor)
    sig2Pi = np.interp(Warr, W_anchor, sigma_2Pi_anchor)

    term1 = F2_1_norm * sig1Pi
    term2 = F2_2_norm * sig2Pi
    return term1, term2, (term1 + term2)

# --- NEW helper: choose which ANL table to use for a given Q2 value ---
def choose_iEe_for_Q2(Q2pred: float) -> int:
    # Simple heuristic; tweak thresholds as you like
    # 1 → use anchor table (E=10.6), 2 → E=15.0, 3 → E=22.0
    if Q2pred < 12.0:
        return 1
    elif Q2pred < 16.0:
        return 2
    else:
        return 3

def _get_err(m, name):
    """Safe getter for iminuit ErrorView; returns float or None."""
    try:
        return float(m.errors[name])
    except Exception:
        return None


# Utility: break model cross-section up into 1-Pion and 2-Pion components (parametrization normalized at anchor-point)
def sigma_components_pred(Q2, W, iEe, r1, r2, rp1, rp2):
    """
    Return (1π term, 2π term, total) with F2 factors normalized at Q2=ANCHOR_Q2.
    """
    Q2arr = np.atleast_1d(Q2).astype(float)
    Warr  = np.atleast_1d(W).astype(float)
    N     = len(Q2arr)

    # F2 at Q^2
    F2_1_Q, F2_2_Q = F2model.f2_norm_eval_both_batch(
        N, Q2arr, Warr,
        np.array([r1,r2], dtype=float),
        np.array([rp1,rp2], dtype=float),
        2
    )
    # F2 at anchor
    Q2_anchor = np.full(N, float(ANCHOR_Q2), dtype=float)
    F2_1_Q0, F2_2_Q0 = F2model.f2_norm_eval_both_batch(
        N, Q2_anchor, Warr,
        np.array([r1,r2], dtype=float),
        np.array([rp1,rp2], dtype=float),
        2
    )
    F2_1_Q0 = np.where(np.abs(F2_1_Q0) < TINY_F2, TINY_F2, F2_1_Q0)
    F2_2_Q0 = np.where(np.abs(F2_2_Q0) < TINY_F2, TINY_F2, F2_2_Q0)

    F2_1_norm = (F2_1_Q / F2_1_Q0)
    F2_2_norm = (F2_2_Q / F2_2_Q0)

    if iEe == 1:
        sig1Pi = np.interp(Warr, W_anchor, sigma_1Pi_anchor)
        sig2Pi = np.interp(Warr, W_anchor, sigma_2Pi_anchor)
    elif iEe == 2:
        sig1Pi = np.interp(Warr, W_E2, sigma_1Pi_E2)
        sig2Pi = np.interp(Warr, W_E2, sigma_2Pi_E2)
    else:
        sig1Pi = np.interp(Warr, W_E3, sigma_1Pi_E3)
        sig2Pi = np.interp(Warr, W_E3, sigma_2Pi_E3)


    term1 = F2_1_norm * sig1Pi
    term2 = F2_2_norm * sig2Pi
    return term1, term2, (term1 + term2)

# ---- bounded<->unbounded maps for Minuit (use atanh/tanh on [-1,1]) ----
def _u_to_r(u, lo, hi):
    # u in (-inf, +inf) -> r in (lo, hi)
    t = np.tanh(u)                     # t in (-1,1)
    return lo + (hi - lo) * (t + 1.0) / 2.0

def _r_to_u(r, lo, hi):
    # r in (lo, hi) -> u in (-inf, +inf)
    # clip into open interval to avoid inf at the ends
    x = (r - lo) / (hi - lo)
    x = np.clip(x, 1e-12, 1.0 - 1e-12)
    return np.arctanh(2.0 * x - 1.0)



# ---------------------------------------------------
# Chi2-evaluator:
def chi2(theta, Q2, W, CS, CS_err):
    r1, r2, rp1, rp2 = theta
    model_vals = sigma_model(Q2, W, r1, r2, rp1, rp2)
    resid = (CS - model_vals)/CS_err
    return np.sum(resid**2)

# ---------------------------------------------------
# Fit runner:
def run_fit(Q2, W, CS, CS_err, label):
    # FCN in *unbounded* variables
    def fcn_u(u1, u2, u3, u4):
        uvec = [u1, u2, u3, u4]
        rvec = [_u_to_r(uvec[i], *PAR_BOUNDS[PAR_ORDER[i]]) for i in range(4)]
        return chi2(rvec, Q2, W, CS, CS_err)

    # choose a reasonable r-start
    r_start = {"r1": -13.87, "r2": 49.4322, "rp1": -8.09425, "rp2": 15.9134}

    # map r-start -> u-start ***WITH u1..u4 KEYS***
    u_vals  = [_r_to_u(r_start[n], *PAR_BOUNDS[n]) for n in PAR_ORDER]
    u_start = {"u1": u_vals[0], "u2": u_vals[1], "u3": u_vals[2], "u4": u_vals[3]}

    m = Minuit(fcn_u, **u_start)
    m.errordef = Minuit.LEAST_SQUARES
    m.migrad(ncall=20000)
    try:
        m.hesse()
    except Exception:
        pass

    # Map fitted u* back to r*, and (optionally) propagate 1σ errors
    # --- with this (use u1..u4) ---
    r_hat = {
        name: _u_to_r(float(m.values[f"u{i+1}"]), *PAR_BOUNDS[name])
        for i, name in enumerate(PAR_ORDER)
    }

    deriv = {
        name: 0.5*(PAR_BOUNDS[name][1] - PAR_BOUNDS[name][0]) *
              (1.0 - np.tanh(float(m.values[f"u{i+1}"]))**2)
        for i, name in enumerate(PAR_ORDER)
    }

    r_err = {}
    for i, name in enumerate(PAR_ORDER):
        try:
            r_err[name] = abs(deriv[name]) * float(m.errors[f"u{i+1}"])
        except Exception:
            r_err[name] = float("nan")


    print(f"\n==== Fit results for {label} ====")
    ndata = len(Q2); dof = max(1, ndata - len(PAR_ORDER))
    for n in PAR_ORDER:
        print(f"{n} = {r_hat[n]:.6g} ± {r_err[n]:.6g}")
    print(f"chi2: {m.fval:.6g}  ndf: {dof}  chi2/ndf: {m.fval/dof:.6g}  chi2/N: {m.fval/ndata:.6g}")

    # hand back Minuit plus best chi2/ndf, but also the mapped r* (you’ll need these for plotting)
    return m, (m.fval/dof), r_hat, r_err


# ---------------------------------------------------
# Minimal plotting helpers (no SciPy/pandas)
def ensure_dirs():
    os.makedirs("results_norm_4Par/coverage", exist_ok=True)
    os.makedirs("results_norm_4Par/q2_slices", exist_ok=True)
    os.makedirs("results_norm_4Par/w_slices", exist_ok=True)
    os.makedirs("results_norm_4Par/global/q2_slices", exist_ok=True)
    os.makedirs("results_norm_4Par/global/w_slices", exist_ok=True)
    os.makedirs("results_norm_4Par/global/predictive_plots/q2_slices", exist_ok=True)
    os.makedirs("results_norm_4Par/global/glob_search", exist_ok=True)
    os.makedirs("results_norm_4Par/global/glob_search/q2_slices", exist_ok=True)
    os.makedirs("results_norm_4Par/parameters/q2_sliced", exist_ok=True)
    os.makedirs("results_norm_4Par/parameters/w_sliced", exist_ok=True)

def _make_grid(a, b, n):
    """Return n-point linspace clipped to a<b; if invalid, return a single-point array."""
    a = float(a); b = float(b)
    if b <= a:
        return np.array([a], dtype=float)
    return np.linspace(a, b, int(max(1, n)))

def plot_coverage(W, Q2):
    plt.figure(figsize=(6,5))
    plt.plot(W, Q2, marker="x", linestyle="none")
    plt.xlabel("W [GeV]")
    plt.ylabel(r"$Q^2$ [GeV$^2$]")
    plt.title("Phase-space coverage (data points)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results_norm_4Par/coverage/coverage.png", dpi=150)
    plt.close()

def plot_slice_W(Q2val, W_slice, CS_slice, ERR_slice, params, outpath, chi2ndf, fit_type):
    # data
    idx = np.argsort(W_slice)
    Wp   = W_slice[idx]
    CSp  = CS_slice[idx]
    ERRp = ERR_slice[idx]
    
    # model on a fine W-grid within both the slice data range and global bounds
    lo = max(Wp.min(), W_MIN)
    hi = min(Wp.max(), W_MAX)
    Wfine = _make_grid(lo, hi, RES_N)
    Q2rep = np.full_like(Wfine, float(Q2val))
    r1,r2,rp1,rp2 = params

    # individual contributions + total
    t1, t2, model_fine = sigma_components(Q2rep, Wfine, r1,r2,rp1,rp2)

    plt.figure(figsize=(6,4))
    plt.errorbar(Wp, CSp, yerr=ERRp, fmt="o", ms=3, lw=1, label="data")
    plt.plot(Wfine, model_fine, "-", lw=2, label=f"model (χ²/ndf={chi2ndf:.3g})")
    plt.plot(Wfine, t1, "--", lw=1.6, label="1π-contr.")
    plt.plot(Wfine, t2, "-.", lw=1.6, label="2π-contr.")
    # Overlay PDF predictions (magenta; dashed for higher Ee, dotted for lower Ee)
    pdf_curves = _load_pdf_curves_for_q2(Q2val, W_MAX, W_MIN)  # or W_CUTOFF if that's your global
    if pdf_curves:
        emax = max(e for (_, _, e) in pdf_curves)
        for (Wtab, XStab, Ee) in pdf_curves:
            ls = "--" if Ee == emax else ":"
            plt.plot(Wtab, XStab, linestyle=ls, color="magenta", lw=1.8,
                     label=f"PDF (Ee={Ee:g} GeV)")
    plt.xlabel("W [GeV]")
    plt.ylabel(r"$\sigma_{\text{incl.}} \; \left[ \frac{\mu b}{\text{GeV}^{3}} \right]$")
    plt.title(f"{fit_type}: W-distribution @ Q2={Q2val:.3f} GeV^2")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    _ensure_parent_dir(outpath)
    plt.savefig(outpath, dpi=150)
    plt.close()

def pred_plot_slice_W(Q2val, params, outpath, chi2ndf_glob, iEe, fit_type):
    # data
    
    # model on a fine W-grid within both the slice data range and global bounds
    # lo = max(Wp.min(), W_MIN)
    # hi = min(Wp.max(), W_MAX)
    Wfine = _make_grid(W_MIN, W_MAX, RES_N)
    Q2rep = np.full_like(Wfine, float(Q2val))
    r1,r2,rp1,rp2 = params

    # use the prediction-aware components:
    t1, t2, model_fine = sigma_components_pred(
        Q2rep, Wfine, iEe, r1,r2,rp1,rp2
        )

    plt.figure(figsize=(6,4))
    plt.plot(Wfine, model_fine, "-", color='orange', lw=2, label=f"model (χ²/ndf={chi2ndf_glob:.3g})")
    plt.plot(Wfine, t1, "--", color='green', lw=1.6, label="1π-contr.")
    plt.plot(Wfine, t2, "-.", color='red', lw=1.6, label="2π-contr.")
    # Overlay PDF predictions (magenta; dashed for higher Ee, dotted for lower Ee)
    pdf_curves = _load_pdf_curves_for_q2(Q2val, W_MAX, W_MIN)  # or W_CUTOFF if that's your global
    if pdf_curves:
        emax = max(e for (_, _, e) in pdf_curves)
        for (Wtab, XStab, Ee) in pdf_curves:
            ls = "--" if Ee == emax else ":"
            plt.plot(Wtab, XStab, linestyle=ls, color="magenta", lw=1.8,
                     label=f"PDF (Ee={Ee:g} GeV)")
    plt.xlabel("W [GeV]")
    plt.ylabel(r"$\sigma_{\text{incl.}} \; \left[ \frac{\mu b}{\text{GeV}^{3}} \right]$")
    plt.title(f"{fit_type}: predicted W-distribution @ Q2={Q2val:.3f} GeV^2")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    _ensure_parent_dir(outpath)
    plt.savefig(outpath, dpi=150)
    plt.close()   

def plot_slice_Q2(Wval, Q2_slice, CS_slice, ERR_slice, params, outpath, chi2ndf, fit_type):
    # data
    idx = np.argsort(Q2_slice)
    Q2p  = Q2_slice[idx]
    CSp  = CS_slice[idx]
    ERRp = ERR_slice[idx]
    
    # model on a fine Q2-grid within both the slice data range and global bounds
    lo = max(Q2p.min(), Q2_MIN)
    hi = min(Q2p.max(), Q2_MAX)
    Q2fine = _make_grid(lo, hi, RES_N)
    Wrep   = np.full_like(Q2fine, float(Wval))
    r1,r2,rp1,rp2 = params

    # individual contributions + total
    t1, t2, model_fine = sigma_components(Q2fine, Wrep, r1,r2,rp1,rp2)

    plt.figure(figsize=(6,4))
    plt.errorbar(Q2p, CSp, yerr=ERRp, fmt="o", ms=3, lw=1, label="data")
    plt.plot(Q2fine, model_fine, "-", lw=2, label=f"model (χ²/ndf={chi2ndf:.3g})")
    plt.plot(Q2fine, t1, "--", lw=1.6, label="1π-contr.")
    plt.plot(Q2fine, t2, "-.", lw=1.6, label="2π-contr.")
    plt.xlabel(r"$Q^2$ [GeV$^2$]")
    plt.ylabel(r"$\sigma_{\text{incl.}} \; \left[ \frac{\mu b}{\text{GeV}^{3}} \right]$")
    plt.title(f"{fit_type}: Q2-distribution @ W={Wval:.3f} GeV")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    _ensure_parent_dir(outpath)
    plt.savefig(outpath, dpi=150)
    plt.close()

def run_global_min_search():
    """
    Stage (1): sample N_SAMPLING points in the 8-dimensional 'box' → calc. chi2 once for each.
    Stage (2): take N_SIMPLEX best → run Minuit.simplex().
    Stage (3): from simplex outputs pick N_MIGRAD best distinct → run MIGRAD for all of them.
    Returns: (best_minuit, best_chi2_over_ndf) and writes a JSON summary.
    """
    os.makedirs("results_norm_4Par/global/glob_search", exist_ok=True)
    t_all = time.time()

    # --- (1) LHS sampling & single chi2 ---
    t1 = time.time()
    seeds = _lhs_uniform(N_SAMPLING, PAR_BOUNDS)
    chi2_vals = np.array([_chi2_only(seeds[i, :]) for i in range(N_SAMPLING)], dtype=float)
    idx_best = np.argsort(chi2_vals)[:N_SIMPLEX]
    seeds_best = seeds[idx_best]
    chi2_best  = chi2_vals[idx_best]

    # Collect meta for JSON
    meta_simplex = []
    meta_migrad  = []

    # --- (2) run simplex from top N_SIMPLEX seeds ---
    simplex_outputs = []
    for i, theta0 in enumerate(seeds_best):
        # build Minuit at seed
        kw = {name: float(theta0[j]) for j, name in enumerate(PAR_ORDER)}

        def fcn_u(u1, u2, u3, u4):
            rvec = [_u_to_r(u, *PAR_BOUNDS[name]) for u, name in zip((u1,u2,u3,u4), PAR_ORDER)]
            return chi2(rvec, Q2_exp, W_exp, CS_exp, CS_tot_err)

        # map r-seed -> u-seed, BUT name the keys u1..u4
        u_seed_vals = [_r_to_u(kw[name], *PAR_BOUNDS[name]) for name in PAR_ORDER]
        u_start = {"u1": u_seed_vals[0], "u2": u_seed_vals[1], "u3": u_seed_vals[2], "u4": u_seed_vals[3]}

        m = Minuit(fcn_u, **u_start)
        m.errordef = Minuit.LEAST_SQUARES   

        m.simplex(ncall=10000)
        theta_fin_u = np.array([float(m.values[f"u{i+1}"]) for i in range(4)], dtype=float)
        chi2_fin    = float(m.fval)
        simplex_outputs.append({"chi2": chi2_fin, "params": theta_fin_u})

        # if you want to keep a readable record in JSON:
        simplex_r = {
            name: _u_to_r(float(m.values[f"u{i+1}"]), *PAR_BOUNDS[name])
            for i, name in enumerate(PAR_ORDER)
        }
        meta_simplex.append({
            "start_params": {n: float(kw[n]) for n in PAR_ORDER},  # these are r-seeds
            "chi2_start": float(chi2_best[i]),
            "simplex_params_u": {f"u{i+1}": float(m.values[f"u{i+1}"]) for i in range(4)},
            "simplex_params_r": {n: float(simplex_r[n]) for n in PAR_ORDER},
            "chi2_simplex": chi2_fin
        })

    # --- (3) pick N_MIGRAD best distinct, then MIGRAD+HESSE ---
    distinct = _distinct_top_k(simplex_outputs, N_MIGRAD)
    best_minuit = None
    best_chi2_over_ndf = float("inf")

    for d in distinct:
        # d["params"] are the *u* values (because we stored m.values from the u-FCN)
        uvals = list(map(float, d["params"]))           # [u1,u2,u3,u4]
        u_start = {"u1": uvals[0], "u2": uvals[1], "u3": uvals[2], "u4": uvals[3]}
        
        def fcn_u(u1, u2, u3, u4):
            rvec = [_u_to_r(u, *PAR_BOUNDS[name]) for u, name in zip((u1,u2,u3,u4), PAR_ORDER)]
            return chi2(rvec, Q2_exp, W_exp, CS_exp, CS_tot_err)
        
        m = Minuit(fcn_u, **u_start)
        m.errordef = Minuit.LEAST_SQUARES

        m.migrad(ncall=20000)
        # ensure cov/err
        def _has_good_cov(m):
            cov = m.covariance
            if cov is None:
                return False
            # iminuit Matrix has `has_accurate`; also ensure finite numbers
            try:
                ok_acc = getattr(cov, "has_accurate", False)
                cov_np = np.asarray(cov)
                ok_fin = np.all(np.isfinite(cov_np))
            except Exception:
                ok_acc, ok_fin = False, False
            return bool(m.valid and m.fmin.is_valid and ok_acc and ok_fin)


        # 1) Try fast Hessian
        m.hesse()   # computes covariance by second derivatives

        if not _has_good_cov(m):
            # 2) Try a more robust pass
            m.strategy = 2              # slower, more robust derivatives
            m.migrad(ncall=40000)       # extra passes
            m.hesse()

        # 3) As a last resort, MINOS for the few parameters you care most about
        if not _has_good_cov(m):
            for p in m.parameters:      # or a subset
                try:
                    m.minos(p)          # one-sided profile errors; slower but robust
                except Exception:
                    pass    

        ndata = len(Q2_exp)
        dof   = max(1, ndata - len(PAR_ORDER))
        chi2_over_ndf = float(m.fval / dof)

        print("\n--- MIGRAD candidate result ---")
        print("Fit only ratios: r1 := c2/c1 & r2 := c3/c1")

        # map u* → r* for reporting
        r_hat_m = {name: _u_to_r(float(m.values[f"u{i+1}"]), *PAR_BOUNDS[name])
                   for i, name in enumerate(PAR_ORDER)}

        # dr/du = (hi-lo)/2 * (1 - tanh(u)^2)
        r_err_m = {}
        for i, name in enumerate(PAR_ORDER):
            u = float(m.values[f"u{i+1}"])
            jac = 0.5*(PAR_BOUNDS[name][1] - PAR_BOUNDS[name][0]) * (1.0 - np.tanh(u)**2)
            try:
                r_err_m[name] = abs(jac) * float(m.errors[f"u{i+1}"])
            except Exception:
                r_err_m[name] = float("nan")

        for name in PAR_ORDER:
            print(f"{name} = {r_hat_m[name]:.6g} ± {r_err_m[name]:.6g}")

        ndata = len(Q2_exp); dof = max(1, ndata - len(PAR_ORDER))
        print(f"chi2: {m.fval:.6g}  ndf: {dof}  chi2/ndf: {m.fval/dof:.6g}")


        # stash meta
        cov = m.covariance
        cov_list  = _matrix_to_list(cov)
        try:
            corr = cov.correlation()
            corr_list = np.asarray(corr).tolist()
        except Exception:
            corr_list = None

        start_r = {
            name: _u_to_r(float(u_start[f"u{i+1}"]), *PAR_BOUNDS[name])
            for i, name in enumerate(PAR_ORDER)
        }

        meta_migrad.append({
            "start_params": {n: _clean_num(start_r[n]) for n in PAR_ORDER},
            "chi2_start": _clean_num(d["chi2"]),
            "final_params": {n: _clean_num(r_hat_m[n]) for n in PAR_ORDER},
            "errors": {n: _clean_num(r_err_m[n]) for n in PAR_ORDER},
            "chi2": _clean_num(m.fval),
            "ndf": int(dof),
            "chi2_over_ndf": _clean_num(chi2_over_ndf),
            "covariance": cov_list,
            "correlation": corr_list,
        })


        if chi2_over_ndf < best_chi2_over_ndf:
            best_chi2_over_ndf = chi2_over_ndf
            best_minuit = m

    # --- Write JSON summary ---
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "N_SAMPLING": int(N_SAMPLING),
        "N_SIMPLEX": int(N_SIMPLEX),
        "N_MIGRAD": int(N_MIGRAD),
        "PAR_ORDER": PAR_ORDER,
        "PAR_BOUNDS": PAR_BOUNDS,
        "stage1_best_preview": [{"chi2": float(chi2_best[i]),
                                 "params": {PAR_ORDER[j]: float(seeds_best[i, j]) for j in range(len(PAR_ORDER))}}
                                for i in range(len(seeds_best))],
        "simplex_runs": meta_simplex,
        "migrad_runs": meta_migrad,
        "total_runtime_s": float(time.time()-t_all),
    }
    with open("results_norm_4Par/global/glob_search/search_meta.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Return the winner to use for plots
    return best_minuit, best_chi2_over_ndf



def _print_correlation_matrix(m, title="Correlation matrix"):
    cov = m.covariance
    if cov is None:
        try:
            m.hesse()  # ensure we have a covariance
            cov = m.covariance
        except Exception:
            cov = None
    if cov is None:
        print(f"\n{title}: (not available)")
        return

    corr = cov.correlation()  # numpy array
    names = list(m.parameters)
    w = max(6, max(len(n) for n in names) + 1)

    print(f"\n{title} (parameters order: {', '.join(names)})")
    # header
    print(" " * w + "".join(f"{n:>{w}s}" for n in names))
    # rows
    for i, ni in enumerate(names):
        row = "".join(f"{corr[i, j]:>{w}.3f}" for j in range(len(names)))
        print(f"{ni:>{w}s}{row}")


def _plot_param_series(xvals, yvals, yerrs, xlabel, par_label, outpng, title_tag):
    idx = np.argsort(xvals)
    x = np.asarray(xvals, float)[idx]
    y = np.asarray(yvals, float)[idx]
    e = None if yerrs is None else np.asarray(yerrs, float)[idx]

    plt.figure(figsize=(6,4))
    if e is None:
        plt.plot(x, y, "o-", lw=1.5, ms=4)
    else:
        plt.errorbar(x, y, yerr=e, fmt="o-", lw=1.5, ms=4)
    plt.xlabel(xlabel)
    plt.ylabel(par_label)
    plt.title(title_tag)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    _ensure_parent_dir(outpng)
    plt.savefig(outpng, dpi=150)
    plt.close()    

# ---------------------------------------------------
if __name__ == "__main__":
    t0 = time.time()
    ensure_dirs()

    # (0) Phase-space coverage
    plot_coverage(W_exp, Q2_exp)

    # containers to reuse for global-plotting later
    q2_fit_params = {}  # Q2 -> tuple(alpha,beta,c1,c2,c3,cp1,cp2,cp3)
    w_fit_params  = {}  # W  -> tuple(...)

    # NEW: also keep 1σ errors (if available from HESSE)
    q2_fit_errors = {}      # Q2 -> (σ_alpha,σ_beta,σ_c1,...,σ_cp3)
    w_fit_errors  = {}      # W  -> (...)


    # (i) Global fit via multi-start search (LHS → simplex → distinct top-K → MIGRAD)
    mglob, chi2ndf_glob = run_global_min_search()
    _print_correlation_matrix(mglob, title="Global fit: parameter correlation-matrix")
    glob_params = tuple(
        _u_to_r(float(mglob.values[f"u{i+1}"]), *PAR_BOUNDS[PAR_ORDER[i]])
        for i in range(4)
    )



    for Q2Val in np.unique(Q2_exp):
        sel = (Q2_exp == Q2Val)
        outpng = f"results_norm_4Par/global/glob_search/q2_slices/Wdist_Q2_{Q2Val:.3f}_GLOBAL.png"
        plot_slice_W(Q2Val, W_exp[sel], CS_exp[sel], CS_tot_err[sel],
                     glob_params, outpng, chi2ndf_glob, "Global fit")

    for WVal in np.unique(W_exp):
        sel = (W_exp == WVal)
        outpng = f"results_norm_4Par/global/glob_search/w_slices/Q2dist_W_{WVal:.3f}_GLOBAL.png"
        plot_slice_Q2(WVal, Q2_exp[sel], CS_exp[sel], CS_tot_err[sel],
                      glob_params, outpng, chi2ndf_glob, "Global fit")

    # When making predictions, choose iEe and pass it in
    for Q2Pr in Q2_PRED:
        outpng = f"results_norm_4Par/global/glob_search/predictive_plots/q2_slices/Wdist_Q2_{float(Q2Pr):.3f}_GLOB_PREDICTION.png"
        iEe = choose_iEe_for_Q2(float(Q2Pr))
        pred_plot_slice_W(Q2Pr, glob_params, outpng, chi2ndf_glob, iEe, "Global fit")   


    # (ii) Global fit, all params starting at 1.0
    mglobII, chi2ndf_globII, rhat_globII, rerr_globII = run_fit(
                        Q2_exp, W_exp, CS_exp, CS_tot_err, "Global (all Q2,W)"
                        )
    _print_correlation_matrix(mglobII, title="Global fit: parameter correlation-matrix")
    glob_paramsII = tuple(rhat_globII[n] for n in PAR_ORDER)

    for Q2Val in np.unique(Q2_exp):
        sel = (Q2_exp == Q2Val)
        outpng = f"results_norm_4Par/global/q2_slices/Wdist_Q2_{Q2Val:.3f}_GLOBAL.png"
        plot_slice_W(Q2Val, W_exp[sel], CS_exp[sel], CS_tot_err[sel],
                     glob_paramsII, outpng, chi2ndf_globII, "Global fit")

    for WVal in np.unique(W_exp):
        sel = (W_exp == WVal)
        outpng = f"results_norm_4Par/global/w_slices/Q2dist_W_{WVal:.3f}_GLOBAL.png"
        plot_slice_Q2(WVal, Q2_exp[sel], CS_exp[sel], CS_tot_err[sel],
                      glob_paramsII, outpng, chi2ndf_globII, "Global fit")

    # When making predictions, choose iEe and pass it in
    for Q2Pr in Q2_PRED:
        outpng = f"results_norm_4Par/global/predictive_plots/q2_slices/Wdist_Q2_{float(Q2Pr):.3f}_GLOB_PREDICTION.png"
        iEe = choose_iEe_for_Q2(float(Q2Pr))
        pred_plot_slice_W(Q2Pr, glob_paramsII, outpng, chi2ndf_globII, iEe, "Global fit")       

    print("\nTotal runtime: %.2f s" % (time.time()-t0))
