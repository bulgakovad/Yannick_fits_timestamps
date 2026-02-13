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
N_SAMPLING = 10000
N_SIMPLEX  = 3000
N_MIGRAD   = 10
IntAlpha = [0.05,50.0]
IntN     = [0.025,10.0]
IntGam   = [-10.0,-0.005]
IntBeta  = [0.05,50.0]
IntNPr   = [0.025,10.0]
IntGamPr = [-10.0,-0.005]
IntC1    = [-500.0,500.0]
IntC2    = [-500.0,500.0]
IntC3    = [-500.0,500.0]
IntCP1   = [-500.0,500.0]
IntCP2   = [-500.0,500.0]
IntCP3   = [-500.0,500.0]
# ---------------------------------------------------
# Plot sampling controls (global "knobs")
RES_N = 350           # number of equidistant sample points on each axis
Q2_MIN, Q2_MAX = 2.5, 20.0   # plotting range for Q2
W_MIN,  W_MAX  = 1.08, 2.0  # plotting range for W
# ---------------------------------------------------
Q2_PRED = [11.25,20.0,22.5,25.0,30.0] # Q2-array fro sampling of model-function for "predictive" plots
# ---------------------------------------------------

# --- ModelB integration (NEW) ---
MODEL_NAME = "AlphaInv_Qn_Exp_ModelB"   # tag for outputs
PDF_BASE_MODELB = "xsecs_tables/pdf_xsecs_ModelB"  # new directory for ModelB files
# Q2 values for which we add pseudo-data (must match available files)
MODELB_Q2_LIST = [12.0, 14.0, 16.0, 18.0]
# Map beam-energy (GeV) → iEe code used by sigma_components_pred
EE_TO_iEe = {10.6: 1, 15.0: 2, 22.0: 3}

# --- quick experiment knob: scale ONLY pseudo-data errors ---
PSEUDO_ERROR_SCALE = 4.0  # e.g., 2.0 halves the weight (since weight ~ 1/err^2)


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

# --- Common W binning used in original fit (NEW) ---
# Use the unique W values present in the real-data after the W<=2.0 cut
W_common = np.unique(W_exp)

# --- Relative error fractions per W from real data (NEW) ---
# error_fract[W] = average over Q2 of sqrt(stat^2+sys^2)/value  at that W
# We already have CS_tot_err and CS_exp for (Q2_exp, W_exp)
error_fract = {}
for wval in W_common:
    m = (W_exp == wval) & np.isfinite(CS_exp) & (CS_exp != 0.0) & np.isfinite(CS_tot_err)
    if not np.any(m):
        continue
    rel = np.abs(CS_tot_err[m] / CS_exp[m])
    # guard: drop crazy entries, then average
    rel = rel[np.isfinite(rel) & (rel >= 0)]
    if rel.size:
        error_fract[wval] = float(np.mean(rel))
# fallback for any W missing: use global mean
if len(error_fract) < len(W_common):
    global_rel = float(np.mean([v for v in error_fract.values()])) if error_fract else 0.2
    for wval in W_common:
        if wval not in error_fract:
            error_fract[wval] = global_rel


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


# --- Build pseudo-data from ModelB PDF files on the common W binning (NEW) ---
import re

def _parse_q2_E_from_relpath(relpath: str):
    # expects like ".../pdf_xsecs_Q2=12_E=15.dat"
    m = re.search(r"Q2=([\d\.]+)_E=([\d\.]+)\.dat$", relpath)
    if not m:
        return None, None
    q2 = float(m.group(1))
    Ee = float(m.group(2))
    return q2, Ee

def build_modelB_pseudodata():
    Q2_pseudo, W_pseudo, CS_pseudo, ERR_pseudo, IEE_pseudo = [], [], [], [], []

    # Reuse your PDF_CURVE_FILES index, but load from ModelB dir and (W, XS=TMC_HT) cols
    for q2 in MODELB_Q2_LIST:
        # collect all (Wtab, XS, Ee) curves for this Q2 from ModelB dir
        curvesB = _load_pdf_curves_for_q2_modelB(q2, W_MAX, W_MIN)
        if not curvesB:
            print(f"[ModelB] No curves found for Q2={q2:g} in {PDF_BASE_MODELB}")
            continue

        # If multiple (Ee, relpath) were configured, collect each Ee separately:
        # (Your uploaded files match: 12→15 GeV, 14→15 GeV, 16→22 GeV, 18→22 GeV)
        for (Wtab, XStab, Ee) in curvesB:
            iEe = EE_TO_iEe.get(float(Ee))
            if iEe is None:
                print(f"[ModelB] Beam energy {Ee} GeV not mapped → skipping.")
                continue

            # Interpolate the ModelB XS to our *exact* W binning, but only for W<=2.0
            # (W_common already respects W<=W_CUTOFF)
            cs_interp = np.interp(W_common, Wtab, XStab, left=np.nan, right=np.nan)

            for wval, cs in zip(W_common, cs_interp):
                if not np.isfinite(cs):
                    continue
                err_frac = error_fract.get(wval, 0.2)
                err = abs(err_frac * cs)
                Q2_pseudo.append(q2)
                W_pseudo.append(float(wval))
                CS_pseudo.append(float(cs))
                ERR_pseudo.append(float(err))
                IEE_pseudo.append(int(iEe))

    return (np.array(Q2_pseudo, float),
            np.array(W_pseudo, float),
            np.array(CS_pseudo, float),
            np.array(ERR_pseudo, float),
            np.array(IEE_pseudo, int))

def _combined_arrays_for_scale(scale):
    """Return (Q2_all, W_all, CS_all, CS_err_all, iEe_all) with the pseudo errors
       rebuilt using the given 'scale' (measured-data errors unchanged)."""
    if Q2_p.size:
        ERRp_scaled = ERR_p.copy() / float(PSEUDO_ERROR_SCALE)  # base (unscaled) copy
        ERRp_scaled *= float(scale)                              # apply requested scale
        Q2_all_loc = np.concatenate([Q2_exp, Q2_p])
        W_all_loc  = np.concatenate([W_exp,  W_p ])
        CS_all_loc = np.concatenate([CS_exp, CS_p])
        CS_err_loc = np.concatenate([CS_tot_err, ERRp_scaled])
        iEe_all_loc= np.concatenate([np.full_like(Q2_exp, 1, int), IEE_p])
    else:
        Q2_all_loc, W_all_loc, CS_all_loc, CS_err_loc, iEe_all_loc = Q2_all, W_all, CS_all, CS_err_all, iEe_all
    return Q2_all_loc, W_all_loc, CS_all_loc, CS_err_loc, iEe_all_loc


def _ensure_parent_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


# def _load_pdf_curves_for_q2(q2_val: float, wmax: float, wmin: float):
#     q2_key = float(f"{q2_val:.3f}")
#     curves = []

#     # find files for this Q2 (tolerant match)
#     if q2_key in PDF_CURVE_FILES:
#         files = PDF_CURVE_FILES[q2_key]
#     else:
#         tol = 5e-3
#         matches = [k for k in PDF_CURVE_FILES if abs(k - float(q2_val)) <= tol]
#         if not matches:
#             return []
#         key = min(matches, key=lambda k: abs(k - float(q2_val)))
#         files = PDF_CURVE_FILES[key]

#     # make sure we read from the right directory
#     base_dir = "xsecs_tables/pdf_xsecs_tables"

#     # robust bounds (tiny epsilon to catch float-edge cases)
#     wmin_f = float(wmin)
#     wmax_f = float(wmax)
#     eps = 1e-9

#     for (Ee, relpath) in files:
#         try:
#             path = os.path.join(base_dir, relpath)
#             arr = np.loadtxt(path, skiprows=1, usecols=(1, 2))

#             if arr.ndim == 1:
#                 Wtab = np.array([float(arr[0])], dtype=float)
#                 XStab = np.array([float(arr[1])], dtype=float)
#             else:
#                 Wtab = arr[:, 0].astype(float)
#                 XStab = arr[:, 1].astype(float)

#             # sort, then cut to [wmin, wmax] with epsilon
#             idx = np.argsort(Wtab)
#             Wtab = Wtab[idx]; XStab = XStab[idx]
#             m = (Wtab >= wmin_f - eps) & (Wtab <= wmax_f + eps) & np.isfinite(XStab)
#             Wtab = Wtab[m]; XStab = XStab[m]

#             if Wtab.size:
#                 curves.append((Wtab, XStab, float(Ee)))
#         except Exception as e:
#             print(f"[warn] Could not read PDF table '{relpath}': {e}")
#     return curves

# --- generic loader that supports different base dirs & column selections (NEW) ---
def _load_pdf_curves_for_q2_generic(q2_val: float, wmax: float, wmin: float,
                                    base_dir: str,
                                    usecols=(1, 2)):
    q2_key = float(f"{q2_val:.3f}")
    curves = []

    # tolerant key lookup reusing your PDF_CURVE_FILES dict
    if q2_key in PDF_CURVE_FILES:
        files = PDF_CURVE_FILES[q2_key]
    else:
        tol = 5e-3
        matches = [k for k in PDF_CURVE_FILES if abs(k - float(q2_val)) <= tol]
        if not matches:
            return []
        key = min(matches, key=lambda k: abs(k - float(q2_val)))
        files = PDF_CURVE_FILES[key]

    wmin_f, wmax_f = float(wmin), float(wmax)
    eps = 1e-9

    for (Ee, relpath) in files:
        try:
            path = os.path.join(base_dir, relpath)

            # NEW: if the file doesn't exist (common for ModelB at 10.6 GeV), skip quietly
            if not os.path.exists(path):
                # Only warn for the default tables; stay quiet for ModelB to avoid noise
                if not base_dir.endswith("pdf_xsecs_ModelB"):
                    print(f"[warn] Could not read PDF table '{relpath}' from {base_dir}: {path} not found.")
                continue

            try:
                arr = np.loadtxt(path, usecols=usecols)
            except Exception:
                arr = np.loadtxt(path, usecols=usecols, skiprows=1)
            if arr.ndim == 1:
                Wtab = np.array([float(arr[0])], dtype=float)
                XStab = np.array([float(arr[1])], dtype=float)
            else:
                Wtab = arr[:, 0].astype(float)
                XStab = arr[:, 1].astype(float)

            idx = np.argsort(Wtab)
            Wtab = Wtab[idx]; XStab = XStab[idx]
            m = (Wtab >= wmin_f - eps) & (Wtab <= wmax_f + eps) & np.isfinite(XStab)
            Wtab = Wtab[m]; XStab = XStab[m]

            if Wtab.size:
                curves.append((Wtab, XStab, float(Ee)))
        except Exception as e:
            print(f"[warn] Could not read PDF table '{relpath}' from {base_dir}: {e}")
    return curves

# Preserve your existing behavior (old directory, columns 2&3)
def _load_pdf_curves_for_q2(q2_val, wmax, wmin):
    return _load_pdf_curves_for_q2_generic(q2_val, wmax, wmin,
                                           base_dir="xsecs_tables/pdf_xsecs_tables",
                                           usecols=(1, 2))

# ModelB version (NEW): columns 2 (W) and 4 (TMC_HT_xsection)
def _load_pdf_curves_for_q2_modelB(q2_val, wmax, wmin):
    return _load_pdf_curves_for_q2_generic(q2_val, wmax, wmin,
                                           base_dir=PDF_BASE_MODELB,
                                           usecols=(1, 3))


# --- Build ModelB pseudo-data on common W grid (NEW) ---
Q2_p, W_p, CS_p, ERR_p, IEE_p = build_modelB_pseudodata()

# scale ONLY pseudo-data errors
if ERR_p.size and PSEUDO_ERROR_SCALE != 1.0:
    ERR_p *= float(PSEUDO_ERROR_SCALE)

# --- Construct beam-energy tag for the *real* data points (assume 10.6 GeV) ---
# If you have mixed Ee in real datasets, replace this with actual tags per point.
iEe_real = np.full_like(Q2_exp, fill_value=1, dtype=int)  # 1→10.6 GeV

# --- Concatenate into one big dataset for the global fit (NEW) ---
Q2_all = np.concatenate([Q2_exp, Q2_p]) if Q2_p.size else Q2_exp
W_all  = np.concatenate([W_exp,  W_p ]) if W_p.size  else W_exp
CS_all = np.concatenate([CS_exp, CS_p]) if CS_p.size else CS_exp
CS_err_all = np.concatenate([CS_tot_err, ERR_p]) if ERR_p.size else CS_tot_err
iEe_all = np.concatenate([iEe_real, IEE_p]) if IEE_p.size else iEe_real

print(f"[ModelB] Added {Q2_p.size} pseudo-points; total N={Q2_all.size}.")


# Utilities for global minimum-search:
# Pack bounds and parameter order once
PAR_ORDER = ["alpha", "n", "gamma", "beta", "nPr", "gammaPr","c1","c2","c3","cp1","cp2","cp3"]
PAR_BOUNDS = {
    "alpha"  : tuple(IntAlpha),
    "n"      : tuple(IntN),
    "gamma"  : tuple(IntGam),
    "beta"   : tuple(IntBeta),
    "nPr"    : tuple(IntNPr),
    "gammaPr": tuple(IntGamPr),
    "c1"     : tuple(IntC1),
    "c2"     : tuple(IntC2),
    "c3"     : tuple(IntC3),
    "cp1"    : tuple(IntCP1),
    "cp2"    : tuple(IntCP2),
    "cp3"    : tuple(IntCP3),
}
# Distinctness control for step (3): minimal normalized distance in parameter space
DIST_MIN_FRAC = 0.15  # 15% of each parameter's range (tweak if needed)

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
    return chi2(theta, Q2_all, W_all, CS_all, CS_err_all, iEe_all)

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

def _exp_q2_lorentz(Q2, A, n, gamma):
    """
    e^{gamma*(Q2-Q0)} * (A^(2n)) / (A^2 + (Q2-Q0)^2)^n
    """
    dQ = np.asarray(Q2, float) - float(ANCHOR_Q2)
    A  = float(A)
    n  = float(n)
    g  = float(gamma)
    denom = (A*A + dQ*dQ)**n
    # guard tiny denom
    denom = np.where(denom <= 0.0, np.finfo(float).tiny, denom)
    return np.exp(g * dQ) * (A**(2.0*n)) / denom


def sigma_model(Q2, W, alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3):
    """
    Evaluate sigma = [F2(Q2)/F2(Q0^2)]*sigma_ANL_1pi + [F2'(Q2)/F2'(Q0^2)]*sigma_ANL_2pi
    using the batched Fortran wrapper. This enforces F2(...)=1 at Q2=ANCHOR_Q2.
    """
    Q2arr = np.atleast_1d(Q2).astype(float)
    Warr  = np.atleast_1d(W).astype(float)
    N     = len(Q2arr)

    # F2 at Q^2
    F2_1_Q, F2_2_Q = F2model.f2_eval_both_batch(
        N, Q2arr, Warr,
        np.array([c1,c2,c3], dtype=float),
        np.array([cp1,cp2,cp3], dtype=float),
        3
    )
    # F2 at anchor Q0^2 (same W grid)
    Q2_anchor = np.full(N, float(ANCHOR_Q2), dtype=float)
    F2_1_Q0, F2_2_Q0 = F2model.f2_eval_both_batch(
        N, Q2_anchor, Warr,
        np.array([c1,c2,c3], dtype=float),
        np.array([cp1,cp2,cp3], dtype=float),
        3
    )
    # guard against tiny denominators
    F2_1_Q0 = np.where(np.abs(F2_1_Q0) < TINY_F2, TINY_F2, F2_1_Q0)
    F2_2_Q0 = np.where(np.abs(F2_2_Q0) < TINY_F2, TINY_F2, F2_2_Q0)

    F2_1_norm = _exp_q2_lorentz(Q2, alpha, n, gamma) * (F2_1_Q / F2_1_Q0)
    F2_2_norm = _exp_q2_lorentz(Q2, beta, nPr, gammaPr) * (F2_2_Q / F2_2_Q0)

    # Interpolate anchor σ at requested W
    sig1Pi = np.interp(Warr, W_anchor, sigma_1Pi_anchor)
    sig2Pi = np.interp(Warr, W_anchor, sigma_2Pi_anchor)

    return F2_1_norm * sig1Pi + F2_2_norm * sig2Pi


# --- Energy-aware batched evaluation (NEW) ---
def sigma_model_Eaware(Q2, W, iEe, alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3):
    """
    Like sigma_model, but selects ANL (1π,2π) anchor tables per data-point via iEe.
    iEe: integer array (1→10.6 GeV, 2→15.0 GeV, 3→22.0 GeV).
    We group by iEe to keep calls vectorized.
    """
    Q2 = np.asarray(Q2, float); W = np.asarray(W, float); iEe = np.asarray(iEe, int)
    out = np.empty_like(Q2, dtype=float)

    for code in (1, 2, 3):
        m = (iEe == code)
        if not np.any(m):
            continue
        # reuse your prediction-aware components for correct ANL tables
        t1, t2, tot = sigma_components_pred(Q2[m], W[m], int(code),
                                            alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3)
        out[m] = tot
    return out



# Utility: break model cross-section up into 1-Pion and 2-Pion components (parametrization normalized at anchor-point)
def sigma_components(Q2, W, alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3):
    """
    Return (1π term, 2π term, total) with F2 factors normalized at Q2=ANCHOR_Q2.
    """
    Q2arr = np.atleast_1d(Q2).astype(float)
    Warr  = np.atleast_1d(W).astype(float)
    N     = len(Q2arr)

    # F2 at Q^2
    F2_1_Q, F2_2_Q = F2model.f2_eval_both_batch(
        N, Q2arr, Warr,
        np.array([c1,c2,c3], dtype=float),
        np.array([cp1,cp2,cp3], dtype=float),
        3
    )
    # F2 at anchor
    Q2_anchor = np.full(N, float(ANCHOR_Q2), dtype=float)
    F2_1_Q0, F2_2_Q0 = F2model.f2_eval_both_batch(
        N, Q2_anchor, Warr,
        np.array([c1,c2,c3], dtype=float),
        np.array([cp1,cp2,cp3], dtype=float),
        3
    )
    F2_1_Q0 = np.where(np.abs(F2_1_Q0) < TINY_F2, TINY_F2, F2_1_Q0)
    F2_2_Q0 = np.where(np.abs(F2_2_Q0) < TINY_F2, TINY_F2, F2_2_Q0)

    F2_1_norm = _exp_q2_lorentz(Q2, alpha, n, gamma) * (F2_1_Q / F2_1_Q0)
    F2_2_norm = _exp_q2_lorentz(Q2, beta, nPr, gammaPr) * (F2_2_Q / F2_2_Q0)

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
def sigma_components_pred(Q2, W, iEe, alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3):
    """
    Return (1π term, 2π term, total) with F2 factors normalized at Q2=ANCHOR_Q2.
    """
    Q2arr = np.atleast_1d(Q2).astype(float)
    Warr  = np.atleast_1d(W).astype(float)
    N     = len(Q2arr)

    # F2 at Q^2
    F2_1_Q, F2_2_Q = F2model.f2_eval_both_batch(
        N, Q2arr, Warr,
        np.array([c1,c2,c3], dtype=float),
        np.array([cp1,cp2,cp3], dtype=float),
        3
    )
    # F2 at anchor
    Q2_anchor = np.full(N, float(ANCHOR_Q2), dtype=float)
    F2_1_Q0, F2_2_Q0 = F2model.f2_eval_both_batch(
        N, Q2_anchor, Warr,
        np.array([c1,c2,c3], dtype=float),
        np.array([cp1,cp2,cp3], dtype=float),
        3
    )
    F2_1_Q0 = np.where(np.abs(F2_1_Q0) < TINY_F2, TINY_F2, F2_1_Q0)
    F2_2_Q0 = np.where(np.abs(F2_2_Q0) < TINY_F2, TINY_F2, F2_2_Q0)

    F2_1_norm = _exp_q2_lorentz(Q2, alpha, n, gamma) * (F2_1_Q / F2_1_Q0)
    F2_2_norm = _exp_q2_lorentz(Q2, beta, nPr, gammaPr) * (F2_2_Q / F2_2_Q0)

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


# ---------------------------------------------------
# --- modify chi2 to accept optional iEe array (NEW) ---
def chi2(params, Q2, W, CS, CS_err, iEe=None):
    alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3 = params
    if iEe is None:
        model_vals = sigma_model(Q2, W, alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3)
    else:
        model_vals = sigma_model_Eaware(Q2, W, iEe, alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3)
    resid = (CS - model_vals)/CS_err
    return np.sum(resid**2)


# --- chi2 splits for explicit arrays (measured vs pseudo) ---
def chi2_contribs(params,
                  Q2_real, W_real, CS_real, ERR_real,
                  Q2_pseudo, W_pseudo, CS_pseudo, ERR_pseudo, IEE_pseudo):
    iEe_real = np.full_like(Q2_real, 1, int)
    c2_real  = chi2(params, Q2_real, W_real, CS_real, ERR_real, iEe_real)
    c2_pseud = 0.0
    if Q2_pseudo is not None and Q2_pseudo.size:
        c2_pseud = chi2(params, Q2_pseudo, W_pseudo, CS_pseudo, ERR_pseudo, IEE_pseudo)
    dof_real = max(1, len(Q2_real)   - len(PAR_ORDER))
    n_pseudo = max(1, len(Q2_pseudo)) if (Q2_pseudo is not None and Q2_pseudo.size) else 1
    return (float(c2_real), int(dof_real)), (float(c2_pseud), int(n_pseudo))

# --- one warm-started refinement at a given scale (no LHS/simplex) ---
def refine_at_scale(scale, start_params):
    # scale only pseudo errors; rebuild combined arrays locally
    if Q2_p.size:
        ERRp = ERR_p.copy() / float(PSEUDO_ERROR_SCALE)  # back to unscaled base
        ERRp *= float(scale)                              # apply new scale
        Q2_all_loc = np.concatenate([Q2_exp, Q2_p])
        W_all_loc  = np.concatenate([W_exp,  W_p ])
        CS_all_loc = np.concatenate([CS_exp, CS_p])
        CS_err_loc = np.concatenate([CS_tot_err, ERRp])
        iEe_all_loc= np.concatenate([np.full_like(Q2_exp, 1, int), IEE_p])
    else:
        # no pseudo points case (degenerate)
        Q2_all_loc, W_all_loc, CS_all_loc, CS_err_loc, iEe_all_loc = Q2_all, W_all, CS_all, CS_err_all, iEe_all

    def fcn_local(alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3):
        theta = np.array([alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3], float)
        return chi2(theta, Q2_all_loc, W_all_loc, CS_all_loc, CS_err_loc, iEe_all_loc)

    # warm start from provided params
    x0 = {name: float(start_params[i]) for i, name in enumerate(PAR_ORDER)}
    m  = Minuit(fcn_local, **x0)
    for name in PAR_ORDER:
        m.limits[name] = PAR_BOUNDS[name]
    m.errordef = Minuit.LEAST_SQUARES
    m.strategy = 1
    m.migrad(ncall=8000)
    try: m.hesse()
    except Exception: pass

    best = tuple(m.values[name] for name in PAR_ORDER)
    ndf  = max(1, len(Q2_all_loc) - len(PAR_ORDER))
    chi2_over_ndf = float(m.fval/ndf)

    # split χ² using the same scale
    if Q2_p.size:
        ERRp_used = ERR_p.copy() / float(PSEUDO_ERROR_SCALE) * float(scale)
    else:
        ERRp_used = ERR_p
    (c2r, dofr), (c2p, Np) = chi2_contribs(best, Q2_exp, W_exp, CS_exp, CS_tot_err,
                                           Q2_p,   W_p,   CS_p,   ERRp_used, IEE_p)
    return {
        "scale": float(scale),
        "params": {k: float(m.values[k]) for k in PAR_ORDER},
        "errors": {k: _get_err(m, k) for k in PAR_ORDER},
        "chi2_total": float(m.fval),
        "ndf_total": int(ndf),
        "chi2_over_ndf": chi2_over_ndf,
        "chi2_real": float(c2r), "dof_real": int(dofr),
        "chi2_pseudo": float(c2p), "N_pseudo": int(Np)
    }

# --- pick sweet spot by balancing normalized contributions ---
def pick_sweet(results):
    # Use |(χ²_real/dof_real) - (χ²_pseudo/N_pseudo)| as balance metric; tie-break by total χ²/ndf
    best = None; best_key = (1e99, 1e99)
    for r in results:
        a = r["chi2_real"]/max(1, r["dof_real"])
        b = r["chi2_pseudo"]/max(1, r["N_pseudo"])
        key = (abs(a - b), r["chi2_over_ndf"])
        if key < best_key:
            best, best_key = r, key
    return best



# ---------------------------------------------------
# Fit runner:
def run_fit(Q2, W, CS, CS_err, label):
    def fcn(alpha,n,gamma,beta,nPr,gammaPr,c1,c2,c3,cp1,cp2,cp3):
        return chi2([alpha,n,gamma,beta,nPr,gammaPr,c1,c2,c3,cp1,cp2,cp3], Q2, W, CS, CS_err)

    m = Minuit(fcn, alpha=-4.0, n=1.5, gamma=0.75, beta=-4.0, nPr=1.5, gammaPr=0.75, c1=1.0, c2=1.0, c3=1.0, cp1=1.0, cp2=1.0, cp3=1.0)
  #  m.limits["alpha"]=(-10.0,0.0)
  #  m.limits["beta"]=(-10.0,0.0)
    m.errordef = Minuit.LEAST_SQUARES
    m.migrad(ncall=20000)

    # make sure parameter uncertainties are estimated
    try:
        m.hesse()
    except Exception:
        pass

    print("\n==== Fit results for", label, "====")
    ndata = len(Q2)
    npar = len(m.parameters)  # 8
    dof = max(1, ndata - npar)

    # ErrorView is indexable: m.errors[name]
    for name in m.parameters:
        val = m.values[name]
        try:
            err = m.errors[name]
        except Exception:
            err = float("nan")
        print(f"{name} = {val:.6g} ± {err:.6g}")

    print(f"chi2: {m.fval:.6g}  ndf: {dof}  chi2/ndf: {m.fval/dof:.6g}  chi2/N: {m.fval/ndata:.6g}")
    return m, (m.fval/dof)

# ---------------------------------------------------
# Minimal plotting helpers (no SciPy/pandas)
def ensure_dirs():
    os.makedirs("results_AlphaInv_Qn_Exp_ModelB/coverage", exist_ok=True)
    os.makedirs("results_AlphaInv_Qn_Exp_ModelB/q2_slices", exist_ok=True)
    os.makedirs("results_AlphaInv_Qn_Exp_ModelB/w_slices", exist_ok=True)
    os.makedirs("results_AlphaInv_Qn_Exp_ModelB/global/q2_slices", exist_ok=True)
    os.makedirs("results_AlphaInv_Qn_Exp_ModelB/global/w_slices", exist_ok=True)
    os.makedirs("results_AlphaInv_Qn_Exp_ModelB/global/predictive_plots/q2_slices", exist_ok=True)
    os.makedirs("results_AlphaInv_Qn_Exp_ModelB/global/glob_search", exist_ok=True)
    os.makedirs("results_AlphaInv_Qn_Exp_ModelB/global/glob_search/q2_slices", exist_ok=True)
    os.makedirs("results_AlphaInv_Qn_Exp_ModelB/global/glob_search/model_tables", exist_ok=True)
    os.makedirs("results_AlphaInv_Qn_Exp_ModelB/parameters/q2_sliced", exist_ok=True)
    os.makedirs("results_AlphaInv_Qn_Exp_ModelB/parameters/w_sliced", exist_ok=True)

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
    plt.savefig("results_AlphaInv_Qn_Exp_ModelB/coverage/coverage.png", dpi=150)
    plt.close()

def pred_plot_slice_W(Q2val, params, outpath, chi2ndf, iEe, fit_type):
    # fine W grid over global range
    Wfine = _make_grid(W_MIN, W_MAX, RES_N)
    Q2rep = np.full_like(Wfine, float(Q2val))
    alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3 = params

    # model (energy-aware via iEe)
    t1, t2, model_fine = sigma_components_pred(
        Q2rep, Wfine, int(iEe),
        alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3
    )

    plt.figure(figsize=(6,4))
    # model and components
    plt.plot(Wfine, model_fine, "-", lw=2, label=fit_type)
    plt.plot(Wfine, t1, "--", lw=1.6, label="1π-contr.")
    plt.plot(Wfine, t2, "-.", lw=1.6, label="2π-contr.")

    # overlay PDF curves (magenta)
    pdf_curves = _load_pdf_curves_for_q2(Q2val, W_MAX, W_MIN)
    if pdf_curves:
        emax = max(e for (_, _, e) in pdf_curves)
        for (Wtab, XStab, Ee) in pdf_curves:
            ls = "--" if Ee == emax else ":"
            plt.plot(Wtab, XStab, linestyle=ls, color="magenta", lw=1.8,
                     label=f"PDF (Ee={Ee:g} GeV)")

    plt.xlabel("W [GeV]")
    plt.ylabel(r"$\sigma_{\text{incl.}} \; \left[ \frac{\mu b}{\text{GeV}^{3}} \right]$")
    plt.title(f"{fit_type}: predicted W-dist. @ Q2={Q2val:.3f} GeV^2")
    plt.grid(True, alpha=0.3)
    plt.legend()
    _ensure_parent_dir(outpath)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


def plot_slice_W(Q2val, W_slice, CS_slice, ERR_slice, params, outpath, chi2ndf, fit_type, iEe_slice=None):
    idx  = np.argsort(W_slice)
    Wp   = W_slice[idx]; CSp  = CS_slice[idx]; ERRp = ERR_slice[idx]
    iEp  = None if iEe_slice is None else np.asarray(iEe_slice, int)[idx]
    
    # model on a fine W-grid within both the slice data range and global bounds
    # lo = max(Wp.min(), W_MIN)
    # hi = min(Wp.max(), W_MAX)
    # choose Ee code for the model curve:
    if iEp is None:
        # default to real-data beam: 10.6 GeV
        iEe_plot = 1
    else:
        # if real points exist in this slice, show 10.6 GeV; else use the dominant pseudo Ee
        if np.any(iEp == 1):
            iEe_plot = 1
        else:
            # pick the most frequent Ee code among pseudo points
            vals, counts = np.unique(iEp, return_counts=True)
            iEe_plot = int(vals[np.argmax(counts)])

    # model on global W-range at this Q2 and chosen Ee
    Wfine = _make_grid(W_MIN, W_MAX, RES_N)
    Q2rep = np.full_like(Wfine, float(Q2val))
    alpha, n, gamma, beta, nPr, gammaPr, c1,c2,c3,cp1,cp2,cp3 = params
    t1, t2, model_fine = sigma_components_pred(
        Q2rep, Wfine, iEe_plot,
        alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3
    )

    plt.figure(figsize=(6,4))
    if iEp is None:
        plt.errorbar(Wp, CSp, yerr=ERRp, fmt="o", ms=3, lw=1, label="data")
    else:
        m_pseudo = (iEp != 1)
        m_real   = ~m_pseudo
        if np.any(m_real):
            plt.errorbar(Wp[m_real], CSp[m_real], yerr=ERRp[m_real],
                         fmt="o", ms=3, lw=1, color="C0", ecolor="C0", label="measured")
        if np.any(m_pseudo):
            plt.errorbar(Wp[m_pseudo], CSp[m_pseudo], yerr=ERRp[m_pseudo],
                         fmt="^", ms=4, lw=1, color="magenta", ecolor="magenta",
                         markerfacecolor="none", label="PDF pseudo-data")

    plt.plot(Wfine, model_fine, "-", lw=2, label=fit_type)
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
    plt.title(f"{fit_type}: predicted W-dist. @ Q2={Q2val:.3f} GeV^2")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    _ensure_parent_dir(outpath)
    plt.savefig(outpath, dpi=150)
    plt.close()   

def plot_slice_Q2(Wval, Q2_slice, CS_slice, ERR_slice, params, outpath, chi2ndf, fit_type, iEe_slice=None):
    idx = np.argsort(Q2_slice)
    Q2p = Q2_slice[idx]; CSp = CS_slice[idx]; ERRp = ERR_slice[idx]
    iEp = None if iEe_slice is None else np.asarray(iEe_slice, int)[idx]
    CSp  = CS_slice[idx]
    ERRp = ERR_slice[idx]
    
    # model on a fine Q2-grid within both the slice data range and global bounds
    lo = max(Q2p.min(), Q2_MIN)
    hi = min(Q2p.max(), Q2_MAX)
    Q2fine = _make_grid(lo, hi, RES_N)
    Wrep   = np.full_like(Q2fine, float(Wval))
    alpha, n, gamma, beta, nPr, gammaPr,c1,c2,c3,cp1,cp2,cp3 = params

    # individual contributions + total
    t1, t2, model_fine = sigma_components(Q2fine, Wrep, alpha,n,gamma,beta,nPr,gammaPr,c1,c2,c3,cp1,cp2,cp3)

    plt.figure(figsize=(6,4))
    if iEp is None:
        plt.errorbar(Q2p, CSp, yerr=ERRp, fmt="o", ms=3, lw=1, label="data")
    else:
        m_pseudo = (iEp != 1)
        m_real   = ~m_pseudo
        if np.any(m_real):
            plt.errorbar(Q2p[m_real], CSp[m_real], yerr=ERRp[m_real],
                         fmt="o", ms=3, lw=1, color="C0", ecolor="C0", label="measured")
        if np.any(m_pseudo):
            plt.errorbar(Q2p[m_pseudo], CSp[m_pseudo], yerr=ERRp[m_pseudo],
                         fmt="^", ms=4, lw=1, color="magenta", ecolor="magenta",
                         markerfacecolor="none", label="PDF pseudo-data")

    plt.plot(Q2fine, model_fine, "-", lw=2, label=fit_type)
    plt.plot(Q2fine, t1, "--", lw=1.6, label="1π-contr.")
    plt.plot(Q2fine, t2, "-.", lw=1.6, label="2π-contr.")
    plt.xlabel(r"$Q^2$ [GeV$^2$]")
    plt.ylabel(r"$\sigma_{\text{incl.}} \; \left[ \frac{\mu b}{\text{GeV}^{3}} \right]$")
    plt.title(f"{fit_type}: Q2-dist. @ W={Wval:.3f} GeV")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    _ensure_parent_dir(outpath)
    plt.savefig(outpath, dpi=150)
    plt.close()


def write_model_table(Q2val, params, outpath, iEe=None):
    """
    Save a 2-column table: W [GeV], total_model(W) at fixed Q2 = Q2val.
    Uses the same plotting grid and W-limits (W_MIN..W_MAX, RES_N).
    If iEe is None → use anchor ANL tables (same as sigma_components).
    If iEe is 1/2/3 → use sigma_components_pred with the corresponding ANL set.
    """
    Wfine = _make_grid(W_MIN, W_MAX, RES_N)
    Q2rep = np.full_like(Wfine, float(Q2val))
    alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3 = params

    if iEe is None:
        _, _, total = sigma_components(Q2rep, Wfine, alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3)
    else:
        _, _, total = sigma_components_pred(Q2rep, Wfine, iEe, alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3)

    _ensure_parent_dir(outpath)
    np.savetxt(outpath, np.column_stack([Wfine, total]), fmt="%.6f %.8e")

def render_all_plots_for_params(params, tag_suffix, chi2_over_ndf_all, chi2_over_ndf_real, scale_for_errors):
    # build arrays with the desired pseudo-error scale
    Q2_plot, W_plot, CS_plot, ERR_plot, IEE_plot = _combined_arrays_for_scale(scale_for_errors)
    """
    Produce the same slice & predictive plots as for the global fit, but
    into directories with a tag suffix (e.g. '_sweetspot').
    """
    base_dir_wslices = f"results_AlphaInv_Qn_Exp_ModelB/global/w_slices{tag_suffix}"
    base_dir_qslices = f"results_AlphaInv_Qn_Exp_ModelB/global/q2_slices{tag_suffix}"
    base_dir_predW   = f"results_AlphaInv_Qn_Exp_ModelB/global/predictive_plots/q2_slices{tag_suffix}"

    os.makedirs(base_dir_wslices, exist_ok=True)
    os.makedirs(base_dir_qslices, exist_ok=True)
    os.makedirs(base_dir_predW,   exist_ok=True)

    label = (f"Global fit (all χ²/ndf={chi2_over_ndf_all:.2f}, "
             f"real-only={chi2_over_ndf_real:.2f})")

    # W-slice plots at each unique Q²
    for Q2Val in np.unique(Q2_plot):
        sel = (Q2_plot == Q2Val)
        outpng = os.path.join(base_dir_wslices, f"Wdist_Q2_{Q2Val:.3f}_GLOBAL{tag_suffix}.png")
        plot_slice_W(Q2Val,
                     W_plot[sel], CS_plot[sel], ERR_plot[sel],
                     params, outpng, chi2_over_ndf_all, label,
                     iEe_slice=IEE_plot[sel])

    # Q²-slice plots at each unique W (bounded by your data support)
    for WVal in np.unique(W_plot):
        sel = (W_plot == WVal)
        outpng = os.path.join(base_dir_qslices, f"Q2dist_W_{WVal:.3f}_GLOBAL{tag_suffix}.png")
        plot_slice_Q2(WVal,
                      Q2_plot[sel], CS_plot[sel], ERR_plot[sel],
                      params, outpng, chi2_over_ndf_all, label,
                      iEe_slice=IEE_plot[sel])

    # Predictive plots: choose energy code from heuristic for each Q²
    for Q2Val in Q2_PRED:
        iEe_pred = choose_iEe_for_Q2(Q2Val)
        outpng = os.path.join(base_dir_predW, f"Wdist_Q2_{Q2Val:.3f}_PRED{tag_suffix}.png")
        pred_plot_slice_W(Q2Val, params, outpath=outpng,
                          chi2ndf=chi2_over_ndf_all, iEe=iEe_pred,
                          fit_type=label)


def run_global_min_search():
    """
    Stage (1): sample N_SAMPLING points in the 8-dimensional 'box' → calc. chi2 once for each.
    Stage (2): take N_SIMPLEX best → run Minuit.simplex().
    Stage (3): from simplex outputs pick N_MIGRAD best distinct → run MIGRAD for all of them.
    Returns: (best_minuit, best_chi2_over_ndf) and writes a JSON summary.
    """
    os.makedirs("results_AlphaInv_Qn_Exp_ModelB/global/glob_search", exist_ok=True)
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
        def fcn_local(alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3):
            theta = np.array([alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3], dtype=float)
            return _chi2_only(theta)

        m = Minuit(fcn_local, **kw)

        # apply limits
        for name in PAR_ORDER:
            m.limits[name] = PAR_BOUNDS[name]
        m.errordef = Minuit.LEAST_SQUARES
        m.simplex(ncall=10000)
        theta_fin = np.array([m.values[n] for n in PAR_ORDER], dtype=float)
        chi2_fin  = float(m.fval)
        simplex_outputs.append({"chi2": chi2_fin, "params": theta_fin})
        meta_simplex.append({
            "start_params": {n: float(kw[n]) for n in PAR_ORDER},
            "chi2_start": float(chi2_best[i]),
            "simplex_params": {n: float(m.values[n]) for n in PAR_ORDER},
            "chi2_simplex": chi2_fin
        })

    # --- (3) pick N_MIGRAD best distinct, then MIGRAD+HESSE ---
    distinct = _distinct_top_k(simplex_outputs, N_MIGRAD)
    best_minuit = None
    best_chi2_over_ndf = float("inf")

    for d in distinct:
        start = {PAR_ORDER[j]: float(d["params"][j]) for j in range(len(PAR_ORDER))}

        def fcn_local(alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3):
            theta = np.array([alpha, n, gamma, beta, nPr, gammaPr, c1, c2, c3, cp1, cp2, cp3], dtype=float)
            return _chi2_only(theta)

        m = Minuit(fcn_local, **start)

        for name in PAR_ORDER:
            m.limits[name] = PAR_BOUNDS[name]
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

        ndata = len(Q2_all)
        dof   = max(1, ndata - len(PAR_ORDER))
        chi2_over_ndf = float(m.fval / dof)

        print("\n--- MIGRAD candidate result ---")
        for name in m.parameters:
            val = float(m.values[name])
            err = _get_err(m, name)
            if err is None or not np.isfinite(err):
                print(f"{name} = {val:.6g} ± nan")
            else:
                print(f"{name} = {val:.6g} ± {err:.6g}")
        print("--------------------------")
        print(f"r1 := (c2/c1) = {m.values['c2']/m.values['c1']:.6g}, "
                  f"r2 := (c3/c1) = {m.values['c3']/m.values['c1']:.6g}")
        print(f"rp1 := (cp2/cp1) = {m.values['cp2']/m.values['cp1']:.6g}, "
                  f"rp2 := (cp3/cp1) = {m.values['cp3']/m.values['cp1']:.6g}")
        print("--------------------------")        
        print(f"chi2: {m.fval:.6g}  ndf: {dof}  chi2/ndf: {m.fval/dof:.6g}")

        # stash meta
        cov = m.covariance
        cov_list  = _matrix_to_list(cov)
        try:
            corr = cov.correlation()
            corr_list = np.asarray(corr).tolist()
        except Exception:
            corr_list = None

        meta_migrad.append({
            "start_params": {n: float(start[n]) for n in PAR_ORDER},
            "chi2_start": _clean_num(d["chi2"]),
            "final_params": {n: _clean_num(m.values[n]) for n in PAR_ORDER},
            "errors": {n: _clean_num(_get_err(m, n)) for n in PAR_ORDER},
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
    with open("results_AlphaInv_Qn_Exp_ModelB/global/glob_search/search_meta.json", "w") as f:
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
    plot_coverage(W_all, Q2_all)

    # containers to reuse for global-plotting later
    q2_fit_params = {}  # Q2 -> tuple(alpha,beta,c1,c2,c3,cp1,cp2,cp3)
    w_fit_params  = {}  # W  -> tuple(...)

    # NEW: also keep 1σ errors (if available from HESSE)
    q2_fit_errors = {}      # Q2 -> (σ_alpha,σ_beta,σ_c1,...,σ_cp3)
    w_fit_errors  = {}      # W  -> (...)


    # (i) Global fit via multi-start search (LHS → simplex → distinct top-K → MIGRAD)
    mglob, chi2ndf_glob = run_global_min_search()
    _print_correlation_matrix(mglob, title="Global fit: parameter correlation-matrix")
    glob_params = tuple(mglob.values[name] for name in ["alpha", "n", "gamma", "beta", "nPr", "gammaPr","c1","c2","c3","cp1","cp2","cp3"])

    # --- also compute chi2/ndf restricted to real data only ---
    chi2_real = chi2(glob_params, Q2_exp, W_exp, CS_exp, CS_tot_err, np.full_like(Q2_exp, 1, int))
    dof_real  = max(1, len(Q2_exp) - len(PAR_ORDER))
    chi2ndf_real = float(chi2_real / dof_real)
    print(f"[real-only] chi2/ndf = {chi2ndf_real:.3f}")

    # === Scan pseudo-error scale around the working value (FAST, warm-start) ===
    # Fine near the action, coarser in the tails:
    scan_scales = list(np.round(np.concatenate([
        np.arange(1.0, 6.01, 0.10),   # 1.00, 1.25, ..., 6.00
        np.arange(6.5, 10.01, 0.5)    # 6.5, 7.0, ..., 10.0
    ]), 3))

    print("\n[scan] Warm-start scale sweep (no global reseed):", scan_scales)
    scan_results = []
    theta = glob_params  # start from best at scale=4.0
    for s in scan_scales:
        res = refine_at_scale(s, theta)
        scan_results.append(res)
        # continuation: warm-start next from current best
        theta = tuple(res["params"][k] for k in PAR_ORDER)
        a = res["chi2_real"]/max(1, res["dof_real"])
        b = res["chi2_pseudo"]/max(1, res["N_pseudo"])
        print(f"[scan] scale={s:>4}: chi2/ndf(all)={res['chi2_over_ndf']:.3f}  "
              f"real={a:.3f}  pseudo={b:.3f}")

    sweet = pick_sweet(scan_results)
    print(f"\n[sweet-spot] scale={sweet['scale']}  chi2/ndf(all)={sweet['chi2_over_ndf']:.3f}  "
          f"real={sweet['chi2_real']/max(1,sweet['dof_real']):.3f}  "
          f"pseudo={sweet['chi2_pseudo']/max(1,sweet['N_pseudo']):.3f}")

    # --- write two compact fit-cards (scale=4.0 and sweet-spot) ---
    def _write_fitcard(tag, res):
        card = {
            "model": MODEL_NAME,
            "pseudo_error_scale": float(res["scale"]),
            "PAR_ORDER": PAR_ORDER,
            "params": {k: float(res["params"][k]) for k in PAR_ORDER},
            "errors": {k: _clean_num(res["errors"][k]) for k in PAR_ORDER},
            "chi2_total": _clean_num(res["chi2_total"]),
            "ndf_total": int(res["ndf_total"]),
            "chi2_over_ndf": _clean_num(res["chi2_over_ndf"]),
            "chi2_real": _clean_num(res["chi2_real"]),
            "dof_real": int(res["dof_real"]),
            "chi2_pseudo": _clean_num(res["chi2_pseudo"]),
            "N_pseudo": int(res["N_pseudo"]),
        }
        _ensure_parent_dir(f"results_AlphaInv_Qn_Exp_ModelB/global/{tag}.json")
        with open(f"results_AlphaInv_Qn_Exp_ModelB/global/{tag}.json", "w") as f:
            json.dump(card, f, indent=2)

    # Find the entry corresponding to scale=4.0 (first that matches)
    base4 = next((r for r in scan_results if abs(r["scale"]-4.0) < 1e-9), None)
    if base4 is None:
        base4 = refine_at_scale(4.0, glob_params)

    _write_fitcard("fitcard_scale_4p0", base4)
    _write_fitcard("fitcard_sweetspot", sweet)

    # === Sweet-spot visualization & CSV dump ===
    os.makedirs("results_AlphaInv_Qn_Exp_ModelB/global/scale_sweep", exist_ok=True)

    # gather series
    scales = np.array([r["scale"] for r in scan_results], float)
    chi2_all_over_ndf = np.array([r["chi2_over_ndf"] for r in scan_results], float)
    real_over_ndf  = np.array([r["chi2_real"]/max(1, r["dof_real"])   for r in scan_results], float)
    pseudo_over_N  = np.array([r["chi2_pseudo"]/max(1, r["N_pseudo"]) for r in scan_results], float)
    balance_diff   = np.abs(real_over_ndf - pseudo_over_N)

    # sort by scale for a nice plot/CSV
    ord_idx = np.argsort(scales)
    scales  = scales[ord_idx]
    chi2_all_over_ndf = chi2_all_over_ndf[ord_idx]
    real_over_ndf     = real_over_ndf[ord_idx]
    pseudo_over_N     = pseudo_over_N[ord_idx]
    balance_diff      = balance_diff[ord_idx]

    # CSV export
    sweep_csv = "results_AlphaInv_Qn_Exp_ModelB/global/scale_sweep/scan_summary.csv"
    np.savetxt(
        sweep_csv,
        np.column_stack([scales, chi2_all_over_ndf, real_over_ndf, pseudo_over_N, balance_diff]),
        fmt="%.6g",
        header="scale, chi2_over_ndf_all, chi2_over_ndf_real, chi2_over_N_pseudo, abs_diff"
    )

    # Plot: per-dof contributions + |Δ| + sweet-spot marker
    plt.figure(figsize=(6.2,4.4))
    plt.plot(scales, real_over_ndf,  "o-", lw=1.6, ms=4, label=r"$\chi^2_{\rm real}/{\rm dof}_{\rm real}$")
    plt.plot(scales, pseudo_over_N,  "s-", lw=1.6, ms=4, label=r"$\chi^2_{\rm pseudo}/N_{\rm pseudo}$")
    plt.plot(scales, balance_diff,   "^-", lw=1.6, ms=4, label=r"$|\Delta|$ balance metric")
    plt.axvline(float(sweet["scale"]), linestyle="--", linewidth=1.5,
                label=f"sweet-spot @ {sweet['scale']:.3g}")
    plt.xlabel("pseudo_error_scale")
    plt.ylabel("value")
    plt.title("Real vs. pseudo contributions across pseudo_error_scale")
    plt.grid(True, alpha=0.3)
    plt.legend()
    outpng = "results_AlphaInv_Qn_Exp_ModelB/global/scale_sweep/chi2_splits_vs_scale.png"
    plt.tight_layout()
    plt.savefig(outpng, dpi=150)
    plt.close()

    # Optional: total chi2/ndf vs scale (quick look)
    plt.figure(figsize=(6.2,4.0))
    plt.plot(scales, chi2_all_over_ndf, "o-", lw=1.6, ms=4, label=r"total $\chi^2/{\rm ndf}$")
    plt.axvline(float(sweet["scale"]), linestyle="--", linewidth=1.5,
                label=f"sweet-spot @ {sweet['scale']:.3g}")
    plt.xlabel("pseudo_error_scale")
    plt.ylabel(r"$\chi^2/{\rm ndf}$ (all data)")
    plt.title("Global goodness-of-fit vs pseudo_error_scale")
    plt.grid(True, alpha=0.3)
    plt.legend()
    outpng2 = "results_AlphaInv_Qn_Exp_ModelB/global/scale_sweep/chi2_total_vs_scale.png"
    plt.tight_layout()
    plt.savefig(outpng2, dpi=150)
    plt.close()


    # === Produce slice/prediction plots for both scale=4.0 and sweet-spot ===
    # 1) scale=4.0 (what you already had as your baseline)
    params_4 = tuple(base4["params"][k] for k in PAR_ORDER)
    # recompute real-only chi2/ndf for the label (using current real data arrays)
    chi2_real_4 = chi2(params_4, Q2_exp, W_exp, CS_exp, CS_tot_err, np.full_like(Q2_exp, 1, int))
    dof_real_4  = max(1, len(Q2_exp) - len(PAR_ORDER))
    chi2ndf_real_4 = float(chi2_real_4 / dof_real_4)
    render_all_plots_for_params(
        params=tuple(base4["params"][k] for k in PAR_ORDER),
        tag_suffix="",
        chi2_over_ndf_all=base4["chi2_over_ndf"],
        chi2_over_ndf_real=base4["chi2_real"]/max(1, base4["dof_real"]),
        scale_for_errors=base4["scale"],
    )

    # 2) sweet-spot set into new *_sweetspot folders
    params_s = tuple(sweet["params"][k] for k in PAR_ORDER)
    chi2_real_s = chi2(params_s, Q2_exp, W_exp, CS_exp, CS_tot_err, np.full_like(Q2_exp, 1, int))
    dof_real_s  = max(1, len(Q2_exp) - len(PAR_ORDER))
    chi2ndf_real_s = float(chi2_real_s / dof_real_s)
    render_all_plots_for_params(
        params=tuple(sweet["params"][k] for k in PAR_ORDER),
        tag_suffix="_sweetspot",
        chi2_over_ndf_all=sweet["chi2_over_ndf"],
        chi2_over_ndf_real=sweet["chi2_real"]/max(1, sweet["dof_real"]),
        scale_for_errors=sweet["scale"],
    )



#    for Q2Val in np.unique(Q2_all):
#        sel = (Q2_all == Q2Val)
#        outpng = f"results_AlphaInv_Qn_Exp_ModelB/global/glob_search/q2_slices/Wdist_Q2_{Q2Val:.3f}_GLOBAL.png"
#        label = f"Global fit (all χ²/ndf={chi2ndf_glob:.2f}, real-only={chi2ndf_real:.2f})"
#        plot_slice_W(Q2Val,
#                     W_all[sel], CS_all[sel], CS_err_all[sel],
#                     glob_params, outpng, chi2ndf_glob, label,
#                     iEe_slice=iEe_all[sel])
#        outdat = f"results_AlphaInv_Qn_Exp_ModelB/global/glob_search/model_tables/Wdist_Q2_{Q2Val:.3f}_GLOBAL.dat"
#        write_model_table(Q2Val, glob_params, outdat, iEe=None)

#    for WVal in np.unique(W_all):
#        sel = (W_all == WVal)
#        outpng = f"results_AlphaInv_Qn_Exp_ModelB/global/glob_search/w_slices/Q2dist_W_{WVal:.3f}_GLOBAL.png"
#        label = f"Global fit (all χ²/ndf={chi2ndf_glob:.2f}, real-only={chi2ndf_real:.2f})"
#        plot_slice_Q2(WVal,
#                      Q2_all[sel], CS_all[sel], CS_err_all[sel],
#                      glob_params, outpng, chi2ndf_glob, label,
#                      iEe_slice=iEe_all[sel])

    # When making predictions, choose iEe and pass it in
    for Q2Pr in Q2_PRED:
        outpng = f"results_AlphaInv_Qn_Exp_ModelB/global/glob_search/predictive_plots/q2_slices/Wdist_Q2_{float(Q2Pr):.3f}_GLOB_PREDICTION.png"
        iEe = choose_iEe_for_Q2(float(Q2Pr))
        pred_plot_slice_W(Q2Pr, glob_params, outpng, chi2ndf_glob, iEe, "Global fit")    
        outdat = f"results_AlphaInv_Qn_Exp_ModelB/global/glob_search/model_tables/Wdist_Q2_{Q2Pr:.3f}_GLOBAL_PREDICTION.dat"
        write_model_table(Q2Pr, glob_params, outdat, iEe=iEe)

    print("\nTotal runtime: %.2f s" % (time.time()-t0))
