import numpy as np
import time
import os
from iminuit import Minuit
import F2_interface as F2model  # f2py-compiled Fortran
import matplotlib.pyplot as plt

# Change working-directory to where input-files are stored
os.chdir("/home/yannick/Incl_CS_ANL-Osaka_Fits")

#----------------------------------------------------
# Some global tuning-knobs:
USE_SYS_ERRORS = True
W_CUTOFF      = 2.0  # Cutoff in CMS energy W, up to which data are fitted 
W_CUTOFF_PLOT = 2.5  # Cutoff in CMS energy W, up to which data are plotted
# ---------------------------------------------------
# Anchor normalization
ANCHOR_Q2 = 2.774     # GeV^2  (ANL-Osaka anchor)
TINY_F2   = 1e-12     # guard to avoid division by ~0 in F2( Q0^2, W )
# ---------------------------------------------------
# Plot sampling controls (global "knobs")
RES_N = 350           # number of equidistant sample points on each axis
Q2_MIN, Q2_MAX = 2.5, 10.0   # plotting range for Q2
W_MIN,  W_MAX  = 1.08, 2.0  # plotting range for W
W_MIN_II,  W_MAX_II  = 1.08, 3.0  # 2nd plotting range for W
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

# Plot only data with W <= W_CUTOFF_PLOT
mask_cut = (W_exp <= W_CUTOFF_PLOT)
Q2_exp_plot   = Q2_exp[mask_cut]
W_exp_plot    = W_exp[mask_cut]
CS_exp_plot   = CS_exp[mask_cut]
CS_tot_err_plot = CS_tot_err[mask_cut]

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

# Where the LO tables really live
LO_PDF_BASEDIR = "xsecs_tables/lo_pdf_tables"

LO_PDF_CURVE_FILES = {
    2.774: [(10.6, "lo_pdf_xsecs_Q2=2.774_E=10.6.dat")],
    3.244: [(10.6, "lo_pdf_xsecs_Q2=3.244_E=10.6.dat")],
    3.793: [(10.6, "lo_pdf_xsecs_Q2=3.793_E=10.6.dat")],
    4.435: [(10.6, "lo_pdf_xsecs_Q2=4.435_E=10.6.dat")],
    5.187: [(10.6, "lo_pdf_xsecs_Q2=5.187_E=10.6.dat")],
    6.065: [(10.6, "lo_pdf_xsecs_Q2=6.065_E=10.6.dat")],
    7.093: [(10.6, "lo_pdf_xsecs_Q2=7.093_E=10.6.dat")],
    8.294: [(10.6, "lo_pdf_xsecs_Q2=8.294_E=10.6.dat")],
    9.699: [(10.6, "lo_pdf_xsecs_Q2=9.699_E=10.6.dat")],
    12.0: [(10.6, "lo_pdf_xsecs_Q2=12_E=10.6.dat"),
           (15.0, "lo_pdf_xsecs_Q2=12_E=15.dat")],
    14.0: [(10.6, "lo_pdf_xsecs_Q2=14_E=10.6.dat"),
           (15.0, "lo_pdf_xsecs_Q2=14_E=15.dat")],
    16.0: [(10.6, "lo_pdf_xsecs_Q2=16_E=10.6.dat"),
           (22.0, "lo_pdf_xsecs_Q2=16_E=22.dat")],
    18.0: [(10.6, "lo_pdf_xsecs_Q2=18_E=10.6.dat"),
           (22.0, "lo_pdf_xsecs_Q2=18_E=22.dat")],
    }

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

    if curves:
        curves = [max(curves, key=lambda t: t[2])]    
        
    return curves



def _load_lo_pdf_curves_for_q2(q2_val: float, wmax: float, wmin: float):
    q2_key = float(f"{q2_val:.3f}")  # robust key rounding
    curves = []

    # direct hit or tolerant match
    files = None
    if q2_key in LO_PDF_CURVE_FILES:
        files = LO_PDF_CURVE_FILES[q2_key]
    else:
        tol = 5e-3
        matches = [k for k in LO_PDF_CURVE_FILES if abs(k - q2_val) <= tol]
        if matches:
            key = min(matches, key=lambda k: abs(k - q2_val))
            files = LO_PDF_CURVE_FILES[key]

    if not files:
        return []

    for (Ee, relname) in files:
        path = os.path.join(LO_PDF_BASEDIR, relname)
        if not os.path.exists(path):
            print(f"[warn] LO PDF file not found: {path}")
            continue
        try:
            # New LO format: W, x_sec, x_sec_err (header in first line)
            arr = np.loadtxt(path, skiprows=1, usecols=(0, 1))
            if arr.ndim == 1:
                Wtab = np.array([float(arr[0])])
                XStab = np.array([float(arr[1])])
            else:
                Wtab = arr[:, 0].astype(float)
                XStab = arr[:, 1].astype(float)

            # sort + cut to window
            idx = np.argsort(Wtab)
            Wtab = Wtab[idx]; XStab = XStab[idx]
            m = (Wtab >= wmin) & (Wtab <= wmax)
            Wtab = Wtab[m]; XStab = XStab[m]

            if Wtab.size:
                curves.append((Wtab, XStab, float(Ee)))
            else:
                print(f"[lo-pdf] After W cut [{wmin}, {wmax}], no points left in {relpath}")
        except Exception as e:
            print(f"[warn] Could not read LO PDF table '{relpath}': {e}")

    if curves:
        curves = [max(curves, key=lambda t: t[2])] 

    return curves




# ---------------------------------------------------
# Utility: model cross section (version normalized at anchor-point)
def sigma_model(Q2, W, alpha, beta, c1, c2, c3, cp1, cp2, cp3):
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

    F2_1_norm = np.exp(alpha*(Q2 - float(ANCHOR_Q2))) * (F2_1_Q / F2_1_Q0)
    F2_2_norm = np.exp(beta*(Q2 - float(ANCHOR_Q2))) * (F2_2_Q / F2_2_Q0)

    # Interpolate anchor σ at requested W
    sig1Pi = np.interp(Warr, W_anchor, sigma_1Pi_anchor)
    sig2Pi = np.interp(Warr, W_anchor, sigma_2Pi_anchor)

    return F2_1_norm * sig1Pi + F2_2_norm * sig2Pi


# Utility: break model cross-section up into 1-Pion and 2-Pion components (parametrization normalized at anchor-point)
def sigma_components(Q2, W, alpha, beta, c1, c2, c3, cp1, cp2, cp3):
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

    F2_1_norm = np.exp(alpha*(Q2 - float(ANCHOR_Q2))) * (F2_1_Q / F2_1_Q0)
    F2_2_norm = np.exp(beta*(Q2 - float(ANCHOR_Q2))) * (F2_2_Q / F2_2_Q0)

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

# Utility: break model cross-section up into 1-Pion and 2-Pion components (parametrization normalized at anchor-point)
def sigma_components_pred(Q2, W, iEe, alpha, beta, c1, c2, c3, cp1, cp2, cp3):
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

    F2_1_norm = np.exp(alpha*(Q2 - float(ANCHOR_Q2))) * (F2_1_Q / F2_1_Q0)
    F2_2_norm = np.exp(beta*(Q2 - float(ANCHOR_Q2))) * (F2_2_Q / F2_2_Q0)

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
# Chi2-evaluator:
def chi2(params, Q2, W, CS, CS_err):
    alpha, beta, c1, c2, c3, cp1, cp2, cp3 = params
    model_vals = sigma_model(Q2, W, alpha, beta, c1, c2, c3, cp1, cp2, cp3)
    resid = (CS - model_vals)/CS_err
    return np.sum(resid**2)

# ---------------------------------------------------
# Fit runner:
def run_fit(Q2, W, CS, CS_err, label):
    def fcn(alpha,beta,c1,c2,c3,cp1,cp2,cp3):
        return chi2([alpha,beta,c1,c2,c3,cp1,cp2,cp3], Q2, W, CS, CS_err)

    m = Minuit(fcn, alpha=-4.0, beta=-4.0, c1=1.0, c2=1.0, c3=1.0, cp1=1.0, cp2=1.0, cp3=1.0)
  #  m.limits["alpha"]=(-10.0,0.0)
  #  m.limits["beta"]=(-10.0,0.0)
    m.errordef = Minuit.LEAST_SQUARES
    m.migrad(ncall=30000)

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
    os.makedirs("results_norm_Lee_II/coverage", exist_ok=True)
    os.makedirs("results_norm_Lee_II/q2_slices", exist_ok=True)
    os.makedirs("results_norm_Lee_II/w_slices", exist_ok=True)
    os.makedirs("results_norm_Lee_II/global/q2_slices", exist_ok=True)
    os.makedirs("results_norm_Lee_II/global/w_slices", exist_ok=True)
    os.makedirs("results_norm_Lee_II/global/predictive_plots/q2_slices", exist_ok=True)
    os.makedirs("results_norm_Lee_II/parameters/q2_sliced", exist_ok=True)
    os.makedirs("results_norm_Lee_II/parameters/w_sliced", exist_ok=True)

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
    plt.savefig("results_norm_Lee_II/coverage/coverage.png", dpi=150)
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
    alpha, beta, c1,c2,c3,cp1,cp2,cp3 = params

    # individual contributions + total
    t1, t2, model_fine = sigma_components(Q2rep, Wfine, alpha,beta,c1,c2,c3,cp1,cp2,cp3)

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
    lo_curves = _load_lo_pdf_curves_for_q2(Q2val, wmax=W_CUTOFF, wmin=W_MIN)
    if lo_curves:
        # determine which Ee is higher to style dashed vs dotted
        ees = [Ee for _, _, Ee in lo_curves]
        if len(ees) >= 2:
            highEe = max(ees)
        else:
            highEe = None

        for (Wtab, XStab, Ee) in lo_curves:
            ls = '--' if (highEe is not None and Ee == highEe) else ':'
            plt.plot(Wtab, XStab, color='c', linestyle=ls, linewidth=1.8,
                    label=f"PDF LO (Ee={Ee:g} GeV)")
    plt.xlabel("W [GeV]")
    plt.ylabel(r"$\sigma_{\text{incl.}} \; \left[ \frac{\mu b}{\text{GeV}^{3}} \right]$")
    plt.title(f"{fit_type}: W-distribution @ Q2={Q2val:.3f} GeV^2")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=250)
    plt.close()

def pred_plot_slice_W(Q2val, params, outpath, chi2ndf_glob, iEe, fit_type):
    # data
    
    # model on a fine W-grid within both the slice data range and global bounds
    # lo = max(Wp.min(), W_MIN)
    # hi = min(Wp.max(), W_MAX)
    Wfine = _make_grid(W_MIN, W_MAX, RES_N)
    Q2rep = np.full_like(Wfine, float(Q2val))
    alpha, beta, c1,c2,c3,cp1,cp2,cp3 = params

    # use the prediction-aware components:
    t1, t2, model_fine = sigma_components_pred(
        Q2rep, Wfine, iEe, alpha,beta,c1,c2,c3,cp1,cp2,cp3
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
    lo_curves = _load_lo_pdf_curves_for_q2(Q2val, wmax=W_CUTOFF, wmin=W_MIN)
    if lo_curves:
        # determine which Ee is higher to style dashed vs dotted
        ees = [Ee for _, _, Ee in lo_curves]
        if len(ees) >= 2:
            highEe = max(ees)
        else:
            highEe = None

        for (Wtab, XStab, Ee) in lo_curves:
            ls = '--' if (highEe is not None and Ee == highEe) else ':'
            plt.plot(Wtab, XStab, color='c', linestyle=ls, linewidth=1.8,
                    label=f"PDF LO (Ee={Ee:g} GeV)")
    plt.xlabel("W [GeV]")
    plt.ylabel(r"$\sigma_{\text{incl.}} \; \left[ \frac{\mu b}{\text{GeV}^{3}} \right]$")
    plt.title(f"{fit_type}: predicted W-distribution @ Q2={Q2val:.3f} GeV^2")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    plt.savefig(outpath, dpi=250)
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
    alpha,beta,c1,c2,c3,cp1,cp2,cp3 = params

    # individual contributions + total
    t1, t2, model_fine = sigma_components(Q2fine, Wrep, alpha,beta,c1,c2,c3,cp1,cp2,cp3)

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
    plt.savefig(outpath, dpi=250)
    plt.close()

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

    # (i) Slice by Q2: fit + plot W-vs-model per slice
    for Q2Val in np.unique(Q2_exp):
        sel = (Q2_exp == Q2Val)
        m, chi2ndf = run_fit(Q2_exp[sel], W_exp[sel], CS_exp[sel], CS_tot_err[sel],
                             f"Q2={Q2Val:.3f}")
        params = tuple(m.values[name] for name in ["alpha","beta","c1","c2","c3","cp1","cp2","cp3"])
        q2_fit_params[float(Q2Val)] = params
        perrs = tuple(m.errors[name] for name in ["alpha","beta","c1","c2","c3","cp1","cp2","cp3"])
        q2_fit_errors[float(Q2Val)] = perrs
        outpng = f"results_norm_Lee_II/q2_slices/Wdist_Q2_{Q2Val:.3f}.png"
        plot_slice_W(Q2Val, W_exp[sel], CS_exp[sel], CS_tot_err[sel],
                     params, outpng, chi2ndf, "Q2-sliced fit")

    # (ii) Slice by W: fit + plot Q2-vs-model per slice
    for WVal in np.unique(W_exp):
        sel = (W_exp == WVal)
        m, chi2ndf = run_fit(Q2_exp[sel], W_exp[sel], CS_exp[sel], CS_tot_err[sel],
                             f"W={WVal:.3f}")
        params = tuple(m.values[name] for name in ["alpha","beta","c1","c2","c3","cp1","cp2","cp3"])
        w_fit_params[float(WVal)] = params
        perrs = tuple(m.errors[name] for name in ["alpha","beta","c1","c2","c3","cp1","cp2","cp3"])
        w_fit_errors[float(WVal)] = perrs
        outpng = f"results_norm_Lee_II/w_slices/Q2dist_W_{WVal:.3f}.png"
        plot_slice_Q2(WVal, Q2_exp[sel], CS_exp[sel], CS_tot_err[sel],
                      params, outpng, chi2ndf, "W-sliced fit")

    # ---------- Parameter-vs-slice plots ----------
    par_names  = ["alpha","beta","c1","c2","c3","cp1","cp2","cp3"]
    par_labels = [
        r"$\alpha$", r"$\beta$", r"$c_1$", r"$c_2$", r"$c_3$",
        r"$c'_1$", r"$c'_2$", r"$c'_3$",
    ]

    # Q2-sliced: params vs Q2
    if q2_fit_params:
        Q2_keys = np.array(sorted(q2_fit_params.keys()))
        vals = np.array([q2_fit_params[k] for k in Q2_keys])
        errs = np.array([q2_fit_errors.get(k, (np.nan,)*8) for k in Q2_keys])
        for j, (pname, plabel) in enumerate(zip(par_names, par_labels)):
            _plot_param_series(
                Q2_keys, vals[:, j], errs[:, j],
                xlabel=r"$Q^2$ [GeV$^2$]",
                par_label=plabel,
                outpng=f"results_norm_Lee_II/parameters/q2_sliced/{pname}_vs_Q2.png",
                title_tag=f"Q2-sliced fit: {plabel} vs $Q^2$"
            )

# W-sliced: params vs W
    if w_fit_params:
        W_keys = np.array(sorted(w_fit_params.keys()))
        vals = np.array([w_fit_params[k] for k in W_keys])
        errs = np.array([w_fit_errors.get(k, (np.nan,)*8) for k in W_keys])
        for j, (pname, plabel) in enumerate(zip(par_names, par_labels)):
            _plot_param_series(
                W_keys, vals[:, j], errs[:, j],
                xlabel="W [GeV]",
                par_label=plabel,
                outpng=f"results_norm_Lee_II/parameters/w_sliced/{pname}_vs_W.png",
                title_tag=f"W-sliced fit: {plabel} vs W"
            )
# ---------------------------------------------------


    # (iii) Global fit
    mglob, chi2ndf_glob = run_fit(Q2_exp, W_exp, CS_exp, CS_tot_err, "Global (all Q2,W)")
    _print_correlation_matrix(mglob, title="Global fit: parameter correlation-matrix")
    glob_params = tuple(mglob.values[name] for name in ["alpha","beta","c1","c2","c3","cp1","cp2","cp3"])

    for Q2Val in np.unique(Q2_exp):
        sel = (Q2_exp == Q2Val)
        outpng = f"results_norm_Lee_II/global/q2_slices/Wdist_Q2_{Q2Val:.3f}_GLOBAL.png"
        plot_slice_W(Q2Val, W_exp[sel], CS_exp[sel], CS_tot_err[sel],
                     glob_params, outpng, chi2ndf_glob, "Global fit")

    for WVal in np.unique(W_exp):
        sel = (W_exp == WVal)
        outpng = f"results_norm_Lee_II/global/w_slices/Q2dist_W_{WVal:.3f}_GLOBAL.png"
        plot_slice_Q2(WVal, Q2_exp[sel], CS_exp[sel], CS_tot_err[sel],
                      glob_params, outpng, chi2ndf_glob, "Global fit")

    # When making predictions, choose iEe and pass it in
    for Q2Pr in Q2_PRED:
        outpng = f"results_norm_Lee_II/global/predictive_plots/q2_slices/Wdist_Q2_{float(Q2Pr):.3f}_GLOB_PREDICTION.png"
        iEe = choose_iEe_for_Q2(float(Q2Pr))
        pred_plot_slice_W(Q2Pr, glob_params, outpng, chi2ndf_glob, iEe, "Global fit")    

    print("\nTotal runtime: %.2f s" % (time.time()-t0))
