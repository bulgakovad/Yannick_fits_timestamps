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
W_CUTOFF = 2.0 # Cutoff in CMS energy W, up to which are fitted 
# ---------------------------------------------------
# Plot sampling controls (global "knobs")
RES_N = 350           # number of equidistant sample points on each axis
Q2_MIN, Q2_MAX = 2.5, 10.0   # plotting range for Q2
W_MIN,  W_MAX  = 1.08, 2.0  # plotting range for W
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

# --- Load ANL-Osaka anchor data ---
ANL_data = np.loadtxt("xsecs_ANL_Osaka.dat")

# unpack columns
W_anchor          = ANL_data[:, 0]
sigma_1Pi_anchor  = ANL_data[:, 2]
sigma_full_anchor = ANL_data[:, 1]
sigma_2Pi_anchor  = sigma_full_anchor - sigma_1Pi_anchor

# sort by W (important for np.interp)
order = np.argsort(W_anchor)
W_anchor         = W_anchor[order]
sigma_1Pi_anchor = sigma_1Pi_anchor[order]
sigma_2Pi_anchor = sigma_2Pi_anchor[order]

# ---------------------------------------------------
# Utility: model cross section
def sigma_model(Q2, W, c1, c2, c3, cp1, cp2, cp3):
    """
    Evaluate sigma_ANL_model = F2(ci)*sigma_ANL_anchor_1Pi + F2(cpi)*sigma_ANL_anchor_2Pi
    using batched Fortran wrapper.
    """
    Q2arr = np.atleast_1d(Q2).astype(float)
    Warr  = np.atleast_1d(W).astype(float)
    N     = len(Q2arr)

    # Call Fortran to evaluate F2-values for both 1-Pion and 2-Pions
    F2_1Pi, F2_2Pi = F2model.f2_eval_both_batch(
        N, Q2arr, Warr,
        np.array([c1,c2,c3], dtype=float),
        np.array([cp1,cp2,cp3], dtype=float),
        3
    )
    # Interpolate anchor σ at requested W
    sig1Pi = np.interp(Warr, W_anchor, sigma_1Pi_anchor)
    sig2Pi = np.interp(Warr, W_anchor, sigma_2Pi_anchor)

    return F2_1Pi * sig1Pi + F2_2Pi * sig2Pi

# ---------------------------------------------------
# Chi2-evaluator:
def chi2(params, Q2, W, CS, CS_err):
    c1, c2, c3, cp1, cp2, cp3 = params
    model_vals = sigma_model(Q2, W, c1, c2, c3, cp1, cp2, cp3)
    resid = (CS - model_vals)/CS_err
    return np.sum(resid**2)

# ---------------------------------------------------
# Fit runner:
def run_fit(Q2, W, CS, CS_err, label):
    def fcn(c1,c2,c3,cp1,cp2,cp3):
        return chi2([c1,c2,c3,cp1,cp2,cp3], Q2, W, CS, CS_err)

    m = Minuit(fcn, c1=1.0, c2=1.0, c3=1.0, cp1=1.0, cp2=1.0, cp3=1.0)
    m.errordef = Minuit.LEAST_SQUARES
    m.migrad(ncall=10000)

    # make sure parameter uncertainties are estimated
    try:
        m.hesse()
    except Exception:
        pass

    print("\n==== Fit results for", label, "====")
    ndata = len(Q2)
    npar = len(m.parameters)  # 6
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
    os.makedirs("results/coverage", exist_ok=True)
    os.makedirs("results/q2_slices", exist_ok=True)
    os.makedirs("results/w_slices", exist_ok=True)
    os.makedirs("results/global/q2_slices", exist_ok=True)
    os.makedirs("results/global/w_slices", exist_ok=True)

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
    plt.savefig("results/coverage/coverage.png", dpi=150)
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
    c1,c2,c3,cp1,cp2,cp3 = params
    model_fine = sigma_model(Q2rep, Wfine, c1,c2,c3,cp1,cp2,cp3)

    plt.figure(figsize=(6,4))
    plt.errorbar(Wp, CSp, yerr=ERRp, fmt="o", ms=3, lw=1, label="data")
    plt.plot(Wfine, model_fine, "-", lw=2, label=f"model (χ²/ndf={chi2ndf:.3g})")
    plt.xlabel("W [GeV]")
    plt.ylabel(r"$\sigma_{\text{incl.}} \; \left[ \frac{\mu b}{\text{GeV}^{3}} \right]$")
    plt.title(f"{fit_type}: W-distribution @ Q2={Q2val:.3f} GeV^2")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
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
    c1,c2,c3,cp1,cp2,cp3 = params
    model_fine = sigma_model(Q2fine, Wrep, c1,c2,c3,cp1,cp2,cp3)

    plt.figure(figsize=(6,4))
    plt.errorbar(Q2p, CSp, yerr=ERRp, fmt="o", ms=3, lw=1, label="data")
    plt.plot(Q2fine, model_fine, "-", lw=2, label=f"model (χ²/ndf={chi2ndf:.3g})")
    plt.xlabel(r"$Q^2$ [GeV$^2$]")
    plt.ylabel(r"$\sigma_{\text{incl.}} \; \left[ \frac{\mu b}{\text{GeV}^{3}} \right]$")
    plt.title(f"{fit_type}: Q2-distribution @ W={Wval:.3f} GeV")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()

# ---------------------------------------------------
if __name__ == "__main__":
    t0 = time.time()
    ensure_dirs()

    # (0) Phase-space coverage
    plot_coverage(W_exp, Q2_exp)

    # containers to reuse for global-plotting later
    q2_fit_params = {}  # Q2 -> tuple(c1,c2,c3,cp1,cp2,cp3)
    w_fit_params  = {}  # W  -> tuple(...)

    # (i) Slice by Q2: fit + plot W-vs-model per slice
    for Q2Val in np.unique(Q2_exp):
        sel = (Q2_exp == Q2Val)
        m, chi2ndf = run_fit(Q2_exp[sel], W_exp[sel], CS_exp[sel], CS_tot_err[sel],
                             f"Q2={Q2Val:.3f}")
        params = tuple(m.values[name] for name in ["c1","c2","c3","cp1","cp2","cp3"])
        q2_fit_params[float(Q2Val)] = params
        outpng = f"results/q2_slices/Wdist_Q2_{Q2Val:.3f}.png"
        plot_slice_W(Q2Val, W_exp[sel], CS_exp[sel], CS_tot_err[sel],
                     params, outpng, chi2ndf, "Q2-sliced fit")

    # (ii) Slice by W: fit + plot Q2-vs-model per slice
    for WVal in np.unique(W_exp):
        sel = (W_exp == WVal)
        m, chi2ndf = run_fit(Q2_exp[sel], W_exp[sel], CS_exp[sel], CS_tot_err[sel],
                             f"W={WVal:.3f}")
        params = tuple(m.values[name] for name in ["c1","c2","c3","cp1","cp2","cp3"])
        w_fit_params[float(WVal)] = params
        outpng = f"results/w_slices/Q2dist_W_{WVal:.3f}.png"
        plot_slice_Q2(WVal, Q2_exp[sel], CS_exp[sel], CS_tot_err[sel],
                      params, outpng, chi2ndf, "W-sliced fit")

    # (iii) Global fit
    mglob, chi2ndf_glob = run_fit(Q2_exp, W_exp, CS_exp, CS_tot_err, "Global (all Q2,W)")
    glob_params = tuple(mglob.values[name] for name in ["c1","c2","c3","cp1","cp2","cp3"])

    for Q2Val in np.unique(Q2_exp):
        sel = (Q2_exp == Q2Val)
        outpng = f"results/global/q2_slices/Wdist_Q2_{Q2Val:.3f}_GLOBAL.png"
        plot_slice_W(Q2Val, W_exp[sel], CS_exp[sel], CS_tot_err[sel],
                     glob_params, outpng, chi2ndf_glob, "Global fit")

    for WVal in np.unique(W_exp):
        sel = (W_exp == WVal)
        outpng = f"results/global/w_slices/Q2dist_W_{WVal:.3f}_GLOBAL.png"
        plot_slice_Q2(WVal, Q2_exp[sel], CS_exp[sel], CS_tot_err[sel],
                      glob_params, outpng, chi2ndf_glob, "Global fit")

    print("\nTotal runtime: %.2f s" % (time.time()-t0))
