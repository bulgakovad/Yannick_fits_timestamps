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
# Anchor soft-penalty-constraint
ANCHOR_Q2        = 2.774    # GeV^2 (ANL-Osaka anchor)
USE_ANCHOR_PENALTY = True   # turn the soft constraint on/off
LAMBDA_ANCHOR      = 2.5    # strength of the penalty (try 0.5..20)
# If you prefer the penalty to be roughly size-independent, keep it per-point:
ANCHOR_PENALTY_PER_POINT = True
# ---------- Lambda-scan knobs for "sweetspot-fit" (Q2-sliced only) ----------
RUN_LAMBDA_SCAN_Q2 = True     # turn on/off per-slice sweet-spot scan
LAMBDA_MAX         = 100.0    # scan upper bound
N_LAMBDA           = 200       # number of grid points in [0, LAMBDA_MAX]
BALANCE_ON_REDUCED = False     # minimize |(chi2_data/ndf) - (chi2_pen/ndf/lambda)| if True
SCAN_OUTDIR        = "results_pen_v5/penalty_scan"  # where to drop CSV/plots
# --------------------------------------------------------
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

# Utility: break model cross-section up into 1-Pion and 2-Pion components
def sigma_components(Q2, W, c1, c2, c3, cp1, cp2, cp3):
    """
    Return (term_1pi, term_2pi, total) on the given Q2,W arrays.
    term_1pi = F2(c1,c2,c3) * sigma_1Pi_anchor(W)
    term_2pi = F2(cp1,cp2,cp3) * sigma_2Pi_anchor(W)
    """
    Q2arr = np.atleast_1d(Q2).astype(float)
    Warr  = np.atleast_1d(W).astype(float)
    N     = len(Q2arr)

    F2_1Pi, F2_2Pi = F2model.f2_eval_both_batch(
        N, Q2arr, Warr,
        np.array([c1,c2,c3], dtype=float),
        np.array([cp1,cp2,cp3], dtype=float),
        3)

    sig1Pi = np.interp(Warr, W_anchor, sigma_1Pi_anchor)
    sig2Pi = np.interp(Warr, W_anchor, sigma_2Pi_anchor)

    term1 = F2_1Pi * sig1Pi
    term2 = F2_2Pi * sig2Pi
    return term1, term2, (term1 + term2)

# Penalty-evaluator:
def _anchor_penalty(params, W):
    """
    Softly encourages F2(Q0^2, W; params) ~ 1 for both (c1,c2,c3) and (cp1,cp2,cp3).
    Penalty = sum_W [(F2_1(Q0^2,W)-1)^2 + (F2_2(Q0^2,W)-1)^2]
    Optionally averaged per-point so the scale doesn't blow up with N.
    """
    if not USE_ANCHOR_PENALTY:
        return 0.0

    c1, c2, c3, cp1, cp2, cp3 = params
    W = np.atleast_1d(W).astype(float)
    N = len(W)
    Q2_anchor = np.full(N, float(ANCHOR_Q2), dtype=float)

    F2_1Pi_Q0, F2_2Pi_Q0 = F2model.f2_eval_both_batch(
        N, Q2_anchor, W,
        np.array([c1,c2,c3], dtype=float),
        np.array([cp1,cp2,cp3], dtype=float),
        3
    )
    pen = np.sum((F2_1Pi_Q0 - 1.0)**2 + (F2_2Pi_Q0 - 1.0)**2)
    if ANCHOR_PENALTY_PER_POINT and N > 0:
        pen = pen / N
    return LAMBDA_ANCHOR * pen


# ---------------------------------------------------
# Chi2-evaluators:
def chi2(params, Q2, W, CS, CS_err):
    c1, c2, c3, cp1, cp2, cp3 = params
    model_vals = sigma_model(Q2, W, c1, c2, c3, cp1, cp2, cp3)
    resid = (CS - model_vals)/CS_err
    chi2_data = np.sum(resid**2)
    # --- soft anchor term ---
    chi2_pen  = _anchor_penalty(params, W)
    return chi2_data + chi2_pen

def chi2_data_only(params, Q2, W, CS, CS_err):
    c1, c2, c3, cp1, cp2, cp3 = params
    model_vals = sigma_model(Q2, W, c1, c2, c3, cp1, cp2, cp3)
    resid = (CS - model_vals) / CS_err
    return np.sum(resid**2)

def chi2_total(params, Q2, W, CS, CS_err):
    # used for minimization only
    return chi2_data_only(params, Q2, W, CS, CS_err) + _anchor_penalty(params, W)    

# ---------------------------------------------------
# Fit runner:
def run_fit(Q2, W, CS, CS_err, label, init_params=None, quiet=False):
    def fcn(c1,c2,c3,cp1,cp2,cp3):
        return chi2([c1,c2,c3,cp1,cp2,cp3], Q2, W, CS, CS_err)

    if init_params is None:
        m = Minuit(fcn, c1=1.0, c2=1.0, c3=1.0, cp1=1.0, cp2=1.0, cp3=1.0)
    else:
        c1,c2,c3,cp1,cp2,cp3 = [float(x) for x in init_params]
        m = Minuit(fcn, c1=c1, c2=c2, c3=c3, cp1=cp1, cp2=cp2, cp3=cp3)

    m.errordef = Minuit.LEAST_SQUARES
    m.migrad(ncall=20000)
    try:
        m.hesse()
    except Exception:
        pass

    ndata = len(Q2)
    npar  = len(m.parameters)  # 6
    dof   = max(1, ndata - npar)

    if not quiet:
        print("\n==== Fit results for", label, "====")
        for name in m.parameters:
            val = m.values[name]
            try:
                err = m.errors[name]
            except Exception:
                err = float("nan")
            print(f"{name} = {val:.6g} ± {err:.6g}")

    best = np.array([m.values[k] for k in ["c1","c2","c3","cp1","cp2","cp3"]], dtype=float)
    chi2_d   = chi2_data_only(best, Q2, W, CS, CS_err)
    chi2_pen = _anchor_penalty(best, W) if USE_ANCHOR_PENALTY else 0.0
    chi2_tot = chi2_d + chi2_pen
    ndf      = max(len(CS) - 6, 1)

    if not quiet:
        print(f"chi2_data: {chi2_d:.4g}  penalty: {chi2_pen:.4g}  chi2_total: {chi2_tot:.4g}  ndf: {ndf}  "
              f"chi2_data/ndf: {chi2_d/ndf:.4g}")

    legend_chi2_ndf = chi2_d / ndf
    return m, (chi2_tot/ndf), legend_chi2_ndf


# ---------------------------------------------------
# Minimal plotting helpers (no SciPy/pandas)
def ensure_dirs():
    os.makedirs("results_pen_v5/coverage", exist_ok=True)
    os.makedirs("results_pen_v5/q2_slices", exist_ok=True)
    os.makedirs("results_pen_v5/w_slices", exist_ok=True)
    os.makedirs("results_pen_v5/global/q2_slices", exist_ok=True)
    os.makedirs("results_pen_v5/global/w_slices", exist_ok=True)
    os.makedirs("results_pen_v5/parameters/q2_sliced", exist_ok=True)
    os.makedirs("results_pen_v5/parameters/w_sliced", exist_ok=True)
    os.makedirs("results_pen_v5/model_exports", exist_ok=True)
    os.makedirs("results_pen_v5/penalty_scan", exist_ok=True)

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
    plt.savefig("results_pen_v5/coverage/coverage.png", dpi=150)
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

    # individual contributions + total
    t1, t2, model_fine = sigma_components(Q2rep, Wfine, c1,c2,c3,cp1,cp2,cp3)

    plt.figure(figsize=(6,4))
    plt.errorbar(Wp, CSp, yerr=ERRp, fmt="o", ms=3, lw=1, label="data")
    plt.plot(Wfine, model_fine, "-", lw=2, label=f"model (χ²(data)/ndf={chi2ndf:.3g})")
    plt.plot(Wfine, t1, "--", lw=1.6, label="1π-contr.")
    plt.plot(Wfine, t2, "-.", lw=1.6, label="2π-contr.")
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

    # individual contributions + total
    t1, t2, model_fine = sigma_components(Q2fine, Wrep, c1,c2,c3,cp1,cp2,cp3)

    plt.figure(figsize=(6,4))
    plt.errorbar(Q2p, CSp, yerr=ERRp, fmt="o", ms=3, lw=1, label="data")
    plt.plot(Q2fine, model_fine, "-", lw=2, label=f"model (χ²(data)/ndf={chi2ndf:.3g})")
    plt.plot(Q2fine, t1, "--", lw=1.6, label="1π-contr.")
    plt.plot(Q2fine, t2, "-.", lw=1.6, label="2π-contr.")
    plt.xlabel(r"$Q^2$ [GeV$^2$]")
    plt.ylabel(r"$\sigma_{\text{incl.}} \; \left[ \frac{\mu b}{\text{GeV}^{3}} \right]$")
    plt.title(f"{fit_type}: Q2-distribution @ W={Wval:.3f} GeV")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()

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

# Lambda-scan helper:
def _lambda_scan_one_q2slice(Q2_slice, W_slice, CS_slice, ERR_slice, tag):
    """
    Scan lambda in [0, LAMBDA_MAX] with N_LAMBDA points, quiet fits.
    Return (lambda0, rows, best_params_at_lambda0).
    """
    os.makedirs(SCAN_OUTDIR, exist_ok=True)
    lambdas = np.linspace(0.0, float(LAMBDA_MAX), int(max(2, N_LAMBDA)))
    rows = []

    # warm-start: keep previous best as next init (helps speed/convergence)
    init_params = None
    saved_lambda = float(LAMBDA_ANCHOR)

    for lam in lambdas:
        # temporarily set global lambda
        globals()['LAMBDA_ANCHOR'] = float(lam)

        m, _, _ = run_fit(Q2_slice, W_slice, CS_slice, ERR_slice,
                          label=f"{tag} (λ={lam:.3g})",
                          init_params=init_params, quiet=True)
        best = np.array([m.values[k] for k in ["c1","c2","c3","cp1","cp2","cp3"]], dtype=float)
        chi2_d   = chi2_data_only(best, Q2_slice, W_slice, CS_slice, ERR_slice)
        chi2_pen = _anchor_penalty(best, W_slice) if USE_ANCHOR_PENALTY else 0.0
        ndf      = max(len(CS_slice) - 6, 1)

        rows.append({
            "lambda": float(lam),
            "chi2_data": float(chi2_d),
            "chi2_penalty": float(chi2_pen),
            "ndf": int(ndf),
            "params": tuple(float(p) for p in best),
            "npts": int(len(CS_slice)), 
        })
        init_params = best  # warm start next λ

    diffs = []
    for r in rows:
        lam  = r["lambda"]
        N    = r["npts"]
        ndf  = r["ndf"]

        if lam <= 0.0:
            diffs.append(float("inf"))
            continue

        # Rebuild R as a SUM (not per-point) to compare apples-to-apples
        R_sum_row = (r["chi2_penalty"] / lam) * (N if ANCHOR_PENALTY_PER_POINT else 1.0)

        if BALANCE_ON_REDUCED:
            diffs.append(abs((r["chi2_data"] / ndf) - (R_sum_row / ndf)))
        else:
            diffs.append(abs(r["chi2_data"] - R_sum_row))

    i0 = int(np.nanargmin(np.asarray(diffs, float)))
    lambda0 = rows[i0]["lambda"]
    best_params_lambda0 = rows[i0]["params"]



    # persist a small CSV + diagnostic plot
    csv_path = os.path.join(SCAN_OUTDIR, f"lambda_scan_Q2_{tag}.csv")
    with open(csv_path, "w") as f:
        f.write("lambda,chi2_data,chi2_penalty,ndf,c1,c2,c3,cp1,cp2,cp3\n")
        for r in rows:
            f.write("{:.6g},{:.6g},{:.6g},{},{}\n".format(
                r["lambda"], r["chi2_data"], r["chi2_penalty"], r["ndf"],
                ",".join(f"{v:.8g}" for v in r["params"])
            ))

    try:
        lam_arr = np.array([r["lambda"] for r in rows], float)
        N_arr   = np.array([r["npts"]   for r in rows], float)
        ndf_arr = np.array([r["ndf"]    for r in rows], float)

        # Data term
        d_arr_sum     = np.array([r["chi2_data"] for r in rows], float)
        d_arr_reduced = d_arr_sum / ndf_arr

        # Penalty term arrays
        pen_arr = np.array([r["chi2_penalty"] for r in rows], float)

        # Raw regularizer R_sum = (chi2_penalty / lambda) * (N if per-point else 1)
        # Avoid division by 0 with a vectorized where:
        if ANCHOR_PENALTY_PER_POINT:
            factor = N_arr
        else:
            factor = np.ones_like(N_arr)

        R_sum = np.where(lam_arr > 0.0, (pen_arr / lam_arr) * factor, np.inf)
        R_red = R_sum / ndf_arr

        if BALANCE_ON_REDUCED:
            y1, y2 = d_arr_reduced, R_red
            ylab = r"$\chi^2/\mathrm{ndf}$ (data)  vs  $R/\mathrm{ndf}$"
            bal_arr = np.abs(y1 - y2)
        else:
            y1, y2 = d_arr_sum, R_sum
            ylab = r"$\chi^2$ (data)  vs  $R$"
            bal_arr = np.abs(y1 - y2)


        # --- masking versus pathologic (infinite) results ---
        mask = np.isfinite(lam_arr) & np.isfinite(y1) & np.isfinite(y2)
        lam_plot = lam_arr[mask]
        y1_plot  = y1[mask]
        y2_plot  = y2[mask]
        bal_plot = np.abs(y1 - y2)[mask]    

        plt.figure(figsize=(6,4))
        plt.plot(lam_plot, y1_plot, "-o", ms=3,
                 label=r"$\chi^2_{\rm data}/\mathrm{ndf}$" if BALANCE_ON_REDUCED else r"$\chi^2_{\rm data}$")
        plt.plot(lam_plot, y2_plot, "-o", ms=3,
                 label=r"$R/\mathrm{ndf}$" if BALANCE_ON_REDUCED else r"$R$")
        plt.plot(lam_plot, bal_plot, "-o", ms=3, alpha=0.65,
                 label=r"$|\chi^2_{\rm data}-R|/\mathrm{ndf}$" if BALANCE_ON_REDUCED else r"$|\chi^2_{\rm data}-R|$")
        plt.axvline(lambda0, linestyle="--", linewidth=1.5, label=fr"$\lambda_0 \approx {lambda0:.2f}$")
        plt.xlabel(r"$\lambda$")
        plt.ylabel(ylab)
        plt.title(f"Penalty scan @ Q2={tag}")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        png_path = os.path.join(SCAN_OUTDIR, f"lambda_scan_Q2_{tag}.png")
        plt.savefig(png_path, dpi=150)
        plt.close()

        print(f"[scan] Q2={tag}: λ0 ≈ {lambda0:.3f}  |  CSV: {csv_path}  |  PNG: {png_path}")
    except Exception as e:
        import traceback
        print(f"[scan] ERROR while saving scan plot for Q2={tag}: {e}")
        traceback.print_exc()
        print(f"[scan] Q2={tag}: λ0 ≈ {lambda0:.3f}  |  CSV: {csv_path}")

    # restore original lambda
    globals()['LAMBDA_ANCHOR'] = saved_lambda
    return lambda0, rows, best_params_lambda0


# ---------------------------------------------------
if __name__ == "__main__":
    t0 = time.time()
    ensure_dirs()

    # (0) Phase-space coverage
    plot_coverage(W_exp, Q2_exp)

    # containers to reuse for global-plotting later
    q2_fit_params = {}  # Q2 -> tuple(c1,c2,c3,cp1,cp2,cp3)
    w_fit_params  = {}  # W  -> tuple(...)

    # NEW: also keep 1σ errors (if available from HESSE)
    q2_fit_errors = {}      # Q2 -> (σ_c1,...,σ_cp3)
    w_fit_errors  = {}      # W  -> (...)

    # (i) Slice by Q2: fit + plot W-vs-model per slice
    for Q2Val in np.unique(Q2_exp):
        sel = (Q2_exp == Q2Val)

        # --- Sweet-spot scan (quiet) to pick lambda0 for THIS Q2 slice ---
        init_for_final = None
        if RUN_LAMBDA_SCAN_Q2:
            tag = f"{Q2Val:.3f}"
            lambda0, _rows, _best_at_lambda0 = _lambda_scan_one_q2slice(
                Q2_exp[sel], W_exp[sel], CS_exp[sel], CS_tot_err[sel], tag
            )
            # Use λ0 for THIS slice
            LAMBDA_ANCHOR = float(lambda0)
            print(f"[scan] Using λ0={LAMBDA_ANCHOR:.3f} for Q2={Q2Val:.3f} GeV^2")

            # Optional: warm-start the final fit at λ0 from the best scan params
            init_for_final = _best_at_lambda0
        else:
            init_for_final = None

        # --- Now do the actual (visible) fit at the chosen λ (or current λ) ---
        m, chi2ndf, leg_chi2ndf = run_fit(
                Q2_exp[sel], W_exp[sel], CS_exp[sel], CS_tot_err[sel],
                label=f"Q2={Q2Val:.3f} (λ={LAMBDA_ANCHOR:.3g})",
                init_params=init_for_final, quiet=False
                )

        params = tuple(m.values[name] for name in ["c1","c2","c3","cp1","cp2","cp3"])
        q2_fit_params[float(Q2Val)] = params
        perrs = tuple(m.errors[name] for name in ["c1","c2","c3","cp1","cp2","cp3"])
        q2_fit_errors[float(Q2Val)] = perrs

        # Include λ in filename so you can tell which λ the plot corresponds to
        outpng = f"results_pen_v5/q2_slices/Wdist_Q2_{Q2Val:.3f}_lam{LAMBDA_ANCHOR:.3g}.png"
        plot_slice_W(
            Q2Val, W_exp[sel], CS_exp[sel], CS_tot_err[sel],
            params, outpng, leg_chi2ndf, f"Q2-sliced fit (λ={LAMBDA_ANCHOR:.3g})"
        )

        # --- If this is the anchor Q2, export model terms on ANL W-grid (unchanged) ---
        if np.isclose(Q2Val, ANCHOR_Q2, atol=1e-6):
            mask_W = (W_anchor <= W_CUTOFF)
            W_grid = W_anchor[mask_W]
            Q2_rep = np.full_like(W_grid, float(ANCHOR_Q2))
            t1, t2, total = sigma_components(Q2_rep, W_grid, *params)
            outdat = np.column_stack([W_grid, total, t1, t2])
            fname = f"results_pen_v5/model_exports/anchor_Q2_{ANCHOR_Q2:.3f}_components.dat"
            np.savetxt(fname, outdat, fmt="%.6f")
            print(f"[export] W-grid components written to: {fname}")


    # (ii) Slice by W: fit + plot Q2-vs-model per slice
    for WVal in np.unique(W_exp):
        sel = (W_exp == WVal)
        m, chi2ndf, leg_chi2ndf = run_fit(Q2_exp[sel], W_exp[sel], CS_exp[sel], CS_tot_err[sel],
                                          f"W={WVal:.3f}")
        params = tuple(m.values[name] for name in ["c1","c2","c3","cp1","cp2","cp3"])
        w_fit_params[float(WVal)] = params
        perrs = tuple(m.errors[name] for name in ["c1","c2","c3","cp1","cp2","cp3"])
        w_fit_errors[float(WVal)] = perrs
        outpng = f"results_pen_v5/w_slices/Q2dist_W_{WVal:.3f}.png"
        plot_slice_Q2(WVal, Q2_exp[sel], CS_exp[sel], CS_tot_err[sel],
                      params, outpng, leg_chi2ndf, "W-sliced fit")

    # ---------- Parameter-vs-slice plots ----------
    par_names  = ["c1","c2","c3","cp1","cp2","cp3"]
    par_labels = [
        r"$c_1$", r"$c_2$", r"$c_3$",
        r"$c'_1$", r"$c'_2$", r"$c'_3$",
    ]

    # Q2-sliced: params vs Q2
    if q2_fit_params:
        Q2_keys = np.array(sorted(q2_fit_params.keys()))
        vals = np.array([q2_fit_params[k] for k in Q2_keys])
        errs = np.array([q2_fit_errors.get(k, (np.nan,)*6) for k in Q2_keys])
        for j, (pname, plabel) in enumerate(zip(par_names, par_labels)):
            _plot_param_series(
                Q2_keys, vals[:, j], errs[:, j],
                xlabel=r"$Q^2$ [GeV$^2$]",
                par_label=plabel,
                outpng=f"results_pen_v5/parameters/q2_sliced/{pname}_vs_Q2.png",
                title_tag=f"Q2-sliced fit: {plabel} vs $Q^2$"
            )

# W-sliced: params vs W
    if w_fit_params:
        W_keys = np.array(sorted(w_fit_params.keys()))
        vals = np.array([w_fit_params[k] for k in W_keys])
        errs = np.array([w_fit_errors.get(k, (np.nan,)*6) for k in W_keys])
        for j, (pname, plabel) in enumerate(zip(par_names, par_labels)):
            _plot_param_series(
                W_keys, vals[:, j], errs[:, j],
                xlabel="W [GeV]",
                par_label=plabel,
                outpng=f"results_pen_v5/parameters/w_sliced/{pname}_vs_W.png",
                title_tag=f"W-sliced fit: {plabel} vs W"
            )
# ---------------------------------------------------


    # (iii) Global fit
    mglob, chi2ndf_glob, leg_chi2ndf_glob = run_fit(Q2_exp, W_exp, CS_exp, CS_tot_err, "Global (all Q2,W)")
    glob_params = tuple(mglob.values[name] for name in ["c1","c2","c3","cp1","cp2","cp3"])

    for Q2Val in np.unique(Q2_exp):
        sel = (Q2_exp == Q2Val)
        outpng = f"results_pen_v5/global/q2_slices/Wdist_Q2_{Q2Val:.3f}_GLOBAL.png"
        plot_slice_W(Q2Val, W_exp[sel], CS_exp[sel], CS_tot_err[sel],
                     glob_params, outpng, leg_chi2ndf_glob, "Global fit")

    for WVal in np.unique(W_exp):
        sel = (W_exp == WVal)
        outpng = f"results_pen_v5/global/w_slices/Q2dist_W_{WVal:.3f}_GLOBAL.png"
        plot_slice_Q2(WVal, Q2_exp[sel], CS_exp[sel], CS_tot_err[sel],
                      glob_params, outpng, leg_chi2ndf_glob, "Global fit")

    print("\nTotal runtime: %.2f s" % (time.time()-t0))
