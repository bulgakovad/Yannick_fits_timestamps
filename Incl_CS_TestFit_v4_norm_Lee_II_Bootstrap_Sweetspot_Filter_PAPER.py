#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
(see previous cell for full docstring—this script bootstraps the sweet-spot fit.)
"""
import os, json, time, re, glob
import numpy as np
import matplotlib.pyplot as plt


# --- Helper: load external PDF cross-section curves (W vs sigma) for a given Q2 ---
def _load_pdf_curve_for_Q2(q2_target, root_rel="pdf_xsecs_tables_NEW/pdf_xsecs_tables", tol=5e-4):
    """Return (W, sigma) for the PDF-based cross section at requested Q2, if present.
    Matches files like 'pdf_xsecs_Q2=<Q2>_E=<E>.dat' under the given folder.
    """
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    search_dir = os.path.join(here, root_rel)
    if not os.path.isdir(search_dir):
        return None
    files = glob.glob(os.path.join(search_dir, "pdf_xsecs_Q2=*_E=*.dat"))
    candidates = []
    for f in files:
        base = os.path.basename(f)
        m = re.match(r"pdf_xsecs_Q2=([0-9.]+)_E=([0-9.]+)\.dat\Z", base)
        if not m:
            continue
        q2 = float(m.group(1)); E = float(m.group(2))
        if abs(q2 - float(q2_target)) <= tol:
            candidates.append((E, f))
    if not candidates:
        return None
    E_pref = 10.6 if float(q2_target) < 12.0 else (15.0 if float(q2_target) < 16.0 else 22.0)
    candidates.sort(key=lambda t: (abs(t[0]-E_pref), t[1]))
    fsel = candidates[0][1]
    try:
        # files have a header line: "Q2  W  TMC_HT_xsection"
        arr = np.loadtxt(fsel, skiprows=1)
        # col1 = W, col2 = σ
        W = arr[:, 1].astype(float)
        S = arr[:, 2].astype(float)
        # ensure monotonic in W
        o = np.argsort(W)
        return (W[o], S[o])

    except Exception:
        return None


# --- Helper: load NLO PDF cross-sections (same format: header + 3 cols: Q2, W, sigma) ---
def _load_pdf_curve_for_Q2_NLO(q2_target, root_rel="NLO_pdf_xsecs_tables", tol=5e-4):
    """
    Return (W, sigma) for the NLO PDF cross section at requested Q2, if present.
    Expects files named: 'NLO_pdf_xsecs_Q2=<Q2>_E=<E>.dat' under root_rel.
    """
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    search_dir = os.path.join(here, root_rel)
    if not os.path.isdir(search_dir):
        return None
    files = glob.glob(os.path.join(search_dir, "NLO_pdf_xsecs_Q2=*_E=*.dat"))
    candidates = []
    for f in files:
        base = os.path.basename(f)
        m = re.match(r"NLO_pdf_xsecs_Q2=([0-9.]+)_E=([0-9.]+)\.dat\Z", base)
        if not m:
            continue
        q2 = float(m.group(1)); E = float(m.group(2))
        if abs(q2 - float(q2_target)) <= tol:
            candidates.append((E, f))
    if not candidates:
        return None
    E_pref = 10.6 if float(q2_target) < 12.0 else (15.0 if float(q2_target) < 16.0 else 22.0)
    candidates.sort(key=lambda t: (abs(t[0]-E_pref), t[1]))
    fsel = candidates[0][1]
    try:
        # header: Q2  W  sigma
        arr = np.loadtxt(fsel, skiprows=1)
        W = arr[:, 1].astype(float)
        S = arr[:, 2].astype(float)
        o = np.argsort(W)
        return (W[o], S[o])
    except Exception:
        return None



from iminuit import Minuit

NBOOT         = 1500
RNG_SEED      = 12345
NCALL_MIGRAD  = 20000

RES_N         = 350
Q2_MIN, Q2_MAX = 2.5, 10.0
W_MIN,  W_MAX  = 1.08, 2.0

Q2_PRED = [11.25,20.0,22.5,25.0,30.0]

# Q2 values that come from pseudo-data and should be treated as \"data\" in plots
PSEUDO_Q2_SET = {12.0, 14.0, 16.0, 18.0}

ANCHOR_Q2 = 2.774
TINY_F2   = 1e-12

# --- Soft-boxing (Huber-style) for stability on r-parameters -----------------
# Each entry: {"mu": center, "halfwidth": H, "lam": strength}
# If "mu" is None, we auto-fill it from the sweet-spot start values.
SOFTBOX = {
    "r1": {"mu": None, "halfwidth": 1.0, "lam": 0.65},
    "r2": {"mu": None, "halfwidth": 2.2, "lam": 0.65},
}

def _huber_softbox_term(x, mu, H, lam):
    """Penalty in chi2 units; quadratic inside |x-mu|<=H, linear outside."""
    if H is None or H <= 0 or lam is None or lam <= 0:
        return 0.0
    t = (x - mu) / H
    a = abs(t)
    return 0.5 * lam * (t*t) if a <= 1.0 else lam * (a - 0.5)

def _softbox_penalty(theta, centers):
    # theta = (alpha,beta,r1,r2,rp1,rp2)
    names = ["alpha","beta","r1","r2","rp1","rp2"]
    pen = 0.0
    for k, spec in SOFTBOX.items():
        if k not in names: 
            continue
        j = names.index(k)
        mu = spec.get("mu", None)
        if mu is None:
            mu = centers.get(k, None)
        H  = float(spec.get("halfwidth", 1.0))
        lam= float(spec.get("lam", 0.0))
        if mu is None:
            continue  # no center provided; disable penalty for this param
        pen += _huber_softbox_term(float(theta[j]), float(mu), H, lam)
    return pen


EXP_DATA_PATH   = "exp_data/Incl_CS_AllData.dat"
ANL_ANCHOR_10p6 = "xsecs_tables/ANL_xsecs_tables/xsecs_for_Q2=2.774_E=10.6_clip.txt"
ANL_ANCHOR_15p0 = "xsecs_tables/ANL_xsecs_tables/xsecs_for_Q2=2.774_E=15.0_clip.txt"
ANL_ANCHOR_22p0 = "xsecs_tables/ANL_xsecs_tables/xsecs_for_Q2=2.774_E=22.0_clip.txt"
PDF_BASE_MODELB = "xsecs_tables/pdf_xsecs_ModelB"

SWEETCARD_JSON  = "results_norm_Lee_II_ModelB/global/fitcard_sweetspot.json"
OUT_ROOT = "results_norm_Lee_II_ModelB/bootstrap_sweetspot"
EE_TO_iEe = {10.6: 1, 15.0: 2, 22.0: 3}

def _ensure_dir(p):
    d = os.path.dirname(p)
    if d:
        os.makedirs(d, exist_ok=True)

def _mkdirs():
    for sub in ["params","bands/w","bands/q2","bands/pred_q2","tables","hists"]:
        os.makedirs(os.path.join(OUT_ROOT, sub), exist_ok=True)

def load_anl_tables():
    A1 = np.loadtxt(ANL_ANCHOR_10p6)
    A2 = np.loadtxt(ANL_ANCHOR_15p0)
    A3 = np.loadtxt(ANL_ANCHOR_22p0)
    W1 = A1[:,0]; sig1_full = A1[:,1]; sig1_1pi = A1[:,2]
    W2 = A2[:,0]; sig2_full = A2[:,1]; sig2_1pi = A2[:,2]
    W3 = A3[:,0]; sig3_full = A3[:,1]; sig3_1pi = A3[:,2]
    sig1_2pi = sig1_full - sig1_1pi
    sig2_2pi = sig2_full - sig2_1pi
    sig3_2pi = sig3_full - sig3_1pi
    o1 = np.argsort(W1); o2 = np.argsort(W2); o3 = np.argsort(W3)
    W1 = W1[o1]; sig1_1pi = sig1_1pi[o1]; sig1_2pi = sig1_2pi[o1]
    W2 = W2[o2]; sig2_1pi = sig2_1pi[o2]; sig2_2pi = sig2_2pi[o2]
    W3 = W3[o3]; sig3_1pi = sig3_1pi[o3]; sig3_2pi = sig3_2pi[o3]
    return (W1, sig1_1pi, sig1_2pi), (W2, sig2_1pi, sig2_2pi), (W3, sig3_1pi, sig3_2pi)

def read_sweetspot_rparams(card_path):
    with open(card_path, "r") as f:
        d = json.load(f)
    if "params" in d:
        fp = d["params"]
        scale = float(d.get("scale", d.get("pseudo_error_scale", 1.0)))
    elif "migrad_runs" in d:
        runs = d["migrad_runs"]
        best = min((r for r in runs if "chi2_over_ndf" in r), key=lambda r: float(r.get("chi2_over_ndf", 1e99)))
        fp = best["final_params"]
        scale = float(d.get("scale", d.get("pseudo_error_scale", 1.0)))
    else:
        raise RuntimeError("Sweet-spot card has unexpected structure.")
    alpha = float(fp["alpha"]); beta = float(fp["beta"])
    c1 = float(fp["c1"]); c2 = float(fp["c2"]); c3 = float(fp["c3"])
    cp1 = float(fp["cp1"]); cp2 = float(fp["cp2"]); cp3 = float(fp["cp3"])
    def _safe_ratio(a, b): return 0.0 if abs(a) < 1e-30 else float(b / a)
    r1  = _safe_ratio(c1, c2)
    r2  = _safe_ratio(c1, c3)
    rp1 = _safe_ratio(cp1, cp2)
    rp2 = _safe_ratio(cp1, cp3)
    return {"alpha":alpha,"beta":beta,"r1":r1,"r2":r2,"rp1":rp1,"rp2":rp2}, scale

# Fortran interface (names follow user's modules)
import F2_interface as F2model
def F2_norm_batch(q2_arr, w_arr, r1, r2, rp1, rp2):
    q2_arr = np.atleast_1d(q2_arr).astype(float)
    w_arr  = np.atleast_1d(w_arr).astype(float)
    N = len(q2_arr)
    c  = np.array([1.0, r1, r2], float)
    cp = np.array([1.0, rp1, rp2], float)
    F2_1_Q, F2_2_Q = F2model.f2_eval_both_batch(N, q2_arr, w_arr, c, cp, 3)
    Q0 = np.full(N, float(ANCHOR_Q2), float)
    F2_1_Q0, F2_2_Q0 = F2model.f2_eval_both_batch(N, Q0, w_arr, c, cp, 3)
    F2_1_Q0 = np.where(np.abs(F2_1_Q0) < TINY_F2, TINY_F2, F2_1_Q0)
    F2_2_Q0 = np.where(np.abs(F2_2_Q0) < TINY_F2, TINY_F2, F2_2_Q0)
    return (F2_1_Q / F2_1_Q0), (F2_2_Q / F2_2_Q0)

def sigma_components_r(Q2, W, alpha, beta, r1, r2, rp1, rp2, W_anchor, sig1_anchor, sig2_anchor):
    Q2 = np.atleast_1d(Q2).astype(float)
    W  = np.atleast_1d(W).astype(float)
    F2_1, F2_2 = F2_norm_batch(Q2, W, r1, r2, rp1, rp2)
    A = np.exp(alpha * (Q2 - float(ANCHOR_Q2)))
    B = np.exp(beta  * (Q2 - float(ANCHOR_Q2)))
    sig1 = np.interp(W, W_anchor, sig1_anchor)
    sig2 = np.interp(W, W_anchor, sig2_anchor)
    term1 = A * F2_1 * sig1
    term2 = B * F2_2 * sig2
    return term1, term2, (term1 + term2)

def sigma_components_pred_r(Q2, W, iEe, alpha, beta, r1, r2, rp1, rp2, tables):
    (W1,s1_1pi,s1_2pi), (W2,s2_1pi,s2_2pi), (W3,s3_1pi,s3_2pi) = tables
    if iEe == 1:
        return sigma_components_r(Q2, W, alpha, beta, r1, r2, rp1, rp2, W1, s1_1pi, s1_2pi)
    elif iEe == 2:
        return sigma_components_r(Q2, W, alpha, beta, r1, r2, rp1, rp2, W2, s2_1pi, s2_2pi)
    else:
        return sigma_components_r(Q2, W, alpha, beta, r1, r2, rp1, rp2, W3, s3_1pi, s3_2pi)

def chi2_pred_r(theta, Q2, W, CS, CS_err, iEe, anchor_tables, soft_centers, penalty_weight=1.0):
    alpha, beta, r1, r2, rp1, rp2 = theta
    model = np.empty_like(CS, dtype=float)
    for code in (1, 2, 3):
        m = (iEe == code)
        if not np.any(m):
            continue
        _, _, tot = sigma_components_pred_r(Q2[m], W[m], int(code), alpha, beta, r1, r2, rp1, rp2, anchor_tables)
        model[m] = tot
    resid = (CS - model) / CS_err
    chi2 = float(np.sum(resid * resid))
    if penalty_weight != 0.0:
        chi2 += _softbox_penalty(theta, soft_centers)
    return chi2

def fit_migrad_r_all(Q2, W, CS, CS_err, iEe, start_params, anchor_tables, penalty_weight=1.0):
    # Soft-box centers: default to sweet-spot start unless user specified SOFTBOX[...]['mu']
    def _resolve_mu(name):
        spec = SOFTBOX.get(name, {}) or {}
        mu = spec.get('mu', None)
        return start_params.get(name) if mu is None else mu
    soft_centers = {
        'r1': _resolve_mu('r1'),
        'r2': _resolve_mu('r2'),
    }
    def fcn(alpha, beta, r1, r2, rp1, rp2):
        return chi2_pred_r([alpha,beta,r1,r2,rp1,rp2],
                           Q2, W, CS, CS_err, iEe, anchor_tables, soft_centers,
                           penalty_weight=penalty_weight)

    m = Minuit(fcn,
        alpha=float(start_params["alpha"]), beta=float(start_params["beta"]),
        r1=float(start_params["r1"]), r2=float(start_params["r2"]),
        rp1=float(start_params["rp1"]), rp2=float(start_params["rp2"]))
    m.errordef = Minuit.LEAST_SQUARES
    m.limits["alpha"] = (-10.0, 5.0)
    m.limits["beta"]  = (-10.0, 5.0)
    for name in ("r1","r2","rp1","rp2"):
        m.limits[name] = (-500.0, 500.0)
    m.migrad(ncall=NCALL_MIGRAD)
    try: m.hesse()
    except Exception: pass
    return m

def make_bootstrap_dataset(Q2, W, CS, CS_err, iEe, rng):
    CS_star = rng.normal(loc=CS, scale=CS_err)
    return Q2, W, CS_star, CS_err, iEe

def _lin(a, b, n):
    a = float(a); b = float(b); n=int(max(1,n))
    if b <= a: return np.array([a], float)
    return np.linspace(a, b, n)

def compute_bands_over_W(Q2val, params_samples, anchor_tables, percentiles=(2.5,16,50,84,97.5)):
    Wgrid = _lin(W_MIN, W_MAX, RES_N)
    Q2rep = np.full_like(Wgrid, float(Q2val))
    # choose energy by Q² (same rule you use elsewhere)
    iEe = 1 if float(Q2val) < 12.0 else (2 if float(Q2val) < 16.0 else 3)
    curves = []
    for (alpha,beta,r1,r2,rp1,rp2) in params_samples:
        _, _, model = sigma_components_pred_r(Q2rep, Wgrid, iEe, alpha,beta,r1,r2,rp1,rp2, anchor_tables)
        curves.append(model)
    if not curves:
        return Wgrid, None
    M = np.vstack(curves)
    P = np.percentile(M, q=np.array(percentiles, float), axis=0)
    return Wgrid, P

def choose_iEe_for_Q2(Q2pred: float) -> int:
    if Q2pred < 12.0: return 1
    elif Q2pred < 16.0: return 2
    else: return 3

def compute_bands_pred_Q2(Q2val, params_samples, anchor_tables, percentiles=(2.5,16,50,84,97.5)):
    Wgrid = _lin(W_MIN, W_MAX, RES_N)
    Q2rep = np.full_like(Wgrid, float(Q2val))
    iEe   = choose_iEe_for_Q2(float(Q2val))
    curves = []
    for (alpha,beta,r1,r2,rp1,rp2) in params_samples:
        _, _, model = sigma_components_pred_r(Q2rep, Wgrid, iEe, alpha,beta,r1,r2,rp1,rp2, anchor_tables)
        curves.append(model)
    if not curves: return Wgrid, None
    M = np.vstack(curves); P = np.percentile(M, q=np.array(percentiles, float), axis=0)
    return Wgrid, P

def plot_histograms(param_samples, params_b0, outdir):
    names = ["alpha","beta","r1","r2","rp1","rp2"]
    arr = np.asarray(param_samples, float)
    for j, name in enumerate(names):
        plt.figure(figsize=(5,3.5))
        vals = arr[:, j]
        plt.hist(vals, bins=40, alpha=0.8)
        qs = np.percentile(vals, [2.5,16,50,84,97.5])
        for q,c in zip(qs, ["red","orange","black","orange","red"]):
            plt.axvline(q, color=c, lw=1.2, ls="--")
        plt.axvline(params_b0[j], linestyle='-', linewidth=2.0, color='darkorange')
        plt.xlabel(name); plt.ylabel("count")
        plt.title(f"Bootstrap distribution: {name}")
        plt.grid(True, alpha=0.3); plt.tight_layout()
        fn = os.path.join(outdir, f"hist_{name}.png")
        plt.savefig(fn, dpi=140); plt.close()

def plot_bands_Wslice(Q2val, W_data, CS_data, ERR_data, Wgrid, P, outpng,
                      label="Bootstrap bands", central=None, pseudo=None,
                      onepi=None, pdf_curve=None, pdf_label="PDF curve (TMC_HT)"):
    if P is None: return
    p2, p16, p50, p84, p98 = P
    plt.figure(figsize=(6,4))
    if W_data.size:
        plt.errorbar(W_data, CS_data, yerr=ERR_data, fmt="o", ms=3, lw=1, label="data")
    # Optional pseudo-data overlay (magenta triangles with magenta error bars)
    if pseudo is not None:
        Wp, CSp, ERRp = pseudo
        if len(Wp):
            plt.errorbar(Wp, CSp, yerr=ERRp, fmt="^", ms=4, lw=1,
                         ecolor="m", mec="m", mfc="m", color="m", label="pseudo-data")
    plt.fill_between(Wgrid, p16, p84, alpha=0.35, label="68% band", zorder=1)
    plt.fill_between(Wgrid, p2,  p98, alpha=0.22, label="95% band", zorder=0)
    plt.plot(Wgrid, p16, "-", lw=1.2, alpha=0.8)
    plt.plot(Wgrid, p84, "-", lw=1.2, alpha=0.8)
    if central is not None:
        plt.plot(Wgrid, central, "-", lw=2.5, color="g", label="b=0 refit (central)", zorder=3)
    else:
        plt.plot(Wgrid, p50, "-", lw=2.0, label="median model", zorder=3)
    
    # Overlays for paper-plots (optional)
    if onepi is not None:
        plt.plot(Wgrid, onepi, linestyle='--', linewidth=2.0, color='g', label='1$\\pi$ (b=0)')
    if pdf_curve is not None:
        Wpdf, Spdf = pdf_curve
        if len(Wpdf):
            wcut = float(W_CUTOFF) if 'W_CUTOFF' in globals() else 2.0
            m = (Wpdf <= wcut)
            plt.plot(Wpdf[m], Spdf[m], '-', linewidth=2.2, color='orange', label=pdf_label)
            
    plt.xlabel("W [GeV]"); plt.ylabel(r"$\sigma_{\text{incl.}}\;[\mu b/\text{GeV}^3]$")
    plt.title(f"{label}: W-slice @ Q2={Q2val:.3f} GeV$^2$")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    _ensure_dir(outpng); plt.savefig(outpng, dpi=150); plt.close()

def plot_bands_Q2slice(Wval, Q2_data, CS_data, ERR_data, Q2grid, P, outpng, label="Bootstrap bands", central=None):
    if P is None: return
    p2, p16, p50, p84, p98 = P
    plt.figure(figsize=(6,4))
    if Q2_data.size:
        plt.errorbar(Q2_data, CS_data, yerr=ERR_data, fmt="o", ms=3, lw=1, label="data")
    plt.fill_between(Q2grid, p16, p84, alpha=0.35, label="68% band", zorder=1)
    plt.fill_between(Q2grid, p2,  p98, alpha=0.22, label="95% band", zorder=0)
    plt.plot(Q2grid, p16, "-", lw=1.2, alpha=0.8)
    plt.plot(Q2grid, p84, "-", lw=1.2, alpha=0.8)
    if central is not None:
        plt.plot(Q2grid, central, "-", lw=2.5, label="b=0 refit (central)", zorder=3)
    else:
        plt.plot(Q2grid, p50, "-", lw=2.0, label="median model", zorder=3)
    plt.xlabel(r"$Q^2$ [GeV$^2$]"); plt.ylabel(r"$\sigma_{\text{incl.}}\;[\mu b/\text{GeV}^3]$")
    plt.title(f"{label}: Q2-slice @ W={Wval:.3f} GeV")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    _ensure_dir(outpng); plt.savefig(outpng, dpi=150); plt.close()

def save_band_table(xgrid, P, central, outdat):
    if P is None: return
    _ensure_dir(outdat)
    p2, p16, p50, p84, p98 = P
    M = np.column_stack([xgrid, central, p16, p84, p2, p98])
    np.savetxt(outdat, M, fmt="%.6f " + " ".join(["%.8e"]*5))

USE_SYS_ERRORS = True
W_CUTOFF = 2.0

def load_experiment_and_build_pseudo(pseudo_error_scale):
    exp = np.loadtxt(EXP_DATA_PATH)
    Q2_exp = exp[:,0]; W_exp = exp[:,1]
    CS_exp = exp[:,3]; CS_stat = exp[:,4]; CS_sys = exp[:,5]
    if USE_SYS_ERRORS:
        CS_tot_err = np.sqrt(CS_stat**2 + CS_sys**2)
    else:
        CS_tot_err = CS_stat
    SCALE = 1e-3
    CS_exp     = CS_exp * SCALE
    CS_stat    = CS_stat * SCALE
    CS_sys     = CS_sys * SCALE
    CS_tot_err = CS_tot_err * SCALE
    mcut = (W_exp <= W_CUTOFF)
    Q2_exp, W_exp, CS_exp, CS_tot_err = Q2_exp[mcut], W_exp[mcut], CS_exp[mcut], CS_tot_err[mcut]
    W_common = np.unique(W_exp)
    error_fract = {}
    for wval in W_common:
        m = (W_exp == wval) & np.isfinite(CS_exp) & (CS_exp != 0.0) & np.isfinite(CS_tot_err)
        if not np.any(m): continue
        rel = np.abs(CS_tot_err[m] / CS_exp[m])
        rel = rel[np.isfinite(rel) & (rel >= 0)]
        if rel.size: error_fract[wval] = float(np.mean(rel))
    if len(error_fract) < len(W_common):
        g = float(np.mean([v for v in error_fract.values()]) if error_fract else 0.2)
        for w in W_common: error_fract.setdefault(w, g)

    PDF_CURVE_FILES = {
        12.0: [(15.0, "pdf_xsecs_Q2=12_E=15.dat")],
        14.0: [(15.0, "pdf_xsecs_Q2=14_E=15.dat")],
        16.0: [(22.0, "pdf_xsecs_Q2=16_E=22.dat")],
        18.0: [(22.0, "pdf_xsecs_Q2=18_E=22.dat")],
    }
    def _load_pdf_curves_for_q2_modelB(q2_val, wmax, wmin):
        curves = []
        wmin_f = float(wmin); wmax_f = float(wmax); eps = 1e-9
        files = PDF_CURVE_FILES.get(float(q2_val), [])
        for (Ee, relpath) in files:
            try:
                path = os.path.join(PDF_BASE_MODELB, relpath)
                try:
                    arr = np.loadtxt(path, usecols=(1,3))
                except Exception:
                    arr = np.loadtxt(path, usecols=(1,3), skiprows=1)
                if arr.ndim == 1:
                    Wtab = np.array([float(arr[0])], float); XStab = np.array([float(arr[1])], float)
                else:
                    Wtab = arr[:,0].astype(float); XStab = arr[:,1].astype(float)
                idx = np.argsort(Wtab); Wtab = Wtab[idx]; XStab = XStab[idx]
                m = (Wtab >= wmin_f - eps) & (Wtab <= wmax_f + eps) & np.isfinite(XStab)
                Wtab = Wtab[m]; XStab = XStab[m]
                if Wtab.size: curves.append((Wtab, XStab, float(Ee)))
            except Exception as e:
                print(f"[warn] Could not read ModelB PDF table '{relpath}': {e}")
        return curves
    Q2_pseudo, W_pseudo, CS_pseudo, ERR_pseudo, IEE_pseudo = [], [], [], [], []
    MODELB_Q2_LIST = [12.0, 14.0, 16.0, 18.0]
    for q2 in MODELB_Q2_LIST:
        curvesB = _load_pdf_curves_for_q2_modelB(q2, W_MAX, W_MIN)
        if not curvesB:
            print(f"[ModelB] No curves for Q2={q2:g} in {PDF_BASE_MODELB}")
            continue
        for (Wtab, XStab, Ee) in curvesB:
            iEe = EE_TO_iEe.get(float(Ee))
            if iEe is None:
                print(f"[ModelB] Beam energy {Ee} GeV not mapped → skip."); continue
            cs_interp = np.interp(W_common, Wtab, XStab, left=np.nan, right=np.nan)
            for wval, cs in zip(W_common, cs_interp):
                if not np.isfinite(cs): continue
                err = abs(error_fract.get(wval, 0.2) * cs)
                Q2_pseudo.append(q2); W_pseudo.append(float(wval))
                CS_pseudo.append(float(cs)); ERR_pseudo.append(float(err))
                IEE_pseudo.append(int(iEe))
    Q2_p = np.array(Q2_pseudo, float); W_p = np.array(W_pseudo, float)
    CS_p = np.array(CS_pseudo, float); ERR_p = np.array(ERR_pseudo, float)
    IEE_p= np.array(IEE_pseudo,int)
    if ERR_p.size and float(pseudo_error_scale) != 1.0:
        ERR_p *= float(pseudo_error_scale)
    iEe_real = np.full_like(Q2_exp, fill_value=1, dtype=int)
    if Q2_p.size:
        Q2_all = np.concatenate([Q2_exp, Q2_p])
        W_all  = np.concatenate([W_exp,  W_p ])
        CS_all = np.concatenate([CS_exp, CS_p])
        ERR_all= np.concatenate([CS_tot_err, ERR_p])
        IEE_all= np.concatenate([iEe_real, IEE_p])
    else:
        Q2_all, W_all, CS_all, ERR_all, IEE_all = Q2_exp, W_exp, CS_exp, CS_tot_err, iEe_real
    print(f"[sweetspot-bootstrap] Added {Q2_p.size} pseudo points; total N={Q2_all.size}.  Using pseudo_error_scale={pseudo_error_scale}")
    return Q2_all, W_all, CS_all, ERR_all, IEE_all

def main():
    t0 = time.time(); _mkdirs()
    tables = load_anl_tables()
    start_r, sweet_scale = read_sweetspot_rparams(SWEETCARD_JSON)
    Q2_all, W_all, CS_all, ERR_all, IEE_all = load_experiment_and_build_pseudo(sweet_scale)
    rng = np.random.default_rng(RNG_SEED)
    param_samples = []
    for b in range(NBOOT + 1):
        if b == 0:
            Q2b, Wb, CSb, ERRb, IEEb = Q2_all, W_all, CS_all, ERR_all, IEE_all
        else:
            Q2b, Wb, CSb, ERRb, IEEb = make_bootstrap_dataset(Q2_all, W_all, CS_all, ERR_all, IEE_all, rng)
        
        if b == 0:
            m = fit_migrad_r_all(Q2b, Wb, CSb, ERRb, IEEb, start_r, tables, penalty_weight=0.0)
        else:
            m = fit_migrad_r_all(Q2b, Wb, CSb, ERRb, IEEb, start_r, tables, penalty_weight=1.0)


        vals = (float(m.values["alpha"]), float(m.values["beta"]),
                float(m.values["r1"]), float(m.values["r2"]),
                float(m.values["rp1"]), float(m.values["rp2"]))
        param_samples.append(vals)
        out_json = os.path.join(OUT_ROOT, "params", f"fit_b{b:05d}.json")
        _ensure_dir(out_json)
        meta = {"b_index": int(b), "values": {"alpha": vals[0], "beta": vals[1], "r1": vals[2], "r2": vals[3], "rp1": vals[4], "rp2": vals[5]},
                "chi2": float(m.fval), "softbox_penalty": float(_softbox_penalty(vals, {k: (SOFTBOX[k].get('mu') if SOFTBOX.get(k) and SOFTBOX[k].get('mu') is not None else start_r.get(k)) for k in ('r1','r2')})), "ndf": int(max(1, len(Q2b) - 6)), "chi2_over_ndf": float(m.fval / max(1, len(Q2b) - 6)),
                "converged": bool(m.valid and m.fmin.is_valid)}
        with open(out_json, "w") as f: json.dump(meta, f, indent=2)
        print(f"[b={b}] chi2/ndf = {meta['chi2_over_ndf']:.4f}  (converged={meta['converged']})")

    params_b0 = tuple(param_samples[0]); samples_arr = np.asarray(param_samples, float)
    plot_histograms(param_samples, params_b0, os.path.join(OUT_ROOT, "hists"))

    Q2_unique_real = np.unique(Q2_all[IEE_all == 1])
    q2_present = set([float(x) for x in np.unique(Q2_all)])
    q2_union = sorted(set(np.round(Q2_unique_real, 6)) | (PSEUDO_Q2_SET & q2_present))
    for qv in q2_union:
        sel_real   = (IEE_all == 1) & (Q2_all == qv)
        sel_pseudo = (IEE_all != 1) & (Q2_all == qv)
        Wgrid, P = compute_bands_over_W(qv, param_samples, tables)
        a0,b0,r10,r20,rp10,rp20 = params_b0
        (W1, s1_1pi, s1_2pi) = tables[0]
        # inside the W-slice loop where you build `central`
        iEe = 1 if float(qv) < 12.0 else (2 if float(qv) < 16.0 else 3)
        _, _, central = sigma_components_pred_r(np.full_like(Wgrid, float(qv)), Wgrid, iEe,
                                                a0,b0,r10,r20,rp10,rp20, tables)
        outpng = os.path.join(OUT_ROOT, "bands", "w", f"Wdist_Q2_{qv:.3f}_bands.png")
        pseudo_tuple = (W_all[sel_pseudo], CS_all[sel_pseudo], ERR_all[sel_pseudo])
        plot_bands_Wslice(qv, W_all[sel_real], CS_all[sel_real], ERR_all[sel_real], Wgrid, P, outpng,
                          label="Bootstrap bands", central=central, pseudo=pseudo_tuple)
        # --- Paper-plot: overlay 1-pi central (green dashed) and external PDF curve (orange) ---
        onepi_central, _, _ = sigma_components_pred_r(np.full_like(Wgrid, float(qv)), Wgrid, int(iEe),
                                                      a0,b0,r10,r20,rp10,rp20, tables)
        pdf_curve = _load_pdf_curve_for_Q2(qv)
        outpng_paper = os.path.join(OUT_ROOT, "paper_plots", "Wslice", f"Wdist_Q2_{float(qv):.3f}_PAPER.png")
        plot_bands_Wslice(qv,
                          W_all[sel_real], CS_all[sel_real], ERR_all[sel_real],
                          Wgrid, P, outpng_paper,
                          label="Paper plot",
                          central=central,
                          pseudo=pseudo_tuple,
                          onepi=onepi_central,
                          pdf_curve=pdf_curve)

        # --- Victor plot: same as paper-plot but WITHOUT the 1π curve ---
        pdf_curve = _load_pdf_curve_for_Q2_NLO(qv)   # <— NLO source
        outpng_victor = os.path.join(OUT_ROOT, "victor_plots", "Wslice", f"Wdist_Q2_{float(qv):.3f}_VICTOR.png")
        plot_bands_Wslice(qv,
                          W_all[sel_real], CS_all[sel_real], ERR_all[sel_real],
                          Wgrid, P, outpng_victor,
                          label="Victor plot",
                          central=central,
                          pseudo=pseudo_tuple,
                          onepi=None,
                          pdf_curve=pdf_curve,
                          pdf_label="PDF curve (NLO)")  # <— legend text

        outdat = os.path.join(OUT_ROOT, "tables", f"Wdist_Q2_{qv:.3f}_bands.dat")
        save_band_table(Wgrid, P, central, outdat)

    W_unique_real = np.unique(W_all[(IEE_all == 1)])
    for wv in W_unique_real:
        sel = (IEE_all == 1) & (W_all == wv)
        Q2grid = np.linspace(Q2_MIN, Q2_MAX, RES_N)
        curves = []
        for (a,b,r1,r2,rp1,rp2) in param_samples:
            (W1, s1_1pi, s1_2pi) = tables[0]
            _,_,model = sigma_components_r(Q2grid, np.full_like(Q2grid, float(wv)), a,b,r1,r2,rp1,rp2, W1, s1_1pi, s1_2pi)
            curves.append(model)
        if curves:
            M = np.vstack(curves); P = np.percentile(M, [2.5,16,50,84,97.5], axis=0)
            a0,b0,r10,r20,rp10,rp20 = params_b0
            (W1, s1_1pi, s1_2pi) = tables[0]
            _,_,central = sigma_components_r(Q2grid, np.full_like(Q2grid, float(wv)), a0,b0,r10,r20,rp10,rp20, W1, s1_1pi, s1_2pi)
            outpng = os.path.join(OUT_ROOT, "bands", "q2", f"Q2dist_W_{wv:.3f}_bands.png")
            plot_bands_Q2slice(wv, Q2_all[sel], CS_all[sel], ERR_all[sel], Q2grid, P, outpng, label="Bootstrap bands", central=central)
            outdat = os.path.join(OUT_ROOT, "tables", f"Q2dist_W_{wv:.3f}_bands.dat")
            save_band_table(Q2grid, P, central, outdat)

    for q2p in Q2_PRED:
        if float(q2p) in PSEUDO_Q2_SET:
            continue  # pseudo-data Q2 are treated as data, not predictions
        Wgrid, P = compute_bands_pred_Q2(q2p, param_samples, tables)
        a0,b0,r10,r20,rp10,rp20 = params_b0
        iEe = choose_iEe_for_Q2(float(q2p))
        _,_,central = sigma_components_pred_r(np.full_like(Wgrid, float(q2p)), Wgrid, iEe, a0,b0,r10,r20,rp10,rp20, tables)
        outpng = os.path.join(OUT_ROOT, "bands", "pred_q2", f"Wdist_Q2_{float(q2p):.3f}_PRED_bands.png")
        plot_bands_Wslice(q2p, np.array([]), np.array([]), np.array([]), Wgrid, P, outpng, label="Bootstrap prediction bands", central=central)
        # --- Paper-plot for predictions: overlay 1-pi central and external PDF curve if available ---
        onepi_central_pred, _, _ = sigma_components_pred_r(np.full_like(Wgrid, float(q2p)), Wgrid, int(iEe),
                                                           a0,b0,r10,r20,rp10,rp20, tables)
        pdf_curve_pred = _load_pdf_curve_for_Q2(q2p)
        outpng_paper_pred = os.path.join(OUT_ROOT, "paper_plots", "Wslice_pred", f"Wdist_Q2_{float(q2p):.3f}_PAPER.png")
        plot_bands_Wslice(q2p, np.array([]), np.array([]), np.array([]),
                          Wgrid, P, outpng_paper_pred,
                          label="Paper prediction plot",
                          central=central,
                          pseudo=None,
                          onepi=onepi_central_pred,
                          pdf_curve=pdf_curve_pred)

        # --- Victor plot for predictions: WITHOUT the 1π curve ---
        pdf_curve_pred = _load_pdf_curve_for_Q2_NLO(q2p)  # <— NLO source
        outpng_victor_pred = os.path.join(OUT_ROOT, "victor_plots", "Wslice_pred", f"Wdist_Q2_{float(q2p):.3f}_VICTOR.png")
        plot_bands_Wslice(q2p, np.array([]), np.array([]), np.array([]),
                          Wgrid, P, outpng_victor_pred,
                          label="Victor prediction plot",
                          central=central,
                          pseudo=None,
                          onepi=None,
                          pdf_curve=pdf_curve_pred,
                          pdf_label="PDF curve (NLO)")   # <— legend text

        outdat = os.path.join(OUT_ROOT, "tables", f"Wdist_Q2_{float(q2p):.3f}_PRED_bands.dat")
        save_band_table(Wgrid, P, central, outdat)

    names = ["alpha","beta","r1","r2","rp1","rp2"]
    summary = {"b0_values": {k: float(v) for k,v in zip(names, params_b0)}}
    quant = {}
    for j, k in enumerate(names):
        col = samples_arr[:, j]
        q2p5, q16, q50, q84, q97p5 = np.percentile(col, [2.5, 16, 50, 84, 97.5])
        quant[k] = {"p2.5": float(q2p5), "p16": float(q16), "p50": float(q50), "p84": float(q84), "p97.5": float(q97p5)}
    summary["quantiles"] = quant
    et_errors = {}
    for j, k in enumerate(names):
        p0 = float(params_b0[j])
        q16 = quant[k]["p16"]; q84 = quant[k]["p84"]
        et_errors[k] = {"lower_error": float(p0 - q16), "upper_error": float(q84 - p0)}
    summary["bootstrap_errors_efron_tibshirani"] = et_errors
    summary["softbox_config"] = SOFTBOX
    with open(os.path.join(OUT_ROOT, "param_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Done.")
if __name__ == "__main__":
    main()