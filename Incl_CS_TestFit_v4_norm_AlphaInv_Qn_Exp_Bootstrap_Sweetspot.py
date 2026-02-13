#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sweet-spot bootstrap for the AlphaInv_Qn_Exp model (ANL-Osaka normalization).

Features (mirrors the simple-model sweet-spot bootstrap):
- Enlarged dataset = measured data + ModelB pseudo-data on the common W grid.
- Pseudo-data errors are scaled by the *sweet-spot* pseudo_error_scale.
- Every bootstrap refit warm-starts at the sweet-spot global minimum (converted to r-space).
- Chi2 is energy-aware: iEe ∈ {1,2,3} chooses ANL tables at Ee={10.6,15.0,22.0} GeV.
- Pseudo-data Q2 ∈ {12,14,16,18} are visualized as *data* (magenta triangles) in W-slice plots.
- Efron/Tibshirani parameter errors (16/84 percentiles around b=0) are saved to param_summary.json.
- Optional Huber-style soft-boxing on r1, r2 (defaults to centers at sweet-spot start).

Assumptions:
- Fortran f2py module is importable as `F2_interface` and exposes `f2_norm_eval_both_batch`:
    f2_norm_eval_both_batch(N, Q2, W, ccs, ccsp, ncc) -> (F2_1, F2_2) unnormalized;
  We normalize by dividing by values at Q0^2 (ANCHOR_Q2).
- File layout matches existing project (update paths below if needed).
"""
import os, json, time, re
import numpy as np
import matplotlib.pyplot as plt
from iminuit import Minuit

# -------------------------------
# Tunables
# -------------------------------
NBOOT         = 1500
RNG_SEED      = 12345
NCALL_MIGRAD  = 20000

RES_N         = 350
Q2_MIN, Q2_MAX = 2.5, 20.0
W_MIN,  W_MAX  = 1.08, 2.0

# treat pseudo Q2 bins as "data"
PSEUDO_Q2_SET = {12.0, 14.0, 16.0, 18.0}

# high-Q2 prediction grid (bins in PSEUDO_Q2_SET are skipped as "pred")
Q2_PRED = [11.25,20.0,22.5,25.0,30.0]

ANCHOR_Q2 = 2.774
TINY_F2   = 1e-12

# --- paths (adjust if needed) ---
EXP_DATA_PATH   = "exp_data/Incl_CS_AllData.dat"
ANL_ANCHOR_10p6 = "xsecs_tables/ANL_xsecs_tables/xsecs_for_Q2=2.774_E=10.6_clip.txt"
ANL_ANCHOR_15p0 = "xsecs_tables/ANL_xsecs_tables/xsecs_for_Q2=2.774_E=15.0_clip.txt"
ANL_ANCHOR_22p0 = "xsecs_tables/ANL_xsecs_tables/xsecs_for_Q2=2.774_E=22.0_clip.txt"

# ModelB pseudo tables directory + map (only existing energies used)
PDF_BASE_MODELB = "xsecs_tables/pdf_xsecs_ModelB"
PDF_CURVE_FILES = {
    12.0: [(15.0, "pdf_xsecs_Q2=12_E=15.dat")],
    14.0: [(15.0, "pdf_xsecs_Q2=14_E=15.dat")],
    16.0: [(22.0, "pdf_xsecs_Q2=16_E=22.dat")],
    18.0: [(22.0, "pdf_xsecs_Q2=18_E=22.dat")],
}
MODELB_Q2_LIST = [12.0, 14.0, 16.0, 18.0]

# sweet-spot fitcard produced by your sweet-spot fit runner for this model
SWEETCARD_JSON  = "results_AlphaInv_Qn_Exp_ModelB/global/fitcard_sweetspot.json"

# outputs
OUT_ROOT = "results_AlphaInv_Qn_Exp_ModelB/bootstrap_sweetspot"

# Ee→iEe mapping
EE_TO_iEe = {10.6: 1, 15.0: 2, 22.0: 3}

# --- Soft-boxing (Huber) for r-parameters (optional) ---
SOFTBOX = {
    "r1":  {"mu": None, "halfwidth": 14.5, "lam": 0.575},
    "r2":  {"mu": None, "halfwidth": 85.0, "lam": 0.8},
    "rp1": {"mu": None, "halfwidth": 7.0,  "lam": 0.6},
    "rp2": {"mu": None, "halfwidth": 70.0, "lam": 0.6},
}

def _ensure_dir(p):
    d = os.path.dirname(p)
    if d:
        os.makedirs(d, exist_ok=True)

def _mkdirs():
    for sub in ["params","bands/w","bands/q2","bands/pred_q2","tables","hists"]:
        os.makedirs(os.path.join(OUT_ROOT, sub), exist_ok=True)

# -------------------------------
# ANL tables
# -------------------------------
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

# -------------------------------
# Sweet-spot r-params + scale
# -------------------------------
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
    # param names in this model: alpha, n, gamma, beta, nPr, gammaPr, c1,c2,c3, cp1,cp2,cp3
    alpha = float(fp["alpha"]); n = float(fp["n"]); gamma = float(fp["gamma"])
    beta  = float(fp["beta"]);  nPr= float(fp["nPr"]); gammaPr = float(fp["gammaPr"])
    c1 = float(fp["c1"]); c2 = float(fp["c2"]); c3 = float(fp["c3"])
    cp1 = float(fp["cp1"]); cp2 = float(fp["cp2"]); cp3 = float(fp["cp3"])
    def _safe_ratio(a, b): return 0.0 if abs(a) < 1e-30 else float(b / a)
    r1  = _safe_ratio(c1, c2); r2  = _safe_ratio(c1, c3)
    rp1 = _safe_ratio(cp1, cp2); rp2 = _safe_ratio(cp1, cp3)
    start = {"alpha":alpha,"n":n,"gamma":gamma,"beta":beta,"nPr":nPr,"gammaPr":gammaPr,
             "r1":r1,"r2":r2,"rp1":rp1,"rp2":rp2}
    return start, scale

# -------------------------------
# Fortran interface & model
# -------------------------------
import F2_interface as F2model

def F2_norm_batch(q2_arr, w_arr, r1, r2, rp1, rp2):
    q2_arr = np.atleast_1d(q2_arr).astype(float)
    w_arr  = np.atleast_1d(w_arr).astype(float)
    N = len(q2_arr)
    c  = np.array([r1, r2], float)
    cp = np.array([rp1, rp2], float)
    # unnormalized F2 at Q2 and at anchor
    F2_1_Q, F2_2_Q = F2model.f2_norm_eval_both_batch(N, q2_arr, w_arr, c, cp, 2)
    Q0 = np.full(N, float(ANCHOR_Q2), float)
    F2_1_Q0, F2_2_Q0 = F2model.f2_norm_eval_both_batch(N, Q0, w_arr, c, cp, 2)
    F2_1_Q0 = np.where(np.abs(F2_1_Q0) < TINY_F2, TINY_F2, F2_1_Q0)
    F2_2_Q0 = np.where(np.abs(F2_2_Q0) < TINY_F2, TINY_F2, F2_2_Q0)
    return (F2_1_Q / F2_1_Q0), (F2_2_Q / F2_2_Q0)

def _exp_q2_lorentz(Q2, A, n, gamma):
    dQ = np.asarray(Q2, float) - float(ANCHOR_Q2)
    A  = float(A); n = float(n); g = float(gamma)
    denom = (A*A + dQ*dQ)**n
    denom = np.where(denom <= 0.0, np.finfo(float).tiny, denom)
    return np.exp(g * dQ) * (A**(2.0*n)) / denom

def sigma_components_r(Q2, W, alpha, n, gamma, beta, nPr, gammaPr, r1, r2, rp1, rp2,
                       W_anchor, sig1_anchor, sig2_anchor):
    Q2 = np.atleast_1d(Q2).astype(float)
    W  = np.atleast_1d(W).astype(float)
    F2_1, F2_2 = F2_norm_batch(Q2, W, r1, r2, rp1, rp2)
    A = _exp_q2_lorentz(Q2, alpha, n, gamma)
    B = _exp_q2_lorentz(Q2, beta,  nPr, gammaPr)
    sig1 = np.interp(W, W_anchor, sig1_anchor)
    sig2 = np.interp(W, W_anchor, sig2_anchor)
    term1 = A * F2_1 * sig1
    term2 = B * F2_2 * sig2
    return term1, term2, (term1 + term2)

def sigma_components_pred_r(Q2, W, iEe, alpha, n, gamma, beta, nPr, gammaPr, r1, r2, rp1, rp2, tables):
    (W1,s1_1pi,s1_2pi), (W2,s2_1pi,s2_2pi), (W3,s3_1pi,s3_2pi) = tables
    if iEe == 1:
        return sigma_components_r(Q2, W, alpha,n,gamma,beta,nPr,gammaPr,r1,r2,rp1,rp2, W1,s1_1pi,s1_2pi)
    elif iEe == 2:
        return sigma_components_r(Q2, W, alpha,n,gamma,beta,nPr,gammaPr,r1,r2,rp1,rp2, W2,s2_1pi,s2_2pi)
    else:
        return sigma_components_r(Q2, W, alpha,n,gamma,beta,nPr,gammaPr,r1,r2,rp1,rp2, W3,s3_1pi,s3_2pi)

# -------------------------------
# Soft-box (Huber) penalty
# -------------------------------
def _huber_softbox_term(x, mu, H, lam):
    if H is None or H <= 0 or lam is None or lam <= 0:
        return 0.0
    t = (x - mu) / H
    a = abs(t)
    return 0.5 * lam * (t*t) if a <= 1.0 else lam * (a - 0.5)

def _softbox_penalty(theta, centers):
    names = ["alpha","n","gamma","beta","nPr","gammaPr","r1","r2","rp1","rp2"]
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
            continue
        pen += _huber_softbox_term(float(theta[j]), float(mu), H, lam)
    return pen

# -------------------------------
# Chi2 and fitting
# -------------------------------
def chi2_pred_r(theta, Q2, W, CS, CS_err, iEe, anchor_tables, soft_centers, penalty_weight=1.0):
    alpha, n, gamma, beta, nPr, gammaPr, r1, r2, rp1, rp2 = theta
    model = np.empty_like(CS, dtype=float)
    for code in (1,2,3):
        m = (iEe == code)
        if not np.any(m): continue
        _, _, tot = sigma_components_pred_r(Q2[m], W[m], int(code), alpha,n,gamma,beta,nPr,gammaPr,r1,r2,rp1,rp2, anchor_tables)
        model[m] = tot
    resid = (CS - model) / CS_err
    chi2 = float(np.sum(resid*resid))
    if penalty_weight != 0.0:
        chi2 += _softbox_penalty(theta, soft_centers)
    return chi2

def fit_migrad_r_all(Q2, W, CS, CS_err, iEe, start_params, anchor_tables, penalty_weight=1.0):
    # resolve centers from SOFTBOX or fall back to start_params
    def _resolve_mu(name):
        spec = SOFTBOX.get(name, {}) or {}
        mu = spec.get('mu', None)
        return start_params.get(name) if mu is None else mu
    # NEW (include rp1, rp2):
    soft_centers = {
        'r1':  _resolve_mu('r1'),
        'r2':  _resolve_mu('r2'),
        'rp1': _resolve_mu('rp1'),
        'rp2': _resolve_mu('rp2'),
    }
    def fcn(alpha, n, gamma, beta, nPr, gammaPr, r1, r2, rp1, rp2):
        return chi2_pred_r(
            [alpha, n, gamma, beta, nPr, gammaPr, r1, r2, rp1, rp2],
            Q2, W, CS, CS_err, iEe, anchor_tables, soft_centers,
            penalty_weight=penalty_weight
        )
    m = Minuit(fcn,
        alpha=float(start_params["alpha"]), n=float(start_params["n"]), gamma=float(start_params["gamma"]),
        beta=float(start_params["beta"]),   nPr=float(start_params["nPr"]), gammaPr=float(start_params["gammaPr"]),
        r1=float(start_params["r1"]), r2=float(start_params["r2"]), rp1=float(start_params["rp1"]), rp2=float(start_params["rp2"]))
    m.errordef = Minuit.LEAST_SQUARES
    m.limits["alpha"] = (-10.0, 50.0)  # model allows positive alpha here
    m.limits["n"]     = (0.025, 10.0)
    m.limits["gamma"] = (-10.0, 10.0)
    m.limits["beta"]  = (-10.0, 50.0)
    m.limits["nPr"]   = (0.025, 10.0)
    m.limits["gammaPr"]=(-10.0, 10.0)
    for name in ("r1","rp1","rp2"):
        m.limits[name] = (-500.0, 500.0)
    m.limits["r2"]=(-1000.0, 500.0)
    m.migrad(ncall=NCALL_MIGRAD)
    try: m.hesse()
    except Exception: pass
    return m

# -------------------------------
# Data assembly: measured + pseudo (ModelB)
# -------------------------------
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
    # Common W grid and relative error fractions from real data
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
    # Load ModelB pseudo and interpolate to W_common
    def _load_pdf_curves_for_q2_modelB(q2_val, wmax, wmin):
        curves = []
        wmin_f = float(wmin); wmax_f = float(wmax); eps = 1e-9
        files = PDF_CURVE_FILES.get(float(q2_val), [])
        for (Ee, relpath) in files:
            try:
                path = os.path.join(PDF_BASE_MODELB, relpath)
                if not os.path.exists(path):
                    continue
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
                print(f"[warn] Could not read ModelB table '{relpath}': {e}")
        return curves
    Q2_pseudo, W_pseudo, CS_pseudo, ERR_pseudo, IEE_pseudo = [], [], [], [], []
    for q2 in MODELB_Q2_LIST:
        curvesB = _load_pdf_curves_for_q2_modelB(q2, W_MAX, W_MIN)
        if not curvesB: 
            print(f"[ModelB] No curves for Q2={q2:g} in {PDF_BASE_MODELB}")
            continue
        for (Wtab, XStab, Ee) in curvesB:
            iEe = EE_TO_iEe.get(float(Ee))
            if iEe is None: continue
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
    return Q2_all, W_all, CS_all, ERR_all, IEE_all, (Q2_exp, W_exp, CS_exp, CS_tot_err)

# -------------------------------
# Bootstrap dataset
# -------------------------------
def make_bootstrap_dataset(Q2, W, CS, CS_err, iEe, rng):
    CS_star = rng.normal(loc=CS, scale=CS_err)
    return Q2, W, CS_star, CS_err, iEe

def _lin(a, b, n):
    a = float(a); b = float(b); n=int(max(1,n))
    if b <= a: return np.array([a], float)
    return np.linspace(a, b, n)

# -------------------------------
# Bands and plotting
# -------------------------------
def compute_bands_over_W(Q2val, params_samples, anchor_tables,
                         percentiles=(2.5,16,50,84,97.5)):
    Wgrid = _lin(W_MIN, W_MAX, RES_N)
    Q2rep = np.full_like(Wgrid, float(Q2val))
    iEe   = 1 if float(Q2val) < 12.0 else (2 if float(Q2val) < 16.0 else 3)
    curves = []
    for (alpha,n,gamma,beta,nPr,gammaPr,r1,r2,rp1,rp2) in params_samples:
        _, _, model = sigma_components_pred_r(Q2rep, Wgrid, iEe,
                                              alpha,n,gamma,beta,nPr,gammaPr,
                                              r1,r2,rp1,rp2, anchor_tables)
        curves.append(model)
    if not curves:
        return Wgrid, None
    M = np.vstack(curves)
    P = np.percentile(M, q=np.array(percentiles, float), axis=0)
    return Wgrid, P


def compute_bands_over_Q2(Wval, params_samples, anchor_tables, percentiles=(2.5,16,50,84,97.5)):
    Q2grid = _lin(Q2_MIN, Q2_MAX, RES_N)
    Wrep   = np.full_like(Q2grid, float(Wval))
    (W1,s1_1pi,s1_2pi), _, _ = anchor_tables
    curves = []
    for (alpha,n,gamma,beta,nPr,gammaPr,r1,r2,rp1,rp2) in params_samples:
        _, _, model = sigma_components_r(Q2grid, Wrep, alpha,n,gamma,beta,nPr,gammaPr,r1,r2,rp1,rp2, W1,s1_1pi,s1_2pi)
        curves.append(model)
    if not curves: return Q2grid, None
    M = np.vstack(curves); P = np.percentile(M, q=np.array(percentiles, float), axis=0)
    return Q2grid, P

def compute_bands_pred_Q2(Q2val, params_samples, anchor_tables, percentiles=(2.5,16,50,84,97.5)):
    Wgrid = _lin(W_MIN, W_MAX, RES_N)
    Q2rep = np.full_like(Wgrid, float(Q2val))
    iEe   = 1 if float(Q2val) < 12.0 else (2 if float(Q2val) < 16.0 else 3)
    curves = []
    for (alpha,n,gamma,beta,nPr,gammaPr,r1,r2,rp1,rp2) in params_samples:
        _, _, model = sigma_components_pred_r(Q2rep, Wgrid, iEe, alpha,n,gamma,beta,nPr,gammaPr,r1,r2,rp1,rp2, anchor_tables)
        curves.append(model)
    if not curves: return Wgrid, None
    M = np.vstack(curves); P = np.percentile(M, q=np.array(percentiles, float), axis=0)
    return Wgrid, P

def plot_histograms(param_samples, params_b0, outdir):
    names = ["alpha","n","gamma","beta","nPr","gammaPr","r1","r2","rp1","rp2"]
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

def plot_bands_Wslice(Q2val, W_data, CS_data, ERR_data, Wgrid, P, outpng, label="Bootstrap bands", central=None, pseudo=None):
    if P is None: return
    p2, p16, p50, p84, p98 = P
    plt.figure(figsize=(6,4))
    if W_data.size:
        plt.errorbar(W_data, CS_data, yerr=ERR_data, fmt="o", ms=3, lw=1, label="data")
    if pseudo is not None:
        Wp, CSp, ERRp = pseudo
        if len(Wp):
            plt.errorbar(Wp, CSp, yerr=ERRp, fmt="^", ms=4, lw=1, ecolor="m", mec="m", mfc="m", color="m", label="pseudo-data")
    plt.fill_between(Wgrid, p16, p84, alpha=0.35, label="68% band", zorder=1)
    plt.fill_between(Wgrid, p2,  p98, alpha=0.22, label="95% band", zorder=0)
    plt.plot(Wgrid, p16, "-", lw=1.2, alpha=0.8)
    plt.plot(Wgrid, p84, "-", lw=1.2, alpha=0.8)
    if central is not None:
        plt.plot(Wgrid, central, "-", lw=2.5, label="b=0 refit (central)", zorder=3)
    else:
        plt.plot(Wgrid, p50, "-", lw=2.0, label="median model", zorder=3)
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
    np.savetxt(outdat, M, fmt="%.6f " + " ".join(['%.8e']*5))

# -------------------------------
# Main
# -------------------------------
def main():
    t0 = time.time(); _mkdirs()
    tables = load_anl_tables()
    start_r, sweet_scale = read_sweetspot_rparams(SWEETCARD_JSON)
    # load enlarged dataset
    Q2_all, W_all, CS_all, ERR_all, IEE_all, real_pack = load_experiment_and_build_pseudo(sweet_scale)
    Q2_real, W_real, CS_real, ERR_real = real_pack
    rng = np.random.default_rng(RNG_SEED)
    param_samples = []
    for b in range(NBOOT + 1):
        if b == 0:
            Q2b, Wb, CSb, ERRb, IEEb = Q2_all, W_all, CS_all, ERR_all, IEE_all
            m = fit_migrad_r_all(Q2b, Wb, CSb, ERRb, IEEb, start_r, tables, penalty_weight=0.0)
        else:
            Q2b, Wb, CSb, ERRb, IEEb = make_bootstrap_dataset(Q2_all, W_all, CS_all, ERR_all, IEE_all, rng)
            m = fit_migrad_r_all(Q2b, Wb, CSb, ERRb, IEEb, start_r, tables, penalty_weight=1.0)
        vals = (float(m.values["alpha"]), float(m.values["n"]), float(m.values["gamma"]),
                float(m.values["beta"]), float(m.values["nPr"]), float(m.values["gammaPr"]),
                float(m.values["r1"]), float(m.values["r2"]), float(m.values["rp1"]), float(m.values["rp2"]))
        param_samples.append(vals)
        # log meta
        out_json = os.path.join(OUT_ROOT, "params", f"fit_b{b:05d}.json")
        _ensure_dir(out_json)
        # compute softbox penalty for record
        def _resolve_mu(name):
            spec = SOFTBOX.get(name, {}) or {}; mu = spec.get('mu', None)
            return start_r.get(name) if mu is None else mu
        centers = {'r1': _resolve_mu('r1'), 'r2': _resolve_mu('r2')}
        def _sb(theta): return _softbox_penalty(theta, centers)
        meta = {"b_index": int(b),
                "values": {"alpha": vals[0], "n": vals[1], "gamma": vals[2], "beta": vals[3], "nPr": vals[4], "gammaPr": vals[5], "r1": vals[6], "r2": vals[7], "rp1": vals[8], "rp2": vals[9]},
                "chi2": float(m.fval), "ndf": int(max(1, len(Q2b) - 10)), "chi2_over_ndf": float(m.fval / max(1, len(Q2b) - 10)),
                "converged": bool(m.valid and m.fmin.is_valid),
                "softbox_penalty": float(_sb(vals))}
        with open(out_json, "w") as f: json.dump(meta, f, indent=2)
        print(f"[b={b}] chi2/ndf = {meta['chi2_over_ndf']:.4f}  (converged={meta['converged']})")
    # summaries / plots
    params_b0 = tuple(param_samples[0]); samples_arr = np.asarray(param_samples, float)
    plot_histograms(param_samples, params_b0, os.path.join(OUT_ROOT, "hists"))
    # W-slices for union of real Q2 and pseudo Q2 present
    q2_present = set([float(x) for x in np.unique(Q2_all)])
    Q2_union = sorted((set(np.unique(Q2_real)) | (PSEUDO_Q2_SET & q2_present)))
    for qv in Q2_union:
        sel_real   = (IEE_all == 1) & (Q2_all == qv)
        sel_pseudo = (IEE_all != 1) & (Q2_all == qv)
        Wgrid, P = compute_bands_over_W(qv, param_samples, tables)
        a0,n0,g0,b0,npr0,gpr0,r10,r20,rp10,rp20 = params_b0
        (W1, s1_1pi, s1_2pi) = tables[0]
        iEe = 1 if float(qv) < 12.0 else (2 if float(qv) < 16.0 else 3)
        _, _, central = sigma_components_pred_r(
            np.full_like(Wgrid, float(qv)), Wgrid, iEe,
            a0, n0, g0, b0, npr0, gpr0, r10, r20, rp10, rp20, tables
        )
        outpng = os.path.join(OUT_ROOT, "bands", "w", f"Wdist_Q2_{qv:.3f}_bands.png")
        pseudo_tuple = (W_all[sel_pseudo], CS_all[sel_pseudo], ERR_all[sel_pseudo])
        plot_bands_Wslice(qv, W_all[sel_real], CS_all[sel_real], ERR_all[sel_real], Wgrid, P, outpng, label="Bootstrap bands", central=central, pseudo=pseudo_tuple)
        outdat = os.path.join(OUT_ROOT, "tables", f"Wdist_Q2_{qv:.3f}_bands.dat")
        save_band_table(Wgrid, P, central, outdat)
    # Q2-slices at real-data W points (iEe==1)
    W_unique_real = np.unique(W_real)
    for wv in W_unique_real:
        sel = (IEE_all == 1) & (W_all == wv)
        Q2grid, P = compute_bands_over_Q2(wv, param_samples, tables)
        a0,n0,g0,b0,npr0,gpr0,r10,r20,rp10,rp20 = params_b0
        (W1, s1_1pi, s1_2pi) = tables[0]
        _,_,central = sigma_components_r(Q2grid, np.full_like(Q2grid, float(wv)), a0,n0,g0,b0,npr0,gpr0,r10,r20,rp10,rp20, W1, s1_1pi, s1_2pi)
        outpng = os.path.join(OUT_ROOT, "bands", "q2", f"Q2dist_W_{wv:.3f}_bands.png")
        plot_bands_Q2slice(wv, Q2_all[sel], CS_all[sel], ERR_all[sel], Q2grid, P, outpng, label="Bootstrap bands", central=central)
        outdat = os.path.join(OUT_ROOT, "tables", f"Q2dist_W_{wv:.3f}_bands.dat")
        save_band_table(Q2grid, P, central, outdat)
    # prediction W-slices for non-pseudo high-Q2
    for q2p in Q2_PRED:
        if float(q2p) in PSEUDO_Q2_SET: 
            continue
        Wgrid, P = compute_bands_pred_Q2(q2p, param_samples, tables)
        a0,n0,g0,b0,npr0,gpr0,r10,r20,rp10,rp20 = params_b0
        iEe = 1 if float(q2p) < 12.0 else (2 if float(q2p) < 16.0 else 3)
        _,_,central = sigma_components_pred_r(np.full_like(Wgrid, float(q2p)), Wgrid, iEe, a0,n0,g0,b0,npr0,gpr0,r10,r20,rp10,rp20, tables)
        outpng = os.path.join(OUT_ROOT, "bands", "pred_q2", f"Wdist_Q2_{float(q2p):.3f}_PRED_bands.png")
        plot_bands_Wslice(q2p, np.array([]), np.array([]), np.array([]), Wgrid, P, outpng, label="Bootstrap prediction bands", central=central)
        outdat = os.path.join(OUT_ROOT, "tables", f"Wdist_Q2_{float(q2p):.3f}_PRED_bands.dat")
        save_band_table(Wgrid, P, central, outdat)
    # parameter summaries + ET errors
    names = ["alpha","n","gamma","beta","nPr","gammaPr","r1","r2","rp1","rp2"]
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
    print("Done.")
if __name__ == "__main__":
    main()
