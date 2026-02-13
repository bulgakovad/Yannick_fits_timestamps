
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bootstrap uncertainty analysis for the normalized (r, r') Ansatz.

- Reads best global-minimum parameters from the JSON summary emitted by the
  global search script.
- Converts {c, c'} -> {r, r'} via r1=c2/c1, r2=c3/c1 (and primes).
- Runs parametric bootstrap: for each data point (Q2, W), draw sigma* ~ N(sigma_data, sigma_err_full).
- Refit each replicate (including b=0 original data) using iminuit.Migrad initialized at the
  converted global-minimum params in {r, r'}-space.
- Saves parameter samples, histograms, and error bands on model curves for both
  data-comparison slices and high-Q2 predictions.

This script follows a deliberately "basic Python" style: flat structure, few abstractions,
and minimal dependencies: numpy, matplotlib, iminuit.
"""

import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from math import sqrt
from iminuit import Minuit

# -------------------------------
# User knobs (adjust as needed):
# -------------------------------
# Bootstrap
NBOOT         = 1500        # number of bootstrap replicates
RNG_SEED      = 12345       # RNG seed for reproducibility
NCALL_MIGRAD  = 20000       # ncall for MIGRAD in each refit

# Plotting / grids
RES_N         = 350         # resolution for W/Q2 grids
Q2_MIN, Q2_MAX = 2.5, 10.0  # compare-plots Q2 range
W_MIN,  W_MAX  = 1.08, 2.0  # compare-plots W range

# Prediction Q2 values (for high-Q2 error bands)
Q2_PRED = [11.25,12.0,14.0,16.0,18.0,20.0,22.5,25.0,30.0]

# Anchor and guards
ANCHOR_Q2 = 2.774
TINY_F2   = 1e-10

# --- Tier-1 bootstrap-filtering knobs ---
EDM_MAX        = 1e-3   # threshold for good gradient/precision
CHI2NDF_MAX    = 5.0    # sanity ceiling for chi2/ndf
# BOUND_KEYS     = ["r1","r2","rp1","rp2"]  # params we check for boundary sticking
BOUND_KEYS     = ["r1","r2"]  # params we check for boundary sticking
BOUND_EPS      = 0.1   # distance from bound to consider "at bound"

# --- Soft-box (Tier-2 style) knobs -----------------------------------------
# Put parameters you want softly confined into this dict.
# Each entry: { "mu": center of box, "halfwidth": H, "lam": strength }
# Huber-style: quadratic inside |x-mu|<=H, linear outside.
SOFTBOX = {
    # examples (tune these!)
    "r1":  {"mu": -8.0, "halfwidth": 14.5, "lam": 0.575},
    "r2":  {"mu": -55.0, "halfwidth": 110.0, "lam": 0.7}
}


# Paths (match your existing project layout)
EXP_DATA_PATH  = "exp_data/Incl_CS_AllData.dat"
ANL_ANCHOR_10p6 = "xsecs_tables/ANL_xsecs_tables/xsecs_for_Q2=2.774_E=10.6_clip.txt"
ANL_ANCHOR_15p0 = "xsecs_tables/ANL_xsecs_tables/xsecs_for_Q2=2.774_E=15.0_clip.txt"
ANL_ANCHOR_22p0 = "xsecs_tables/ANL_xsecs_tables/xsecs_for_Q2=2.774_E=22.0_clip.txt"
PDF_BASE_DIR    = "xsecs_tables/pdf_xsecs_tables"
SUMMARY_JSON    = "results_norm_AlphaInv_Qn_SoftExp_C/global/glob_search/search_meta.json"

# Output root
OUT_ROOT = "results_norm_AlphaInv_Qn_SoftExp_C/bootstrap"
# -------------------------------

# Ensure output directories
def _ensure_dir(p):
    d = os.path.dirname(p)
    if d:
        os.makedirs(d, exist_ok=True)

def _mkdirs():
    os.makedirs(OUT_ROOT, exist_ok=True)
    os.makedirs(os.path.join(OUT_ROOT, "params"), exist_ok=True)
    os.makedirs(os.path.join(OUT_ROOT, "bands", "w_slices"), exist_ok=True)
    os.makedirs(os.path.join(OUT_ROOT, "bands", "q2_slices"), exist_ok=True)
    os.makedirs(os.path.join(OUT_ROOT, "bands", "pred_q2"), exist_ok=True)
    os.makedirs(os.path.join(OUT_ROOT, "plots", "param_hist"), exist_ok=True)
    os.makedirs(os.path.join(OUT_ROOT, "tables"), exist_ok=True)

# Simple helper: linspace with guard
def _lin(a, b, n):
    a = float(a); b = float(b); n = int(max(1, n))
    if b <= a:
        return np.array([a], dtype=float)
    return np.linspace(a, b, n, dtype=float)

# Heuristic for which ANL table to use when predicting at high Q2
def choose_iEe_for_Q2(Q2pred):
    if Q2pred < 12.0:
        return 1  # 10.6 GeV
    elif Q2pred < 16.0:
        return 2  # 15.0 GeV
    else:
        return 3  # 22.0 GeV

# -------------------------------
# 1) Load experimental data
# -------------------------------
def load_experiment():
    # columns: Q2, W, eps, CS, CS_stat, CS_sys
    arr = np.loadtxt(EXP_DATA_PATH)
    Q2 = arr[:,0]
    W  = arr[:,1]
    CS = arr[:,3]
    CS_stat = arr[:,4]
    CS_sys  = arr[:,5]
    # combine in quadrature
    CS_err = np.sqrt(CS_stat**2 + CS_sys**2)
    # rescale (units to match ANL-Osaka)
    SCALE = 1e-3
    CS     = CS * SCALE
    CS_err = CS_err * SCALE
    # Cut to W range used in fits
    mask = (W <= W_MAX)
    return Q2[mask], W[mask], CS[mask], CS_err[mask]

# -------------------------------
# 2) Load ANL-Osaka anchor tables
# -------------------------------
def load_anl_tables():
    # txt cols: W, sigma_full, sigma_1pi
    A1 = np.loadtxt(ANL_ANCHOR_10p6)
    A2 = np.loadtxt(ANL_ANCHOR_15p0)
    A3 = np.loadtxt(ANL_ANCHOR_22p0)

    W1 = A1[:,0]; sig1_full = A1[:,1]; sig1_1pi = A1[:,2]
    W2 = A2[:,0]; sig2_full = A2[:,1]; sig2_1pi = A2[:,2]
    W3 = A3[:,0]; sig3_full = A3[:,1]; sig3_1pi = A3[:,2]

    sig1_2pi = sig1_full - sig1_1pi
    sig2_2pi = sig2_full - sig2_1pi
    sig3_2pi = sig3_full - sig3_1pi

    # sort by W
    o1 = np.argsort(W1); o2 = np.argsort(W2); o3 = np.argsort(W3)
    W1 = W1[o1]; sig1_1pi = sig1_1pi[o1]; sig1_2pi = sig1_2pi[o1]
    W2 = W2[o2]; sig2_1pi = sig2_1pi[o2]; sig2_2pi = sig2_2pi[o2]
    W3 = W3[o3]; sig3_1pi = sig3_1pi[o3]; sig3_2pi = sig3_2pi[o3]

    return (W1, sig1_1pi, sig1_2pi), (W2, sig2_1pi, sig2_2pi), (W3, sig3_1pi, sig3_2pi)

# -------------------------------
# 3) Read best global-minimum from JSON and convert to r-space
# -------------------------------
def read_best_params_rspace(summary_json_path):
    with open(summary_json_path, "r") as f:
        d = json.load(f)

    # choose best entry from migrad_runs by smallest chi2_over_ndf
    runs = d.get("migrad_runs", [])
    if not runs:
        raise RuntimeError("No 'migrad_runs' found in summary JSON.")

    best = None
    best_val = float("inf")
    for r in runs:
        v = r.get("chi2_over_ndf", None)
        if v is None:
            continue
        try:
            vf = float(v)
        except Exception:
            continue
        if vf < best_val:
            best_val = vf
            best = r
    if best is None:
        raise RuntimeError("Could not find a valid best run in 'migrad_runs'.")

    fp = best["final_params"]
    alpha = float(fp["alpha"]); n = float(fp["n"]) 
    beta = float(fp["beta"]); nPr = float(fp["nPr"])
    gam = float(fp["gam"]); gamPr = float(fp["gamPr"])
    c1 = float(fp["c1"]); c2 = float(fp["c2"]); c3 = float(fp["c3"])
    cp1 = float(fp["cp1"]); cp2 = float(fp["cp2"]); cp3 = float(fp["cp3"])

    # convert to r-space (handle potential division by zero)
    def _safe_ratio(a, b):
        if abs(a) < 1e-30:
            return 0.0
        return float(b / a)

    r1  = _safe_ratio(c1, c2)  # r1 = c2/c1
    r2  = _safe_ratio(c1, c3)  # r2 = c3/c1
    rp1 = _safe_ratio(cp1, cp2)
    rp2 = _safe_ratio(cp1, cp3)

    start_params = {
        "alpha": alpha, "n": n, "beta": beta, "nPr": nPr, "gam": gam, "gamPr": gamPr, "r1": r1, "r2": r2, "rp1": rp1, "rp2": rp2
    }
    return start_params

# Helper to check whether parameter ended up near boundary:
def _at_bound(m, key):
    lo, hi = m.limits[key]
    v = float(m.values[key])
    return (v <= lo + BOUND_EPS) or (v >= hi - BOUND_EPS)

# Map parameter names to indices in theta used by chi2_r
_PARAM_INDEX = {"alpha":0, "n":1, "beta":2, "nPr":3, "gam":4, "gamPr":5,  "r1":6, "r2":7, "rp1":8, "rp2":9}

def _huber_softbox_term(x, mu, H, lam):
    """Huber-like penalty in 'chi2 units':
       inside box:  0.5 * lam * ((x-mu)/H)^2
       outside:     lam * (|x-mu|/H - 0.5)
    """
    if H <= 0 or lam <= 0:
        return 0.0
    t = (x - mu) / H
    a = abs(t)
    if a <= 1.0:
        return 0.5 * lam * (t * t)
    else:
        return lam * (a - 0.5)

def _softbox_penalty(theta):
    """Sum soft penalties for the subset of parameters in SOFTBOX."""
    if not SOFTBOX:
        return 0.0
    pen = 0.0
    for k, spec in SOFTBOX.items():
        j = _PARAM_INDEX.get(k, None)
        if j is None:
            continue
        mu = float(spec.get("mu", 0.0))
        H  = float(spec.get("halfwidth", 1.0))
        lam= float(spec.get("lam", 1.0))
        pen += _huber_softbox_term(theta[j], mu, H, lam)
    return pen


# -------------------------------
# 4) F2 normalized evaluation via Fortran wrapper (r-space)
# -------------------------------
# Expect a module named F2_interface (f2py) exposing: F2_norm_eval_both_batch(N, Q2, W, ccs, ccsp, ncc)
import F2_interface as F2model

def F2_norm_batch(q2_arr, w_arr, r1, r2, rp1, rp2):
    """
    Return normalized F2 factors: F2(Q2)/F2(Q0^2) for both 1π and 2π components.
    The Fortran wrapper returns *unnormalized* F2; we normalize here in Python.
    """
    N = len(q2_arr)
    ccs  = np.array([r1, r2], dtype=float)
    ccsp = np.array([rp1, rp2], dtype=float)
    q2_arr = np.asarray(q2_arr, float)
    w_arr  = np.asarray(w_arr, float)
    # Evaluate at requested Q2
    F2_1_Q, F2_2_Q = F2model.f2_norm_eval_both_batch(N, q2_arr, w_arr, ccs, ccsp, 2)
    # Evaluate at anchor Q0^2 (per element same W)
    Q0 = np.full(N, float(ANCHOR_Q2), dtype=float)
    F2_1_Q0, F2_2_Q0 = F2model.f2_norm_eval_both_batch(N, Q0, w_arr, ccs, ccsp, 2)
    # Guard tiny denominators
    F2_1_Q0 = np.where(np.abs(F2_1_Q0) < TINY_F2, TINY_F2, F2_1_Q0)
    F2_2_Q0 = np.where(np.abs(F2_2_Q0) < TINY_F2, TINY_F2, F2_2_Q0)
    return (F2_1_Q / F2_1_Q0, F2_2_Q / F2_2_Q0)

# -------------------------------
# 5) Model evaluation in r-space (components and total)
# -------------------------------
def sigma_components_r(Q2, W, alpha, n, beta, nPr, gam, gamPr, r1, r2, rp1, rp2,
                       W_anchor, sig1_anchor, sig2_anchor):
    Q2 = np.atleast_1d(Q2).astype(float)
    W  = np.atleast_1d(W).astype(float)
    N  = len(Q2)
    # normalized F2 factors (already normalized at Q0 inside the Fortran call)
    F2_1, F2_2 = F2_norm_batch(Q2, W, r1, r2, rp1, rp2)

    # inverse-Q^n prefactors
    A = np.exp(gam*(Q2-float(ANCHOR_Q2))) * (((alpha*alpha)**n)/((alpha*alpha + (Q2 - float(ANCHOR_Q2))*(Q2 - float(ANCHOR_Q2)))**n))
    B = np.exp(gamPr*(Q2-float(ANCHOR_Q2))) * (((beta*beta)**nPr)/((beta*beta + (Q2 - float(ANCHOR_Q2))*(Q2 - float(ANCHOR_Q2)))**nPr))

    # interpolate anchor σ at requested W
    sig1 = np.interp(W, W_anchor, sig1_anchor)
    sig2 = np.interp(W, W_anchor, sig2_anchor)

    term1 = A * F2_1 * sig1
    term2 = B * F2_2 * sig2
    total = term1 + term2
    return term1, term2, total

def sigma_components_pred_r(Q2, W, iEe, alpha, n, beta, nPr, gam, gamPr, r1, r2, rp1, rp2,
                            tables):
    (W1,s1_1pi,s1_2pi), (W2,s2_1pi,s2_2pi), (W3,s3_1pi,s3_2pi) = tables
    if iEe == 1:
        return sigma_components_r(Q2, W, alpha, n, beta, nPr, gam, gamPr, r1, r2, rp1, rp2, W1, s1_1pi, s1_2pi)
    elif iEe == 2:
        return sigma_components_r(Q2, W, alpha, n, beta, nPr, gam, gamPr, r1, r2, rp1, rp2, W2, s2_1pi, s2_2pi)
    else:
        return sigma_components_r(Q2, W, alpha, n, beta, nPr, gam, gamPr, r1, r2, rp1, rp2, W3, s3_1pi, s3_2pi)

# -------------------------------
# 6) Chi2 and fitting (r-space parameters)
# -------------------------------
#def chi2_r(theta, Q2, W, CS, CS_err, anchor_tables):
#    alpha, n, beta, nPr, r1, r2, rp1, rp2 = theta
#    (W1,s1_1pi,s1_2pi), _, _ = anchor_tables
#    _, _, model = sigma_components_r(Q2, W, alpha, n, beta, nPr, r1, r2, rp1, rp2, W1, s1_1pi, s1_2pi)
#    resid = (CS - model) / CS_err
#    return float(np.sum(resid*resid))

def chi2_r(theta, Q2, W, CS, CS_err, anchor_tables):
    alpha, n, beta, nPr, gam, gamPr, r1, r2, rp1, rp2 = theta
    (W1,s1_1pi,s1_2pi), _, _ = anchor_tables
    _, _, model = sigma_components_r(Q2, W, alpha, n, beta, nPr, gam, gamPr, r1, r2, rp1, rp2, W1, s1_1pi, s1_2pi)
    resid = (CS - model) / CS_err
    chi2  = float(np.sum(resid * resid))
    # --- soft-box addition (Huber-style) ---
    chi2 += _softbox_penalty(theta)
    return chi2


def fit_migrad_r(Q2, W, CS, CS_err, start_params, anchor_tables):
    def fcn(alpha, n, beta, nPr, gam, gamPr, r1, r2, rp1, rp2):
        return chi2_r([alpha,n,beta,nPr,gam,gamPr,r1,r2,rp1,rp2], Q2, W, CS, CS_err, anchor_tables)

    # Initialize from global-min in r-space
    m = Minuit(fcn,
               alpha=float(start_params["alpha"]),
               n=float(start_params["n"]),
               beta=float(start_params["beta"]),
               nPr=float(start_params["nPr"]),
               gam=float(start_params["gam"]),
               gamPr=float(start_params["gamPr"]),
               r1=float(start_params["r1"]), r2=float(start_params["r2"]),
               rp1=float(start_params["rp1"]), rp2=float(start_params["rp2"]))
    m.errordef = Minuit.LEAST_SQUARES

    # Reasonable loose limits for stability
    m.limits["alpha"] = (-10.0, 5.0)
    m.limits["n"]     = (0.025,10.0)
    m.limits["beta"]  = (-10.0, 5.0)
    m.limits["nPr"]   = (0.025,10.0)
    m.limits["gam"]   = (-10.0,10.005)
    m.limits["gamPr"] = (-10.0,10.005)
    m.limits["r1"]    = (-500.0, 500.0)
    m.limits["r2"]    = (-1000.0, 500.0)
    m.limits["rp1"]   = (-500.0, 500.0)
    m.limits["rp2"]   = (-500.0, 500.0)

    # One MIGRAD pass
    m.migrad(ncall=NCALL_MIGRAD)
    # Try hesse for uncertainties (optional for bootstrap)
    try:
        m.hesse()
    except Exception:
        pass

    return m

# -------------------------------
# 7) Bootstrap generation
# -------------------------------
def make_bootstrap_dataset(Q2, W, CS, CS_err, rng):
    # parametric: draw around observed data with known errors
    CS_star = rng.normal(loc=CS, scale=CS_err)
    return Q2, W, CS_star, CS_err

# -------------------------------
# 8) Error bands computation (percentiles over bootstrap curves)
# -------------------------------
def compute_bands_over_W(Q2val, params_samples, anchor_tables, percentiles=(2.5,16,50,84,97.5)):
    Wgrid = _lin(W_MIN, W_MAX, RES_N)
    Q2rep = np.full_like(Wgrid, float(Q2val))
    (W1,s1_1pi,s1_2pi), _, _ = anchor_tables

    curves = []
    for (alpha,n,beta,nPr,gam,gamPr,r1,r2,rp1,rp2) in params_samples:
        _, _, model = sigma_components_r(Q2rep, Wgrid, alpha,n,beta,nPr,gam,gamPr,r1,r2,rp1,rp2, W1,s1_1pi,s1_2pi)
        curves.append(model)
    if not curves:
        return Wgrid, None
    M = np.vstack(curves)  # shape (nboot, ngrid)
    P = np.percentile(M, q=np.array(percentiles, float), axis=0)
    return Wgrid, P  # P shape (len(percentiles), ngrid)

def compute_bands_over_Q2(Wval, params_samples, anchor_tables, percentiles=(2.5,16,50,84,97.5)):
    Q2grid = _lin(Q2_MIN, Q2_MAX, RES_N)
    Wrep   = np.full_like(Q2grid, float(Wval))
    (W1,s1_1pi,s1_2pi), _, _ = anchor_tables

    curves = []
    for (alpha,n,beta,nPr,gam,gamPr,r1,r2,rp1,rp2) in params_samples:
        _, _, model = sigma_components_r(Q2grid, Wrep, alpha,n,beta,nPr,gam,gamPr,r1,r2,rp1,rp2, W1,s1_1pi,s1_2pi)
        curves.append(model)
    if not curves:
        return Q2grid, None
    M = np.vstack(curves)
    P = np.percentile(M, q=np.array(percentiles, float), axis=0)
    return Q2grid, P

def compute_bands_pred_Q2(Q2val, params_samples, anchor_tables, percentiles=(2.5,16,50,84,97.5)):
    Wgrid = _lin(W_MIN, W_MAX, RES_N)
    Q2rep = np.full_like(Wgrid, float(Q2val))
    iEe   = choose_iEe_for_Q2(float(Q2val))

    curves = []
    for (alpha,n,beta,nPr,gam,gamPr,r1,r2,rp1,rp2) in params_samples:
        _, _, model = sigma_components_pred_r(Q2rep, Wgrid, iEe, alpha,n,beta,nPr,gam,gamPr,r1,r2,rp1,rp2, anchor_tables)
        curves.append(model)
    if not curves:
        return Wgrid, None
    M = np.vstack(curves)
    P = np.percentile(M, q=np.array(percentiles, float), axis=0)
    return Wgrid, P

# -------------------------------
# 9) Plotting
# -------------------------------
def plot_histograms(param_samples, params_b0, outdir):
    names = ["alpha","n","beta","nPr","gamma","gammaPr","r1","r2","rp1","rp2"]
    arr = np.asarray(param_samples, float)  # shape (N+1, 10)
    for j, name in enumerate(names):
        plt.figure(figsize=(5,3.5))
        vals = arr[:, j]
        plt.hist(vals, bins=40, alpha=0.8)
        qs = np.percentile(vals, [2.5,16,50,84,97.5])
        for q,color in zip(qs, ["red","orange","black","orange","red"]):
            plt.axvline(q, color=color, lw=1.2, ls="--")
        plt.axvline(params_b0[j], linestyle='-', linewidth=2.0, color='darkorange')
        plt.xlabel(name)
        plt.ylabel("count")
        plt.title(f"Bootstrap distribution: {name}")
        plt.grid(True, alpha=0.3)
        fn = os.path.join(outdir, f"hist_{name}.png")
        plt.tight_layout()
        plt.savefig(fn, dpi=140)
        plt.close()


def plot_chi2_hist(vals, outpng, title):
    plt.figure(figsize=(5,3.5))
    plt.hist(vals, bins=40, alpha=0.85)
    if len(vals) > 0:
        q2, q16, q50, q84, q98 = np.percentile(vals, [2.5, 16, 50, 84, 97.5])
        for q, color, ls in [(q16, "orange", "--"), (q84, "orange", "--"),
                             (q2, "red", ":"), (q98, "red", ":"), (q50, "black", "--")]:
            plt.axvline(q, color=color, lw=1.2, ls=ls)
    plt.xlabel(r"$\chi^2/\mathrm{ndf}$")
    plt.ylabel("count")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    _ensure_dir(outpng)
    plt.savefig(outpng, dpi=140)
    plt.close()


def plot_bands_Wslice(Q2val, W_data, CS_data, ERR_data, Wgrid, P, outpng, label="Bootstrap bands", central=None):
    # P rows: [2.5,16,50,84,97.5] percentiles
    if P is None:
        return
    p2, p16, p50, p84, p98 = P
    plt.figure(figsize=(6,4))
    plt.errorbar(W_data, CS_data, yerr=ERR_data, fmt="o", ms=3, lw=1, label="data")
    # thicker, more visible bands + outlines
    plt.fill_between(Wgrid, p16, p84, alpha=0.35, label="68% band", zorder=1)
    plt.fill_between(Wgrid, p2,  p98, alpha=0.22, label="95% band", zorder=0)
    plt.plot(Wgrid, p16, "-", lw=1.2, alpha=0.8)
    plt.plot(Wgrid, p84, "-", lw=1.2, alpha=0.8)
    if central is not None:
        plt.plot(Wgrid, central, "-", lw=2.5, label="b=0 refit (central)", zorder=3)
    else:
        plt.plot(Wgrid, p50, "-", lw=2.0, label="median model", zorder=3)
    plt.xlabel("W [GeV]")
    plt.ylabel(r"$\sigma_{\text{incl.}}\;[\mu b/\text{GeV}^3]$")
    plt.title(f"{label}: W-slice @ Q2={Q2val:.3f} GeV$^2$")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    _ensure_dir(outpng)
    plt.savefig(outpng, dpi=150)
    plt.close()

def plot_bands_Q2slice(Wval, Q2_data, CS_data, ERR_data, Q2grid, P, outpng, label="Bootstrap bands", central=None):
    if P is None:
        return
    p2, p16, p50, p84, p98 = P
    plt.figure(figsize=(6,4))
    plt.errorbar(Q2_data, CS_data, yerr=ERR_data, fmt="o", ms=3, lw=1, label="data")
    plt.fill_between(Q2grid, p16, p84, alpha=0.35, label="68% band", zorder=1)
    plt.fill_between(Q2grid, p2,  p98, alpha=0.22, label="95% band", zorder=0)
    plt.plot(Q2grid, p16, "-", lw=1.2, alpha=0.8)
    plt.plot(Q2grid, p84, "-", lw=1.2, alpha=0.8)
    if central is not None:
        plt.plot(Q2grid, central, "-", lw=2.5, label="b=0 refit (central)", zorder=3)
    else:
        plt.plot(Q2grid, p50, "-", lw=2.0, label="median model", zorder=3)
    plt.xlabel(r"$Q^2$ [GeV$^2$]")
    plt.ylabel(r"$\sigma_{\text{incl.}}\;[\mu b/\text{GeV}^3]$")
    plt.title(f"{label}: Q2-slice @ W={Wval:.3f} GeV")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    _ensure_dir(outpng)
    plt.savefig(outpng, dpi=150)
    plt.close()

def plot_softbox_activity(softbox_penalties, outdir):
    for k, contribs in softbox_penalties.items():
        if not contribs:
            continue
        plt.figure(figsize=(5,3.5))
        plt.hist(contribs, bins=40, alpha=0.8)
        plt.xlabel("Penalty contribution")
        plt.ylabel("count")
        plt.title(f"Softbox activity: {k}")
        plt.grid(True, alpha=0.3)
        fn = os.path.join(outdir, f"softbox_activity_{k}.png")
        _ensure_dir(fn)
        plt.tight_layout()
        plt.savefig(fn, dpi=140)
        plt.close()


def save_band_table(xgrid, P, central, outdat):
    if P is None:
        return
    _ensure_dir(outdat)
    p2, p16, p50, p84, p98 = P
    M = np.column_stack([xgrid, central, p16, p84, p2, p98])
    # columns: W, central(b0), low68, up68, low95, up95
    np.savetxt(outdat, M, fmt="%.6f " + " ".join(["%.8e"]*5))

# -------------------------------
# 10) Main
# -------------------------------
def main():
    t0 = time.time()
    _mkdirs()

    # Change to your data directory if needed
    # os.chdir("/home/yannick/Incl_CS_ANL-Osaka_Fits")

    # Load resources
    Q2_exp, W_exp, CS_exp, CS_err = load_experiment()
    tables = load_anl_tables()
    start_r = read_best_params_rspace(SUMMARY_JSON)

    # Prepare RNG
    rng = np.random.default_rng(RNG_SEED)

    # Storage for parameter samples across b=0..NBOOT
    param_samples = []           # list of (alpha,n,beta,nPr,r1,r2,rp1,rp2)
    accepted_samples = []        # <- Tier-1 accepted only (used for bands/hists)
    reject_reasons = {"invalid":0, "high_edm":0, "bad_chi2":0, "at_bound":0}

    chi2ndf_all = []
    chi2ndf_acc = []

    softbox_penalties = {k: [] for k in SOFTBOX.keys()}

    # --- Loop over bootstrap index b ---
    for b in range(NBOOT + 1):
        if b == 0:
            # original data
            Q2b, Wb, CSb, ERRb = Q2_exp, W_exp, CS_exp, CS_err
        else:
            Q2b, Wb, CSb, ERRb = make_bootstrap_dataset(Q2_exp, W_exp, CS_exp, CS_err, rng)

        # Fit
        m = fit_migrad_r(Q2b, Wb, CSb, ERRb, start_r, tables)
        vals = (float(m.values["alpha"]), float(m.values["n"]), 
                float(m.values["beta"]), float(m.values["nPr"]),
                float(m.values["gam"]), float(m.values["gamPr"]),
                float(m.values["r1"]), float(m.values["r2"]),
                float(m.values["rp1"]), float(m.values["rp2"]))
        param_samples.append(vals)

        # Compute meta
        ndf  = int(max(1, len(Q2b) - 10))
        chi2 = float(m.fval)
        chi2ndf = chi2 / ndf
        converged = bool(m.valid and m.fmin.is_valid)

        # ---- Tier-1 acceptance test ----
        ok = converged
        reason = None
        if not ok:
            reason = "invalid"; reject_reasons["invalid"] += 1
        ok = ok and (m.fmin.edm < EDM_MAX)
        if ok is False and reason is None:
            reason = "high_edm"; reject_reasons["high_edm"] += 1
        if ok and (chi2ndf >= CHI2NDF_MAX):
            ok = False; reason = "bad_chi2"; reject_reasons["bad_chi2"] += 1
        if ok and any(_at_bound(m, k) for k in BOUND_KEYS):
            ok = False; reason = "at_bound"; reject_reasons["at_bound"] += 1

        # Always accept b=0 (central fit) regardless of filters
        if b == 0:
            ok = True
            reason = "central"

        if ok:
            accepted_samples.append(vals)

        chi2ndf_all.append(chi2ndf)
        if ok:
            chi2ndf_acc.append(chi2ndf)

        penalty = _softbox_penalty(vals)  # vals is your tuple of 10 params
        chi2_no_pen = chi2 - penalty

        for k, spec in SOFTBOX.items():
            j = _PARAM_INDEX[k]
            mu = float(spec.get("mu", 0.0))
            H  = float(spec.get("halfwidth", 1.0))
            lam= float(spec.get("lam", 1.0))
            # penalty contribution for this parameter only
            contrib = _huber_softbox_term(vals[j], mu, H, lam)
            softbox_penalties[k].append(contrib)


        # Save per-b results (JSON) with acceptance info
        out_json = os.path.join(OUT_ROOT, "params", f"fit_b{b:05d}.json")
        _ensure_dir(out_json)
        meta = {
            "b_index": int(b),
            "values": {
                "alpha": vals[0], "n":vals[1], "beta": vals[2], "nPr": vals[3],
                "gamma": vals[4], "gammaPr": vals[5], "r1": vals[6], "r2": vals[7], "rp1": vals[8], "rp2": vals[9]
            },
            "chi2_no_softbox": chi2_no_pen,
            "softbox_penalty": penalty,
            "chi2": chi2,
            "ndf": ndf,
            "chi2_over_ndf": chi2ndf,
            "converged": converged,
            "accepted_tier1": bool(ok),
            "reject_reason": (None if ok else reason)
        }
        with open(out_json, "w") as f:
            json.dump(meta, f, indent=2)

        print(f"[b={b}] chi2/ndf={chi2ndf:.4f} converged={converged} accepted={ok} reason={reason}")


    # Save all samples
    params_b0 = tuple(param_samples[0])  # b=0 always present and accepted
    samples_arr_all = np.asarray(param_samples, float)

    # Tier-1 effective set (includes b=0 plus all accepted b>=1)
    if len(accepted_samples) == 0 or tuple(accepted_samples[0]) != params_b0:
        accepted_samples.insert(0, params_b0)
    samples_arr = np.asarray(accepted_samples, float)

    # Bookkeeping summary
    NBootEff = len(samples_arr) - 1  # exclude b=0 for the "effective bootstrap count"
    acc_summary = {
        "NBOOT_requested": int(NBOOT),
        "NBOOT_effective": int(NBootEff),
        "accept_rate": float(NBootEff / max(1, NBOOT)),
        "reject_reasons": reject_reasons
    }
    with open(os.path.join(OUT_ROOT, "params", "tier1_acceptance_summary.json"), "w") as f:
        json.dump(acc_summary, f, indent=2)
    print("Tier-1:", acc_summary)


    # Write parameter summary JSON (b=0 values and 68/95% quantiles)
    names = ["alpha","n","beta","nPr","gamma","gammaPr","r1","r2","rp1","rp2"]
    summary = {"b0_values": {}}
    for k, v in zip(names, params_b0):
        summary["b0_values"][k] = float(v)
    # Bootstrap quantiles across all samples (including b=0 by convention)
    quant = {}
    for j, k in enumerate(names):
        col = samples_arr[:, j]
        q2p5, q16, q50, q84, q97p5 = np.percentile(col, [2.5, 16, 50, 84, 97.5])
        b0 = summary["b0_values"][k]
        # Efron & Tibshirani percentile (asymmetric) errors, referenced to b=0
        err68_lo = b0 - q16
        err68_hi = q84 - b0
        err95_lo = b0 - q2p5
        err95_hi = q97p5 - b0
        quant[k] = {
            "q2p5":  float(q2p5),
            "q16":   float(q16),
            "q50":   float(q50),
            "q84":   float(q84),
            "q97p5": float(q97p5),
            "et_err68_lower": float(err68_lo),
            "et_err68_upper": float(err68_hi),
            "et_err95_lower": float(err95_lo),
            "et_err95_upper": float(err95_hi),
        }
    summary["bootstrap_quantiles"] = quant
    out_json_summary = os.path.join(OUT_ROOT, "params", "bootstrap_param_summary.json")
    _ensure_dir(out_json_summary)
    with open(out_json_summary, "w") as f:
        json.dump(summary, f, indent=2)
    np.savetxt(os.path.join(OUT_ROOT, "tables", "param_samples_rspace.dat"),
           samples_arr, header="alpha n beta nPr gam gamPr r1 r2 rp1 rp2", fmt="%.10e")

    # Histograms
    plot_histograms(accepted_samples, params_b0, os.path.join(OUT_ROOT, "plots", "param_hist"))

    hist_dir = os.path.join(OUT_ROOT, "plots", "param_hist")
    plot_chi2_hist(chi2ndf_all, os.path.join(hist_dir, "hist_chi2ndf_all.png"),
                   r"Bootstrap $\chi^2/\mathrm{ndf}$ (all)")
    plot_chi2_hist(chi2ndf_acc, os.path.join(hist_dir, "hist_chi2ndf_accepted.png"),
                   r"Bootstrap $\chi^2/\mathrm{ndf}$ (accepted)")
    np.savetxt(os.path.join(OUT_ROOT, "tables", "chi2ndf_all.dat"), np.asarray(chi2ndf_all))
    np.savetxt(os.path.join(OUT_ROOT, "tables", "chi2ndf_accepted.dat"), np.asarray(chi2ndf_acc))

    softbox_dir = os.path.join(OUT_ROOT, "plots", "softbox_activity")
    os.makedirs(softbox_dir, exist_ok=True)
    plot_softbox_activity(softbox_penalties, softbox_dir)

    # ---------------- Bands on slices from data ----------------
    # W-slices at each unique Q2 in data
    unique_Q2 = np.unique(Q2_exp)
    for q2v in unique_Q2:
        sel = (Q2_exp == q2v)
        Wgrid, P = compute_bands_over_W(q2v, accepted_samples, tables)
        # Central curve from b=0 params on the same grid
        alpha0,n0,beta0,nPr0,gam0,gamPr0,r10,r20,rp10,rp20 = params_b0
        (W1,s1_1pi,s1_2pi), _, _ = tables
        Q2rep = np.full_like(Wgrid, float(q2v))
        _, _, central = sigma_components_r(Q2rep, Wgrid, alpha0,n0,beta0,nPr0,gam0,gamPr0,r10,r20,rp10,rp20, W1,s1_1pi,s1_2pi)
        outpng = os.path.join(OUT_ROOT, "bands", "w_slices", f"Wdist_Q2_{q2v:.3f}_bands.png")
        plot_bands_Wslice(q2v, W_exp[sel], CS_exp[sel], CS_err[sel], Wgrid, P, outpng, central=central)
        outdat = os.path.join(OUT_ROOT, "tables", f"Wdist_Q2_{q2v:.3f}_bands.dat")
        save_band_table(Wgrid, P, central, outdat)

    # Q2-slices at each unique W in data (within grid limits)
    unique_W = np.unique(W_exp[(W_exp >= W_MIN) & (W_exp <= W_MAX)])
    for wv in unique_W:
        sel = (W_exp == wv)
        Q2grid, P = compute_bands_over_Q2(wv, accepted_samples, tables)
        alpha0,n0,beta0,nPr0,gam0,gamPr0,r10,r20,rp10,rp20 = params_b0
        (W1,s1_1pi,s1_2pi), _, _ = tables
        Wrep = np.full_like(Q2grid, float(wv))
        _, _, central = sigma_components_r(Q2grid, Wrep, alpha0,n0,beta0,nPr0,gam0,gamPr0,r10,r20,rp10,rp20, W1,s1_1pi,s1_2pi)
        outpng = os.path.join(OUT_ROOT, "bands", "q2_slices", f"Q2dist_W_{wv:.3f}_bands.png")
        plot_bands_Q2slice(wv, Q2_exp[sel], CS_exp[sel], CS_err[sel], Q2grid, P, outpng, central=central)
        outdat = os.path.join(OUT_ROOT, "tables", f"Q2dist_W_{wv:.3f}_bands.dat")
        save_band_table(Q2grid, P, central, outdat)

    # ---------------- Bands for high-Q2 predictions ----------------
    for q2p in Q2_PRED:
        Wgrid, P = compute_bands_pred_Q2(q2p, accepted_samples, tables)
        alpha0,n0,beta0,nPr0,gam0,gamPr0,r10,r20,rp10,rp20 = params_b0
        iEe = choose_iEe_for_Q2(float(q2p))
        _, _, central = sigma_components_pred_r(np.full_like(Wgrid, float(q2p)), Wgrid, iEe,
                                                alpha0,n0,beta0,nPr0,gam0,gamPr0,r10,r20,rp10,rp20, tables)
        outpng = os.path.join(OUT_ROOT, "bands", "pred_q2", f"Wdist_Q2_{float(q2p):.3f}_PRED_bands.png")
        plot_bands_Wslice(q2p, np.array([]), np.array([]), np.array([]), Wgrid, P, outpng,
                          label="Bootstrap prediction bands", central=central)
        outdat = os.path.join(OUT_ROOT, "tables", f"Wdist_Q2_{float(q2p):.3f}_PRED_bands.dat")
        save_band_table(Wgrid, P, central, outdat)


    # ---------------- Summary JSON of parameter distributions ----------------
    names = ["alpha","n","beta","nPr","gamma","gammaPr","r1","r2","rp1","rp2"]
    arr = np.asarray(param_samples, float)
    central = dict(zip(names, param_samples[0]))
    percentiles = [2.5,16,50,84,97.5]
    summary = {"central_b0": central, "percentiles": {}}
    for j, name in enumerate(names):
        vals = arr[:, j]
        p2, p16, p50, p84, p98 = np.percentile(vals, percentiles)
        b0 = central[name]
        summary["percentiles"][name] = {
            "p2.5": float(p2), "p16": float(p16), "p50": float(p50),
            "p84": float(p84), "p97.5": float(p98),
            "et_err68_lower": float(b0 - p16),
            "et_err68_upper": float(p84 - b0),
            "et_err95_lower": float(b0 - p2),
            "et_err95_upper": float(p98 - b0),
        }
    with open(os.path.join(OUT_ROOT, "param_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Done. Total runtime: {time.time()-t0:.2f} s")

if __name__ == "__main__":
    main()
