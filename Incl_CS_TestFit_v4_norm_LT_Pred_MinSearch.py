#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Global minimum-search for LT-separated model:
    sigma_tot(Q2, W; E_beam) = sigma_T(Q2, W) + epsilon(E_beam, Q2, W) * sigma_L(Q2, W)

with
    sigma_T(Q2,W) = exp(alpha * (Q2 - Q0^2)) * [F2_1(Q2)/F2_1(Q0^2)] * sigma_T^ANL(Q0^2, W)
    sigma_L(Q2,W) = exp(beta  * (Q2 - Q0^2)) * [F2_2(Q2)/F2_2(Q0^2)] * sigma_L^ANL(Q0^2, W)

Anchor point: Q0^2 = 2.774 GeV^2

- Uses universal ANL-Osaka LT table at the anchor:
      xsecs_tables/LT_xsecs_tables/sigma_LT_Q2=2.774.dat
  columns: W, sigma_L_anchor(W), sigma_T_anchor(W)

- Fits measured-only data (no pseudo data). Uses eps column from data by default,
  but can recompute epsilon from (Q2,W,E_beam) for cross-check.

- Plots, per W-slice and Q2-slice:
    * sigma_total (solid)
    * sigma_T (dashed)
    * epsilon_ref * sigma_L (dash-dot)   [epsilon_ref uses a chosen reference E_beam for smooth curves]
  plus companion plots for R_LT = sigma_L / sigma_T

Author: ChatGPT (with Yannick)
"""
import os
import json
import time
import math
import numpy as np
from math import sqrt
from iminuit import Minuit
import matplotlib.pyplot as plt
import F2_interface as F2model  # f2py Fortran wrapper (same as your other scripts)

# -------------------------------
# Working directory
os.chdir("/home/yannick/Incl_CS_ANL-Osaka_Fits")

# -------------------------------
# Knobs / constants
USE_SYS_ERRORS    = True
ANCHOR_Q2         = 2.774
TINY_F2           = 1e-12
W_MIN, W_MAX      = 1.08, 2.0
Q2_MIN, Q2_MAX    = 2.5, 10.0
RES_N             = 350

# Data epsilon handling
RECOMPUTE_EPSILON = False     # default: use epsilon from data file; set True to recompute from (Q2,W,E)
DEFAULT_E_BEAM    = 10.6      # GeV; used if recomputing eps and no per-point beam energy is available
MASS_N            = 0.9382720813  # nucleon mass (GeV)

# Global search controls
N_SAMPLING = 5000
N_SIMPLEX  = 2000
N_MIGRAD   = 10

# Parameter bounds (same style as your exp-scaling model)
PAR_ORDER  = ["alpha","beta","c1","c2","c3","cp1","cp2","cp3"]
PAR_BOUNDS = {
    "alpha": (-4.5, 0.0),
    "beta" : (-4.5, 0.0),
    "c1"   : (-500.0, 500.0),
    "c2"   : (-500.0, 500.0),
    "c3"   : (-500.0, 500.0),
    "cp1"  : (-500.0, 500.0),
    "cp2"  : (-500.0, 500.0),
    "cp3"  : (-500.0, 500.0),
}
DIST_MIN_FRAC = 0.15

# -------------------------------
# IO helpers
def _ensure_dir(path: str):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)

def _lin(a, b, n):
    a = float(a); b = float(b); n = int(max(1, n))
    if b <= a:
        return np.array([a], float)
    return np.linspace(a, b, n)

# -------------------------------
# Epsilon computation and cross-check
def epsilon_from_Q2_W_E(Q2, W, E, mN=MASS_N):
    """Compute epsilon from Q2, W, beam energy E (GeV)."""
    Q2 = float(Q2); W = float(W); E = float(E)
    nu = (W*W + Q2 - mN*mN) / (2.0*mN)
    Eprime = E - nu
    # guards
    if Eprime <= 0 or Q2 <= 0 or not np.isfinite(Eprime):
        return np.nan
    cos_th = 1.0 - Q2 / (2.0 * E * Eprime)
    cos_th = max(-1.0, min(1.0, cos_th))
    th = math.acos(cos_th)
    t2 = math.tan(0.5 * th)**2
    eps = 1.0 / (1.0 + 2.0 * (1.0 + (nu*nu)/Q2) * t2)
    # clamp
    if not np.isfinite(eps):
        return np.nan
    return max(0.0, min(1.0, eps))

def cross_check_eps(eps_data, Q2, W, Eref=DEFAULT_E_BEAM):
    """If RECOMPUTE_EPSILON, compare recomputed eps with data eps and print summary."""
    if not RECOMPUTE_EPSILON:
        return None
    eps_calc = np.array([epsilon_from_Q2_W_E(Q2[i], W[i], Eref) for i in range(len(Q2))], float)
    m = np.isfinite(eps_calc) & np.isfinite(eps_data)
    if not np.any(m):
        print("[warn] epsilon cross-check: no finite overlaps")
        return None
    diff = eps_calc[m] - eps_data[m]
    rel  = diff / np.maximum(1e-12, eps_data[m])
    print(f"[eps-check] mean abs diff = {np.mean(np.abs(diff)):.3e}  "
          f"mean abs rel = {np.mean(np.abs(rel)):.3e}  "
          f"max abs diff = {np.max(np.abs(diff)):.3e}")
    return eps_calc

# -------------------------------
# Load data (measured only)
exp_data = np.loadtxt("exp_data/Incl_CS_AllData.dat")
# columns: Q2, W, eps, CS, CS_stat, CS_sys
Q2_exp  = exp_data[:,0].astype(float)
W_exp   = exp_data[:,1].astype(float)
EPS_exp = exp_data[:,2].astype(float)
CS_exp  = exp_data[:,3].astype(float)
ERR_stat= exp_data[:,4].astype(float)
ERR_sys = exp_data[:,5].astype(float)

if USE_SYS_ERRORS:
    ERR_tot = np.sqrt(ERR_stat**2 + ERR_sys**2)
else:
    ERR_tot = ERR_stat

# Bring units to ANL-Osaka scale
SCALE = 1e-3
CS_exp  *= SCALE
ERR_tot *= SCALE

# Cut to W range if desired (keep ≤ W_MAX)
mW = (W_exp <= W_MAX) & (W_exp >= W_MIN)
Q2_exp, W_exp, EPS_exp, CS_exp, ERR_tot = Q2_exp[mW], W_exp[mW], EPS_exp[mW], CS_exp[mW], ERR_tot[mW]

# If asked, recompute epsilon (single reference beam energy)
if RECOMPUTE_EPSILON:
    EPS_calc = cross_check_eps(EPS_exp, Q2_exp, W_exp, Eref=DEFAULT_E_BEAM)
    if EPS_calc is not None:
        EPS_use = EPS_calc
    else:
        EPS_use = EPS_exp
else:
    EPS_use = EPS_exp

# -------------------------------
# Load universal ANL-Osaka LT table at anchor
# columns: W, sigma_L_anchor(W), sigma_T_anchor(W)
LT_tab = np.loadtxt("xsecs_tables/LT_xsecs_tables/sigma_LT_Q2=2.774_clip.dat")
W_tab  = LT_tab[:,0].astype(float)
sigL0  = LT_tab[:,1].astype(float)
sigT0  = LT_tab[:,2].astype(float)

# sort by W (safety)
ordW = np.argsort(W_tab)
W_tab = W_tab[ordW]
sigL0 = sigL0[ordW]
sigT0 = sigT0[ordW]

LT_TABLE_SCALE = 1./100.0  # <-- try this first; use the printed suggestion
sigL0 *= LT_TABLE_SCALE
sigT0 *= LT_TABLE_SCALE

# -------------------------------
# F2 machinery helpers
def _f2_both(Q2, W, c, cp):
    """Return F2_1(Q2,W), F2_2(Q2,W) with shapes matching Q2/W arrays via Fortran batch call."""
    Q2arr = np.atleast_1d(Q2).astype(float)
    Warr  = np.atleast_1d(W).astype(float)
    N     = len(Q2arr)
    F2_1_Q, F2_2_Q = F2model.f2_eval_both_batch(
        N, Q2arr, Warr,
        np.array(c, dtype=float), np.array(cp, dtype=float), 3
    )
    return F2_1_Q, F2_2_Q

def _f2_both_anchor(W, c, cp):
    """Return F2_1(Q0^2,W), F2_2(Q0^2,W) at the anchor Q2 for same W-grid."""
    Warr = np.atleast_1d(W).astype(float); N = len(Warr)
    Q2_anchor = np.full(N, float(ANCHOR_Q2))
    F2_1_Q0, F2_2_Q0 = F2model.f2_eval_both_batch(
        N, Q2_anchor, Warr,
        np.array(c, dtype=float), np.array(cp, dtype=float), 3
    )
    F2_1_Q0 = np.where(np.abs(F2_1_Q0) < TINY_F2, TINY_F2, F2_1_Q0)
    F2_2_Q0 = np.where(np.abs(F2_2_Q0) < TINY_F2, TINY_F2, F2_2_Q0)
    return F2_1_Q0, F2_2_Q0

# -------------------------------
# Model evaluators
def sigma_TL_components(Q2, W, alpha, beta, c1,c2,c3, cp1,cp2,cp3):
    """
    Return (sigma_T, sigma_L, sigma_total_no_eps) normalized at the anchor.
    Note: 'sigma_total_no_eps' here means sigma_T + sigma_L (epsilon not applied).
    """
    Q2arr = np.atleast_1d(Q2).astype(float)
    Warr  = np.atleast_1d(W).astype(float)
    c  = [c1,c2,c3]; cp = [cp1,cp2,cp3]

    F2_1_Q, F2_2_Q   = _f2_both(Q2arr, Warr, c, cp)
    F2_1_Q0, F2_2_Q0 = _f2_both_anchor(Warr, c, cp)

    F2_1_norm = np.exp(alpha*(Q2arr - ANCHOR_Q2)) * (F2_1_Q / F2_1_Q0)
    F2_2_norm = np.exp(beta *(Q2arr - ANCHOR_Q2)) * (F2_2_Q / F2_2_Q0)

    sigT = F2_1_norm * np.interp(Warr, W_tab, sigT0)
    sigL = F2_2_norm * np.interp(Warr, W_tab, sigL0)
    return sigT, sigL, (sigT + sigL)

def sigma_tot_with_eps(Q2, W, eps, alpha, beta, c1,c2,c3, cp1,cp2,cp3):
    sigT, sigL, _ = sigma_TL_components(Q2, W, alpha, beta, c1,c2,c3, cp1,cp2,cp3)
    return sigT + eps * sigL

# -------------------------------
# Chi2
def chi2(theta, Q2, W, eps, CS, ERR):
    alpha,beta,c1,c2,c3,cp1,cp2,cp3 = theta
    model = sigma_tot_with_eps(Q2, W, eps, alpha,beta,c1,c2,c3,cp1,cp2,cp3)
    r = (CS - model)/ERR
    return float(np.sum(r*r))

# Convenience
def _chi2_only(theta):
    return chi2(theta, Q2_exp, W_exp, EPS_use, CS_exp, ERR_tot)

# -------------------------------
# Search utilities
def _lhs_uniform(nsamples, bounds_dict):
    rng = np.random.default_rng()
    ndim = len(PAR_ORDER)
    cut = np.linspace(0,1,nsamples+1)
    u = rng.random((nsamples, ndim))
    pts = (cut[:-1,None] + u) / nsamples
    for j in range(ndim):
        rng.shuffle(pts[:,j])
    out = np.empty_like(pts)
    for j,name in enumerate(PAR_ORDER):
        a,b = bounds_dict[name]
        out[:,j] = a + pts[:,j]*(b-a)
    return out

def _normalized_distance(p, q):
    s = 0.0
    for j,name in enumerate(PAR_ORDER):
        a,b = PAR_BOUNDS[name]
        rng = (b-a) if (b>a) else 1.0
        s += ((p[j]-q[j])/rng)**2
    return sqrt(s)

def _distinct_top_k(cands, k):
    cands = sorted(cands, key=lambda d: d["chi2"])
    picked = []
    min_dist = DIST_MIN_FRAC * sqrt(len(PAR_ORDER))
    for c in cands:
        p = c["params"]
        if all(_normalized_distance(p, d["params"]) >= min_dist for d in picked):
            picked.append(c)
            if len(picked) >= k:
                break
    return picked

# -------------------------------
# Fit runner (global search like your template)
def run_global_min_search():
    os.makedirs("results_LT/global/glob_search", exist_ok=True)
    t_all = time.time()

    # Stage 1: sampling
    seeds = _lhs_uniform(N_SAMPLING, PAR_BOUNDS)
    chi2_vals = np.array([_chi2_only(seeds[i,:]) for i in range(N_SAMPLING)], float)
    idx = np.argsort(chi2_vals)[:N_SIMPLEX]
    seeds_best = seeds[idx]; chi2_best = chi2_vals[idx]

    meta_simplex = []; meta_migrad = []
    simplex_outputs = []

    # Stage 2: simplex
    for i, theta0 in enumerate(seeds_best):
        kw = {PAR_ORDER[j]: float(theta0[j]) for j in range(len(PAR_ORDER))}
        def fcn_local(alpha,beta,c1,c2,c3,cp1,cp2,cp3):
            return _chi2_only([alpha,beta,c1,c2,c3,cp1,cp2,cp3])
        m = Minuit(fcn_local, **kw)
        for name in PAR_ORDER:
            m.limits[name] = PAR_BOUNDS[name]
        m.errordef = Minuit.LEAST_SQUARES
        m.simplex(ncall=10000)
        theta_fin = np.array([m.values[n] for n in PAR_ORDER], float)
        chi2_fin  = float(m.fval)
        simplex_outputs.append({"chi2": chi2_fin, "params": theta_fin})
        meta_simplex.append({
            "start_params": {n: float(kw[n]) for n in PAR_ORDER},
            "chi2_start": float(chi2_best[i]),
            "simplex_params": {n: float(m.values[n]) for n in PAR_ORDER},
            "chi2_simplex": chi2_fin
        })

    # Stage 3: distinct + MIGRAD
    distinct = _distinct_top_k(simplex_outputs, N_MIGRAD)
    best_minuit = None; best_chi2_over_ndf = float("inf")
    for d in distinct:
        start = {PAR_ORDER[j]: float(d["params"][j]) for j in range(len(PAR_ORDER))}
        def fcn_local(alpha,beta,c1,c2,c3,cp1,cp2,cp3):
            return _chi2_only([alpha,beta,c1,c2,c3,cp1,cp2,cp3])
        m = Minuit(fcn_local, **start)
        for name in PAR_ORDER:
            m.limits[name] = PAR_BOUNDS[name]
        m.errordef = Minuit.LEAST_SQUARES
        m.migrad(ncall=20000)
        try:
            m.hesse()
        except Exception:
            pass
        ndata = len(Q2_exp); dof = max(1, ndata - len(PAR_ORDER))
        chi2_over_ndf = float(m.fval / dof)

        # print result
        print("\n--- MIGRAD candidate (LT model) ---")
        for name in m.parameters:
            val = float(m.values[name])
            err = float(m.errors[name]) if name in m.errors else float("nan")
            print(f"{name} = {val:.6g} ± {err:.6g}")
        print(f"chi2: {m.fval:.6g}  ndf: {dof}  chi2/ndf: {chi2_over_ndf:.6g}")
        meta_migrad.append({
            "start_params": {n: float(start[n]) for n in PAR_ORDER},
            "chi2_start": float(d["chi2"]),
            "final_params": {n: float(m.values[n]) for n in PAR_ORDER},
            "errors": {n: float(m.errors[n]) if n in m.errors else None for n in PAR_ORDER},
            "chi2": float(m.fval),
            "ndf": int(dof),
            "chi2_over_ndf": chi2_over_ndf,
        })
        if chi2_over_ndf < best_chi2_over_ndf:
            best_chi2_over_ndf = chi2_over_ndf
            best_minuit = m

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
        "total_runtime_s": float(time.time() - t_all),
        "RECOMPUTE_EPSILON": bool(RECOMPUTE_EPSILON),
        "DEFAULT_E_BEAM": float(DEFAULT_E_BEAM),
    }
    with open("results_LT/global/glob_search/search_meta.json", "w") as f:
        json.dump(summary, f, indent=2)

    return best_minuit, best_chi2_over_ndf

# -------------------------------
# Plotting
def ensure_dirs():
    for d in [
        "results_LT/coverage",
        "results_LT/global/glob_search",
        "results_LT/global/glob_search/q2_slices",
        "results_LT/global/glob_search/w_slices",
        "results_LT/global/glob_search/model_tables",
        "results_LT/global/glob_search/RTL/q2_slices",
        "results_LT/global/glob_search/RTL/w_slices",
    ]:
        os.makedirs(d, exist_ok=True)

def plot_slice_W(Q2val, W_slice, EPS_slice, CS_slice, ERR_slice, params, outpng, chi2ndf, fit_type, Eref=DEFAULT_E_BEAM):
    idx = np.argsort(W_slice)
    Wp   = W_slice[idx]
    Ep   = EPS_slice[idx]
    CSp  = CS_slice[idx]
    ERRp = ERR_slice[idx]

    Wfine = _lin(max(Wp.min(), W_MIN), min(Wp.max(), W_MAX), RES_N)
    Q2rep = np.full_like(Wfine, float(Q2val))

    a,b,c1,c2,c3,cp1,cp2,cp3 = params
    sigT, sigL, _ = sigma_TL_components(Q2rep, Wfine, a,b,c1,c2,c3,cp1,cp2,cp3)

    # smooth component curves need a single epsilon; use reference E_beam
    eps_ref = np.array([epsilon_from_Q2_W_E(Q2val, wf, Eref) for wf in Wfine], float)
    model_fine = sigT + eps_ref * sigL

    plt.figure(figsize=(6,4))
    plt.errorbar(Wp, CSp, yerr=ERRp, fmt="o", ms=3, lw=1, label="data")
    plt.plot(Wfine, model_fine, "-", lw=2, label=f"total (χ²/ndf={chi2ndf:.3g})")
    plt.plot(Wfine, sigT, "--", lw=1.6, label=r"$\sigma_T$")
    plt.plot(Wfine, eps_ref*sigL, "-.", lw=1.6, label=r"$\varepsilon\,\sigma_L$  (E=%.1f GeV)" % Eref)
    plt.xlabel("W [GeV]"); plt.ylabel(r"$\sigma \; [\mu b / \mathrm{GeV}^3]$")
    plt.title(f"{fit_type}: W-slice @ Q2={Q2val:.3f} GeV$^2$")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    _ensure_dir(outpng); plt.savefig(outpng, dpi=150); plt.close()

    # R_LT on same W grid
    RTL = np.divide(sigL, sigT, out=np.full_like(sigT, np.nan), where=(sigT!=0))
    plt.figure(figsize=(6,4))
    plt.plot(Wfine, RTL, "-", lw=1.8)
    plt.xlabel("W [GeV]"); plt.ylabel(r"$R_{LT}=\sigma_L/\sigma_T$")
    plt.title(f"{fit_type}: R_LT @ Q2={Q2val:.3f} GeV$^2$")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    outpng_R = outpng.replace("/q2_slices/", "/RTL/q2_slices/").replace("Wdist_", "Wdist_RLT_")
    _ensure_dir(outpng_R); plt.savefig(outpng_R, dpi=150); plt.close()

def plot_slice_Q2(Wval, Q2_slice, EPS_slice, CS_slice, ERR_slice, params, outpng, chi2ndf, fit_type, Eref=DEFAULT_E_BEAM):
    idx = np.argsort(Q2_slice)
    Q2p  = Q2_slice[idx]
    Ep   = EPS_slice[idx]
    CSp  = CS_slice[idx]
    ERRp = ERR_slice[idx]

    Q2fine = _lin(max(Q2p.min(), Q2_MIN), min(Q2p.max(), Q2_MAX), RES_N)
    Wrep   = np.full_like(Q2fine, float(Wval))

    a,b,c1,c2,c3,cp1,cp2,cp3 = params
    sigT, sigL, _ = sigma_TL_components(Q2fine, Wrep, a,b,c1,c2,c3,cp1,cp2,cp3)

    # smooth curves need a single epsilon; use reference E_beam
    eps_ref = np.array([epsilon_from_Q2_W_E(qf, Wval, Eref) for qf in Q2fine], float)
    model_fine = sigT + eps_ref * sigL

    plt.figure(figsize=(6,4))
    plt.errorbar(Q2p, CSp, yerr=ERRp, fmt="o", ms=3, lw=1, label="data")
    plt.plot(Q2fine, model_fine, "-", lw=2, label=f"total (χ²/ndf={chi2ndf:.3g})")
    plt.plot(Q2fine, sigT, "--", lw=1.6, label=r"$\sigma_T$")
    plt.plot(Q2fine, eps_ref*sigL, "-.", lw=1.6, label=r"$\varepsilon\,\sigma_L$  (E=%.1f GeV)" % Eref)
    plt.xlabel(r"$Q^2$ [GeV$^2$]"); plt.ylabel(r"$\sigma \; [\mu b / \mathrm{GeV}^3]$")
    plt.title(f"{fit_type}: Q2-slice @ W={Wval:.3f} GeV")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    _ensure_dir(outpng); plt.savefig(outpng, dpi=150); plt.close()

    # R_LT on same Q2 grid
    RTL = np.divide(sigL, sigT, out=np.full_like(sigT, np.nan), where=(sigT!=0))
    plt.figure(figsize=(6,4))
    plt.plot(Q2fine, RTL, "-", lw=1.8)
    plt.xlabel(r"$Q^2$ [GeV$^2$]"); plt.ylabel(r"$R_{LT}=\sigma_L/\sigma_T$")
    plt.title(f"{fit_type}: R_LT @ W={Wval:.3f} GeV")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    outpng_R = outpng.replace("/w_slices/", "/RTL/w_slices/").replace("Q2dist_", "Q2dist_RLT_")
    _ensure_dir(outpng_R); plt.savefig(outpng_R, dpi=150); plt.close()

def plot_coverage(W, Q2):
    plt.figure(figsize=(6,5))
    plt.plot(W, Q2, "x", ms=4)
    plt.xlabel("W [GeV]"); plt.ylabel(r"$Q^2$ [GeV$^2$]$")
    plt.title("Phase-space coverage (data points)")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    _ensure_dir("results_LT/coverage/coverage.png")
    plt.savefig("results_LT/coverage/coverage.png", dpi=150); plt.close()

def write_model_table_W(Q2val, params, outpath, Eref=DEFAULT_E_BEAM):
    Wfine = _lin(W_MIN, W_MAX, RES_N)
    Q2rep = np.full_like(Wfine, float(Q2val))
    a,b,c1,c2,c3,cp1,cp2,cp3 = params
    sigT, sigL, _ = sigma_TL_components(Q2rep, Wfine, a,b,c1,c2,c3,cp1,cp2,cp3)
    eps_ref = np.array([epsilon_from_Q2_W_E(Q2val, wf, Eref) for wf in Wfine], float)
    total = sigT + eps_ref * sigL
    arr = np.column_stack([Wfine, total, sigT, eps_ref*sigL])
    _ensure_dir(outpath); np.savetxt(outpath, arr, fmt="%.6f %.8e %.8e %.8e",
                                     header="W  sigma_tot  sigma_T  eps*sigma_L")

# -------------------------------
if __name__ == "__main__":
    t0 = time.time()
    ensure_dirs()
    plot_coverage(W_exp, Q2_exp)

    # Global fit
    mglob, chi2ndf = run_global_min_search()
    params = tuple(mglob.values[n] for n in PAR_ORDER)

    # Per-Q2 W-slices (+ R_LT)
    for Q2val in np.unique(Q2_exp):
        sel = (Q2_exp == Q2val)
        outpng = f"results_LT/global/glob_search/q2_slices/Wdist_Q2_{Q2val:.3f}_GLOBAL_LT.png"
        plot_slice_W(Q2val, W_exp[sel], EPS_use[sel], CS_exp[sel], ERR_tot[sel],
                     params, outpng, chi2ndf, "Global LT fit", Eref=DEFAULT_E_BEAM)
        outdat = f"results_LT/global/glob_search/model_tables/Wdist_Q2_{Q2val:.3f}_GLOBAL_LT.dat"
        write_model_table_W(Q2val, params, outdat, Eref=DEFAULT_E_BEAM)

    # Per-W Q2-slices (+ R_LT)
    for Wval in np.unique(W_exp):
        sel = (W_exp == Wval)
        outpng = f"results_LT/global/glob_search/w_slices/Q2dist_W_{Wval:.3f}_GLOBAL_LT.png"
        plot_slice_Q2(Wval, Q2_exp[sel], EPS_use[sel], CS_exp[sel], ERR_tot[sel],
                      params, outpng, chi2ndf, "Global LT fit", Eref=DEFAULT_E_BEAM)

    print("Total runtime: %.2f s" % (time.time() - t0))
