#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
(Updated) Global minimum-search for LT-separated model with proper
flux/Jacobian/unit conversion applied to ANL-Osaka σ_T, σ_L.

Key additions:
  - Hand virtual-photon flux Γ_v
  - Jacobian J = π W / (M E E')
  - Unit conversion: 1 GeV^-2 = 389.379 μb
"""
import os, re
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
W_MAX_EXT         = 2.5
Q2_MIN, Q2_MAX    = 2.5, 10.0
RES_N             = 350

# Data epsilon handling
RECOMPUTE_EPSILON = True     # default: use epsilon from data file; set True to recompute from (Q2,W,E)
DEFAULT_E_BEAM    = 10.6      # GeV; used if recomputing eps and no per-point beam energy is available
MASS_N            = 0.9382720813  # nucleon mass (GeV)

# New physics constants for conversion
ALPHA_EM          = 1/137.035999084
UNIT_GEV2_TO_UB   = 389.379  # GeV^-2 -> microbarn

RLT_ABS_ERR_MIN = 0.05   # minimum absolute error in R_LT (tune if desired)
# --- NEW: penalty controls ---
Q2_ASTRID_MAX      = 7.093   # Astrid model validity upper limit in GeV^2
RLT_POS_ERR        = RLT_ABS_ERR_MIN  # scale for positivity penalty
RLT_POS_PEN_WEIGHT = 1e6     # overall weight for R_LT positivity penalty


# Global search controls
N_SAMPLING = 5000
N_SIMPLEX  = 2000
N_MIGRAD   = 10

# Parameter bounds (same style as your exp-scaling model)
PAR_ORDER  = ["alpha","beta","c1","c2","c3","c4","cp1","cp2","cp3","cp4","kLT"]
PAR_BOUNDS = {
    "alpha": (-4.5, 0.0),
    "beta" : (-4.5, 0.0),
    "c1"   : (-600.0, 600.0),
    "c2"   : (-600.0, 600.0),
    "c3"   : (-600.0, 600.0),
    "c4"   : (-600.0, 600.0),
    "cp1"  : (-600.0, 600.0),
    "cp2"  : (-600.0, 600.0),
    "cp3"  : (-600.0, 600.0),
    "cp4"  : (-600.0, 600.0),
    "kLT"  : (1.0, 1.0),
}
DIST_MIN_FRAC = 0.15

# High-Q2 prediction points (GeV^2) for W-extended model tables
Q2_PRED_LIST = [11.25, 12.0, 14.0, 16.0, 18.0, 20.0, 22.5, 25.0, 30.0]

# Beam energies (GeV) to use for high-Q2 predictions
E_BEAM_PRED_1 = 10.6  # anchor
E_BEAM_PRED_2 = 15.0
E_BEAM_PRED_3 = 22.0

def choose_prediction_Ebeam(Q2pred: float) -> float:
    """
    Choose which beam energy to use for a given Q2 value
    when producing W-extended prediction plots/tables.

      Q2 < 12   -> 10.6 GeV
      12 <= Q2 < 16 -> 15.0 GeV
      Q2 >= 16  -> 22.0 GeV

    Adjust thresholds/values if needed.
    """
    if Q2pred < 12.0:
        return E_BEAM_PRED_1
    elif Q2pred < 16.0:
        return E_BEAM_PRED_2
    else:
        return E_BEAM_PRED_3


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
# NEW: kinematics helpers for flux & Jacobian
def _nu_Ep_theta_from_EQ2W(E, Q2, W, mN=MASS_N):
    """Return (nu, E', theta) for arrays/scalars using E, Q2, W."""
    E  = np.asarray(E,  float)
    Q2 = np.asarray(Q2, float)
    W  = np.asarray(W,  float)
    nu = (W*W + Q2 - mN*mN) / (2.0*mN)
    Ep = E - nu
    # clip cosθ numerically into [-1,1]
    cos_th = 1.0 - Q2/(2.0*E*Ep)
    cos_th = np.clip(cos_th, -1.0, 1.0)
    th = np.arccos(cos_th)
    return nu, Ep, th

def _gamma_hand(E, Ep, Q2, W, eps, mN=MASS_N):
    """Hand virtual-photon flux Γ_v."""
    K = (W*W - mN*mN) / (2.0*mN)
    return (ALPHA_EM/(2.0*np.pi**2)) * (Ep/E) * (K/Q2) * (1.0/(1.0 - eps))

def _jacobian_WQ2(E, Ep, W, mN=MASS_N):
    """Jacobian from (Ω,E') -> (W,Q^2): J = π W / (M E E')."""
    return np.pi * W / (mN * E * Ep)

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

ERR_FLOOR = 1e-12
ERR_tot = np.where(np.isfinite(ERR_tot) & (ERR_tot > ERR_FLOOR), ERR_tot, ERR_FLOOR)

# NOTE: no longer rescale data by 1e-3; we now convert model properly.
SCALE = 1e-3
CS_exp  *= SCALE
ERR_tot *= SCALE

# --- NEW: keep a copy of the *full* arrays for the extended 2.5 GeV plots ---
Q2_exp_full  = Q2_exp.copy()
W_exp_full   = W_exp.copy()
EPS_exp_full = EPS_exp.copy()
CS_exp_full  = CS_exp.copy()
ERR_full     = ERR_tot.copy()

# NEW: build W-extended arrays (up to W_MAX_EXT = 2.5 GeV)
mW_ext = (W_exp_full <= W_MAX_EXT) & (W_exp_full >= W_MIN)
Q2_exp_ext  = Q2_exp_full[mW_ext]
W_exp_ext   = W_exp_full[mW_ext]
EPS_exp_ext = EPS_exp_full[mW_ext]
CS_exp_ext  = CS_exp_full[mW_ext]
ERR_ext     = ERR_full[mW_ext]

# --- ORIGINAL behavior: keep only W ≤ W_MAX (2.0 GeV) for legacy code ---
mW = (W_exp <= W_MAX) & (W_exp >= W_MIN)
Q2_exp, W_exp, EPS_exp, CS_exp, ERR_tot = (
    Q2_exp[mW],
    W_exp[mW],
    EPS_exp[mW],
    CS_exp[mW],
    ERR_tot[mW],
)

# Cut to W range if desired (keep ≤ W_MAX)
mW = (W_exp <= W_MAX) & (W_exp >= W_MIN)
Q2_exp, W_exp, EPS_exp, CS_exp, ERR_tot = Q2_exp[mW], W_exp[mW], EPS_exp[mW], CS_exp[mW], ERR_tot[mW]


# If asked, recompute epsilon (single reference beam energy for cross-check only)
if RECOMPUTE_EPSILON:
    EPS_calc = cross_check_eps(EPS_exp, Q2_exp, W_exp, Eref=DEFAULT_E_BEAM)
    EPS_use = EPS_calc if EPS_calc is not None else EPS_exp
else:
    EPS_use = EPS_exp

# If asked, recompute epsilon (single reference beam energy for cross-check only), for 'W-extended' case:
if RECOMPUTE_EPSILON:
    EPS_calc_ext = cross_check_eps(EPS_exp_ext, Q2_exp_ext, W_exp_ext, Eref=DEFAULT_E_BEAM)
    EPS_use_ext  = EPS_calc_ext if EPS_calc_ext is not None else EPS_exp_ext
else:
    EPS_use_ext = EPS_exp_ext


# -------------------------------
# Load universal ANL-Osaka LT table at anchor
# columns: W, sigma_L_anchor(W), sigma_T_anchor(W)  [GeV^-2, 4π-integrated, no flux]
LT_tab = np.loadtxt("xsecs_tables/LT_xsecs_tables/sigma_LT_Q2=2.774_clip.dat")
W_tab  = LT_tab[:,0].astype(float)
sigL0  = LT_tab[:,1].astype(float)
sigT0  = LT_tab[:,2].astype(float)

# sort by W (safety)
ordW = np.argsort(W_tab)
W_tab = W_tab[ordW]
sigL0 = sigL0[ordW]
sigT0 = sigT0[ordW]

LT_TABLE_SCALE = 1.0
sigL0 *= LT_TABLE_SCALE
sigT0 *= LT_TABLE_SCALE


# >>> NEW <<<  extended LT table up to W = 2.5 GeV
LT_tab_ext = np.loadtxt(
    "xsecs_tables/LT_xsecs_tables/extended_sigma_LT_Q2=2.774_clip.dat"
)
W_LT_ext  = LT_tab_ext[:, 0].astype(float)
sigL0_ext = LT_tab_ext[:, 1].astype(float)
sigT0_ext = LT_tab_ext[:, 2].astype(float)

# sort by W (safety)
ordW_ext = np.argsort(W_LT_ext)
W_LT_ext = W_LT_ext[ordW_ext]
sigL0_ext = sigL0_ext[ordW_ext]
sigT0_ext = sigT0_ext[ordW_ext]

LT_TABLE_SCALE = 1.0
sigL0_ext *= LT_TABLE_SCALE
sigT0_ext *= LT_TABLE_SCALE


# Load 1π-only ANL-Osaka LT table at anchor
# columns: W, sigma_L^1pi(W), sigma_T^1pi(W)  [GeV^-2, 4π-integrated, no flux]
LT_1pi_tab = np.loadtxt("xsecs_tables/LT_xsecs_tables/sigma_LT_Q2=2.774_1pi_clip.dat")
W_tab_1pi   = LT_1pi_tab[:,0].astype(float)
sigL0_1pi_r = LT_1pi_tab[:,1].astype(float)
sigT0_1pi_r = LT_1pi_tab[:,2].astype(float)

# sort by W (safety)
ordW1 = np.argsort(W_tab_1pi)
W_tab_1pi   = W_tab_1pi[ordW1]
sigL0_1pi_r = sigL0_1pi_r[ordW1]
sigT0_1pi_r = sigT0_1pi_r[ordW1]

# interpolate 1π pieces onto the same W-grid as the total AO table
sigL0_1pi = np.interp(W_tab, W_tab_1pi, sigL0_1pi_r)
sigT0_1pi = np.interp(W_tab, W_tab_1pi, sigT0_1pi_r)

# apply same global scaling factor
sigL0_1pi *= LT_TABLE_SCALE
sigT0_1pi *= LT_TABLE_SCALE

# define the corresponding 2π components at the anchor:
#   σ_L0(W) = σ_L0^1π(W) + σ_L0^2π(W)
#   σ_T0(W) = σ_T0^1π(W) + σ_T0^2π(W)
sigL0_2pi = sigL0 - sigL0_1pi
sigT0_2pi = sigT0 - sigT0_1pi



# Precompute AO anchor R_LT(W) = sigma_L0 / sigma_T0 at Q0^2
RTL_AO_tab = np.divide(
    sigL0, sigT0,
    out=np.full_like(sigL0, np.nan),
    where=(sigT0 != 0)
)


ASTRID_DIR = "R_LT-Astrid"

def _load_astrid_tables():
    """
    Reads files like: RLT_Astrid_Output_Q2_2.774_GeV2.dat
    Format: two columns, no header:  W[GeV]   R_LT
    Returns: dict[Q2_float] = (Warr, Rarr)
    """
    d = {}
    pat = re.compile(r"Q2_([0-9]+(?:\.[0-9]+)?)_GeV2")
    for fn in os.listdir(ASTRID_DIR):
        if not fn.endswith(".dat"):
            continue
        m = pat.search(fn)
        if not m:
            continue
        q2 = float(m.group(1))
        arr = np.loadtxt(os.path.join(ASTRID_DIR, fn))
        Wtab = arr[:, 0].astype(float)
        Rtab = arr[:, 1].astype(float)
        d[q2] = (Wtab, Rtab)
    if not d:
        raise RuntimeError(f"No Astrid R_LT tables found in {ASTRID_DIR}")
    return d

ASTRID_TAB = _load_astrid_tables()

def astrid_RLT(Q2_arr, W_arr):
    """
    Returns Astrid R_LT evaluated on arrays (Q2_arr, W_arr).
    Assumes Q2_arr takes values that match your bin-centers (or very close).
    Uses nearest-Q2 table if floating representation differs slightly.
    Interpolates in W within that Q2 table.
    """
    Q2_arr = np.asarray(Q2_arr, float)
    W_arr  = np.asarray(W_arr, float)

    q2_keys = np.array(sorted(ASTRID_TAB.keys()), float)
    out = np.full_like(W_arr, np.nan, dtype=float)

    # do per unique Q2 (keeps it fast + simple)
    for q2 in np.unique(Q2_arr):
        # nearest available Astrid table in case of tiny float mismatches
        q2_use = q2_keys[np.argmin(np.abs(q2_keys - q2))]
        Wtab, Rtab = ASTRID_TAB[q2_use]
        sel = (Q2_arr == q2)
        out[sel] = np.interp(W_arr[sel], Wtab, Rtab, left=np.nan, right=np.nan)
    return out

def astrid_RLT_err(R):
    R = np.asarray(R, float)
    return np.maximum(0.3 * R, RLT_ABS_ERR_MIN)


def _format_Q2_tag(q2: float) -> str:
    """
    Format Q2 so that it matches filenames like
      '..._Q2=14.0_...' or '..._Q2=11.25_...'.
    """
    s = f"{q2:.3f}"       # e.g. 14.000, 11.250
    s = s.rstrip("0")     # 14., 11.25
    if s.endswith("."):
        s += "0"          # 14. -> 14.0
    return s


CJ15_DIR_NLO_ONLY   = "Higher_Q2_sigmaLT_R_tables_CJ15nlo_NLO_only"
CJ15_DIR_NLO_TMC_HT = "HIGHER_Q2_sigmaLT_CJ15nlo_NLO_TMC_HT"


def _load_cj15_sigmaLT(Q2val: float, kind: str, Ebeam: float):
    """
    Load CJ15 sigma_L,T tables for a given Q2 and beam energy,
    convert them to measured μb/GeV^3, and return
      (W, total, sigma_T, eps*sigma_L).

      kind = 'NLO_only'   -> CJ15nlo_NLO_only
             'NLO_TMC_HT' -> CJ15nlo_NLO_TMC_HT
    """
    if kind == "NLO_only":
        dirname = CJ15_DIR_NLO_ONLY
        suffix  = "CJ15nlo_NLO_only"
    elif kind == "NLO_TMC_HT":
        dirname = CJ15_DIR_NLO_TMC_HT
        suffix  = "CJ15nlo_NLO_TMC_HT"
    else:
        raise ValueError(f"Unknown CJ15 kind: {kind}")

    tag = _format_Q2_tag(Q2val)
    fname = f"sigmaLT_R_Q2={tag}_{suffix}.dat"
    path = os.path.join(dirname, fname)

    try:
        # header line, then:
        # Q2   W   sigma_L(GeV^-2)  sigma_T(GeV^-2)  R_LT
        arr = np.loadtxt(path, skiprows=1)
    except OSError as exc:
        print(f"[warn] could not read CJ15 file '{path}': {exc}")
        return None

    arr = np.atleast_2d(arr)
    if arr.shape[1] < 5:
        print(f"[warn] CJ15 file '{path}' has {arr.shape[1]} columns, expected ≥5")
        return None

    Q2_col, W_col, sigL_abs, sigT_abs, RTL_col = arr.T
    Q2_tab = float(Q2_col[0])
    W_tab  = W_col.astype(float)

    # epsilon and flux at chosen beam energy
    eps_tab = np.array(
        [epsilon_from_Q2_W_E(Q2_tab, w, Ebeam) for w in W_tab],
        dtype=float,
    )
    E_arr  = np.full_like(W_tab, float(Ebeam))
    Q2_arr = np.full_like(W_tab, float(Q2_tab))

    nu, Ep, th = _nu_Ep_theta_from_EQ2W(E_arr, Q2_arr, W_tab)
    Gv = _gamma_hand(E_arr, Ep, Q2_arr, W_tab, eps_tab)
    J  = _jacobian_WQ2(E_arr, Ep, W_tab)

    # Convert absorption σ_L,T (GeV^-2) to measured μb/GeV^3
    sigT_meas  = UNIT_GEV2_TO_UB * Gv * sigT_abs * J
    sigL_meas  = UNIT_GEV2_TO_UB * Gv * sigL_abs * J
    total_meas = sigT_meas + eps_tab * sigL_meas

    idx = np.argsort(W_tab)
    return (
        W_tab[idx],
        total_meas[idx],
        sigT_meas[idx],
        (eps_tab * sigL_meas)[idx],
    )



# -------------------------------
# Harry W1, W2 → inclusive cross section helper
def sigma_tot_from_W1W2(Q2, W, Ebeam, W1_tab_W, W1_tab, W2_tab):
    """
    Compute d^2σ/(dW dQ^2) [μb/GeV^3] from Harry's W1, W2 structure functions
    at fixed Q^2, using the σ_T, σ_L relations from Harry's note.

      W1, W2  →  σ_T, σ_L (GeV^-2, 4π-integrated)
               →  d^2σ/(dW dQ^2) via Hand flux + Jacobian.

    Inputs:
      Q2, W      : arrays or scalars of the kinematics where we want σ
      Ebeam      : beam energy (GeV)
      W1_tab_W   : W grid of Harry's table
      W1_tab, W2_tab : W1, W2 on that grid (1/GeV)

    Output:
      σ(Q2,W) in μb/GeV^3
    """
    # ensure arrays
    Q2_arr = np.atleast_1d(Q2).astype(float)
    W_arr  = np.atleast_1d(W).astype(float)
    E_arr  = np.full_like(Q2_arr, float(Ebeam))

    # 1) interpolate W1, W2 from Harry's table to our W grid
    W1 = np.interp(W_arr, W1_tab_W, W1_tab)
    W2 = np.interp(W_arr, W1_tab_W, W2_tab)

    # 2) kinematics (ν, E', θ) for these (E, Q2, W)
    nu, Ep, th = _nu_Ep_theta_from_EQ2W(E_arr, Q2_arr, W_arr)

    # 3) K = (W^2 - M^2)/(2M)
    M = MASS_N
    K = (W_arr*W_arr - M*M) / (2.0*M)
    K_safe = np.where(np.abs(K) < 1e-12, 1e-12, K)  # avoid 0 in denominator

    # 4) σ_T, σ_L in GeV^-2 using Eqs. (11)-(12) of Harry's note
    #    σ_T = (4π^2 α / K) W1
    #    σ_L = (4π^2 α (Q^2 + ν^2)/(K Q^2)) W2 - σ_T
    pref_T = 4.0 * np.pi**2 * ALPHA_EM / K_safe
    pref_L = 4.0 * np.pi**2 * ALPHA_EM * (Q2_arr + nu*nu) / (K_safe * Q2_arr)

    sigT_abs = pref_T * W1
    sigL_abs = pref_L * W2 - sigT_abs   # from Eq. (12)

    # 5) ε, Hand flux, Jacobian → measured d^2σ/(dW dQ^2)
    eps = np.array(
        [epsilon_from_Q2_W_E(Q2_arr[i], W_arr[i], Ebeam) for i in range(len(Q2_arr))]
    )

    Gv = _gamma_hand(E_arr, Ep, Q2_arr, W_arr, eps)
    J  = _jacobian_WQ2(E_arr, Ep, W_arr)

    # final cross section in μb/GeV^3
    sigma = UNIT_GEV2_TO_UB * Gv * (sigT_abs + eps * sigL_abs) * J

    # keep scalar vs array behaviour
    return sigma[0] if np.isscalar(Q2) and np.isscalar(W) else sigma

# Load Harrys CS-data directly from file:
def load_AOfile_sigma(path, Q2_target, E_target, q2_atol=5e-3, e_atol=5e-2):
    """
    Read Harry's AO cross-section file with columns:
      E  Q2  W  sigma(μb/GeV^3 * 1e-5)
    Returns W (ascending), sigma (μb/GeV^3) for the chosen (Q2,E).
    """
    try:
        arr = np.loadtxt(path, skiprows=1)
    except Exception as e:
        print(f"[warn] could not read {path}: {e}")
        return None, None

    if arr.ndim == 1:  # single line edge case
        arr = arr[None, :]

    if arr.shape[1] < 4:
        print("[warn] AO file does not have 4 numeric columns; got", arr.shape[1])
        return None, None

    E, Q2, W, cs_scaled = arr.T
    mask = np.isclose(Q2, Q2_target, atol=q2_atol) & np.isclose(E, E_target, atol=e_atol)
    if not np.any(mask):
        # relax Q2-only if E is not fixed in the file
        mask = np.isclose(Q2, Q2_target, atol=q2_atol)
        if not np.any(mask):
            print(f"[warn] no rows near Q2={Q2_target}, E={E_target} found in {path}")
            return None, None

    W_sel = W[mask]
    cs_mu = (cs_scaled[mask]) * 1e-5  # convert “×1e−5 μb/GeV^3” → μb/GeV^3

    # sort in W for a nice line
    idx = np.argsort(W_sel)
    return W_sel[idx], cs_mu[idx]


# -------------------------------
# F2 machinery helpers (now with higher-power terms!)
def _f2_both(Q2, W, c, cp):
    """Return F2_1(Q2,W), F2_2(Q2,W) with shapes matching Q2/W arrays via Fortran batch call."""
    Q2arr = np.atleast_1d(Q2).astype(float)
    Warr  = np.atleast_1d(W).astype(float)
    N     = len(Q2arr)
    F2_1_Q, F2_2_Q = F2model.f2_highpow_eval_both_batch(
        N, Q2arr, Warr,
        np.array(c, dtype=float), np.array(cp, dtype=float), 4
    )
    return F2_1_Q, F2_2_Q

def _f2_both_anchor(W, c, cp):
    """Return F2_1(Q0^2,W), F2_2(Q0^2,W) at the anchor Q2 for same W-grid."""
    Warr = np.atleast_1d(W).astype(float); N = len(Warr)
    Q2_anchor = np.full(N, float(ANCHOR_Q2))
    F2_1_Q0, F2_2_Q0 = F2model.f2_highpow_eval_both_batch(
        N, Q2_anchor, Warr,
        np.array(c, dtype=float), np.array(cp, dtype=float), 4
    )
    F2_1_Q0 = np.where(np.abs(F2_1_Q0) < TINY_F2, TINY_F2, F2_1_Q0)
    F2_2_Q0 = np.where(np.abs(F2_2_Q0) < TINY_F2, TINY_F2, F2_2_Q0)
    return F2_1_Q0, F2_2_Q0

# -------------------------------
# Model evaluators
def sigma_TL_components(Q2, W, alpha, beta, c1,c2,c3,c4, cp1,cp2,cp3,cp4, kLT):
    """
    Returns σ_T(Q2,W), σ_L(Q2,W), and σ_T+σ_L in *absorption* units (GeV^-2), 4π-integrated.
    Conversion to measured d^2σ/(dWdQ^2) happens later via flux/Jacobian.
    """
    Q2arr = np.atleast_1d(Q2).astype(float)
    Warr  = np.atleast_1d(W).astype(float)
    c  = [c1,c2,c3,c4]
    cp = [cp1,cp2,cp3,cp4]

    F2_1_Q, F2_2_Q   = _f2_both(Q2arr, Warr, c, cp)
    F2_1_Q0, F2_2_Q0 = _f2_both_anchor(Warr, c, cp)

    F2_1_norm = np.exp(alpha*(Q2arr - ANCHOR_Q2)) * (F2_1_Q / F2_1_Q0)
    F2_2_norm = np.exp(beta *(Q2arr - ANCHOR_Q2)) * (F2_2_Q / F2_2_Q0)

    sigT = kLT * F2_1_norm * np.interp(Warr, W_tab, sigT0)
    sigL = kLT * F2_2_norm * np.interp(Warr, W_tab, sigL0)
    return sigT, sigL, (sigT + sigL)

def sigma_TL_ext_components(Q2, W, alpha, beta, c1,c2,c3,c4, cp1,cp2,cp3,cp4, kLT):
    """
    Returns σ_T(Q2,W), σ_L(Q2,W), and σ_T+σ_L in *absorption* units (GeV^-2), 4π-integrated.
    Conversion to measured d^2σ/(dWdQ^2) happens later via flux/Jacobian.
    """
    Q2arr = np.atleast_1d(Q2).astype(float)
    Warr  = np.atleast_1d(W).astype(float)
    c  = [c1,c2,c3,c4]
    cp = [cp1,cp2,cp3,cp4]

    F2_1_Q, F2_2_Q   = _f2_both(Q2arr, Warr, c, cp)
    F2_1_Q0, F2_2_Q0 = _f2_both_anchor(Warr, c, cp)

    F2_1_norm = np.exp(alpha*(Q2arr - ANCHOR_Q2)) * (F2_1_Q / F2_1_Q0)
    F2_2_norm = np.exp(beta *(Q2arr - ANCHOR_Q2)) * (F2_2_Q / F2_2_Q0)

    sigT_ext = kLT * F2_1_norm * np.interp(Warr, W_LT_ext, sigT0_ext)
    sigL_ext = kLT * F2_2_norm * np.interp(Warr, W_LT_ext, sigL0_ext)
    return sigT_ext, sigL_ext, (sigT_ext + sigL_ext)



def sigma_tot_with_eps(Q2, W, eps, alpha, beta, c1,c2,c3,c4, cp1,cp2,cp3,cp4, kLT, E=None):
    """
    Convert absorption σ_T, σ_L (GeV^-2) to measured d^2σ/(dW dQ^2) [μb/GeV^3]
    using Hand flux, Jacobian, and unit conversion. If E is None, uses DEFAULT_E_BEAM.

    NOTE: model now uses the W-extended AO tables (sigma_TL_ext_components),
    so the fit is defined up to W_MAX_EXT = 2.5 GeV.
    """
    # --- CHANGED: use sigma_TL_ext_components here ---
    sigT_abs, sigL_abs, _ = sigma_TL_ext_components(
        Q2, W, alpha, beta, c1,c2,c3,c4, cp1,cp2,cp3,cp4, kLT
    )

    # per-point kinematics
    if E is None:
        E_arr = np.full_like(np.atleast_1d(Q2), float(DEFAULT_E_BEAM))
    else:
        E_arr = np.asarray(E, float)

    Q2_arr = np.atleast_1d(Q2).astype(float)
    W_arr  = np.atleast_1d(W ).astype(float)
    eps_arr= np.atleast_1d(eps).astype(float)

    nu, Ep, th = _nu_Ep_theta_from_EQ2W(E_arr, Q2_arr, W_arr)
    Gv = _gamma_hand(E_arr, Ep, Q2_arr, W_arr, eps_arr)
    J  = _jacobian_WQ2(E_arr, Ep, W_arr)

    # final measured cross section
    return UNIT_GEV2_TO_UB * Gv * (sigT_abs + eps_arr * sigL_abs) * J




# -------------------------------
# Chi2 (now with penalty-term ...)

def chi2_terms(theta, Q2, W, eps, CS, ERR):
    """
    Return (chi2_data, chi2_pen_astrid, chi2_pen_pos).

    - chi2_data: describes measured cross-section data only (W-extended arrays)
    - chi2_pen_astrid: R_LT constraint to Astrid model (ONLY for Q2 <= Q2_ASTRID_MAX and W <= W_MAX=2.0)
    - chi2_pen_pos: brute-force positivity penalty enforcing R_LT >= 0
        (evaluated on all data kinematics in the fit-range + one explicit point at W=W_MIN for each Q2-bin)
    """
    alpha,beta,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT = theta

    # --- 1) data part (uses passed-in arrays; typically W-extended) ---
    model = sigma_tot_with_eps(
        Q2, W, eps,
        alpha,beta,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT,
        E=None
    )
    r = (CS - model)/ERR
    chi2_data = float(np.sum(r*r))

    # --- 2) Astrid R_LT penalty: ONLY for Q2 <= Q2_ASTRID_MAX and W <= W_MAX (=2.0) ---
    m_ast = (Q2_exp <= (Q2_ASTRID_MAX + 1e-9))
    Q2_ast = Q2_exp[m_ast]
    W_ast  = W_exp[m_ast]

    if len(Q2_ast) > 0:
        sigT_abs, sigL_abs, _ = sigma_TL_components(
            Q2_ast, W_ast,
            alpha,beta,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT
        )
        RTL_model = np.divide(
            sigL_abs, sigT_abs,
            out=np.full_like(sigT_abs, np.nan),
            where=(sigT_abs != 0)
        )

        RTL_ast = astrid_RLT(Q2_ast, W_ast)
        m = np.isfinite(RTL_model) & np.isfinite(RTL_ast)
        if np.any(m):
            sigma_R = np.maximum(0.3 * RTL_ast[m], RLT_ABS_ERR_MIN)
            delta = (RTL_model[m] - RTL_ast[m]) / sigma_R
            chi2_pen_astrid = float(np.sum(delta*delta))
        else:
            chi2_pen_astrid = 0.0
    else:
        chi2_pen_astrid = 0.0

    # --- 3) Brute-force positivity penalty on R_LT = sigma_L/sigma_T ---
    # Evaluate on all W-extended data points + one explicit W=W_MIN point per unique Q2 bin.
    Q2_base = np.asarray(Q2_exp_ext, float)
    W_base  = np.asarray(W_exp_ext,  float)

    q2_unique = np.unique(Q2_base)
    Q2_extra  = q2_unique
    W_extra   = np.full_like(q2_unique, float(W_MIN))

    Q2_pos = np.concatenate([Q2_base, Q2_extra])
    W_pos  = np.concatenate([W_base,  W_extra])

    sigT_abs_p, sigL_abs_p, _ = sigma_TL_ext_components(
        Q2_pos, W_pos,
        alpha,beta,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT
    )
    RTL_pos = np.divide(
        sigL_abs_p, sigT_abs_p,
        out=np.full_like(sigT_abs_p, np.nan),
        where=(sigT_abs_p != 0)
    )

    mneg = np.isfinite(RTL_pos) & (RTL_pos < 0.0)
    if np.any(mneg):
        delta = RTL_pos[mneg] / max(1e-12, float(RLT_POS_ERR))
        chi2_pen_pos = float(RLT_POS_PEN_WEIGHT * np.sum(delta*delta))
    else:
        chi2_pen_pos = 0.0

    return chi2_data, chi2_pen_astrid, chi2_pen_pos


def chi2(theta, Q2, W, eps, CS, ERR):
    """Total chi2 = chi2_data + all penalty terms."""
    c2d, c2a, c2p = chi2_terms(theta, Q2, W, eps, CS, ERR)
    return c2d + c2a + c2p
# Convenience
# Convenience
def _chi2_only(theta):
    # CHANGED: use W-extended dataset (up to W_MAX_EXT = 2.5 GeV)
    return chi2(theta, Q2_exp_ext, W_exp_ext, EPS_use_ext, CS_exp_ext, ERR_ext)


# -------------------------------
# Search utilities (unchanged)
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
    os.makedirs("results_LT_Corr_Constrained_Astrid_HighW/global/glob_search", exist_ok=True)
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
        def fcn_local(alpha,beta,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT):
            return _chi2_only([alpha,beta,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT])
        m = Minuit(fcn_local, **kw)
        m.values["kLT"] = 1.0
        m.fixed["kLT"]  = True
        for name in PAR_ORDER:
            m.limits[name] = PAR_BOUNDS[name]
        m.errordef = Minuit.LEAST_SQUARES
        m.strategy = 2
        for name in PAR_ORDER:
            lo, hi = m.limits[name]
            m.errors[name] = 0.02 * (hi - lo if np.isfinite(hi) and np.isfinite(lo) else 1.0)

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
    best_minuit = None; best_chi2_over_ndf = float("inf"); best_chi2_data_over_ndf = float("inf")
    for d in distinct:
        start = {PAR_ORDER[j]: float(d["params"][j]) for j in range(len(PAR_ORDER))}
        def fcn_local(alpha,beta,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT):
            return _chi2_only([alpha,beta,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT])
        m = Minuit(fcn_local, **start)
        m.values["kLT"] = 1.0
        m.fixed["kLT"]  = True
        for name in PAR_ORDER:
            m.limits[name] = PAR_BOUNDS[name]
        m.errordef = Minuit.LEAST_SQUARES
        m.strategy = 2
        for name in PAR_ORDER:
            lo, hi = m.limits[name]
            m.errors[name] = 0.02 * (hi - lo if np.isfinite(hi) and np.isfinite(lo) else 1.0)
        m.migrad(ncall=20000)
        try:
            m.hesse()
        except Exception:
            pass
        ndata = len(Q2_exp_ext); dof = max(1, ndata - len(PAR_ORDER))
        chi2_over_ndf = float(m.fval / dof)
        # NEW: chi2/ndf for data only (penalties subtracted)
        theta_fin = np.array([m.values[n] for n in PAR_ORDER], float)
        chi2_data_only, chi2_pen_astrid, chi2_pen_pos = chi2_terms(
            theta_fin, Q2_exp_ext, W_exp_ext, EPS_use_ext, CS_exp_ext, ERR_ext
        )
        chi2_data_over_ndf = float(chi2_data_only / dof)

        # print result
        print("\n--- MIGRAD candidate (LT model) ---")
        for name in m.parameters:
            val = float(m.values[name])
            err = float(m.errors[name]) if name in m.errors else float("nan")
            print(f"{name} = {val:.6g} ± {err:.6g}")
        print(f"chi2_total: {m.fval:.6g}  ndf: {dof}  chi2_total/ndf: {chi2_over_ndf:.6g}")
        print(f"chi2_data:  {chi2_data_only:.6g}  chi2_data/ndf:  {chi2_data_over_ndf:.6g}  (pen_astrid={chi2_pen_astrid:.6g}, pen_pos={chi2_pen_pos:.6g})")
        meta_migrad.append({
            "start_params": {n: float(start[n]) for n in PAR_ORDER},
            "chi2_start": float(d["chi2"]),
            "final_params": {n: float(m.values[n]) for n in PAR_ORDER},
            "errors": {n: float(m.errors[n]) if n in m.errors else None for n in PAR_ORDER},
            "chi2": float(m.fval),
            "ndf": int(dof),
            "chi2_over_ndf": chi2_over_ndf,
            "chi2_data": float(chi2_data_only),
            "chi2_data_over_ndf": float(chi2_data_over_ndf),
            "chi2_pen_astrid": float(chi2_pen_astrid),
            "chi2_pen_pos": float(chi2_pen_pos),
        })
        if chi2_over_ndf < best_chi2_over_ndf:
            best_chi2_over_ndf = chi2_over_ndf
            best_chi2_data_over_ndf = chi2_data_over_ndf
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
    with open("results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/search_meta.json", "w") as f:
        json.dump(summary, f, indent=2)

    return best_minuit, best_chi2_over_ndf, best_chi2_data_over_ndf

# -------------------------------
# Plotting (apply conversion to components and totals)
def ensure_dirs():
    for d in [
        "results_LT_Corr_Constrained_Astrid_HighW/coverage",
        "results_LT_Corr_Constrained_Astrid_HighW/global/glob_search",
        "results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/q2_slices",
        "results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/w_slices",
        "results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/model_tables",
        "results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/RTL/q2_slices",
        "results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/RTL/w_slices",
    ]:
        os.makedirs(d, exist_ok=True)

def _converted_components(Q2arr, Warr, eps_arr, params, Ebeam):
    a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT = params
    sigT_abs, sigL_abs, _ = sigma_TL_components(Q2arr, Warr, a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT)
    # per-point kinematics at chosen Ebeam
    E_arr = np.full_like(Q2arr, float(Ebeam))
    nu, Ep, th = _nu_Ep_theta_from_EQ2W(E_arr, Q2arr, Warr)
    Gv = _gamma_hand(E_arr, Ep, Q2arr, Warr, eps_arr)
    J  = _jacobian_WQ2(E_arr, Ep, Warr)
    # convert components to measured units for plotting
    sigT_meas = UNIT_GEV2_TO_UB * Gv * sigT_abs * J
    sigL_meas = UNIT_GEV2_TO_UB * Gv * sigL_abs * J
    return sigT_meas, sigL_meas

def _converted_components_extended(Q2arr, Warr, eps_arr, params, Ebeam):
    a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT = params
    sigT_abs, sigL_abs, _ = sigma_TL_ext_components(Q2arr, Warr, a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT)
    # per-point kinematics at chosen Ebeam
    E_arr = np.full_like(Q2arr, float(Ebeam))
    nu, Ep, th = _nu_Ep_theta_from_EQ2W(E_arr, Q2arr, Warr)
    Gv = _gamma_hand(E_arr, Ep, Q2arr, Warr, eps_arr)
    J  = _jacobian_WQ2(E_arr, Ep, Warr)
    # convert components to measured units for plotting
    sigT_meas = UNIT_GEV2_TO_UB * Gv * sigT_abs * J
    sigL_meas = UNIT_GEV2_TO_UB * Gv * sigL_abs * J
    return sigT_meas, sigL_meas


def _converted_components_1pi2pi(Q2arr, Warr, eps_arr, params, Ebeam):
    """
    Return measured 1π and 2π contributions
      \tilde{σ}^{AO,1π}(Q²,W,E) and \tilde{σ}^{AO,2π}(Q²,W,E)
    in μb/GeV³ for given kinematics and fit parameters.
    """
    a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT = params

    Q2arr   = np.atleast_1d(Q2arr).astype(float)
    Warr    = np.atleast_1d(Warr).astype(float)
    eps_arr = np.atleast_1d(eps_arr).astype(float)

    c  = [c1,c2,c3,c4]
    cp = [cp1,cp2,cp3,cp4]

    # same F2 anchor-normalization as in sigma_TL_components
    F2_1_Q, F2_2_Q   = _f2_both(Q2arr, Warr, c, cp)
    F2_1_Q0, F2_2_Q0 = _f2_both_anchor(Warr, c, cp)

    F2_1_norm = np.exp(a*(Q2arr - ANCHOR_Q2)) * (F2_1_Q / F2_1_Q0)
    F2_2_norm = np.exp(b*(Q2arr - ANCHOR_Q2)) * (F2_2_Q / F2_2_Q0)

    # 1π and 2π absorption components (GeV^-2), using AO anchor split
    sigT1_abs = kLT * F2_1_norm * np.interp(Warr, W_tab, sigT0_1pi)
    sigL1_abs = kLT * F2_2_norm * np.interp(Warr, W_tab, sigL0_1pi)
    sigT2_abs = kLT * F2_1_norm * np.interp(Warr, W_tab, sigT0_2pi)
    sigL2_abs = kLT * F2_2_norm * np.interp(Warr, W_tab, sigL0_2pi)

    # convert to measured d^2σ/(dW dQ^2) [μb/GeV^3]
    E_arr = np.full_like(Q2arr, float(Ebeam))
    nu, Ep, th = _nu_Ep_theta_from_EQ2W(E_arr, Q2arr, Warr)
    Gv = _gamma_hand(E_arr, Ep, Q2arr, Warr, eps_arr)
    J  = _jacobian_WQ2(E_arr, Ep, Warr)

    sigma1_meas = UNIT_GEV2_TO_UB * Gv * (sigT1_abs + eps_arr*sigL1_abs) * J
    sigma2_meas = UNIT_GEV2_TO_UB * Gv * (sigT2_abs + eps_arr*sigL2_abs) * J

    return sigma1_meas, sigma2_meas




def _chi2_legend_label(chi2ndf_full, chi2ndf_data=None):
    if chi2ndf_data is None:
        return f"total (χ²/ndf={chi2ndf_full:.3g})"
    return f"total (χ²/ndf={chi2ndf_full:.3g}; data-only={chi2ndf_data:.3g})"

def plot_slice_W(Q2val, W_slice, EPS_slice, CS_slice, ERR_slice, params, outpng, chi2ndf_full, fit_type, Eref=DEFAULT_E_BEAM, chi2ndf_data=None):
    idx = np.argsort(W_slice)
    Wp   = W_slice[idx]
    Ep   = EPS_slice[idx]
    CSp  = CS_slice[idx]
    ERRp = ERR_slice[idx]

    Wfine = _lin(max(Wp.min(), W_MIN), min(Wp.max(), W_MAX), RES_N)
    Q2rep = np.full_like(Wfine, float(Q2val))

    # components converted to measured units
    eps_ref = np.array([epsilon_from_Q2_W_E(Q2val, wf, Eref) for wf in Wfine], float)
    sigT_m, sigL_m = _converted_components(Q2rep, Wfine, eps_ref, params, Eref)
    model_fine = sigT_m + eps_ref * sigL_m

    plt.figure(figsize=(6,4))
    plt.errorbar(Wp, CSp, yerr=ERRp, fmt="o", ms=3, lw=1, label="data")
    plt.plot(Wfine, model_fine, "-", lw=2, label=_chi2_legend_label(chi2ndf_full, chi2ndf_data))
    plt.plot(Wfine, sigT_m, "--", lw=1.6, label=r"$\sigma_T$")
    #plt.plot(Wfine, eps_ref*sigL_m, "-.", lw=1.6, label=r"$\varepsilon\,\sigma_L$  (E=%.1f GeV)" % Eref)
    # NEW: plain sigma_L without epsilon (blue dashed)
    plt.plot(Wfine, sigL_m, "--", lw=1.6, color="C0", label=r"$\sigma_L$")
    plt.xlabel("W [GeV]") 
    plt.ylabel(
        r"$\dfrac{d^2 \sigma}{d W\,d Q^{2}}\;"
        r"\left[\mu b/\mathrm{GeV}^{3}\right]$"
        )
    plt.title(f"{fit_type}: W-slice @ Q2={Q2val:.3f} GeV$^2$")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    _ensure_dir(outpng); plt.savefig(outpng, dpi=150); plt.close()

    # R_LT (ratio of absorption pieces)
    a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT = params
    sigT_abs, sigL_abs, _ = sigma_TL_components(
        Q2rep, Wfine, a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT
    )
    RTL = np.divide(
        sigL_abs, sigT_abs,
        out=np.full_like(sigT_abs, np.nan),
        where=(sigT_abs != 0)
    )

    # AO anchor R_LT(W) pseudo-data with 30% errors, on the same W-binning as the measured data
    idx = np.argsort(W_slice)
    Wp = W_slice[idx]
    RTL_AO_data = np.interp(Wp, W_tab, RTL_AO_tab)
    RTL_AO_err  = 0.3 * RTL_AO_data

    plt.figure(figsize=(6,4))
    plt.plot(Wfine, RTL, "-", lw=1.8, label="fit R_LT")

    # magenta triangles with error bars = AO pseudo-data
    plt.errorbar(
        Wp, RTL_AO_data, yerr=RTL_AO_err,
        fmt="v", ms=4,
        mfc="magenta", mec="magenta",
        ecolor="magenta", elinewidth=1, capsize=2,
        label="AO anchor R_LT ±30%"
    )

    plt.xlabel("W [GeV]")
    plt.ylabel(r"$R_{LT}=\sigma_L/\sigma_T$")
    plt.title(f"{fit_type}: R_LT @ Q2={Q2val:.3f} GeV$^2$")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    outpng_R = outpng.replace("/q2_slices/", "/RTL/q2_slices/").replace("Wdist_", "Wdist_RLT_")
    _ensure_dir(outpng_R)
    plt.savefig(outpng_R, dpi=150)
    plt.close()


def plot_slice_W_extended(Q2val, W_slice, EPS_slice, CS_slice, ERR_slice, params, outpng, chi2ndf_full, fit_type, Eref=DEFAULT_E_BEAM, chi2ndf_data=None):
    idx = np.argsort(W_slice)
    Wp   = W_slice[idx]
    Ep   = EPS_slice[idx]
    CSp  = CS_slice[idx]
    ERRp = ERR_slice[idx]

    # --- CHANGED: extend model grid up to W = 2.5 GeV (independent of fit W_MAX) ---
    W_low  = max(Wp.min(), W_MIN)
    W_high = 2.5
    Wfine  = _lin(W_low, W_high, RES_N)
    # ------------------------------------------------------------------------------

    Q2rep = np.full_like(Wfine, float(Q2val))

    # components converted to measured units
    eps_ref = np.array([epsilon_from_Q2_W_E(Q2val, wf, Eref) for wf in Wfine], float)

    # --- CHANGED: use extended converted components -------------------------------
    sigT_m, sigL_m = _converted_components_extended(Q2rep, Wfine, eps_ref, params, Eref)
    # ------------------------------------------------------------------------------

    model_fine = sigT_m + eps_ref * sigL_m

    plt.figure(figsize=(6,4))
    plt.errorbar(Wp, CSp, yerr=ERRp, fmt="o", ms=3, lw=1, label="data")
    plt.plot(Wfine, model_fine, "-", lw=2, label=_chi2_legend_label(chi2ndf_full, chi2ndf_data))
    plt.plot(Wfine, sigT_m, "--", lw=1.6, label=r"$\sigma_T$")
    #plt.plot(Wfine, eps_ref*sigL_m, "-.", lw=1.6, label=r"$\varepsilon\,\sigma_L$  (E=%.1f GeV)" % Eref)
    # NEW: plain sigma_L without epsilon (blue dashed)
    plt.plot(Wfine, sigL_m, "--", lw=1.6, color="C0", label=r"$\sigma_L$")
    plt.xlabel("W [GeV]") 
    plt.ylabel(
        r"$\dfrac{d^2 \sigma}{d W\,d Q^{2}}\;"
        r"\left[\mu b/\mathrm{GeV}^{3}\right]$"
        )
    plt.title(f"{fit_type}: W-slice @ Q2={Q2val:.3f} GeV$^2$")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    _ensure_dir(outpng); plt.savefig(outpng, dpi=150); plt.close()

    # R_LT (ratio of absorption pieces)
    a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT = params

    # --- CHANGED: use sigma_TL_components_extended here --------------------------
    sigT_abs, sigL_abs, _ = sigma_TL_ext_components(
        Q2rep, Wfine, a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT
    )
    # ---------------------------------------------------------------------------

    RTL = np.divide(
        sigL_abs, sigT_abs,
        out=np.full_like(sigT_abs, np.nan),
        where=(sigT_abs != 0)
    )

    # AO anchor R_LT(W) pseudo-data with 30% errors, on the same W-binning as the measured data
    idx = np.argsort(W_slice)
    Wp = W_slice[idx]

    if Q2val <= Q2_ASTRID_MAX:
        mask = (Wp <= 2.0)  # Astrid tables stop at 2.0 GeV (as you said)
        RTL_ast = astrid_RLT(np.full_like(Wp[mask], Q2val), Wp[mask])
        RTL_err = astrid_RLT_err(RTL_ast)

    plt.figure(figsize=(6,4))
    plt.plot(Wfine, RTL, "-", lw=1.8, label="fit R_LT")

    # magenta triangles with error bars = Astrid pseudo-data
    if Q2val <= Q2_ASTRID_MAX:
        good = np.isfinite(RTL_ast)
        plt.errorbar(
            Wp[mask][good], RTL_ast[good], yerr=RTL_err[good],
            fmt="v", ms=4,
            mfc="magenta", mec="magenta",
            ecolor="magenta", elinewidth=1, capsize=2,
            label=f"Astrid R_LT ±(max(30%, {RLT_ABS_ERR_MIN:.3g}))"
        )

    plt.xlabel("W [GeV]")
    plt.ylabel(r"$R_{LT}=\sigma_L/\sigma_T$")
    plt.title(f"{fit_type}: R_LT @ Q2={Q2val:.3f} GeV$^2$")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    outpng_R = outpng.replace("/q2_slices/", "/RTL/q2_slices/").replace("Wdist_", "Wdist_RLT_")
    _ensure_dir(outpng_R)
    plt.savefig(outpng_R, dpi=150)
    plt.close()


def plot_prediction_W_extended(Q2val, params, outpng, chi2ndf_full,
                               fit_type="Global LT fit (ext pred)",
                               Eref=DEFAULT_E_BEAM, chi2ndf_data=None):
    """
    Pure-model W-slice for high-Q2 predictions:
      - uses W-extended AO tables up to W_MAX_EXT = 2.5 GeV
      - no data points, just model components + R_LT vs AO prior.
    """
    # W grid over full extended region
    Wfine = _lin(W_MIN, W_MAX_EXT, RES_N)
    Q2rep = np.full_like(Wfine, float(Q2val))

    # epsilon at reference beam energy
    eps_ref = np.array(
        [epsilon_from_Q2_W_E(Q2val, wf, Eref) for wf in Wfine],
        float
    )

    # model components in measured units (μb/GeV^3)
    sigT_m, sigL_m = _converted_components_extended(Q2rep, Wfine,
                                                    eps_ref, params, Eref)
    model_fine = sigT_m + eps_ref * sigL_m

    # --- main σ plot ---------------------------------------------------------
    plt.figure(figsize=(6, 4))
    plt.plot(Wfine, model_fine, "-", lw=2,
             label=_chi2_legend_label(chi2ndf_full, chi2ndf_data))
    plt.plot(Wfine, sigT_m, "--", lw=1.6, label=r"$\sigma_T$")
    #plt.plot(Wfine, eps_ref * sigL_m, "-.", lw=1.6,
    #         label=rf"$\varepsilon\,\sigma_L$  (E={Eref:.1f} GeV)")
    # plain σ_L without epsilon
    plt.plot(Wfine, sigL_m, ":", lw=1.6, label=r"$\sigma_L$")

    plt.xlabel("W [GeV]")
    plt.ylabel(
        r"$\dfrac{d^2 \sigma}{d W\,d Q^{2}}\;"
        r"\left[\mu b/\mathrm{GeV}^{3}\right]$"
        )
    plt.title(f"{fit_type}: W-slice @ Q2={Q2val:.3f} GeV$^2$")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    _ensure_dir(outpng)
    plt.savefig(outpng, dpi=150)
    plt.close()

    # --- R_LT prediction vs AO prior ----------------------------------------
    a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT = params
    sigT_abs, sigL_abs, _ = sigma_TL_ext_components(
        Q2rep, Wfine,
        a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT
    )
    RTL = np.divide(
        sigL_abs, sigT_abs,
        out=np.full_like(sigT_abs, np.nan),
        where=(sigT_abs != 0)
    )

    mask = (Wfine <= 2.0)
    RTL_ast = astrid_RLT(np.full_like(Wfine[mask], Q2val), Wfine[mask])
    RTL_err = astrid_RLT_err(RTL_ast)

    plt.figure(figsize=(6, 4))
    plt.plot(Wfine, RTL, "-", lw=1.8, label="fit R_LT")

    plt.fill_between(
        Wfine[mask],
        RTL_ast - RTL_err,
        RTL_ast + RTL_err,
        color="magenta", alpha=0.15,
        label=f"Astrid R_LT ±(max(30%, {RLT_ABS_ERR_MIN:.3g}))"
    )
    good = np.isfinite(RTL_ast)
    plt.plot(Wfine[mask][good], RTL_ast[good], "v", ms=3,
            mfc="magenta", mec="magenta")

    plt.xlabel("W [GeV]")
    plt.ylabel(r"$R_{LT}=\sigma_L/\sigma_T$")
    plt.title(f"{fit_type}: R_LT @ Q2={Q2val:.3f} GeV$^2$")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    outpng_R = (
        outpng
        .replace("/q2_slices_ext_pred/", "/RTL/q2_slices_ext_pred/")
        .replace("Wdist_", "Wdist_RLT_")
    )
    _ensure_dir(outpng_R)
    plt.savefig(outpng_R, dpi=150)
    plt.close()

def plot_prediction_W_extended_with_CJ15(
    Q2val,
    params,
    outpng,
    chi2ndf_full,
    cj15_kind: str,
    cj15_label: str,
    fit_type="Global LT fit (ext pred)",
    Eref=DEFAULT_E_BEAM,
    chi2ndf_data=None,
):
    """
    W-slice prediction including:
      - main fitted model components (total, σ_T, εσ_L, σ_L),
      - CJ15 curves (total, σ_T, εσ_L) in cyan.

    cj15_kind: 'NLO_only' or 'NLO_TMC_HT'
    cj15_label: legend label, e.g. 'CJ15 NLO-only' or 'CJ15 NLO+TMC+HT'
    """
    # Model on extended W-grid
    Wfine = _lin(W_MIN, W_MAX_EXT, RES_N)
    Q2rep = np.full_like(Wfine, float(Q2val))

    eps_ref = np.array(
        [epsilon_from_Q2_W_E(Q2val, wf, Eref) for wf in Wfine],
        float,
    )

    sigT_m, sigL_m = _converted_components_extended(
        Q2rep, Wfine, eps_ref, params, Eref
    )
    model_fine = sigT_m + eps_ref * sigL_m

    plt.figure(figsize=(6, 4))

    # --- main model curves -----------------------------------------
    plt.plot(
        Wfine,
        model_fine,
        "-",
        lw=2,
        label=_chi2_legend_label(chi2ndf_full, chi2ndf_data),
    )
    plt.plot(Wfine, sigT_m, "--", lw=1.6, label=r"$\sigma_T$")
    #plt.plot(
    #    Wfine,
    #    eps_ref * sigL_m,
    #    "-.",
    #    lw=1.6,
    #    label=rf"$\varepsilon\,\sigma_L$  (E={Eref:.1f} GeV)",
    #)
    plt.plot(Wfine, sigL_m, ":", lw=1.6, label=r"$\sigma_L$")

    # --- CJ15 overlay in cyan --------------------------------------
    cj = _load_cj15_sigmaLT(Q2val, cj15_kind, Eref)
    if cj is not None:
        Wc, tot_cj, sigT_cj, epssigL_cj = cj
        plt.plot(
            Wc,
            tot_cj,
            "-",
            lw=1.6,
            color="c",
            label=f"{cj15_label} total",
        )
        plt.plot(
            Wc,
            sigT_cj,
            "--",
            lw=1.6,
            color="c",
            label=f"{cj15_label} $\\sigma_T$",
        )
        plt.plot(
            Wc,
            epssigL_cj,
            "-.",
            lw=1.6,
            color="c",
            label=f"{cj15_label} $\\varepsilon\\sigma_L$",
        )
    else:
        print(f"[warn] No CJ15 curves for Q2={Q2val:.3f} ({cj15_kind})")

    plt.xlabel("W [GeV]")
    plt.ylabel(
        r"$\dfrac{d^2 \sigma}{d W\,d Q^{2}}\;"
        r"\left[\mu b/\mathrm{GeV}^{3}\right]$"
        )
    plt.title(f"{fit_type}: W-slice @ Q2={Q2val:.3f} GeV$^2$")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    _ensure_dir(outpng)
    plt.savefig(outpng, dpi=150)
    plt.close()


def plot_slice_W_1pi2pi(Q2val, W_slice, EPS_slice, CS_slice, ERR_slice,
                         params, outpng, chi2ndf_full, fit_type, Eref=DEFAULT_E_BEAM, chi2ndf_data=None):
    """
    New W-slice plots:
      data, full model, 1π, 2π.
    Existing plot_slice_W remains unchanged.
    """
    idx = np.argsort(W_slice)
    Wp   = W_slice[idx]
    Ep   = EPS_slice[idx]
    CSp  = CS_slice[idx]
    ERRp = ERR_slice[idx]

    # fine W grid in the covered region
    Wfine = _lin(max(Wp.min(), W_MIN), min(Wp.max(), W_MAX), RES_N)
    Q2rep = np.full_like(Wfine, float(Q2val))

    # epsilon at reference beam energy
    eps_ref = np.array([epsilon_from_Q2_W_E(Q2val, wf, Eref) for wf in Wfine], float)

    # full model (same as in plot_slice_W)
    sigT_m, sigL_m = _converted_components(Q2rep, Wfine, eps_ref, params, Eref)
    model_fine = sigT_m + eps_ref * sigL_m

    # 1π and 2π total contributions (measured)
    sig1pi_m, sig2pi_m = _converted_components_1pi2pi(Q2rep, Wfine, eps_ref, params, Eref)

    plt.figure(figsize=(6,4))
    # data
    plt.errorbar(Wp, CSp, yerr=ERRp, fmt="o", ms=3, lw=1, label="data")
    # full model
    plt.plot(Wfine, model_fine, "-", lw=2,
             label=_chi2_legend_label(chi2ndf_full, chi2ndf_data))
    # 1π and 2π components
    plt.plot(Wfine, sig1pi_m, "--", lw=1.8, color="green",
             label=r"$\tilde{\sigma}^{1\pi}$")
    plt.plot(Wfine, sig2pi_m, "-.", lw=1.8, color="red",
             label=r"$\tilde{\sigma}^{2\pi}$")

    plt.xlabel("W [GeV]")
    plt.ylabel(
        r"$\dfrac{d^2 \sigma}{d W\,d Q^{2}}\;"
        r"\left[\mu b/\mathrm{GeV}^{3}\right]$"
        )
    plt.title(f"{fit_type}: 1π/2π W-slice @ Q2={Q2val:.3f} GeV$^2$")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    _ensure_dir(outpng)
    plt.savefig(outpng, dpi=150)
    plt.close()


def plot_slice_Q2(Wval, Q2_slice, EPS_slice, CS_slice, ERR_slice, params, outpng, chi2ndf_full, fit_type, Eref=DEFAULT_E_BEAM, chi2ndf_data=None):
    idx = np.argsort(Q2_slice)
    Q2p  = Q2_slice[idx]
    Ep   = EPS_slice[idx]
    CSp  = CS_slice[idx]
    ERRp = ERR_slice[idx]

    Q2fine = _lin(max(Q2p.min(), Q2_MIN), min(Q2p.max(), Q2_MAX), RES_N)
    Wrep   = np.full_like(Q2fine, float(Wval))

    eps_ref = np.array([epsilon_from_Q2_W_E(qf, Wval, Eref) for qf in Q2fine], float)
    sigT_m, sigL_m = _converted_components(Q2fine, Wrep, eps_ref, params, Eref)
    model_fine = sigT_m + eps_ref * sigL_m

    plt.figure(figsize=(6,4))
    plt.errorbar(Q2p, CSp, yerr=ERRp, fmt="o", ms=3, lw=1, label="data")
    plt.plot(Q2fine, model_fine, "-", lw=2, label=_chi2_legend_label(chi2ndf_full, chi2ndf_data))
    plt.plot(Q2fine, sigT_m, "--", lw=1.6, label=r"$\sigma_T$")
    #plt.plot(Q2fine, eps_ref*sigL_m, "-.", lw=1.6, label=r"$\varepsilon\,\sigma_L$  (E=%.1f GeV)" % Eref)
    # NEW: plain sigma_L without epsilon (blue dashed)
    plt.plot(Q2fine, sigL_m, "--", lw=1.6, color="C0", label=r"$\sigma_L$")
    plt.xlabel(r"$Q^2$ [GeV$^2$]") 
    plt.ylabel(
        r"$\dfrac{d^2 \sigma}{d W\,d Q^{2}}\;"
        r"\left[\mu b/\mathrm{GeV}^{3}\right]$"
        )
    plt.title(f"{fit_type}: Q2-slice @ W={Wval:.3f} GeV")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    _ensure_dir(outpng); plt.savefig(outpng, dpi=150); plt.close()

    # R_LT from absorption pieces
    a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT = params
    sigT_abs, sigL_abs, _ = sigma_TL_components(Q2fine, Wrep, a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT)
    RTL = np.divide(sigL_abs, sigT_abs, out=np.full_like(sigT_abs, np.nan), where=(sigT_abs!=0))
    plt.figure(figsize=(6,4))
    plt.plot(Q2fine, RTL, "-", lw=1.8)
    plt.xlabel(r"$Q^2$ [GeV$^2$]"); plt.ylabel(r"$R_{LT}=\sigma_L/\sigma_T$")
    plt.title(f"{fit_type}: R_LT @ W={Wval:.3f} GeV")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    outpng_R = outpng.replace("/w_slices/", "/RTL/w_slices/").replace("Q2dist_", "Q2dist_RLT_")
    _ensure_dir(outpng_R); plt.savefig(outpng_R, dpi=150); plt.close()


def plot_highQ2_W1W2_compare(params, chi2ndf_full, Eref=DEFAULT_E_BEAM, chi2ndf_data=None):
    """
    For the highest Q^2 bin in the data, make a W-slice plot comparing:
      - data,
      - LT-fit model (ANL-Osaka based),
      - Harry's W1,W2-based prediction.

    Output is written to: Harry_Plot/Wdist_Q2_<Q2>_W1W2_compare.png
    """
    # 1) highest Q2 in the data
    Q2_unique = np.unique(Q2_exp)
    Q2_high = float(Q2_unique.max())

    sel = (Q2_exp == Q2_high)
    if not np.any(sel):
        print("[warn] no data for highest Q^2 bin, skipping W1W2 comparison plot")
        return

    W_slice   = W_exp[sel]
    EPS_slice = EPS_use[sel]
    CS_slice  = CS_exp[sel]
    ERR_slice = ERR_tot[sel]

    # 2) fine W-grid within data coverage (and [W_MIN, W_MAX])
    W_min_loc = max(W_slice.min(), W_MIN)
    W_max_loc = min(W_slice.max(), W_MAX)
    Wfine = _lin(W_min_loc, W_max_loc, RES_N)
    Q2rep = np.full_like(Wfine, Q2_high)

    # 3) LT-fit model on this grid (same as plot_slice_W logic)
    eps_ref = np.array([epsilon_from_Q2_W_E(Q2_high, wf, Eref) for wf in Wfine], float)
    sigT_m, sigL_m = _converted_components(Q2rep, Wfine, eps_ref, params, Eref)
    model_fine = sigT_m + eps_ref * sigL_m

    # 4) Load Harry's W1,W2 table and compute σ_W1W2 on the same grid
    try:
        # File format:
        #   x         W(GeV)    W1(1/GeV)   W2(1/GeV)
        #   0.55132E+00 0.29621E+01 0.32104E-01 0.35446E-02
        #   ...
        # → Whitespace-separated, 1 header line.
        w1w2_tab = np.genfromtxt(
            "Harry_Plot/w1-w2-9p779.dat",
            skip_header=1   # skip the header with 'x W(GeV) W1 W2'
            # delimiter=None  # default: any whitespace, so we can omit this
        )
    except OSError as e:
        print(f"[warn] could not read W1W2 file: {e}")
        return

    # Ensure it's 2D even if there's only one line
    if w1w2_tab.ndim == 1:
        w1w2_tab = w1w2_tab[None, :]

    if w1w2_tab.shape[1] < 4:
        print("[warn] W1W2 table does not have 4 numeric columns (x, W, W1, W2); adjust parser.")
        return

    # Columns: 0 = x, 1 = W(GeV), 2 = W1(1/GeV), 3 = W2(1/GeV)
    x_tab    = w1w2_tab[:, 0].astype(float)
    W_tab_W1 = w1w2_tab[:, 1].astype(float)
    W1_tab   = w1w2_tab[:, 2].astype(float)
    W2_tab   = w1w2_tab[:, 3].astype(float)



    # compute W1W2-based cross section at the same (Q2_high, Wfine)
    sigma_w1w2 = sigma_tot_from_W1W2(Q2rep, Wfine, Eref, W_tab_W1, W1_tab, W2_tab)

    # 5) Make the comparison plot
    idx = np.argsort(W_slice)
    Wp   = W_slice[idx]
    CSp  = CS_slice[idx]
    ERRp = ERR_slice[idx]

    # === Overlay AO direct cross section from file, if present ===
    ao_path = "Harry_Plot/dcrst-Q2=9.669.dat"  # adjust if you generalize
    W_ao, sigma_ao = load_AOfile_sigma(ao_path, Q2_target=9.669, E_target=Eref, q2_atol=0.1, e_atol=0.5)

    plt.figure(figsize=(6,4))
    plt.errorbar(Wp, CSp, yerr=ERRp, fmt="o", ms=3, lw=1, label="data")
    plt.plot(Wfine, model_fine, "-", lw=2, label=_chi2_legend_label(chi2ndf_full, chi2ndf_data))

    # after plotting data and model_fine on 'ax' and after computing W_ao, sigma_ao
    if (W_ao is not None) and (sigma_ao is not None) and len(W_ao) > 0:
        # sort once (some AO files are not strictly ordered)
        order = np.argsort(W_ao)
        W_ao, sigma_ao = W_ao[order], sigma_ao[order]

        # --- Clip to the visible x-range, not Wfine ---
        xmin, xmax = plt.xlim()        # current plot window
        mclip = (W_ao >= xmin) & (W_ao <= xmax)
        W_ao_c, sigma_ao_c = W_ao[mclip], sigma_ao[mclip]

        if len(W_ao_c) > 0:
            plt.plot(W_ao_c, sigma_ao_c, "--", lw=2.0, dashes=(6,2),
                    color="tab:green", label=r"AO file (as provided)")

    plt.xlabel("W [GeV]")
    plt.ylabel(
        r"$\dfrac{d^2 \sigma}{d W\,d Q^{2}}\;"
        r"\left[\mu b/\mathrm{GeV}^{3}\right]$"
        )
    plt.title(rf"W-slice @ $Q^2={Q2_high:.3f}\,\mathrm{{GeV}}^2$ (data vs LT vs $W_1,W_2$)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    outpng = f"Harry_Plot/Wdist_Q2_{Q2_high:.3f}_W1W2_compare.png"
    _ensure_dir(outpng)
    plt.savefig(outpng, dpi=150)
    plt.close()
    print(f"[info] W1W2 comparison plot written to: {outpng}")



def plot_coverage(W, Q2):
    plt.figure(figsize=(6,5))
    plt.plot(W, Q2, "x", ms=4)
    plt.xlabel("W [GeV]"); plt.ylabel(r"$Q^2$ [GeV$^2$]$")
    plt.title("Phase-space coverage (data points)")
    plt.grid(True, alpha=0.3); plt.tight_layout()
    _ensure_dir("results_LT_Corr_Constrained_Astrid_HighW/coverage/coverage.png")
    plt.savefig("results_LT_Corr_Constrained_Astrid_HighW/coverage/coverage.png", dpi=150); plt.close()

def write_model_table_W(Q2val, params, outpath, Eref=DEFAULT_E_BEAM, chi2ndf_data=None):
    Wfine = _lin(W_MIN, W_MAX, RES_N)
    Q2rep = np.full_like(Wfine, float(Q2val))
    eps_ref = np.array([epsilon_from_Q2_W_E(Q2val, wf, Eref) for wf in Wfine], float)
    sigT_m, sigL_m = _converted_components(Q2rep, Wfine, eps_ref, params, Eref)
    total = sigT_m + eps_ref * sigL_m
     # NEW: add sigma_L (no epsilon) as its own column
    arr = np.column_stack([Wfine, total, sigT_m, eps_ref*sigL_m, sigL_m])
    _ensure_dir(outpath); np.savetxt(
        outpath, arr, fmt="%.6f %.8e %.8e %.8e %.8e",
        header="W  sigma_tot[ub/GeV^3]  sigma_T  eps*sigma_L  sigma_L(no-epsilon)"
    )

def write_extended_model_table_W(Q2val, params, outpath, Eref=DEFAULT_E_BEAM, chi2ndf_data=None):
    Wfine = _lin(W_MIN, W_MAX_EXT, RES_N)
    Q2rep = np.full_like(Wfine, float(Q2val))
    eps_ref = np.array([epsilon_from_Q2_W_E(Q2val, wf, Eref) for wf in Wfine], float)

    sigT_m, sigL_m = _converted_components_extended(Q2rep, Wfine, eps_ref, params, Eref)
    total = sigT_m + eps_ref * sigL_m

    # --- NEW: R_LT and its provisional "error" on the same Wfine grid ---
    a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT = params
    sigT_abs, sigL_abs, _ = sigma_TL_ext_components(
        Q2rep, Wfine, a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT
    )
    RTL = np.divide(
        sigL_abs, sigT_abs,
        out=np.full_like(sigT_abs, np.nan),
        where=(sigT_abs != 0)
    )
    RTL_err = 0.3 * RTL
    # -------------------------------------------------------------------

    arr = np.column_stack([Wfine, total, sigT_m, eps_ref*sigL_m, sigL_m, RTL, RTL_err])

    _ensure_dir(outpath)
    np.savetxt(
        outpath, arr,
        fmt="%.6f %.8e %.8e %.8e %.8e %.8e %.8e",
        header="W  sigma_tot[ub/GeV^3]  sigma_T  eps*sigma_L  sigma_L(no-epsilon)  R_LT=sigma_L/sigma_T  dR_LT(=0.3*R_LT)"
    )


def write_extended_model_table_W_ExpBin(Q2val, params, outpath, Eref=DEFAULT_E_BEAM, chi2ndf_data=None):
    # NEW colleague grid: 1.15 -> 2.50 in steps of 0.05
    Wfine = np.arange(1.15, 2.5 + 1e-9, 0.05)
    Q2rep = np.full_like(Wfine, float(Q2val))
    eps_ref = np.array([epsilon_from_Q2_W_E(Q2val, wf, Eref) for wf in Wfine], float)

    sigT_m, sigL_m = _converted_components_extended(Q2rep, Wfine, eps_ref, params, Eref)
    total = sigT_m + eps_ref * sigL_m

    # --- NEW: R_LT and its provisional "error" on the same Wfine grid ---
    a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT = params
    sigT_abs, sigL_abs, _ = sigma_TL_ext_components(
        Q2rep, Wfine, a,b,c1,c2,c3,c4,cp1,cp2,cp3,cp4,kLT
    )
    RTL = np.divide(
        sigL_abs, sigT_abs,
        out=np.full_like(sigT_abs, np.nan),
        where=(sigT_abs != 0)
    )
    RTL_err = 0.3 * RTL
    # -------------------------------------------------------------------

    arr = np.column_stack([Wfine, total, sigT_m, eps_ref*sigL_m, sigL_m, RTL, RTL_err])

    _ensure_dir(outpath)
    np.savetxt(
        outpath, arr,
        fmt="%.6f %.8e %.8e %.8e %.8e %.8e %.8e",
        header="W  sigma_tot[ub/GeV^3]  sigma_T  eps*sigma_L  sigma_L(no-epsilon)  R_LT=sigma_L/sigma_T  dR_LT(=0.3*R_LT)"
    )


# -------------------------------
if __name__ == "__main__":
    t0 = time.time()
    ensure_dirs()
    plot_coverage(W_exp, Q2_exp)

    # Global fit
    mglob, chi2ndf_full, chi2ndf_data = run_global_min_search()
    params = tuple(mglob.values[n] for n in PAR_ORDER)


    # ------------------------------------------------------------
    # NEW: transform (c, c') parameters -> irreducible r-parameters
    #      and print + store a compact summary at the global minimum.
    #      See Model_LT_Constrained_Fits_Central_Params_and_errors.pdf.
    # ------------------------------------------------------------
    ndata = len(Q2_exp_ext)
    dof = max(1, ndata - len(PAR_ORDER))

    chi2_data_only, chi2_pen_astrid, chi2_pen_pos = chi2_terms(
        params, Q2_exp_ext, W_exp_ext, EPS_use_ext, CS_exp_ext, ERR_ext
    )

    CHI2NDF_TOTAL = float(chi2ndf_full)
    CHI2NDF_DATAONLY = float(chi2_data_only / dof)
    PHI_PENALTY = float(chi2_pen_astrid + chi2_pen_pos)
    PHI_PENALTY_NDF = float(PHI_PENALTY / dof)

    alpha, beta, c1, c2, c3, c4, cp1, cp2, cp3, cp4, kLT = params

    def _safe_div(num, den):
        return float(num / den) if (den is not None and den != 0.0 and np.isfinite(den)) else float("nan")

    r1  = _safe_div(c2, c1)
    r2  = _safe_div(c3, c1)
    r3  = _safe_div(c4, c1)
    rp1 = _safe_div(cp2, cp1)
    rp2 = _safe_div(cp3, cp1)
    rp3 = _safe_div(cp4, cp1)

    print("")
    print("============================================================")
    print(" Global minimum summary (derived r-parameters) [Astrid constraint]")
    print("============================================================")
    print(f"alpha = {alpha:.8g}")
    print(f"beta  = {beta:.8g}")
    print(f"r1    = {r1:.8g}")
    print(f"r2    = {r2:.8g}")
    print(f"r3    = {r3:.8g}")
    print(f"r'1   = {rp1:.8g}")
    print(f"r'2   = {rp2:.8g}")
    print(f"r'3   = {rp3:.8g}")
    print(f"chi2_total/ndf  = {CHI2NDF_TOTAL:.8g}")
    print(f"chi2_data/ndf   = {CHI2NDF_DATAONLY:.8g}")
    print(f"phi_penalty/ndf = {PHI_PENALTY_NDF:.8g}  (phi_astrid/ndf={(chi2_pen_astrid/dof):.8g}, phi_pos/ndf={(chi2_pen_pos/dof):.8g})")
    print("============================================================")
    print("")

    # Write derived r-parameters and chi2 breakdown into the existing summary JSON
    _meta_path = "results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/search_meta.json"
    try:
        with open(_meta_path, "r") as f:
            _meta = json.load(f)
    except Exception:
        _meta = {}

    _meta["best_fit"] = {
        "alpha": float(alpha),
        "beta": float(beta),
        "c_params": {
            "c1": float(c1), "c2": float(c2), "c3": float(c3), "c4": float(c4),
            "cp1": float(cp1), "cp2": float(cp2), "cp3": float(cp3), "cp4": float(cp4),
            "kLT": float(kLT),
        },
        "r_params": {
            "r1": float(r1), "r2": float(r2), "r3": float(r3),
            "rp1": float(rp1), "rp2": float(rp2), "rp3": float(rp3),
        },
        "chi2": {
            "ndf": int(dof),
            "chi2_total_over_ndf": float(CHI2NDF_TOTAL),
            "chi2_data_over_ndf": float(CHI2NDF_DATAONLY),
            "phi_penalty_over_ndf": float(PHI_PENALTY_NDF),
            "phi_astrid_over_ndf": float(chi2_pen_astrid / dof),
            "phi_pos_over_ndf": float(chi2_pen_pos / dof),
            "chi2_total": float(CHI2NDF_TOTAL * dof),
            "chi2_data": float(chi2_data_only),
            "phi_penalty": float(PHI_PENALTY),
            "phi_astrid": float(chi2_pen_astrid),
            "phi_pos": float(chi2_pen_pos),
        },
    }

    try:
        with open(_meta_path, "w") as f:
            json.dump(_meta, f, indent=2)
    except Exception as _e:
        print(f"[WARN] Could not update {_meta_path}: {_e}")

    # Per-Q2 W-slices (+ R_LT)
    for Q2val in np.unique(Q2_exp):
        sel = (Q2_exp == Q2val)
        outpng = f"results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/q2_slices/Wdist_Q2_{Q2val:.3f}_GLOBAL_LT.png"
        plot_slice_W(Q2val, W_exp[sel], EPS_use[sel], CS_exp[sel], ERR_tot[sel],
                     params, outpng, chi2ndf_full, "Global LT fit", Eref=DEFAULT_E_BEAM, chi2ndf_data=chi2ndf_data)
        outdat = f"results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/model_tables/Wdist_Q2_{Q2val:.3f}_GLOBAL_LT.dat"
        write_model_table_W(Q2val, params, outdat, Eref=DEFAULT_E_BEAM, chi2ndf_data=chi2ndf_data)

        # NEW: separate 1π/2π decomposition plots (W-slices)
        outpng_decomp = (
            f"results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/"
            f"q2_slices_1pi2pi/Wdist_Q2_{Q2val:.3f}_GLOBAL_LT_1pi2pi.png"
        )
        plot_slice_W_1pi2pi(Q2val, W_exp[sel], EPS_use[sel], CS_exp[sel], ERR_tot[sel],
                            params, outpng_decomp, chi2ndf_full,
                            "Global LT fit", Eref=DEFAULT_E_BEAM, chi2ndf_data=chi2ndf_data)

    # Per-Q2 W-slice plots for "W-extended" model:
    for Q2val in np.unique(Q2_exp):
        sel = (Q2_exp_ext == Q2val)
        # New: W-extended output-pictures:
        outpng_ext = f"results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/q2_slices_ext/Wdist_Q2_{Q2val:.3f}_GLOBAL_LT_ext.png"
        plot_slice_W_extended(Q2val, W_exp_ext[sel], EPS_use_ext[sel], CS_exp_ext[sel], ERR_ext[sel],
                     params, outpng_ext, chi2ndf_full, "Global LT fit (ext)", Eref=DEFAULT_E_BEAM, chi2ndf_data=chi2ndf_data)
        #------------------------------------
        outdat_ext = f"results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/model_tables_ext/Wdist_Q2_{Q2val:.3f}_GLOBAL_LT.dat"
        write_extended_model_table_W(Q2val, params, outdat_ext, Eref=DEFAULT_E_BEAM, chi2ndf_data=chi2ndf_data)
        #------------------------------------
        outdat_ext_expbin = f"results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/model_tables_ext_expbin/Wdist_Q2_{Q2val:.3f}_GLOBAL_LT.dat"
        write_extended_model_table_W_ExpBin(Q2val, params, outdat_ext_expbin, Eref=DEFAULT_E_BEAM, chi2ndf_data=chi2ndf_data)

    # ------------------------------------------------------------
    # High-Q2 prediction plots + tables (W-extended model)
    # ------------------------------------------------------------
    for Q2pred in Q2_PRED_LIST:
        Epred = choose_prediction_Ebeam(Q2pred)

        # Plot: pure model components (no data) in W up to 2.5 GeV
        outpng_pred = (
            "results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/"
            f"q2_slices_ext_pred/Wdist_Q2_{Q2pred:.3f}_GLOBAL_LT_pred.png"
        )
        plot_prediction_W_extended(
            Q2pred, params, outpng_pred, chi2ndf_full,
            fit_type=f"Global LT fit (ext pred, E={Epred:.1f} GeV)",
            Eref=Epred,
        )

        # --- NEW plot set (i): model + CJ15 NLO-only ---------------
        outpng_pred_cj_nlo = (
            "results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/"
            f"q2_slices_ext_pred/"
            f"Wdist_Q2_{Q2pred:.3f}_GLOBAL_LT_pred_CJ15nlo_NLO_only.png"
        )
        plot_prediction_W_extended_with_CJ15(
            Q2pred,
            params,
            outpng_pred_cj_nlo,
            chi2ndf_full,
            cj15_kind="NLO_only",
            cj15_label="CJ15 NLO-only",
            fit_type=f"Global LT fit (ext pred, E={Epred:.1f} GeV)",
            Eref=Epred,
        )

        # --- NEW plot set (ii): model + CJ15 NLO+TMC+HT ------------
        outpng_pred_cj_tmc = (
            "results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/"
            f"q2_slices_ext_pred/"
            f"Wdist_Q2_{Q2pred:.3f}_GLOBAL_LT_pred_CJ15nlo_NLO_TMC_HT.png"
        )
        plot_prediction_W_extended_with_CJ15(
            Q2pred,
            params,
            outpng_pred_cj_tmc,
            chi2ndf_full,
            cj15_kind="NLO_TMC_HT",
            cj15_label="CJ15 NLO+TMC+HT",
            fit_type=f"Global LT fit (ext pred, E={Epred:.1f} GeV)",
            Eref=Epred,
        )

        # Table: matching W-dependent model components
        outdat_pred = (
            "results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/"
            f"model_tables_ext_pred/Wdist_Q2_{Q2pred:.3f}_GLOBAL_LT_pred.dat"
        )
        write_extended_model_table_W(
            Q2pred, params, outdat_pred, Eref=Epred,
        )


    # Per-W Q2-slices (+ R_LT)
    for Wval in np.unique(W_exp):
        sel = (W_exp == Wval)
        outpng = f"results_LT_Corr_Constrained_Astrid_HighW/global/glob_search/w_slices/Q2dist_W_{Wval:.3f}_GLOBAL_LT.png"
        plot_slice_Q2(Wval, Q2_exp[sel], EPS_use[sel], CS_exp[sel], ERR_tot[sel],
                      params, outpng, chi2ndf_full, "Global LT fit", Eref=DEFAULT_E_BEAM, chi2ndf_data=chi2ndf_data)

    # NEW: Harry W1,W2 vs data vs LT-fit at highest Q^2
    plot_highQ2_W1W2_compare(params, chi2ndf_full, Eref=DEFAULT_E_BEAM, chi2ndf_data=chi2ndf_data)

    print("Total runtime: %.2f s" % (time.time() - t0))
