#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bootstrap driver for the AO-constrained (Corr) LT fit — r-parameter refits.

As requested:
  - Refit ONLY: alpha, beta, r1,r2,r3, rp1,rp2,rp3
  - Keep frozen: c1 = 1.0, cp1 = 1.0, kLT = 1.0
  - b=0: redundant refit on original data starting from stored global-minimum r-params
  - b=1..N_BOOT: Gaussian bootstrap replicas:
        y_i* ~ Normal(y_i, sqrt(stat_i^2 + sys_i^2))   (or ERR_ext if stat/sys not available)
  - Writes bootstrap_results.json + parameter histograms + W-slice percentile bands.

Run:
    python3 LT_bootstrap_AO_Corr_autorun_rfit.py

Edit only the USER KNOBS section if paths differ.
"""

from __future__ import annotations
import os, json, importlib.util
from typing import Dict, Any, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
from iminuit import Minuit

# =========================
# USER KNOBS (edit only here)
# =========================
WORKDIR = "/home/yannick/Incl_CS_ANL-Osaka_Fits"
FIT_SCRIPT_PATH = os.path.join(WORKDIR, "Incl_CS_TestFit_v4_norm_LT_Scaled_Corr_MinSearch_V_UPDATED.py")
META_JSON_PATH  = os.path.join(WORKDIR, "results_LT_Corr_Constrained_HighW/global/glob_search/search_meta.json")
OUTDIR          = os.path.join(WORKDIR, "results_LT_Corr_Constrained_HighW/bootstrap_gauss_rfit")
N_BOOT          = 600          # number of bootstrap replicas (excluding b=0)
SEED            = 12345
MIGRAD_NCALL    = 25000
BAND_PCTS_68    = (16.0, 84.0)  # central 68% band
BAND_PCTS_95    = (5.0, 95.0)   # central 95% band
W_BAND_MAX      = 2.5           # plot bands up to this W [GeV]
# =========================

FROZEN_C1  = 1.0
FROZEN_CP1 = 1.0
FROZEN_KLT = 1.0

FREE_PAR_ORDER = ["alpha","beta","r1","r2","r3","rp1","rp2","rp3"]

def _ensure_dir(d: str) -> None:
    os.makedirs(d, exist_ok=True)

def _import_fit_module(script_path: str):
    spec = importlib.util.spec_from_file_location("lt_fit_module", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import fit script: {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod


def _converted_components_any(mod, Q2, W, eps, theta, Ebeam):
    """Dispatch to the correct (W-extended) component evaluator.

    The AO fitting module uses a different evaluator for the extended W-range
    (W > ~2.0 GeV). For anything that reaches beyond W=2.0 GeV we must use
    ``_converted_components_extended`` to stay consistent with the original
    global-fit script.
    """
    W_arr = np.asarray(W)
    wmax = float(np.max(W_arr))
    if (wmax > 2.0) and hasattr(mod, "_converted_components_extended"):
        return mod._converted_components_extended(Q2, W_arr, eps, theta, Ebeam)
    # fall back to the standard evaluator (defined for the fitted data-range)
    if not hasattr(mod, "_converted_components"):
        raise AttributeError("Fit module has no _converted_components().")
    return mod._converted_components(Q2, W_arr, eps, theta, Ebeam)


def _sanity_check_kinematics(mod) -> None:
    """Basic sanity checks to ensure we are fitting the full intended dataset."""
    # 1) Extended arrays must exist and be mutually consistent
    need_base = [
        "Q2_exp_ext",
        "W_exp_ext",
        "EPS_use_ext",
        "CS_exp_ext",
    ]

    # Error arrays are not named consistently across fit-modules.
    # - Some provide a single combined error: ERR_ext
    # - Others provide stat/sys separately: ERR_stat_ext, ERR_sys_ext
    err_keys: list[str]
    if hasattr(mod, "ERR_ext"):
        err_keys = ["ERR_ext"]
    elif hasattr(mod, "ERR_stat_ext") and hasattr(mod, "ERR_sys_ext"):
        err_keys = ["ERR_stat_ext", "ERR_sys_ext"]
    else:
        err_keys = []

    need = need_base + err_keys
    missing = [k for k in need if not hasattr(mod, k)]
    if missing or not err_keys:
        raise AttributeError(
            "Fit module is missing required *_ext arrays. "
            "Need at least Q2_exp_ext, W_exp_ext, EPS_use_ext, CS_exp_ext and either ERR_ext "
            "or (ERR_stat_ext & ERR_sys_ext). Missing: " + ", ".join(sorted(set(missing) | (set() if err_keys else {"ERR_ext|ERR_stat_ext+ERR_sys_ext"})))
        )

    n = len(mod.W_exp_ext)
    for k in need:
        if len(getattr(mod, k)) != n:
            raise ValueError(
                f"Length mismatch: len({k})={len(getattr(mod, k))} but len(W_exp_ext)={n}"
            )

    # 2) Make sure dataset actually includes W > 2.0 GeV (if that's expected)
    wmax = float(np.max(mod.W_exp_ext))
    n_hi = int(np.sum(np.asarray(mod.W_exp_ext) > 2.0))
    if wmax <= 2.0 or n_hi == 0:
        print(
            "[sanity] WARNING: W_exp_ext has no points above W=2.0 GeV "
            f"(max W={wmax:.3f}, N(W>2.0)={n_hi}). "
            "If you intended to include the high-W data, double-check the imported fit module."
        )
    else:
        print(f"[sanity] W_exp_ext: N={n}  max W={wmax:.3f}  N(W>2.0)={n_hi}")

    # 3) If data reach beyond 2.0, require the extended component evaluator
    if (wmax > 2.0) and (not hasattr(mod, "_converted_components_extended")):
        print(
            "[sanity] WARNING: data reach W>2.0 but module has no "
            "_converted_components_extended(). Band plots can be inconsistent."
        )


def _sanity_check_chi2_consistency(mod, theta, y, err_tot) -> None:
    """Check that chi2_terms add up and that extended-data chi2 is finite.

    Different fit modules return different numbers of penalty terms:
      - Some: (chi2_data, chi2_pen)
      - Others: (chi2_data, chi2_pen_model, chi2_pen_pos)  [or similar]
    This sanity check accepts both.
    """
    chi2 = float(mod.chi2(theta, mod.Q2_exp_ext, mod.W_exp_ext, mod.EPS_use_ext, y, err_tot))
    if not np.isfinite(chi2):
        raise ValueError("chi2(theta) is not finite on the extended dataset.")

    if not hasattr(mod, "chi2_terms"):
        print(f"[sanity] chi2_terms not available; chi2={chi2:.6g}")
        return

    terms = mod.chi2_terms(theta, mod.Q2_exp_ext, mod.W_exp_ext, mod.EPS_use_ext, y, err_tot)

    # normalize to a tuple of floats
    if isinstance(terms, (list, tuple)):
        terms_f = [float(t) for t in terms]
    else:
        terms_f = [float(terms)]

    if any((not np.isfinite(t)) for t in terms_f):
        raise ValueError("chi2_terms contain non-finite values.")

    sum_terms = float(np.sum(terms_f))
    rel = abs(sum_terms - chi2) / max(1.0, abs(chi2))

    if rel > 1e-8:
        print(
            "[sanity] WARNING: chi2 != sum(chi2_terms) on extended dataset: "
            f"chi2={chi2:.6g}, sum_terms={sum_terms:.6g}, terms={terms_f} (rel diff={rel:.2e})"
        )
    else:
        print(f"[sanity] chi2_terms consistency OK (chi2={chi2:.6g}, terms={terms_f})")



def _sanity_check_hiW_contribution(mod, theta, y, err_tot, w_split: float = 2.0) -> None:
    """Check that points with W>w_split actually contribute to the objective.

    This guards against accidental truncation (e.g. fitting only up to W=2.0)
    while later plotting up to W=2.5.
    """
    W = np.asarray(mod.W_exp_ext, dtype=float)
    mask_hi = W > float(w_split)
    n_hi = int(np.sum(mask_hi))
    if n_hi == 0:
        return

    chi2_all = float(mod.chi2(theta, mod.Q2_exp_ext, mod.W_exp_ext, mod.EPS_use_ext, y, err_tot))
    chi2_lo = float(mod.chi2(theta,
                             np.asarray(mod.Q2_exp_ext)[~mask_hi],
                             np.asarray(mod.W_exp_ext)[~mask_hi],
                             np.asarray(mod.EPS_use_ext)[~mask_hi],
                             np.asarray(y)[~mask_hi],
                             np.asarray(err_tot)[~mask_hi]))
    chi2_hi = chi2_all - chi2_lo
    if chi2_hi <= 0:
        print(
            "[sanity] WARNING: high-W (W>%.1f) contribution to chi2 is non-positive "
            "(chi2_all=%.6g, chi2_lo=%.6g, chi2_hi=%.6g). "
            "This can indicate the high-W points were not actually used in the fit." % (w_split, chi2_all, chi2_lo, chi2_hi)
        )
    else:
        frac = chi2_hi / max(1e-12, chi2_all)
        print(f"[sanity] high-W contribution: N_hi={n_hi}  chi2_hi={chi2_hi:.6g}  frac={frac:.3f}")

def _read_bestfit_rparams(meta_json_path: str) -> Dict[str, float]:
    """
    Read alpha,beta,r1,r2,r3,rp1,rp2,rp3 from the search_meta.json produced by
    Incl_CS_TestFit_v4_norm_LT_Scaled_Corr_MinSearch_V_UPDATED.py.

    In that script, the final best-fit is appended as:

        meta["best_fit"] = {
            "alpha": ...,
            "beta": ...,
            "c_params": {...},
            "r_params": {"r1":...,"r2":...,"r3":...,"rp1":...,"rp2":...,"rp3":...}
        }

    We therefore prefer that exact layout, but still keep a small amount of
    backwards-compatibility (alternative names for the prime ratios).
    """
    with open(meta_json_path, "r") as f:
        meta = json.load(f)

    bf = meta.get("best_fit")
    if not isinstance(bf, dict):
        raise KeyError(f"Missing dict 'best_fit' in {meta_json_path}")

    alpha = bf.get("alpha", None)
    beta  = bf.get("beta", None)

    rblk = bf.get("r_params", None)
    if not isinstance(rblk, dict):
        # legacy fallbacks (older bootstrap meta formats)
        rblk = bf.get("r", None) or bf.get("rparams", None)
    if not isinstance(rblk, dict):
        raise KeyError(f"Missing dict best_fit.r_params (or best_fit.r) in {meta_json_path}")

    def pick_prime(i: int):
        # canonical in your current fit scripts: rp1/rp2/rp3
        for k in (f"rp{i}", f"rprime{i}", f"r_p{i}", f"r'{i}", f"r_{i}'"):
            if k in rblk:
                return rblk[k]
        return None

    r1 = rblk.get("r1", None)
    r2 = rblk.get("r2", None)
    r3 = rblk.get("r3", None)
    rp1 = pick_prime(1)
    rp2 = pick_prime(2)
    rp3 = pick_prime(3)

    missing = [k for k,v in [
        ("alpha", alpha), ("beta", beta),
        ("r1", r1), ("r2", r2), ("r3", r3),
        ("rp1", rp1), ("rp2", rp2), ("rp3", rp3),
    ] if v is None]
    if missing:
        raise KeyError(
            f"Missing keys {missing} in {meta_json_path}. "
            f"Available best_fit keys: {sorted(list(bf.keys()))}; "
            f"available r_params keys: {sorted(list(rblk.keys()))}."
        )

    return {
        "alpha": float(alpha),
        "beta": float(beta),
        "r1": float(r1),
        "r2": float(r2),
        "r3": float(r3),
        "rp1": float(rp1),
        "rp2": float(rp2),
        "rp3": float(rp3),
    }


def _make_total_err(mod) -> np.ndarray:
    if hasattr(mod, "ERR_stat_ext") and hasattr(mod, "ERR_sys_ext"):
        stat = np.asarray(mod.ERR_stat_ext, float)
        sys  = np.asarray(mod.ERR_sys_ext, float)
        return np.sqrt(stat*stat + sys*sys)
    if hasattr(mod, "ERR_ext"):
        return np.asarray(mod.ERR_ext, float)
    raise AttributeError("No ERR_ext (or ERR_stat_ext/ERR_sys_ext) found in fit module.")

def _theta_from_free(alpha,beta,r1,r2,r3,rp1,rp2,rp3) -> List[float]:
    # scale-fixed c/c' via r-params
    c1 = FROZEN_C1
    cp1 = FROZEN_CP1
    return [
        float(alpha), float(beta),
        c1, float(r1)*c1, float(r2)*c1, float(r3)*c1,
        cp1, float(rp1)*cp1, float(rp2)*cp1, float(rp3)*cp1,
        FROZEN_KLT
    ]

def _chi2_terms_wrapped(mod, Q2, W, eps, y, err_tot, alpha,beta,r1,r2,r3,rp1,rp2,rp3) -> Tuple[float,float]:
    theta = _theta_from_free(alpha,beta,r1,r2,r3,rp1,rp2,rp3)
    chi2_data, chi2_pen = mod.chi2_terms(theta, Q2, W, eps, y, err_tot)
    return float(chi2_data), float(chi2_pen)

def _minuit_refit(mod, y: np.ndarray, err_tot: np.ndarray, start_r: Dict[str, float]) -> Tuple[Dict[str, float], List[float], Dict[str, Any]]:
    Q2  = np.asarray(mod.Q2_exp_ext, float)
    W   = np.asarray(mod.W_exp_ext, float)
    eps = np.asarray(mod.EPS_use_ext, float)

    def chi2_wrapped(alpha,beta,r1,r2,r3,rp1,rp2,rp3):
        theta = _theta_from_free(alpha,beta,r1,r2,r3,rp1,rp2,rp3)
        return float(mod.chi2(theta, Q2, W, eps, y, err_tot))

    m = Minuit(
        chi2_wrapped,
        alpha=start_r["alpha"], beta=start_r["beta"],
        r1=start_r["r1"], r2=start_r["r2"], r3=start_r["r3"],
        rp1=start_r["rp1"], rp2=start_r["rp2"], rp3=start_r["rp3"],
    )
    m.errordef = 1.0

    # Minimal bounds: apply alpha/beta bounds if present in original fit module
    if hasattr(mod, "PAR_BOUNDS") and isinstance(mod.PAR_BOUNDS, dict):
        for k in ("alpha","beta"):
            if k in mod.PAR_BOUNDS:
                lo, hi = mod.PAR_BOUNDS[k]
                try:
                    m.limits[k] = (float(lo), float(hi))
                except Exception:
                    pass

    m.migrad(ncall=int(MIGRAD_NCALL))

    best_r = {k: float(m.values[k]) for k in FREE_PAR_ORDER}
    theta_best = _theta_from_free(best_r["alpha"], best_r["beta"], best_r["r1"], best_r["r2"], best_r["r3"],
                                  best_r["rp1"], best_r["rp2"], best_r["rp3"])
    chi2_data, chi2_pen = _chi2_terms_wrapped(mod, Q2, W, eps, y, err_tot, **best_r)
    chi2_tot = chi2_data + chi2_pen

    npar_free = len(FREE_PAR_ORDER)
    ndf = int(len(y) - npar_free)

    info = dict(
        is_valid=bool(m.fmin.is_valid),
        edm=float(m.fmin.edm),
        nfcn=int(m.nfcn),
        npar_free=int(npar_free),
        ndf=int(ndf),
        chi2_total=float(chi2_tot),
        chi2_data=float(chi2_data),
        phi_penalty=float(chi2_pen),
        chi2_total_over_ndf=float(chi2_tot/ndf) if ndf>0 else float("nan"),
        chi2_data_over_ndf=float(chi2_data/ndf) if ndf>0 else float("nan"),
        phi_penalty_over_ndf=float(chi2_pen/ndf) if ndf>0 else float("nan"),
        frozen=dict(c1=FROZEN_C1, cp1=FROZEN_CP1, kLT=FROZEN_KLT),
    )
    return best_r, theta_best, info


def _plot_param_hists(results: List[Dict[str, Any]], outdir: str) -> None:
    """Histogram plots with:
      - solid orange vertical line: b=0 refit value
      - dashed black vertical line: mean of bootstrap distribution (b>=1)
      - dashed quantile lines:
          * 16% and 84% in one color
          * 5%  and 95% in a different color
    """
    _ensure_dir(outdir)
    keys = FREE_PAR_ORDER

    # b=0 values (for vertical reference line)
    b0 = next((rec for rec in results if int(rec.get("b", -1)) == 0), None)
    b0_vals = b0.get("r_params", {}) if isinstance(b0, dict) else {}

    vals = {k: [] for k in keys}
    for rec in results:
        if int(rec.get("b", -1)) == 0:
            continue
        r = rec.get("r_params", {})
        for k in keys:
            if k in r:
                vals[k].append(float(r[k]))

    for k in keys:
        arr = np.asarray(vals[k], float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue

        q05, q16, q84, q95 = np.nanpercentile(arr, [5.0, 16.0, 84.0, 95.0])
        mean = float(np.nanmean(arr))

        plt.figure(figsize=(5.8, 4.4))
        plt.hist(arr, bins=40)

        # b=0 reference (solid orange)
        if k in b0_vals and np.isfinite(float(b0_vals[k])):
            plt.axvline(float(b0_vals[k]), linestyle="-", linewidth=2.2, color="orange", label="b=0 refit")

        # mean (dashed black)
        if np.isfinite(mean):
            plt.axvline(mean, linestyle="--", linewidth=2.0, color="k", label="mean (b≥1)")

        # quantiles: 16/84 one color, 5/95 another
        plt.axvline(float(q16), linestyle="--", linewidth=1.6, color="tab:blue", alpha=0.9, label="16% / 84%")
        plt.axvline(float(q84), linestyle="--", linewidth=1.6, color="tab:blue", alpha=0.9)
        plt.axvline(float(q05), linestyle="--", linewidth=1.6, color="tab:red",  alpha=0.9, label="5% / 95%")
        plt.axvline(float(q95), linestyle="--", linewidth=1.6, color="tab:red",  alpha=0.9)

        plt.xlabel(k)
        plt.ylabel("count")
        plt.title(f"Bootstrap distribution: {k} (N={arr.size})")

        # de-duplicate legend labels
        handles, labels = plt.gca().get_legend_handles_labels()
        seen = set()
        uniq_h, uniq_l = [], []
        for h, l in zip(handles, labels):
            if l in seen:
                continue
            seen.add(l)
            uniq_h.append(h); uniq_l.append(l)
        if uniq_h:
            plt.legend(uniq_h, uniq_l, frameon=False, fontsize=9)

        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"hist_{k}.png"), dpi=180)
        plt.close()



def _percentile_band(curves: np.ndarray, p_lo: float, p_hi: float):
    med = np.nanpercentile(curves, 50.0, axis=0)
    lo  = np.nanpercentile(curves, p_lo, axis=0)
    hi  = np.nanpercentile(curves, p_hi, axis=0)
    return med, lo, hi


def _plot_Wslice_bands(mod, results: List[Dict[str, Any]], outdir: str) -> None:
    """W-slice bands from bootstrap replicas.

    Produces, for each Q2-bin:
      - median curve
      - 68% band: [16,84] percentiles
      - 95% band: [5,95] percentiles
      - overlays ORIGINAL data points (at their measured eps) as errorbars

    Note: the model curves are evaluated using eps(W,Q2,Eref) with DEFAULT_E_BEAM,
    matching the style of the original W-slice plots in your fit scripts.
    """
    _ensure_dir(outdir)
    # Band construction uses bootstrap replicas b>=1.
    # BUT: the pointwise median of those replicas is *not* guaranteed to
    # reproduce the original best-fit (or the b=0 refit). To make the plots
    # directly comparable to the original fit-result, we plot the b=0 refit
    # as the central curve, and use b>=1 replicas only to compute the
    # 68%/95% bands.
    theta0_list = [rec["theta_best"] for rec in results if int(rec.get("b", -1)) == 0]
    theta0 = np.asarray(theta0_list[0], float) if len(theta0_list) > 0 else None

    thetas = [rec["theta_best"] for rec in results if int(rec.get("b", -1)) != 0]
    if len(thetas) == 0:
        print("[warn] no bootstrap replicas (b>=1) found for band plots")
        return
    thetas = np.asarray(thetas, float)

    Q2_ext = np.asarray(getattr(mod, "Q2_exp_ext", getattr(mod, "Q2_exp", [])), float)
    W_ext  = np.asarray(getattr(mod, "W_exp_ext", getattr(mod, "W_exp", [])), float)
    Y_ext  = np.asarray(getattr(mod, "CS_exp_ext", getattr(mod, "CS_exp", [])), float)
    ERR_ext = _make_total_err(mod)

    # Determine Q2 bins from the (original) binned representation, if available
    if hasattr(mod, "Q2_BINS"):
        Q2_bins = np.asarray(mod.Q2_BINS, float)
    else:
        Q2_bins = np.unique(Q2_ext)

    Wlo = float(getattr(mod, "W_MIN", 1.08))
    Whi = float(W_BAND_MAX)
    RES_N = int(getattr(mod, "RES_N", 350))
    Wgrid = np.linspace(Wlo, Whi, RES_N)

    Eref = float(getattr(mod, "DEFAULT_E_BEAM", 10.6))
    p68_lo, p68_hi = BAND_PCTS_68
    p95_lo, p95_hi = BAND_PCTS_95

    for Q2val in Q2_bins:
        eps_grid = np.array([mod.epsilon_from_Q2_W_E(float(Q2val), float(w), Eref) for w in Wgrid], float)
        Q2grid = np.full_like(Wgrid, float(Q2val))

        tot_curves, t_curves, el_curves = [], [], []
        for theta in thetas:
            sigT_meas, sigL_meas = _converted_components_any(mod, Q2grid, Wgrid, eps_grid, theta, Eref)
            tot_curves.append(sigT_meas + eps_grid * sigL_meas)
            t_curves.append(sigT_meas)
            el_curves.append(eps_grid * sigL_meas)

        tot_curves = np.asarray(tot_curves, float)
        t_curves   = np.asarray(t_curves, float)
        el_curves  = np.asarray(el_curves, float)

        # bands
        tot_med, tot_68_lo, tot_68_hi = _percentile_band(tot_curves, p68_lo, p68_hi)
        _,       tot_95_lo, tot_95_hi = _percentile_band(tot_curves, p95_lo, p95_hi)

        t_med,   t_68_lo,   t_68_hi   = _percentile_band(t_curves, p68_lo, p68_hi)
        _,       t_95_lo,   t_95_hi   = _percentile_band(t_curves, p95_lo, p95_hi)

        el_med,  el_68_lo,  el_68_hi  = _percentile_band(el_curves, p68_lo, p68_hi)
        _,       el_95_lo,  el_95_hi  = _percentile_band(el_curves, p95_lo, p95_hi)

        # --- central curve choice ---
        # Prefer the b=0 refit curve if present, so the "central" line matches
        # the deterministic re-fit of the original dataset. Otherwise fall back
        # to the bootstrap pointwise median.
        if theta0 is not None:
            sigT0, sigL0 = _converted_components_any(mod, Q2grid, Wgrid, eps_grid, theta0, Eref)
            tot_c = sigT0 + eps_grid * sigL0
            t_c   = sigT0
            el_c  = eps_grid * sigL0
            lab_total = "total (b=0)"
            lab_t     = r"$\sigma_T$ (b=0)"
            lab_el    = r"$\epsilon\sigma_L$ (b=0)"
        else:
            tot_c = tot_med
            t_c   = t_med
            el_c  = el_med
            lab_total = "total (median)"
            lab_t     = r"$\sigma_T$ (median)"
            lab_el    = r"$\epsilon\sigma_L$ (median)"

        plt.figure(figsize=(6.6, 4.8))

        # 95% first (wider band underneath)
        plt.fill_between(Wgrid, tot_95_lo, tot_95_hi, alpha=0.18, label="total 95% band")
        plt.fill_between(Wgrid, tot_68_lo, tot_68_hi, alpha=0.28, label="total 68% band")

        plt.plot(Wgrid, tot_c, label=lab_total)

        plt.fill_between(Wgrid, t_95_lo, t_95_hi, alpha=0.12, label=r"$\sigma_T$ 95% band")
        plt.fill_between(Wgrid, t_68_lo, t_68_hi, alpha=0.22, label=r"$\sigma_T$ 68% band")
        plt.plot(Wgrid, t_c, label=lab_t)

        plt.fill_between(Wgrid, el_95_lo, el_95_hi, alpha=0.12, label=r"$\epsilon\sigma_L$ 95% band")
        plt.fill_between(Wgrid, el_68_lo, el_68_hi, alpha=0.22, label=r"$\epsilon\sigma_L$ 68% band")
        plt.plot(Wgrid, el_c, label=lab_el)

        # Overlay original data points for this Q2 slice
        # (same convention as in your fit scripts: points are all eps values for the given Q2 bin)
        mask = np.isfinite(Q2_ext) & np.isfinite(W_ext) & np.isfinite(Y_ext) & (np.abs(Q2_ext - float(Q2val)) < 1e-6)
        if np.any(mask):
            wdat = W_ext[mask]
            ydat = Y_ext[mask]
            edat = ERR_ext[mask]
            # keep within plotted W-range
            m2 = (wdat >= Wlo) & (wdat <= Whi) & np.isfinite(edat)
            if np.any(m2):
                plt.errorbar(wdat[m2], ydat[m2], yerr=edat[m2], fmt="o", ms=3.5, elinewidth=1.0, capsize=2, label="data")

        plt.xlabel(r"$W\;[\mathrm{GeV}]$")
        plt.ylabel(r"$\dfrac{\mathrm{d}^2\sigma}{\mathrm{d}W\,\mathrm{d}Q^{2}}\;[\mu\mathrm{b}/\mathrm{GeV}^{3}]$")
        plt.title(rf"$Q^2 = {float(Q2val):.3f}\,\mathrm{{GeV}}^2$")
        plt.legend(frameon=False, fontsize=8, ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"Wband_Q2_{float(Q2val):.3f}.png"), dpi=180)
        plt.close()



def _bootstrap_param_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute bootstrap summary statistics for each free parameter using b>=1 replicas.
    Stores:
      - q05,q16,q84,q95
      - mean, std
      - b0 (reference)
      - err_low_68 = b0 - q16
      - err_up_68  = q84 - b0
      - bias = mean - b0
    """
    keys = FREE_PAR_ORDER
    b0_rec = next((rec for rec in results if int(rec.get("b", -1)) == 0), None)
    b0_vals = b0_rec.get("r_params", {}) if isinstance(b0_rec, dict) else {}

    vals = {k: [] for k in keys}
    for rec in results:
        if int(rec.get("b", -1)) == 0:
            continue
        r = rec.get("r_params", {})
        for k in keys:
            try:
                vals[k].append(float(r[k]))
            except Exception:
                pass

    out: Dict[str, Any] = {}
    for k in keys:
        arr = np.asarray(vals[k], float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        q05, q16, q84, q95 = np.nanpercentile(arr, [5.0, 16.0, 84.0, 95.0]).tolist()
        mean = float(np.nanmean(arr))
        std  = float(np.nanstd(arr, ddof=1)) if arr.size > 1 else float("nan")
        b0   = float(b0_vals.get(k, float("nan")))
        out[k] = dict(
            N=int(arr.size),
            b0=b0,
            mean=mean,
            std=std,
            q05=float(q05), q16=float(q16), q84=float(q84), q95=float(q95),
            err_low_68=float(b0 - q16) if np.isfinite(b0) else float("nan"),
            err_up_68=float(q84 - b0) if np.isfinite(b0) else float("nan"),
            bias=float(mean - b0) if np.isfinite(b0) else float("nan"),
        )
    return out

def main() -> None:
    os.chdir(WORKDIR)
    _ensure_dir(OUTDIR)

    mod = _import_fit_module(FIT_SCRIPT_PATH)
    # Make sure we're really using the FULL (extended) kinematic dataset.
    _sanity_check_kinematics(mod)
    r_start = _read_bestfit_rparams(META_JSON_PATH)

    y0 = np.asarray(mod.CS_exp_ext, float)
    err_tot = _make_total_err(mod)
    rng = np.random.default_rng(SEED)

    results: List[Dict[str, Any]] = []

    # b=0 refit
    best_r0, theta0, info0 = _minuit_refit(mod, y0, err_tot, r_start)
    # Extra diagnostics at the reference point (b=0)
    _sanity_check_chi2_consistency(mod, theta0, y0, err_tot)
    _sanity_check_hiW_contribution(mod, theta0, y0, err_tot, w_split=2.0)
    print("\n=== Bootstrap b=0 (refit on original data; r-fit) ===")
    print("alpha, beta:", best_r0["alpha"], best_r0["beta"])
    print("r:", best_r0["r1"], best_r0["r2"], best_r0["r3"])
    print("rp:", best_r0["rp1"], best_r0["rp2"], best_r0["rp3"])
    print("chi2_total/ndf:", info0["chi2_total_over_ndf"])
    print("chi2_data/ndf :", info0["chi2_data_over_ndf"])
    print("phi_pen/ndf   :", info0["phi_penalty_over_ndf"])
    results.append(dict(b=0, r_params=best_r0, theta_best=theta0, fit_info=info0))

    # b=1..N_BOOT replicas
    for b in range(1, int(N_BOOT)+1):
        yb = rng.normal(loc=y0, scale=err_tot)
        best_rb, theta_b, info_b = _minuit_refit(mod, yb, err_tot, r_start)
        results.append(dict(b=int(b), r_params=best_rb, theta_best=theta_b, fit_info=info_b))
        if (b <= 5) or (b % 50 == 0):
            print(f"[b={b:4d}] chi2_total/ndf={info_b['chi2_total_over_ndf']:.4g}  chi2_data/ndf={info_b['chi2_data_over_ndf']:.4g}  phi/ndf={info_b['phi_penalty_over_ndf']:.4g}")

    out_json = os.path.join(OUTDIR, "bootstrap_results.json")
    with open(out_json, "w") as f:
        json.dump(dict(
            meta_json_source=META_JSON_PATH,
            fit_script=FIT_SCRIPT_PATH,
            N_BOOT=int(N_BOOT),
            SEED=int(SEED),
            BAND_PCTS_68=list(BAND_PCTS_68),
            BAND_PCTS_95=list(BAND_PCTS_95),
            W_BAND_MAX=float(W_BAND_MAX),
            frozen=dict(c1=FROZEN_C1, cp1=FROZEN_CP1, kLT=FROZEN_KLT),
            r_start_from_json=r_start,
            results=results,
            bootstrap_summary=_bootstrap_param_summary(results),
        ), f, indent=2)
    print(f"\n[done] wrote: {out_json}")
    bs = _bootstrap_param_summary(results)
    if bs:
        print("[bootstrap] summary (68% err_low/err_up, std, bias):")
        for k in FREE_PAR_ORDER:
            if k in bs:
                d = bs[k]
                print(f"  {k:>5s}: -{d['err_low_68']:.3g} +{d['err_up_68']:.3g}   std={d['std']:.3g}   bias={d['bias']:.3g}")

    _plot_param_hists(results, os.path.join(OUTDIR, "param_hists"))
    _plot_Wslice_bands(mod, results, os.path.join(OUTDIR, "Wslices_bands"))
    print(f"[done] plots in: {OUTDIR}")

if __name__ == "__main__":
    main()