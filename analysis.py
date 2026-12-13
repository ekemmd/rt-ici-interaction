"""
================================================================================
HYPOTHESIS-GENERATING MULTI-SCALE BAYESIAN SYNTHESIS: RT + ICI RANDOMIZED TRIALS
================================================================================
Generates:
  - 18 standalone 300-DPI figures in `figures/`
  - `data/table1_primary_abscopal_synthesis.csv` (incl. ROPE & prior sensitivity)
  - `data/table2_breast_multiscale_did.csv` (Bliss-Hazard, ARD, & Logit; FE & RE)
  - `data/summary_metrics.json` (auto-synced into index.qmd inline prose)
  - `downloads/rt_ici_manuscript_figures.zip`
================================================================================
"""

from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass
from typing import List, Optional, Tuple

import matplotlib
if os.environ.get("CI") or not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import xarray as xr
from scipy.stats import binom, gaussian_kde, rankdata

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 1.0,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "axes.labelsize": 11.0,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "legend.fontsize": 9.1,
    "xtick.color": "#1e293b",
    "ytick.color": "#1e293b",
    "text.color": "#0f172a",
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.8,
})

DRAWS = 1500
TUNE = 1500
CHAINS = 4
S_EXACT = CHAINS * DRAWS
SEED = 2026

FIG_DIR, DATA_DIR, DL_DIR = "figures", "data", "downloads"
for _d in (FIG_DIR, DATA_DIR, DL_DIR):
    os.makedirs(_d, exist_ok=True)

SAVED_FILES: List[str] = []


# ==============================================================================
# 1. NUMERIC & PLOTTING HELPERS
# ==============================================================================
def logit_np(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def bliss_hazard_np(p: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(1.0 - p, 1e-9, 1.0))


def reflected_kde_01(draws: np.ndarray, grid: np.ndarray, bw_adjust: float = 1.15) -> np.ndarray:
    arr = np.clip(np.asarray(draws, dtype=float).ravel(), 0.0, 1.0)
    reflected = np.concatenate([-arr, arr, 2.0 - arr])
    kd = gaussian_kde(reflected)
    kd.set_bandwidth(kd.factor * bw_adjust)
    return 3.0 * kd(grid)


def add_header(fig, title: str, subtitle: str):
    fig.text(0.025, 0.962, title, fontsize=13.4, fontweight="bold", ha="left", va="top", color="#0f172a")
    fig.text(0.025, 0.910, subtitle, fontsize=9.5, ha="left", va="top", color="#475569")


def save_and_show(fig, filename: str):
    path = os.path.join(FIG_DIR, filename)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    SAVED_FILES.append(path)
    if not os.environ.get("CI"):
        plt.show()
    plt.close(fig)


def style_axes(ax, grid_axis: str = "x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="-", alpha=0.65, zorder=0)
    ax.set_axisbelow(True)


def draw_halfeye(
    ax, draws: np.ndarray, y: float, color: str, height: float = 0.60,
    log_scale: bool = False, fill_alpha: float = 0.30, is_summary: bool = False,
    linestyle: str = "-", bw_adjust: float = 1.15,
):
    arr = np.asarray(draws, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if log_scale:
        arr = arr[arr > 0]
        x_eval = np.log(arr)
    else:
        x_eval = arr

    lo95, lo66, med, hi66, hi95 = np.percentile(x_eval, [2.5, 17.0, 50.0, 83.0, 97.5])
    q_lo, q_hi = np.percentile(x_eval, [0.4, 99.6])
    grid = np.linspace(q_lo, q_hi, 240)

    kde = gaussian_kde(x_eval)
    kde.set_bandwidth(kde.factor * bw_adjust)
    dens = kde(grid)
    dens = dens / (dens.max() + 1e-12) * height

    x_plot = np.exp(grid) if log_scale else grid
    pts = np.exp([lo95, lo66, med, hi66, hi95]) if log_scale else [lo95, lo66, med, hi66, hi95]

    ax.fill_between(x_plot, y, y + dens, color=color, alpha=fill_alpha, lw=0, zorder=2)
    ax.plot(x_plot, y + dens, color=color, lw=1.4 if is_summary else 1.0, ls=linestyle, alpha=0.95, zorder=3)
    ax.plot([pts[0], pts[4]], [y, y], color=color, lw=1.8 if is_summary else 1.4, solid_capstyle="round", zorder=4)
    ax.plot([pts[1], pts[3]], [y, y], color=color, lw=4.8 if is_summary else 3.8, solid_capstyle="round", zorder=5)
    ax.plot(
        pts[2], y, marker="D" if is_summary else "o",
        markersize=7.4 if is_summary else 5.8,
        color="white", markeredgecolor=color, markeredgewidth=2.1, zorder=6,
    )


def draw_lineribbon(ax, x_grid: np.ndarray, y_draws_2d: np.ndarray, color: str, label: str, interval_suffix: str = "(50/80/95% CrI)"):
    q025, q10, q25, q50, q75, q90, q975 = np.percentile(y_draws_2d, [2.5, 10, 25, 50, 75, 90, 97.5], axis=0)
    ax.fill_between(x_grid, q025, q975, color=color, alpha=0.11, lw=0)
    ax.fill_between(x_grid, q10, q90, color=color, alpha=0.19, lw=0)
    ax.fill_between(x_grid, q25, q75, color=color, alpha=0.30, lw=0)
    ax.plot(x_grid, q50, color=color, lw=2.5, label=f"{label} {interval_suffix}".strip())


def diag_metrics(idata: az.InferenceData) -> dict:
    return {
        "div": int(idata.sample_stats["diverging"].sum()),
        "rhat": float(np.nanmax(az.rhat(idata).to_array().values)),
        "bess": float(np.nanmin(az.ess(idata, method="bulk").to_array().values)),
        "tess": float(np.nanmin(az.ess(idata, method="tail").to_array().values)),
        "bfmi": float(np.min(az.bfmi(idata))),
    }


def diag_str(idata: az.InferenceData) -> str:
    d = diag_metrics(idata)
    return f"div={d['div']} | max R-hat={d['rhat']:.3f} | min Bulk ESS={d['bess']:.0f} | min Tail ESS={d['tess']:.0f} | min E-BFMI={d['bfmi']:.2f}"


def compute_pareto_k(idata: az.InferenceData) -> np.ndarray:
    ll_tot = idata.log_likelihood["k0_obs"] + idata.log_likelihood["k1_obs"]
    idata_ll = az.InferenceData(
        posterior=idata.posterior,
        log_likelihood=xr.Dataset({"tot": ll_tot}),
    )
    res = az.loo(idata_ll, pointwise=True, var_name="tot")
    return np.asarray(res.pareto_k)


# ==============================================================================
# 2. DATA & BAYESIAN MODELS
# ==============================================================================
@dataclass(frozen=True)
class BinaryRCT:
    name: str
    short_name: str
    k0: int
    n0: int
    k1: int
    n1: int
    comparative: bool = True
    ici_naive_nsclc: int = 0


def get_abscopal_trials() -> List[BinaryRCT]:
    return [
        BinaryRCT("PEMBRO-RT (NSCLC)",             "PEMBRO-RT",   7, 40, 13, 36, True,  1),
        BinaryRCT("MDACC (NSCLC)",                 "MDACC",       8, 36, 17, 36, True,  1),
        BinaryRCT("CHEERS (Basket)",               "CHEERS",     11, 52, 13, 47, True,  0),
        BinaryRCT("McBride (HNSCC)",               "McBride",    10, 29,  9, 31, True,  0),
        BinaryRCT("Schoenfeld (Refractory NSCLC)", "Schoenfeld",  3, 26,  3, 26, True,  0),
        BinaryRCT("TONIC (TNBC, Phase II)",        "TONIC",       2, 12,  1, 12, False, 0),
        BinaryRCT("Pakkala (SCLC, Phase II)",      "Pakkala",     0,  8,  2,  7, False, 0),
    ]


def sample_unpooled_exact_conjugate(trials: List[BinaryRCT]) -> Tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(SEED)
    rows, or_map = [], {}
    for t in trials:
        p0 = rng.beta(t.k0 + 0.5, t.n0 - t.k0 + 0.5, size=S_EXACT)
        p1 = rng.beta(t.k1 + 0.5, t.n1 - t.k1 + 0.5, size=S_EXACT)
        or_d = np.exp(logit_np(p1) - logit_np(p0))
        or_map[t.name] = or_d
        lo, med, hi = np.percentile(or_d, [2.5, 50, 97.5])
        rows.append({
            "study": t.name, "ctrl": f"{t.k0}/{t.n0}", "combo": f"{t.k1}/{t.n1}",
            "OR_med": med, "OR_lo95": lo, "OR_hi95": hi, "P_gt1": float(np.mean(or_d > 1.0)),
        })
    return pd.DataFrame(rows), or_map


def fit_binomial_meta(
    trials: List[BinaryRCT],
    fixed_effect: bool = False,
    covariate: Optional[np.ndarray] = None,
    tau_prior: str = "halfnormal",
    tau_scale: float = 0.75,
    mu_scale: float = 1.5,
    with_full_workflow: bool = False,
) -> az.InferenceData:
    J = len(trials)
    k0 = np.array([t.k0 for t in trials], dtype=int)
    n0 = np.array([t.n0 for t in trials], dtype=int)
    k1 = np.array([t.k1 for t in trials], dtype=int)
    n1 = np.array([t.n1 for t in trials], dtype=int)

    coords = {"study": [t.name for t in trials]}
    with pm.Model(coords=coords):
        alpha = pm.Normal("alpha", 0.0, 1.5, shape=J, dims="study")
        mu = pm.Normal("mu", 0.0, mu_scale)

        if covariate is not None:
            beta = pm.Normal("beta", 0.0, 1.5)
            lin = mu + beta * np.asarray(covariate, dtype=float)
            pm.Deterministic("mu_x0", mu)
            pm.Deterministic("mu_x1", mu + beta)
        else:
            lin = mu

        if fixed_effect:
            delta = pm.Deterministic("delta", pm.math.ones(J) * lin, dims="study")
        else:
            if tau_prior == "halfnormal":
                tau = pm.HalfNormal("tau", tau_scale)
            elif tau_prior == "halfcauchy":
                tau = pm.HalfCauchy("tau", tau_scale)
            elif tau_prior == "lognormal":
                # Empirical meta-analytic prior (Turner-like: median tau ~ 0.30)
                tau = pm.LogNormal("tau", -1.2, 0.7)
            else:
                raise ValueError(f"Unknown tau_prior: {tau_prior}")
            delta = pm.Deterministic("delta", lin + tau * pm.Normal("z", 0.0, 1.0, shape=J), dims="study")

        pm.Deterministic("OR_mu", pm.math.exp(mu))
        pm.Deterministic("p0_hat", pm.math.sigmoid(alpha), dims="study")
        pm.Deterministic("p1_hat", pm.math.sigmoid(alpha + delta), dims="study")

        # True POPULATION-MEAN Bliss-Hazard & ARD add-on effects evaluated at mean baseline alpha_bar
        # (Fixes previous bug that averaged finite-sample study effects instead of population mu)
        alpha_bar = alpha.mean()
        pm.Deterministic("h_bliss_pop", pm.math.log1pexp(alpha_bar + mu) - pm.math.log1pexp(alpha_bar))
        pm.Deterministic("ard_pop_pp", (pm.math.sigmoid(alpha_bar + mu) - pm.math.sigmoid(alpha_bar)) * 100.0)

        pm.Binomial("k0_obs", n=n0, logit_p=alpha, observed=k0, dims="study")
        pm.Binomial("k1_obs", n=n1, logit_p=alpha + delta, observed=k1, dims="study")

        idata = pm.sample(
            draws=DRAWS, tune=TUNE, chains=CHAINS, target_accept=0.98,
            random_seed=SEED, progressbar=False,
        )
        pm.compute_log_likelihood(idata, var_names=["k0_obs", "k1_obs"], progressbar=False)
        if with_full_workflow:
            idata.extend(pm.sample_prior_predictive(draws=2000, random_seed=SEED))
            pm.sample_posterior_predictive(
                idata, var_names=["k0_obs", "k1_obs"],
                extend_inferencedata=True, random_seed=SEED, progressbar=False,
            )
    return idata


def summarize_meta_draws(
    label: str,
    idata: az.InferenceData,
    mu_var: str = "mu",
    fixed_effect: bool = False,
) -> dict:
    post = idata.posterior
    mu_arr = post[mu_var].values.ravel()
    or_arr = np.exp(mu_arr)
    rng = np.random.default_rng(SEED)

    if fixed_effect:
        tau_med, tau_lo, tau_hi = 0.0, 0.0, 0.0
        pred_or = or_arr
    else:
        tau = post["tau"].values.ravel()
        tau_lo, tau_med, tau_hi = np.percentile(tau, [2.5, 50, 97.5])
        pred_or = np.exp(rng.normal(mu_arr, tau))

    pk = compute_pareto_k(idata)
    lo, med, hi = np.percentile(or_arr, [2.5, 50, 97.5])
    p_lo, p_hi = np.percentile(pred_or, [2.5, 97.5])

    # Population-mean Bliss-Hazard & ARD (for mu_var == "mu")
    if mu_var == "mu":
        hb = post["h_bliss_pop"].values.ravel()
        ard = post["ard_pop_pp"].values.ravel()
        hb_lo, hb_med, hb_hi = np.percentile(hb, [2.5, 50, 97.5])
        ard_lo, ard_med, ard_hi = np.percentile(ard, [2.5, 50, 97.5])
        p_hb_gt0 = float(np.mean(hb > 0))
    else:
        hb_lo = hb_med = hb_hi = ard_lo = ard_med = ard_hi = p_hb_gt0 = np.nan

    row = {
        "model": label, "J": idata.posterior.sizes["study"],
        "OR_med": float(med), "OR_lo95": float(lo), "OR_hi95": float(hi),
        "P_OR_gt1": float(np.mean(or_arr > 1.0)),
        "P_gt_ROPE": float(np.mean(or_arr > 1.25)),
        "P_in_ROPE": float(np.mean((or_arr >= 0.80) & (or_arr <= 1.25))),
        "P_lt_ROPE": float(np.mean(or_arr < 0.80)),
        "Pred95_lo": float(p_lo), "Pred95_hi": float(p_hi),
        "Pred_P_gt1": float(np.mean(pred_or > 1.0)),
        "h_bliss_med": float(hb_med), "h_bliss_lo95": float(hb_lo), "h_bliss_hi95": float(hb_hi),
        "P_bliss_gt0": p_hb_gt0,
        "ard_pp_med": float(ard_med), "ard_pp_lo95": float(ard_lo), "ard_pp_hi95": float(ard_hi),
        "tau_med": float(tau_med), "tau_lo95": float(tau_lo), "tau_hi95": float(tau_hi),
        "pk_gt07": int((pk > 0.7).sum()),
        "beta_med": np.nan, "P_beta_gt0": np.nan, "diag": diag_str(idata),
    }
    if "beta" in post:
        b = post["beta"].values.ravel()
        row["beta_med"] = float(np.median(b))
        row["P_beta_gt0"] = float(np.mean(b > 0))
    return row


def fit_breast_3rct_multiscale(
    label: str,
    trials: List[Tuple[str, int, int, int, int, int]],
    tau_scale: Optional[float] = 0.35,
    tau_bliss_sd: float = 0.0,
    tau_ard_sd: float = 0.0,
) -> Tuple[dict, az.InferenceData, dict]:
    """Multi-scale Breast 3-RCT DiD propagating cross-trial heterogeneity
    explicitly onto ALL THREE scales (Logit OR, Bliss-Hazard, and ARD).
    - tau_scale = None / tau_bliss_sd = 0 / tau_ard_sd = 0 => Fixed-Effect (tau=0).
    - Positive tau_* propagates cross-trial discrepancy honestly across scales.
    """
    J = len(trials)
    k0 = np.array([t[1] for t in trials], dtype=int)
    n0 = np.array([t[2] for t in trials], dtype=int)
    k1 = np.array([t[3] for t in trials], dtype=int)
    n1 = np.array([t[4] for t in trials], dtype=int)
    is_rt = np.array([t[5] for t in trials], dtype=float)
    rt_idx = int(np.where(is_rt == 1.0)[0][0])
    nort_idxs = [i for i in range(J) if i != rt_idx]

    coords = {"study": [t[0] for t in trials]}
    with pm.Model(coords=coords):
        alpha = pm.Normal("alpha", -1.5, 2.0, shape=J, dims="study")
        mu_nort = pm.Normal("mu_nort", 0.0, 1.5)
        theta_did = pm.Normal("theta_did", 0.0, 1.5)

        if tau_scale is None:
            delta = pm.Deterministic("delta", mu_nort + theta_did * is_rt, dims="study")
        else:
            tau = pm.HalfNormal("tau_trial", tau_scale)
            delta = pm.Deterministic(
                "delta",
                mu_nort + theta_did * is_rt + tau * pm.Normal("z", 0.0, 1.0, shape=J),
                dims="study",
            )

        pm.Deterministic("OR_did", pm.math.exp(theta_did))
        pm.Binomial("k0_obs", n=n0, logit_p=alpha, observed=k0, dims="study")
        pm.Binomial("k1_obs", n=n1, logit_p=alpha + delta, observed=k1, dims="study")

        idata = pm.sample(
            draws=DRAWS, tune=TUNE, chains=CHAINS, target_accept=0.98,
            random_seed=SEED, progressbar=False,
        )

    # Exact Jeffreys Beta-Binomial arms for native Bliss-Hazard & ARD DiD
    rng = np.random.default_rng(SEED)
    p0_ud = rng.beta(k0 + 0.5, n0 - k0 + 0.5, size=(S_EXACT, J))
    p1_ud = rng.beta(k1 + 0.5, n1 - k1 + 0.5, size=(S_EXACT, J))

    # 1) Native Bliss-Hazard DiD (with optional cross-trial heterogeneity propagation!)
    h_u = bliss_hazard_np(p1_ud) - bliss_hazard_np(p0_ud)
    h_nort_u = h_u[:, nort_idxs].mean(axis=1)
    h_rt_u = h_u[:, rt_idx]
    i_bliss = h_rt_u - h_nort_u
    if tau_bliss_sd > 0.0:
        tau_bh_draw = np.abs(rng.normal(0.0, tau_bliss_sd, size=S_EXACT))
        i_bliss = i_bliss + rng.normal(0.0, tau_bh_draw)

    p11_bliss_pred = 1.0 - (1.0 - p0_ud[:, rt_idx]) * np.exp(-h_nort_u)
    ex_bliss_pp = (p1_ud[:, rt_idx] - p11_bliss_pred) * 100.0

    # 2) Native Additive Risk Difference (ARD) DiD (Rothman / VanderWeele sufficient-cause scale)
    ard_u = (p1_ud - p0_ud) * 100.0
    i_ard_pp = ard_u[:, rt_idx] - ard_u[:, nort_idxs].mean(axis=1)
    if tau_ard_sd > 0.0:
        tau_a_draw = np.abs(rng.normal(0.0, tau_ard_sd, size=S_EXACT))
        i_ard_pp = i_ard_pp + rng.normal(0.0, tau_a_draw)

    post = idata.posterior
    th = post["theta_did"].values.ravel()
    lo_o, med_o, hi_o = np.percentile(post["OR_did"].values.ravel(), [2.5, 50, 97.5])
    lo_h, med_h, hi_h = np.percentile(i_bliss, [2.5, 50, 97.5])
    lo_eb, med_eb, hi_eb = np.percentile(ex_bliss_pp, [2.5, 50, 97.5])
    lo_a, med_a, hi_a = np.percentile(i_ard_pp, [2.5, 50, 97.5])

    row = {
        "spec": label, "J": J,
        "I_BlissH_med": float(med_h), "I_BlissH_lo95": float(lo_h), "I_BlissH_hi95": float(hi_h),
        "P_BlissH_gt0": float(np.mean(i_bliss > 0.0)),
        "ExBliss_pp_med": float(med_eb), "ExBliss_pp_lo95": float(lo_eb), "ExBliss_pp_hi95": float(hi_eb),
        "I_ARD_pp_med": float(med_a), "I_ARD_pp_lo95": float(lo_a), "I_ARD_pp_hi95": float(hi_a),
        "P_ARD_gt0": float(np.mean(i_ard_pp > 0.0)),
        "OR_did_med": float(med_o), "OR_did_lo95": float(lo_o), "OR_did_hi95": float(hi_o),
        "P_Logit_gt0": float(np.mean(th > 0.0)),
        "diag": diag_str(idata),
    }
    return row, idata, {"I_bliss": i_bliss, "I_ard_pp": i_ard_pp, "ex_bliss_pp": ex_bliss_pp}


def sample_rectal_exact_conjugate() -> dict:
    rng = np.random.default_rng(SEED)

    def beta_pair(k0, n0, k1, n1):
        p0 = rng.beta(k0 + 0.5, n0 - k0 + 0.5, size=S_EXACT)
        p1 = rng.beta(k1 + 0.5, n1 - k1 + 0.5, size=S_EXACT)
        return p0, p1, np.exp(logit_np(p1) - logit_np(p0))

    p10_p, p11_sp, or_st2_pcr = beta_pair(48, 247, 88, 211)
    _, _, or_st2_cr = beta_pair(78, 291, 150, 289)
    p01_p, p11_tp, or_tor_pcr = beta_pair(19, 58, 23, 52)
    _, _, or_tor_cr = beta_pair(26, 70, 48, 78)
    _, _, or_sp1_pcr = beta_pair(16, 49, 29, 49)
    _, _, or_nrg_pcr = beta_pair(20, 68, 22, 69)

    # Formal cross-trial contrast: SCRT (STELLAR II pCR) vs LCRT (NRG-GI002 pCR) Ratio of ORs
    ror_st2_nrg = or_st2_pcr / or_nrg_pcr

    p11_comb = (211.0 * p11_sp + 52.0 * p11_tp) / 263.0
    p00_grid = np.linspace(0.04, 0.17, 27)
    p00_safe = np.minimum(p00_grid[None, :], np.minimum(p10_p, p01_p)[:, None] - 0.005)

    i_bliss_h = (bliss_hazard_np(p11_comb)[:, None] - bliss_hazard_np(p10_p)[:, None]) - (
        bliss_hazard_np(p01_p)[:, None] - bliss_hazard_np(p00_safe)
    )
    i_ard_pp = (p11_comb[:, None] - p10_p[:, None] - p01_p[:, None] + p00_safe) * 100.0
    theta_logit = (logit_np(p11_comb)[:, None] - logit_np(p10_p)[:, None]) - (
        logit_np(p01_p)[:, None] - logit_np(p00_safe)
    )

    return {
        "or_st2_cr": or_st2_cr, "or_st2_pcr": or_st2_pcr,
        "or_sp1_pcr": or_sp1_pcr, "or_tor_cr": or_tor_cr,
        "or_tor_pcr": or_tor_pcr, "or_nrg_pcr": or_nrg_pcr,
        "ror_st2_nrg": ror_st2_nrg,
        "p00_grid": p00_grid, "i_bliss_h": i_bliss_h,
        "i_ard_pp": i_ard_pp, "theta_logit": theta_logit,
    }


def sample_altorki_exact_conjugate() -> dict:
    rng = np.random.default_rng(SEED)
    return {
        "p01_mpr": rng.beta(2 + 0.5, 28 + 0.5, size=S_EXACT),
        "p11_mpr": rng.beta(16 + 0.5, 14 + 0.5, size=S_EXACT),
        "p01_pcr": rng.beta(0 + 0.5, 30 + 0.5, size=S_EXACT),
        "p11_pcr": rng.beta(8 + 0.5, 22 + 0.5, size=S_EXACT),
        "pmis_mpr": rng.beta(22 + 0.5, 13 + 0.5, size=S_EXACT),
    }


# ==============================================================================
# 3. MAIN EXECUTION + 18 FIGURES + AUTO-SYNCED JSON METRICS
# ==============================================================================
if __name__ == "__main__":
    absc7 = get_abscopal_trials()
    comp5 = [t for t in absc7 if t.comparative]
    unp7_df, unp7_or = sample_unpooled_exact_conjugate(absc7)

    # Primary & Pre-Specified Sensitivities (including tau & mu prior sensitivity!)
    id_primary = fit_binomial_meta(comp5, fixed_effect=False, tau_prior="halfnormal", tau_scale=0.75, mu_scale=1.5, with_full_workflow=True)
    id_fe5     = fit_binomial_meta(comp5, fixed_effect=True)
    id_hn05    = fit_binomial_meta(comp5, fixed_effect=False, tau_prior="halfnormal", tau_scale=0.50)
    id_hc05    = fit_binomial_meta(comp5, fixed_effect=False, tau_prior="halfcauchy", tau_scale=0.50)
    id_ln_emp  = fit_binomial_meta(comp5, fixed_effect=False, tau_prior="lognormal")
    id_mu075   = fit_binomial_meta(comp5, fixed_effect=False, tau_prior="halfnormal", tau_scale=0.75, mu_scale=0.75)
    id_j7      = fit_binomial_meta(absc7, fixed_effect=False, tau_prior="halfnormal", tau_scale=0.75)
    id_expl    = fit_binomial_meta(
        comp5, fixed_effect=False,
        covariate=np.array([t.ici_naive_nsclc for t in comp5]), tau_scale=0.75,
    )

    p_rows = [
        summarize_meta_draws("Primary RE (J=5; tau~HN 0.75)",         id_primary, "mu",    False),
        summarize_meta_draws("Sensitivity: Fixed-Effect (J=5)",       id_fe5,     "mu",    True),
        summarize_meta_draws("Sensitivity: tau ~ HN(0.50)",           id_hn05,    "mu",    False),
        summarize_meta_draws("Sensitivity: tau ~ HalfCauchy(0.50)",   id_hc05,    "mu",    False),
        summarize_meta_draws("Sensitivity: Empirical tau ~ LN(-1.2)", id_ln_emp,  "mu",    False),
        summarize_meta_draws("Sensitivity: Tighter mu ~ N(0, 0.75)",  id_mu075,   "mu",    False),
        summarize_meta_draws("Sensitivity: All Randomized (J=7)",     id_j7,      "mu",    False),
        summarize_meta_draws("Exploratory: Other / Refractory (x=0)", id_expl,    "mu_x0", False),
        summarize_meta_draws("Exploratory: ICI-Naive NSCLC (x=1)",    id_expl,    "mu_x1", False),
    ]
    loso_rows, loso_draws = [], {}
    for j, t in enumerate(comp5):
        id_l = fit_binomial_meta([x for i, x in enumerate(comp5) if i != j])
        lbl = f"Excluding {t.name}"
        loso_rows.append(summarize_meta_draws(lbl, id_l, "mu", False))
        loso_draws[lbl] = id_l.posterior["OR_mu"].values.ravel()

    t1_path = os.path.join(DATA_DIR, "table1_primary_abscopal_synthesis.csv")
    pd.DataFrame(p_rows + loso_rows).to_csv(t1_path, index=False)
    SAVED_FILES.append(t1_path)

    # --- SECONDARY 1: BREAST 3-RCT MULTI-SCALE DiD (FE & RE ACROSS ALL 3 SCALES) ---
    itt_arm2 = [("CheckMate 7FL", 35, 253, 63, 257, 0), ("KEYNOTE-756", 100, 643, 154, 635, 0), ("Neo-CheckRay Arm 2", 8, 48, 15, 51, 1)]
    neg_arm2 = [("CheckMate 7FL SP142−", 16, 150, 22, 155, 0), ("KEYNOTE-756 CPS<1", 4, 154, 11, 153, 0), ("Neo-CheckRay PD-L1− Arm 2", 1, 29, 9, 32, 1)]
    neg_arm23 = [("CheckMate 7FL SP142−", 16, 150, 22, 155, 0), ("KEYNOTE-756 CPS<1", 4, 154, 11, 153, 0), ("Neo-CheckRay PD-L1− Arms 2+3", 1, 29, 18, 62, 1)]

    b_rows, b_idatas, b_extras = [], {}, {}
    for lbl, sub, ts, tbh, tard in [
        ("ITT — 3-RCT RE (0.35), Arm 2",        itt_arm2,  0.35, 0.08, 6.0),
        ("PD-L1− — 3-RCT FE (tau=0), Arm 2",    neg_arm2,  None, 0.00, 0.0),
        ("PD-L1− — 3-RCT RE (0.35), Arm 2",     neg_arm2,  0.35, 0.08, 6.0),
        ("PD-L1− — 3-RCT RE (0.75), Arm 2",     neg_arm2,  0.75, 0.16, 12.0),
        ("PD-L1− — 3-RCT RE (0.35), Arms 2+3",  neg_arm23, 0.35, 0.08, 6.0),
        ("PD-L1− — vs CheckMate 7FL (FE)",      [neg_arm2[0], neg_arm2[2]], None, 0.00, 0.0),
        ("PD-L1− — vs KEYNOTE-756 (FE)",        [neg_arm2[1], neg_arm2[2]], None, 0.00, 0.0),
    ]:
        r, id_b, ext_b = fit_breast_3rct_multiscale(lbl, sub, tau_scale=ts, tau_bliss_sd=tbh, tau_ard_sd=tard)
        b_rows.append(r); b_idatas[lbl] = id_b; b_extras[lbl] = ext_b

    t2_path = os.path.join(DATA_DIR, "table2_breast_multiscale_did.csv")
    pd.DataFrame(b_rows).to_csv(t2_path, index=False)
    SAVED_FILES.append(t2_path)

    # --- SECONDARY 2 & 3 ---
    rect = sample_rectal_exact_conjugate()
    alt_post = sample_altorki_exact_conjugate()

    # ==========================================================================
    # EXPORT EXACT JSON METRICS SO PROSE & TABLES CAN NEVER DISAGREE
    # ==========================================================================
    r_prim = p_rows[0]
    r_fe   = p_rows[1]
    r_j7   = p_rows[6]
    r_oth  = p_rows[7]
    r_nsc  = p_rows[8]
    r_drop_pembro = loso_rows[0]
    r_drop_mdacc  = loso_rows[1]

    b_itt  = b_rows[0]
    b_nfe  = b_rows[1]
    b_nre3 = b_rows[2]
    b_nre7 = b_rows[3]
    b_n23  = b_rows[4]
    b_cm7  = b_rows[5]
    b_kn7  = b_rows[6]

    dm = diag_metrics(id_primary)
    bfmis = az.bfmi(id_primary)
    check_vars = ["mu", "tau", "alpha", "delta"]
    rhat_ds = az.rhat(id_primary, var_names=check_vars)
    bess_ds = az.ess(id_primary, var_names=check_vars, method="bulk")
    tess_ds = az.ess(id_primary, var_names=check_vars, method="tail")
    mcse_ds = az.mcse(id_primary, var_names=check_vars, method="mean")

    p_labels, b_vals, t_vals, rh_vals, ms_vals = [], [], [], [], []
    for v in check_vars:
        arr_v = id_primary.posterior[v].values
        if arr_v.ndim == 2:
            p_labels.append(r"Population Mean ($\mu$)" if v == "mu" else r"Heterogeneity ($\tau$)")
            b_vals.append(float(bess_ds[v].values)); t_vals.append(float(tess_ds[v].values))
            rh_vals.append(float(rhat_ds[v].values)); ms_vals.append(float(mcse_ds[v].values) / float(arr_v.std()))
        else:
            sym = r"\alpha" if v == "alpha" else r"\delta"
            for j, st in enumerate(comp5):
                p_labels.append(rf"${sym}_{j+1}$ ({st.short_name})")
                b_vals.append(float(bess_ds[v].values[j])); t_vals.append(float(tess_ds[v].values[j]))
                rh_vals.append(float(rhat_ds[v].values[j])); ms_vals.append(float(mcse_ds[v].values[j]) / float(arr_v[:, :, j].std()))

    # Altorki exact crossing thresholds
    grid_alt = np.linspace(0.0, 0.70, 71)
    ibh_m = bliss_hazard_np(alt_post["p11_mpr"])[:, None] - bliss_hazard_np(grid_alt)[None, :] - bliss_hazard_np(alt_post["p01_mpr"])[:, None]
    ibh_p = bliss_hazard_np(alt_post["p11_pcr"])[:, None] - bliss_hazard_np(grid_alt)[None, :] - bliss_hazard_np(alt_post["p01_pcr"])[:, None]
    mpr_p95_max = float(grid_alt[np.where(np.percentile(ibh_m, 2.5, axis=0) > 0)[0][-1]] * 100)
    mpr_med_cross = float(grid_alt[np.argmin(np.abs(np.median(ibh_m, axis=0)))] * 100)
    pcr_p95_max = float(grid_alt[np.where(np.percentile(ibh_p, 2.5, axis=0) > 0)[0][-1]] * 100)
    pcr_med_cross = float(grid_alt[np.argmin(np.abs(np.median(ibh_p, axis=0)))] * 100)

    # Rectal FOWARC 6.6% index & SCRT-vs-LCRT ROR
    idx_fow = int(np.argmin(np.abs(rect["p00_grid"] - 0.066)))
    ror_lo, ror_med, ror_hi = np.percentile(rect["ror_st2_nrg"], [2.5, 50, 97.5])
    st2_lo, st2_med, st2_hi = np.percentile(rect["or_st2_pcr"], [2.5, 50, 97.5])
    sp1_lo, sp1_med, sp1_hi = np.percentile(rect["or_sp1_pcr"], [2.5, 50, 97.5])
    tor_cr_lo, tor_cr_med, tor_cr_hi = np.percentile(rect["or_tor_cr"], [2.5, 50, 97.5])
    tor_p_lo, tor_p_med, tor_p_hi = np.percentile(rect["or_tor_pcr"], [2.5, 50, 97.5])
    nrg_lo, nrg_med, nrg_hi = np.percentile(rect["or_nrg_pcr"], [2.5, 50, 97.5])

    # Primary Bliss stress test at 2% RT-alone
    h_prim_pop = id_primary.posterior["h_bliss_pop"].values.ravel()
    h_2pct = h_prim_pop - bliss_hazard_np(np.array([0.02]))[0]
    h_5pct = h_prim_pop - bliss_hazard_np(np.array([0.05]))[0]

    M = {
        "prim_or": f"{r_prim['OR_med']:.2f}",
        "prim_or_cri": f"{r_prim['OR_lo95']:.2f}–{r_prim['OR_hi95']:.2f}",
        "prim_pr_gt1": f"{r_prim['P_OR_gt1']*100:.1f}%",
        "prim_pr_gt_rope": f"{r_prim['P_gt_ROPE']*100:.1f}%",
        "prim_pr_in_rope": f"{r_prim['P_in_ROPE']*100:.1f}%",
        "prim_pr_lt_rope": f"{r_prim['P_lt_ROPE']*100:.1f}%",
        "prim_pred_cri": f"{r_prim['Pred95_lo']:.2f}–{r_prim['Pred95_hi']:.2f}",
        "prim_pred_pr_gt1": f"{r_prim['Pred_P_gt1']*100:.0f}%",
        "prim_tau": f"{r_prim['tau_med']:.2f}",
        "prim_tau_cri": f"{r_prim['tau_lo95']:.2f}–{r_prim['tau_hi95']:.2f}",
        "prim_bh": f"{r_prim['h_bliss_med']:+.3f}",
        "prim_bh_cri": f"{r_prim['h_bliss_lo95']:+.3f} to {r_prim['h_bliss_hi95']:+.3f}",
        "prim_bh_pr": f"{r_prim['P_bliss_gt0']*100:.1f}%",
        "prim_bh2_med": f"{np.median(h_2pct):+.3f}",
        "prim_bh2_pr": f"{np.mean(h_2pct > 0)*100:.0f}%",
        "prim_bh5_med": f"{np.median(h_5pct):+.3f}",
        "prim_bh5_pr": f"{np.mean(h_5pct > 0)*100:.0f}%",
        "prim_ard": f"{r_prim['ard_pp_med']:+.1f} pp",
        "prim_ard_cri": f"{r_prim['ard_pp_lo95']:+.1f} to {r_prim['ard_pp_hi95']:+.1f} pp",
        "fe_or": f"{r_fe['OR_med']:.2f}",
        "fe_or_cri": f"{r_fe['OR_lo95']:.2f}–{r_fe['OR_hi95']:.2f}",
        "fe_pr_gt1": f"{r_fe['P_OR_gt1']*100:.1f}%",
        "j7_or": f"{r_j7['OR_med']:.2f}",
        "j7_or_cri": f"{r_j7['OR_lo95']:.2f}–{r_j7['OR_hi95']:.2f}",
        "j7_pr_gt1": f"{r_j7['P_OR_gt1']*100:.1f}%",
        "loso_mdacc_or": f"{r_drop_mdacc['OR_med']:.2f}",
        "loso_mdacc_cri": f"{r_drop_mdacc['OR_lo95']:.2f}–{r_drop_mdacc['OR_hi95']:.2f}",
        "loso_mdacc_pr": f"{r_drop_mdacc['P_OR_gt1']*100:.1f}%",
        "loso_pembro_or": f"{r_drop_pembro['OR_med']:.2f}",
        "loso_pembro_cri": f"{r_drop_pembro['OR_lo95']:.2f}–{r_drop_pembro['OR_hi95']:.2f}",
        "loso_pembro_pr": f"{r_drop_pembro['P_OR_gt1']*100:.1f}%",
        "expl_nsclc_or": f"{r_nsc['OR_med']:.2f}",
        "expl_nsclc_cri": f"{r_nsc['OR_lo95']:.2f}–{r_nsc['OR_hi95']:.2f}",
        "expl_nsclc_pr": f"{r_nsc['P_OR_gt1']*100:.1f}%",
        "expl_oth_or": f"{r_oth['OR_med']:.2f}",
        "expl_oth_cri": f"{r_oth['OR_lo95']:.2f}–{r_oth['OR_hi95']:.2f}",
        "expl_oth_pr": f"{r_oth['P_OR_gt1']*100:.1f}%",
        "expl_beta_pr": f"{r_nsc['P_beta_gt0']*100:.1f}%",
        "expl_tau": f"{r_nsc['tau_med']:.2f}",
        "br_itt_bh": f"{b_itt['I_BlissH_med']:+.3f}",
        "br_itt_bh_cri": f"{b_itt['I_BlissH_lo95']:+.2f} to {b_itt['I_BlissH_hi95']:+.2f}",
        "br_itt_bh_pr": f"{b_itt['P_BlissH_gt0']*100:.1f}%",
        "br_itt_ard": f"{b_itt['I_ARD_pp_med']:+.1f} pp",
        "br_itt_or": f"{b_itt['OR_did_med']:.2f}",
        "br_itt_or_cri": f"{b_itt['OR_did_lo95']:.2f}–{b_itt['OR_did_hi95']:.2f}",
        "br_itt_or_pr": f"{b_itt['P_Logit_gt0']*100:.1f}%",
        "br_nfe_bh": f"{b_nfe['I_BlissH_med']:+.3f}",
        "br_nfe_bh_cri": f"{b_nfe['I_BlissH_lo95']:+.2f} to {b_nfe['I_BlissH_hi95']:+.2f}",
        "br_nfe_bh_pr": f"{b_nfe['P_BlissH_gt0']*100:.1f}%",
        "br_nfe_ard": f"{b_nfe['I_ARD_pp_med']:+.1f} pp",
        "br_nfe_ard_cri": f"{b_nfe['I_ARD_pp_lo95']:+.1f} to {b_nfe['I_ARD_pp_hi95']:+.1f} pp",
        "br_nfe_ard_pr": f"{b_nfe['P_ARD_gt0']*100:.1f}%",
        "br_nre3_bh": f"{b_nre3['I_BlissH_med']:+.3f}",
        "br_nre3_bh_cri": f"{b_nre3['I_BlissH_lo95']:+.2f} to {b_nre3['I_BlissH_hi95']:+.2f}",
        "br_nre3_bh_pr": f"{b_nre3['P_BlissH_gt0']*100:.1f}%",
        "br_nre3_ard": f"{b_nre3['I_ARD_pp_med']:+.1f} pp",
        "br_nre3_ard_cri": f"{b_nre3['I_ARD_pp_lo95']:+.1f} to {b_nre3['I_ARD_pp_hi95']:+.1f} pp",
        "br_nre3_ard_pr": f"{b_nre3['P_ARD_gt0']*100:.1f}%",
        "br_nre3_or": f"{b_nre3['OR_did_med']:.2f}",
        "br_nre3_or_cri": f"{b_nre3['OR_did_lo95']:.2f}–{b_nre3['OR_did_hi95']:.2f}",
        "br_nre3_or_pr": f"{b_nre3['P_Logit_gt0']*100:.1f}%",
        "br_nre7_bh_pr": f"{b_nre7['P_BlissH_gt0']*100:.1f}%",
        "br_nre7_or": f"{b_nre7['OR_did_med']:.2f}",
        "br_nre7_or_cri": f"{b_nre7['OR_did_lo95']:.2f}–{b_nre7['OR_did_hi95']:.2f}",
        "br_nre7_or_pr": f"{b_nre7['P_Logit_gt0']*100:.1f}%",
        "br_cm7_bh": f"{b_cm7['I_BlissH_med']:+.3f}",
        "br_kn7_bh": f"{b_kn7['I_BlissH_med']:+.3f}",
        "rect_st2_pcr_or": f"{st2_med:.2f} ({st2_lo:.2f}–{st2_hi:.2f})",
        "rect_sp1_pcr_or": f"{sp1_med:.2f} ({sp1_lo:.2f}–{sp1_hi:.2f})",
        "rect_tor_cr_or": f"{tor_cr_med:.2f} ({tor_cr_lo:.2f}–{tor_cr_hi:.2f})",
        "rect_tor_pcr_or": f"{tor_p_med:.2f} ({tor_p_lo:.2f}–{tor_p_hi:.2f})",
        "rect_nrg_pcr_or": f"{nrg_med:.2f} ({nrg_lo:.2f}–{nrg_hi:.2f})",
        "rect_nrg_pr": f"{np.mean(rect['or_nrg_pcr'] > 1)*100:.0f}%",
        "rect_ror_st2_nrg": f"{ror_med:.2f} ({ror_lo:.2f}–{ror_hi:.2f})",
        "rect_ror_pr": f"{np.mean(rect['ror_st2_nrg'] > 1)*100:.1f}%",
        "rect_fowarc_bh": f"{np.median(rect['i_bliss_h'][:, idx_fow]):+.3f}",
        "rect_fowarc_ard": f"{np.median(rect['i_ard_pp'][:, idx_fow]):+.1f} pp",
        "rect_fowarc_logit": f"{np.median(rect['theta_logit'][:, idx_fow]):+.2f}",
        "alt_mpr_p95": f"{mpr_p95_max:.0f}%",
        "alt_mpr_cross": f"{mpr_med_cross:.0f}%",
        "alt_pcr_p95": f"{pcr_p95_max:.0f}%",
        "alt_pcr_cross": f"{pcr_med_cross:.0f}%",
        "diag_div": f"{dm['div']}",
        "diag_rhat": f"{max(rh_vals):.3f}",
        "diag_bess": f"{min(b_vals):.0f}",
        "diag_tess": f"{min(t_vals):.0f}",
        "diag_mcsesd": f"{max(ms_vals):.3f}",
        "diag_bfmi_range": f"{bfmis.min():.2f}–{bfmis.max():.2f}",
    }
    json_path = os.path.join(DATA_DIR, "summary_metrics.json")
    with open(json_path, "w") as fj:
        json.dump(M, fj, indent=2)
    SAVED_FILES.append(json_path)

    # ==========================================================================
    # FIGURES 1–18
    # ==========================================================================
    p5 = id_primary.posterior

    # FIG 1: Primary Forest
    fig, ax = plt.subplots(figsize=(13.8, 7.6))
    fig.subplots_adjust(top=0.80, bottom=0.11, left=0.25, right=0.61)
    add_header(
        fig,
        "Figure 1. Focal SBRT Added to ICI: Non-Irradiated Metastatic Lesion Response",
        "One-stage Binomial-Normal RE meta-analysis (J=5 comparative RCTs)  •  Slabs scaled to equal peak height; thick=66%, thin=95% CrI",
    )
    pred5 = np.exp(np.random.default_rng(SEED).normal(p5["mu"].values.ravel(), p5["tau"].values.ravel()))
    ax.axvspan(0.80, 1.25, color="#f1f5f9", zorder=0); ax.axvline(1.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    f_entries = [
        ("Future Trial 95% Predictive Distribution", pred5, "#64748b", True, "", True),
        ("Sensitivity Pooled: All Randomized (J=7)", id_j7.posterior["OR_mu"].values.ravel(), "#0369a1", True, "", False),
        ("Primary Pooled: Comparative RCTs (J=5)",   p5["OR_mu"].values.ravel(), "#0284c7", True, "", False),
    ]
    for _, r in unp7_df.iloc[::-1].iterrows():
        is_nc = "Phase II" in r["study"]
        f_entries.append((r["study"], unp7_or[r["study"]], "#94a3b8" if is_nc else "#1e293b", False, f"{r['ctrl']} → {r['combo']}", False))
    ax.text(1.03, 1.02, f"{'Control → Combo':<16}  {'OR (95% CrI)':<22}  {'Pr(>1)':>6}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.7, fontweight="bold", family="monospace", color="#334155")
    for y_idx, (lbl, arr, col, is_sum, arm_txt, is_pred) in enumerate(f_entries):
        draw_halfeye(ax, arr, y_idx, color=col, height=0.60, log_scale=True,
                     fill_alpha=0.20 if is_pred else (0.34 if is_sum else 0.24),
                     is_summary=is_sum, linestyle="--" if is_pred else "-")
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        hi_txt = f"{hi:.1f}" if hi >= 100 else f"{hi:.2f}"
        or_str = f"{med:.2f} ({lo:.2f}–{hi_txt})"
        ax.text(1.03, y_idx + 0.08, f"{arm_txt:<16}  {or_str:<22}  {np.mean(arr > 1.0)*100:5.0f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=8.5, family="monospace", fontweight="bold" if is_sum else "normal", color=col, clip_on=False)
    ax.axhline(2.75, color="#cbd5e1", lw=1.3); ax.set_xscale("log"); ax.set_xlim(0.12, 35.0); ax.set_ylim(-0.55, len(f_entries) + 0.15)
    ax.set_yticks(range(len(f_entries))); ax.set_yticklabels([x[0] for x in f_entries], fontweight="bold")
    ax.set_xlabel("Non-Irradiated Lesion Odds Ratio (Log Scale; Shaded Region = ROPE [0.80–1.25])"); style_axes(ax, "x")
    save_and_show(fig, "fig01_primary_abscopal_forest.png")

    # FIG 2: Prior & Exploratory Subgroup
    fig, ax = plt.subplots(figsize=(12.8, 5.8))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.30, right=0.66)
    b_nsc = id_expl.posterior["beta"].values.ravel()
    add_header(fig, "Figure 2. Prior-to-Posterior Updating and Exploratory Post-Hoc Subgroup Comparison",
               f"Post-hoc subgroup contrast (J=2 vs J=3; confounded with tumor type/line): Pr(β > 0) = {np.mean(b_nsc > 0)*100:.1f}%")
    ax.axvspan(np.log(0.80), np.log(1.25), color="#f1f5f9", zorder=0); ax.axvline(0.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    b_entries = [
        ("Exploratory: ICI-Naive NSCLC (J=2)",   id_expl.posterior["mu_x1"].values.ravel(), "#be123c", True),
        ("Exploratory: Other / Refractory (J=3)", id_expl.posterior["mu_x0"].values.ravel(), "#475569", True),
        ("Primary Pooled Posterior (J=5)",        p5["mu"].values.ravel(), "#0284c7", True),
        ("Weakly Informative Prior, N(0, 1.5)",   id_primary.prior["mu"].values.ravel(), "#94a3b8", False),
    ]
    ax.text(1.03, 1.02, f"{'OR (95% CrI)':<21}  {'Pr(OR>1)':>8}", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.0, fontweight="bold", family="monospace", color="#334155")
    for y_idx, (lbl, arr, col, is_s) in enumerate(b_entries):
        draw_halfeye(ax, arr, y_idx, color=col, height=0.64, log_scale=False, fill_alpha=0.16 if not is_s else 0.34, is_summary=is_s, linestyle="--" if not is_s else "-")
        lo, med, hi = np.percentile(np.exp(arr), [2.5, 50, 97.5])
        ax.text(1.03, y_idx + 0.12, f"{f'{med:.2f} ({lo:.2f}–{hi:.2f})':<21}  {np.mean(arr > 0)*100:7.1f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.9, family="monospace", fontweight="bold" if is_s else "normal", color=col, clip_on=False)
    ax.set_xlim(-2.3, 2.5); ax.set_ylim(-0.5, 3.95); ax.set_yticks(range(len(b_entries))); ax.set_yticklabels([x[0] for x in b_entries], fontweight="bold")
    ax.set_xlabel("Log-Odds Ratio (0 = No Effect; Shaded Region = ROPE [0.80–1.25])"); style_axes(ax, "x")
    save_and_show(fig, "fig02_primary_prior_and_subgroup.png")

    # FIG 3: LOSO
    fig, ax = plt.subplots(figsize=(12.8, 5.8))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.29, right=0.66)
    add_header(fig, "Figure 3. Leave-One-Study-Out Sensitivity Analysis (Primary Comparative J=5)",
               "Exact refitting after omitting each trial individually  •  Highlights influence of MDACC and PEMBRO-RT")
    ax.axvspan(0.80, 1.25, color="#f1f5f9", zorder=0); ax.axvline(1.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    ax.text(1.03, 1.02, f"{'Pooled OR (95% CrI)':<21}  {'Pr(>1)':>6}", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.0, fontweight="bold", family="monospace", color="#334155")
    for y_idx, r in enumerate(loso_rows):
        draw_halfeye(ax, loso_draws[r["model"]], y_idx, color="#0284c7", height=0.60, log_scale=True, fill_alpha=0.30)
        ax.text(1.03, y_idx + 0.10, f"{f'{r[\"OR_med\"]:.2f} ({r[\"OR_lo95\"]:.2f}–{r[\"OR_hi95\"]:.2f})':<21}  {r['P_OR_gt1']*100:5.0f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.9, family="monospace", color="#0369a1", clip_on=False)
    ax.set_xscale("log"); ax.set_xlim(0.35, 7.5); ax.set_ylim(-0.5, len(loso_rows) + 0.05)
    ax.set_yticks(range(len(loso_rows))); ax.set_yticklabels([r["model"] for r in loso_rows], fontweight="bold")
    ax.set_xlabel("Pooled Non-Irradiated Odds Ratio After Omitting Study (Log Scale)"); style_axes(ax, "x")
    save_and_show(fig, "fig03_primary_loso_sensitivity.png")

    # FIG 4: Population-Mean Bliss-Hazard Stress Test (FIXED: uses h_bliss_pop!)
    fig, ax = plt.subplots(figsize=(12.8, 5.2))
    fig.subplots_adjust(top=0.80, bottom=0.15, left=0.31, right=0.65)
    add_header(fig, "Figure 4. Population-Mean Bliss-Hazard Interaction Under Nonzero RT-Alone Rates",
               r"Evaluated at population mean $\mu$ (consistent with RE model uncertainty) across assumed out-of-field $h_{\mathrm{RT}}$")
    ax.axvline(0.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    bh_entries = [
        (r"Assumed RT Alone = 5% ($h_{\mathrm{RT}}$ = 0.051)", h_5pct, "#64748b", False),
        (r"Assumed RT Alone = 2% ($h_{\mathrm{RT}}$ = 0.020)", h_2pct, "#0369a1", False),
        (r"Assumed RT Alone = 0% ($h_{\mathrm{RT}}$ = 0.000)", h_prim_pop, "#0284c7", True),
    ]
    ax.text(1.03, 1.02, f"{'Bliss-H (95% CrI)':<24}  {'Pr(>0)':>6}", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.0, fontweight="bold", family="monospace", color="#334155")
    for y_idx, (lbl, arr, col, is_s) in enumerate(bh_entries):
        draw_halfeye(ax, arr, y_idx, color=col, height=0.64, log_scale=False, fill_alpha=0.32, is_summary=is_s)
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        ax.text(1.03, y_idx + 0.12, f"{f'{med:+.3f} ({lo:+.3f} to {hi:+.3f})':<24}  {np.mean(arr > 0)*100:5.0f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.8, family="monospace", fontweight="bold" if is_s else "normal", color=col, clip_on=False)
    ax.set_xlim(-0.22, 0.42); ax.set_ylim(-0.5, 2.95); ax.set_yticks(range(len(bh_entries))); ax.set_yticklabels([x[0] for x in bh_entries], fontweight="bold")
    ax.set_xlabel(r"Population-Mean Bliss-Hazard Interaction, $I_{\mathrm{Bliss}}$ (0 = Bliss Independence)"); style_axes(ax, "x")
    save_and_show(fig, "fig04_primary_bliss_hazard_stress.png")

    # FIG 5: Breast DiD on Bliss-Hazard Scale (Now Shows FE vs RE Heterogeneity Honestly!)
    fig, ax = plt.subplots(figsize=(13.8, 6.6))
    fig.subplots_adjust(top=0.80, bottom=0.13, left=0.28, right=0.60)
    add_header(fig, r"Figure 5. Early ER+/HER2− Breast Cancer: Bliss-Hazard Interaction [$H = -\log(1-p)$]",
               "FE (zero cross-trial heterogeneity) vs RE (propagating cross-trial assay/protocol drift)  •  PD-L1− control: 1/29")
    ax.axvline(0.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    ax.text(1.03, 1.02, f"{'Bliss-H (95% CrI)':<23}  {'ARD_int':>8}  {'Pr(>0)':>6}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.7, fontweight="bold", family="monospace", color="#334155")
    for y_idx, r in enumerate(b_rows):
        arr = b_extras[r["spec"]]["I_bliss"]
        col = "#be123c" if "PD-L1−" in r["spec"] else "#475569"
        is_s = "RE (0.35), Arm 2" in r["spec"]
        draw_halfeye(ax, arr, y_idx, color=col, height=0.60, log_scale=False, fill_alpha=0.32, is_summary=is_s)
        bh_str = f"{r['I_BlissH_med']:+.3f} ({r['I_BlissH_lo95']:+.2f} to {r['I_BlissH_hi95']:+.2f})"
        ard_str = f"{r['I_ARD_pp_med']:+5.1f} pp"
        ax.text(1.03, y_idx + 0.10, f"{bh_str:<23}  {ard_str:>8}  {r['P_BlissH_gt0']*100:5.1f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.5, family="monospace", fontweight="bold" if is_s else "normal", color=col, clip_on=False)
    ax.axhline(0.75, color="#cbd5e1", lw=1.2); ax.set_xlim(-0.30, 0.72); ax.set_ylim(-0.5, len(b_rows) + 0.05)
    ax.set_yticks(range(len(b_rows))); ax.set_yticklabels([r["spec"] for r in b_rows], fontweight="bold")
    ax.set_xlabel(r"Bliss-Hazard Interaction, $I_{\mathrm{Bliss}}$ (0 = Bliss Independence; More Lenient Than ARD)"); style_axes(ax, "x")
    save_and_show(fig, "fig05_breast_did_bliss_hazard.png")

    # FIG 6: Breast DiD on Logit OR Scale
    fig, ax = plt.subplots(figsize=(13.8, 6.6))
    fig.subplots_adjust(top=0.80, bottom=0.13, left=0.28, right=0.61)
    add_header(fig, "Figure 6. Early ER+/HER2− Breast Cancer: Logit Interaction Odds Ratio",
               r"Cross-trial heterogeneity sensitivity ($\tau_{\mathrm{trial}}$ prior separates $\theta$ from single-RT-trial noise)  •  PD-L1− control: 1/29")
    ax.axvspan(0.80, 1.25, color="#f1f5f9", zorder=0); ax.axvline(1.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    ax.text(1.03, 1.02, f"{'Interaction OR (95% CrI)':<23}  {'ARD_int':>8}  {'Pr(>1)':>6}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.7, fontweight="bold", family="monospace", color="#334155")
    for y_idx, r in enumerate(b_rows):
        arr = b_idatas[r["spec"]].posterior["OR_did"].values.ravel()
        col = "#be123c" if "PD-L1−" in r["spec"] else "#475569"
        is_s = "RE (0.35), Arm 2" in r["spec"]
        draw_halfeye(ax, arr, y_idx, color=col, height=0.60, log_scale=True, fill_alpha=0.30, is_summary=is_s)
        or_str = f"{r['OR_did_med']:.2f} ({r['OR_did_lo95']:.2f}–{r['OR_did_hi95']:.2f})"
        ard_str = f"{r['I_ARD_pp_med']:+5.1f} pp"
        ax.text(1.03, y_idx + 0.10, f"{or_str:<23}  {ard_str:>8}  {r['P_Logit_gt0']*100:5.1f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.5, family="monospace", fontweight="bold" if is_s else "normal", color=col, clip_on=False)
    ax.axhline(0.75, color="#cbd5e1", lw=1.2); ax.set_xscale("log"); ax.set_xlim(0.25, 160.0); ax.set_ylim(-0.5, len(b_rows) + 0.05)
    ax.set_yticks(range(len(b_rows))); ax.set_yticklabels([r["spec"] for r in b_rows], fontweight="bold")
    ax.set_xlabel("Logit Interaction Odds Ratio, OR(ICI | iSBRT) / OR(ICI | No RT)  (Log Scale)"); style_axes(ax, "x")
    save_and_show(fig, "fig06_breast_did_logit_or.png")

    # FIG 7: Rectal Observed Contrasts + Formal Cross-Trial SCRT vs LCRT ROR
    fig, ax = plt.subplots(figsize=(13.6, 6.4))
    fig.subplots_adjust(top=0.80, bottom=0.13, left=0.33, right=0.65)
    add_header(fig, "Figure 7. Locally Advanced pMMR Rectal Cancer: Observed Contrasts & SCRT/LCRT ROR",
               "Exact Jeffreys Beta-Binomial within-trial contrasts plus exploratory cross-trial Ratio of ORs (STELLAR II / NRG-GI002)")
    ax.axvspan(0.80, 1.25, color="#f1f5f9", zorder=0); ax.axvline(1.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    r_entries = [
        ("Cross-Trial ROR: STELLAR II / NRG-GI002", rect["ror_st2_nrg"], "#0f172a", True),
        ("NRG-GI002: LCRT 50.4 Gy ± Pembro (pCR)",  rect["or_nrg_pcr"],  "#64748b", False),
        ("TORCH-iTNT: CAPOX+PD-1 ± SCRT (Surg pCR)", rect["or_tor_pcr"], "#0284c7", False),
        ("TORCH-iTNT: CAPOX+PD-1 ± SCRT (Total CR)", rect["or_tor_cr"],  "#0369a1", False),
        ("STELLAR II: SCRT+CAPOX ± PD-1 (Surg pCR)", rect["or_st2_pcr"], "#be123c", False),
        ("STELLAR II: SCRT+CAPOX ± PD-1 (Total CR)", rect["or_st2_cr"],  "#9f1239", False),
        ("SPRING-01: SCRT+CAPOX ± PD-1 (Surg pCR)",  rect["or_sp1_pcr"], "#881337", False),
    ]
    ax.text(1.03, 1.02, f"{'OR / ROR (95% CrI)':<21}  {'Pr(>1)':>6}", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.0, fontweight="bold", family="monospace", color="#334155")
    for y_idx, (lbl, arr, col, is_s) in enumerate(r_entries):
        draw_halfeye(ax, arr, y_idx, color=col, height=0.58, log_scale=True, fill_alpha=0.30, is_summary=is_s)
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        ax.text(1.03, y_idx + 0.10, f"{f'{med:.2f} ({lo:.2f}–{hi:.2f})':<21}  {np.mean(arr > 1.0)*100:5.0f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.8, family="monospace", fontweight="bold", color=col, clip_on=False)
    ax.axhline(0.75, color="#cbd5e1", lw=1.2); ax.set_xscale("log"); ax.set_xlim(0.35, 14.0); ax.set_ylim(-0.5, len(r_entries) + 0.05)
    ax.set_yticks(range(len(r_entries))); ax.set_yticklabels([x[0] for x in r_entries], fontweight="bold")
    ax.set_xlabel("Observed Within-Trial Odds Ratio / Exploratory Cross-Trial ROR (Log Scale)"); style_axes(ax, "x")
    save_and_show(fig, "fig07_rectal_observed_contrasts.png")

    # FIG 8: Rectal Surgical pCR Bliss-Hazard Bound
    fig, ax = plt.subplots(figsize=(11.6, 6.0))
    fig.subplots_adjust(top=0.75, bottom=0.14, left=0.11, right=0.96)
    add_header(fig, "Figure 8. Rectal Cancer Surgical pCR: Bounded Sensitivity on Bliss-Hazard Scale",
               r"Cross-trial surgical pCR (STELLAR II $p_{10}$ & TORCH-iTNT $p_{01}$) across assumed chemo-alone rate $p_{00}$")
    draw_lineribbon(ax, rect["p00_grid"] * 100, rect["i_bliss_h"], "#be123c", r"Bliss-Hazard Interaction ($I_{\mathrm{Bliss}}$)")
    ax.axhline(0.0, color="#0f172a", ls="--", lw=1.4, label=r"Bliss Independence ($I_{\mathrm{Bliss}} = 0$)")
    ax.axvline(6.6, color="#d97706", ls=":", lw=2.2, label="FOWARC mFOLFOX6-Alone Reference (6.6% pCR)")
    ax.set_xlabel(r"Assumed Unobserved Chemotherapy-Alone Surgical pCR Rate, $p_{00}$ (%)"); ax.set_ylabel(r"Bliss-Hazard Interaction, $I_{\mathrm{Bliss}}$")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False); style_axes(ax, "both")
    save_and_show(fig, "fig08_rectal_pcr_bliss_bound.png")

    # FIG 9: Rectal Surgical pCR Native Logit Bound
    fig, ax = plt.subplots(figsize=(11.6, 6.0))
    fig.subplots_adjust(top=0.75, bottom=0.14, left=0.11, right=0.96)
    add_header(fig, "Figure 9. Rectal Cancer Surgical pCR: Bounded Sensitivity on Native Logit Scale",
               r"Native log-odds interaction $\theta_{\mathrm{logit}}$ across assumed chemotherapy-alone surgical pCR $p_{00}$")
    draw_lineribbon(ax, rect["p00_grid"] * 100, rect["theta_logit"], "#0284c7", r"Logit Interaction ($\theta_{\mathrm{logit}}$)")
    ax.axhline(0.0, color="#0f172a", ls="--", lw=1.4, label=r"Multiplicative OR Independence ($\theta_{\mathrm{logit}} = 0$)")
    ax.axvline(6.6, color="#d97706", ls=":", lw=2.2, label="FOWARC mFOLFOX6-Alone Reference (6.6% pCR)")
    ax.set_xlabel(r"Assumed Unobserved Chemotherapy-Alone Surgical pCR Rate, $p_{00}$ (%)"); ax.set_ylabel(r"Logit Interaction, $\theta_{\mathrm{logit}}$ (Log-OR)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False); style_axes(ax, "both")
    save_and_show(fig, "fig09_rectal_pcr_logit_bound.png")

    # FIG 10: NSCLC Altorki Bliss-Hazard Bound
    fig, ax = plt.subplots(figsize=(11.8, 6.2))
    fig.subplots_adjust(top=0.74, bottom=0.13, left=0.11, right=0.96)
    add_header(fig, "Figure 10. Operable NSCLC (Altorki): Conditional Bliss-Hazard Bound vs. Unobserved 8 Gy × 3 Alone",
               r"Exact conjugate bounds on Bliss-Hazard scale ($p_{00}=0$)  •  Ablative ceiling reference: MISSILE-NSCLC (54–60 Gy, 10 wks)")
    draw_lineribbon(ax, grid_alt * 100, ibh_m, "#be123c", "Altorki MPR (16/30 vs 2/30)")
    draw_lineribbon(ax, grid_alt * 100, ibh_p, "#0284c7", "Altorki pCR (8/30 vs 0/30)")
    ax.axhline(0.0, color="#0f172a", ls="--", lw=1.4, label=r"Bliss Independence ($I_{\mathrm{Bliss}} = 0$)")
    mis_lo, mis_med, mis_hi = np.percentile(alt_post["pmis_mpr"] * 100, [2.5, 50, 97.5])
    ax.axvspan(mis_lo, mis_hi, color="#64748b", alpha=0.12)
    ax.axvline(mis_med, color="#334155", ls=":", lw=2.2, label=f"MISSILE-NSCLC Ablative SABR Reference ({mis_med:.0f}% MPR)")
    ax.set_xlim(0, 70); ax.set_ylim(-0.85, 1.25)
    ax.set_xlabel(r"Assumed Unobserved 8 Gy $\times$ 3 Monotherapy Response Rate, $p_{10}$ (%)"); ax.set_ylabel(r"Bliss-Hazard Interaction, $I_{\mathrm{Bliss}}$")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False); style_axes(ax, "both")
    save_and_show(fig, "fig10_nsclc_altorki_bliss_bound.png")

    # FIG 11: Reflected Prior vs Posterior Arm ORR
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    fig.subplots_adjust(top=0.75, bottom=0.14, left=0.10, right=0.96)
    add_header(fig, "Figure 11. Prior Predictive vs. Posterior Implied Arm Response Rates",
               r"Boundary-reflected KDE on [0, 1] (Primary J=5 model)  •  $\alpha_j \sim \mathcal{N}(0, 1.5)$ yields a near-uniform probability-scale prior")
    pr_p = np.concatenate([id_primary.prior["p0_hat"].values.ravel(), id_primary.prior["p1_hat"].values.ravel()])
    po_p = np.concatenate([p5["p0_hat"].values.ravel(), p5["p1_hat"].values.ravel()])
    obs_rates = np.array([t.k0 / t.n0 for t in comp5] + [t.k1 / t.n1 for t in comp5])
    gp = np.linspace(0.0, 1.0, 240)
    for arr, col, lbl, ls in [(pr_p, "#94a3b8", "Prior Predictive Arm ORR (Reflected KDE)", "--"),
                              (po_p, "#0284c7", "Posterior Implied Arm ORR (Reflected KDE)", "-")]:
        y_d = reflected_kde_01(arr, gp, bw_adjust=1.15)
        ax.fill_between(gp, 0, y_d, color=col, alpha=0.18 if ls == "--" else 0.30); ax.plot(gp, y_d, color=col, lw=2.3, ls=ls, label=lbl)
    ax.plot(obs_rates, np.zeros_like(obs_rates) + 0.08, "|", color="#be123c", ms=18, mew=2.4, label="Observed RCT Arm Rates (n=10)")
    ax.set_xlim(0, 1); ax.set_xlabel("Arm Non-Irradiated Objective Response Rate (k / n)"); ax.set_ylabel("Density")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, frameon=False); style_axes(ax, "both")
    save_and_show(fig, "fig11_workflow_prior_vs_posterior_orr.png")

    # FIG 12: Arm-Level PPC
    fig, ax = plt.subplots(figsize=(12.8, 6.8))
    fig.subplots_adjust(top=0.77, bottom=0.12, left=0.30, right=0.74)
    add_header(fig, "Figure 12. In-Sample Posterior Predictive Check Across All 10 Primary RCT Arms",
               r"Free study baselines $\alpha_j$ fit control arms closely (mid-$p$ near 0.50 expected in-sample); checks model misfit on combo arms")
    ppc0 = id_primary.posterior_predictive["k0_obs"].values.reshape(-1, len(comp5))
    ppc1 = id_primary.posterior_predictive["k1_obs"].values.reshape(-1, len(comp5))
    arm_labels, obs_k_all, obs_n_all, rep_k_all = [], [], [], []
    for j, t in enumerate(comp5):
        arm_labels.extend([f"{t.name} [ICI]", f"{t.name} [ICI+RT]"])
        obs_k_all.extend([t.k0, t.k1]); obs_n_all.extend([t.n0, t.n1]); rep_k_all.extend([ppc0[:, j], ppc1[:, j]])
    ax.text(1.03, 1.02, f"{'Observed (k/n)':<16}  {'Mid-p':>6}", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.0, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, ok, on, rk) in enumerate(zip(arm_labels, obs_k_all, obs_n_all, rep_k_all)):
        rp = rk / on; q025, q25, q50, q75, q975 = np.percentile(rp, [2.5, 25, 50, 75, 97.5])
        pb = float(np.mean(rk > ok) + 0.5 * np.mean(rk == ok))
        ax.plot([q025, q975], [idx, idx], color="#94a3b8", lw=1.8, solid_capstyle="round", zorder=2, label="95% Predictive Interval" if idx == 0 else None)
        ax.plot([q25, q75], [idx, idx], color="#0284c7", lw=5.0, alpha=0.70, solid_capstyle="round", zorder=3, label="50% Predictive Interval" if idx == 0 else None)
        ax.plot(ok / on, idx, "D", color="#be123c", ms=6.8, zorder=5, label="Observed" if idx == 0 else None)
        ax.text(1.03, idx, f"{f'{ok:>2d}/{on:<2d} ({100*ok/on:4.1f}%)':<16}  {pb:6.2f}",
                transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8.8, family="monospace", color="#1e293b", clip_on=False)
    ax.set_xlim(-0.02, 0.72); ax.set_yticks(range(len(arm_labels))); ax.set_yticklabels(arm_labels, fontweight="bold")
    ax.set_xlabel("Non-Irradiated Objective Response Proportion (k / n)"); ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, frameon=False); style_axes(ax, "x")
    save_and_show(fig, "fig12_workflow_arm_ppc_pvals.png")

    # FIG 13: Randomized PIT
    fig, ax = plt.subplots(figsize=(11.4, 5.8))
    fig.subplots_adjust(top=0.75, bottom=0.14, left=0.11, right=0.96)
    add_header(fig, "Figure 13. In-Sample Discrete Randomized Binomial PIT Calibration",
               "Band reflects 250 discrete tie-break draws (not posterior CrI)  •  KS band shown as reference for independent continuous PITs")
    rng = np.random.default_rng(SEED); u_grid = np.linspace(0, 1, 101); ecdf_diffs = []
    for _ in range(250):
        u_vals = np.array([np.mean(rk < ok) + rng.random() * np.mean(rk == ok) for ok, rk in zip(obs_k_all, rep_k_all)])
        ecdf_diffs.append(np.mean(u_vals[:, None] <= u_grid[None, :], axis=0) - u_grid)
    ks_band = 1.358 / np.sqrt(len(obs_k_all))
    ax.fill_between(u_grid, -ks_band, ks_band, color="#e2e8f0", alpha=0.80, label="95% KS Uniformity Reference Band")
    ax.axhline(0.0, color="#0f172a", ls="--", lw=1.3, label="Uniform Calibration (ECDF = u)")
    draw_lineribbon(ax, u_grid, np.array(ecdf_diffs), "#0284c7", "Randomized PIT ECDF Diff", "(50/80/95% Tie-Break Band)")
    ax.set_xlim(0, 1); ax.set_ylim(-0.55, 0.55); ax.set_xlabel("Uniform Quantile, u"); ax.set_ylabel("ECDF(u) − u")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False); style_axes(ax, "both")
    save_and_show(fig, "fig13_workflow_pit_calibration.png")

    # FIG 14: Pareto-k
    fig, ax = plt.subplots(figsize=(11.8, 5.8))
    fig.subplots_adjust(top=0.73, bottom=0.14, left=0.10, right=0.96)
    add_header(fig, r"Figure 14. Study-Level PSIS-LOO Pareto $\hat{k}$ Diagnostic (J=5)",
               r"High $\hat{k}$ reflects unmarginalized study baselines $\alpha_j$ (PSIS ELPD omitted; see exact LOSO refits in Figure 3)")
    pk_re, pk_fe, pk_ex = compute_pareto_k(id_primary), compute_pareto_k(id_fe5), compute_pareto_k(id_expl)
    x_st = np.arange(len(comp5))
    for off, (lbl, pk, col) in zip([-0.22, 0.0, 0.22], [("Primary RE Model", pk_re, "#0284c7"), ("Fixed-Effect Model", pk_fe, "#64748b"), ("Exploratory Subgroup Model", pk_ex, "#be123c")]):
        ax.vlines(x_st + off, 0, pk, color=col, lw=2.8, alpha=0.85); ax.plot(x_st + off, pk, "o", color=col, ms=7.8, label=lbl)
    ax.axhline(0.5, color="#d97706", ls=":", lw=1.7, label=r"$\hat{k} = 0.5$ (Good)"); ax.axhline(0.7, color="#dc2626", ls="--", lw=1.7, label=r"$\hat{k} = 0.7$ (Reliability Threshold)")
    ax.set_xticks(x_st); ax.set_xticklabels([t.short_name for t in comp5], fontsize=9.8, fontweight="bold")
    ax.set_ylim(-0.04, max(0.85, float(max(pk_re.max(), pk_fe.max(), pk_ex.max())) + 0.14)); ax.set_ylabel(r"PSIS-LOO Pareto Shape, $\hat{k}$")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, frameon=False); style_axes(ax, "y")
    save_and_show(fig, "fig14_workflow_psis_loo_paretok.png")

    # FIG 15: Trankplot
    chain_cols = ["#0284c7", "#be123c", "#059669", "#d97706"]
    mu_ch, tau_ch = p5["mu"].values, p5["tau"].values
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    fig.subplots_adjust(top=0.75, bottom=0.14, left=0.10, right=0.96)
    add_header(fig, r"Figure 15. Rank-Normalized Chain Mixing Diagnostic (Trankplot for $\mu$)",
               f"4 NUTS chains × {DRAWS} draws (Primary J=5 RE)  •  95% pointwise Binomial band (~4 excursions in 80 points expected by chance)")
    B = 20; edges = np.linspace(0, 1, B + 1); mids = 0.5 * (edges[:-1] + edges[1:])
    u_lo, u_hi = binom.ppf([0.025, 0.975], DRAWS, 1.0 / B)
    ax.axhspan(u_lo, u_hi, color="#e2e8f0", alpha=0.85, label="95% Pointwise Binomial Band"); ax.axhline(DRAWS / B, color="#0f172a", ls="--", lw=1.2)
    ranks = (rankdata(mu_ch.ravel()).reshape(mu_ch.shape) - 0.5) / mu_ch.size
    for c in range(CHAINS):
        cnt, _ = np.histogram(ranks[c], bins=edges); ax.step(mids, cnt, where="mid", color=chain_cols[c], lw=2.0, alpha=0.92, label=f"Chain {c+1}")
    ax.set_xlim(0, 1); ax.set_xlabel(r"Normalized Rank Quantile (Parameter: $\mu$)"); ax.set_ylabel("Draws per Bin")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=5, frameon=False); style_axes(ax, "y")
    save_and_show(fig, "fig15_mcmc_trankplot_mu.png")

    # FIG 16: Traceplots
    fig, axes = plt.subplots(2, 1, figsize=(11.8, 6.4), sharex=True)
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.11, right=0.96, hspace=0.22)
    add_header(fig, r"Figure 16. Multi-Chain NUTS Traceplots for Population Mean ($\mu$) and Heterogeneity ($\tau$)",
               rf"Primary J=5 RE Model  •  Divergences = {dm['div']}  |  max $\hat{{R}}$ = {dm['rhat']:.3f}  |  min Bulk ESS = {dm['bess']:.0f}  |  min E-BFMI = {dm['bfmi']:.2f}")
    for ax_t, (arr_ch, ylab) in zip(axes, [(mu_ch, r"$\mu$ (Log-OR)"), (tau_ch, r"$\tau$ (Heterogeneity SD)")]):
        for c in range(CHAINS):
            ax_t.plot(arr_ch[c], color=chain_cols[c], lw=0.7, alpha=0.72, label=f"Chain {c+1}")
        ax_t.set_ylabel(ylab); style_axes(ax_t, "y")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=4, frameon=False); axes[1].set_xlabel("Post-Warmup Iteration")
    save_and_show(fig, "fig16_mcmc_trace_mu_tau.png")

    # FIG 17: Energy / E-BFMI
    fig, ax = plt.subplots(figsize=(11.4, 5.6))
    fig.subplots_adjust(top=0.75, bottom=0.14, left=0.10, right=0.96)
    en = id_primary.sample_stats["energy"].values
    add_header(fig, "Figure 17. Hamiltonian Monte Carlo Energy Transition Diagnostic",
               f"Per-chain centered energy  •  E-BFMI (healthy threshold > 0.30):  {'  |  '.join([f'Chain {i+1}: {v:.2f}' for i, v in enumerate(bfmis)])}")
    en_c = (en - en.mean(axis=1, keepdims=True)).ravel(); en_diff = np.diff(en, axis=1).ravel()
    g_e = np.linspace(min(en_c.min(), en_diff.min()), max(en_c.max(), en_diff.max()), 240)
    for arr_e, col, lbl, ls in [(en_c, "#0284c7", r"Marginal Energy, $\pi_E$ (per-chain centered)", "-"), (en_diff, "#be123c", r"Energy Transition, $\pi_{\Delta E}$", "--")]:
        kd_e = gaussian_kde(arr_e); y_e = kd_e(g_e); ax.fill_between(g_e, 0, y_e, color=col, alpha=0.22); ax.plot(g_e, y_e, color=col, lw=2.3, ls=ls, label=lbl)
    ax.set_xlabel("Per-Chain Centered Hamiltonian Energy"); ax.set_ylabel("Density")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False); style_axes(ax, "both")
    save_and_show(fig, "fig17_mcmc_energy_bfmi.png")

    # FIG 18: Convergence Audit
    ok_all = (max(rh_vals) < 1.01) and (min(b_vals) > 1000) and (min(t_vals) > 1000) and (max(ms_vals) < 0.05)
    dyn_sub = (
        rf"{'All thresholds met' if ok_all else 'Review flagged parameter'}  •  max $\hat{{R}}$ = {max(rh_vals):.3f}  |  "
        rf"min Bulk ESS = {min(b_vals):.0f}  |  min Tail ESS = {min(t_vals):.0f}  |  max MCSE/SD = {max(ms_vals):.3f}"
    )
    fig, ax = plt.subplots(figsize=(13.0, 7.0))
    fig.subplots_adjust(top=0.77, bottom=0.12, left=0.22, right=0.69)
    add_header(fig, "Figure 18. Parameter-Level MCMC Convergence Audit (Primary J=5 RE Model)", dyn_sub)
    y_p = np.arange(len(p_labels))
    ax.barh(y_p - 0.18, b_vals, height=0.35, color="#0284c7", alpha=0.88, label="Bulk ESS")
    ax.barh(y_p + 0.18, t_vals, height=0.35, color="#64748b", alpha=0.78, label="Tail ESS")
    ax.axvline(1000, color="#059669", ls="--", lw=1.6, label="ESS = 1,000 Reference")
    ax.text(1.03, 1.02, f"{'R-hat':<7}  {'MCSE/SD':<8}  {'Bulk / Tail ESS'}", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.8, fontweight="bold", family="monospace", color="#334155")
    for idx, (rh, ms, bv, tv) in enumerate(zip(rh_vals, ms_vals, b_vals, t_vals)):
        ax.text(1.03, idx, f"{rh:5.3f}    {ms:5.3f}     {bv:5.0f} / {tv:5.0f}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8.6, family="monospace", color="#1e293b", clip_on=False)
    ax.set_yticks(y_p); ax.set_yticklabels(p_labels, fontweight="bold"); ax.set_xlim(0, max(max(b_vals), max(t_vals)) * 1.12)
    ax.set_xlabel("Effective Sample Size (Post-Warmup Draws)"); ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, frameon=False); style_axes(ax, "x")
    save_and_show(fig, "fig18_mcmc_convergence_audit.png")

    # --- ZIP Archive ---
    zip_name = os.path.join(DL_DIR, "rt_ici_manuscript_figures.zip")
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in SAVED_FILES:
            if os.path.exists(f):
                zf.write(f)
    print(f"Saved {len(SAVED_FILES)} files into {zip_name}")