"""
================================================================================
RT x ICI INTERACTION SYNTHESIS — COMPLETE PHASE 1-3 BAYESIAN PIPELINE
================================================================================
Reads verified counts from `data/master_trial_data_with_sources.csv` and runs:
  1. Build-time cell-sum & reference-target assertions
  2. Primary abscopal meta-analysis (J=5 comparative; CHEERS 11/51 vs 12/45)
     across 4+ prior families, prior-only run, Savage-Dickey BF10, ROPE/MCID,
     arm-level PSIS-LOO, Bayesian stacking (FE/RE), LOSO, & small-study check
  3. Formal PD-L1-stratified NSCLC interaction test (Theelen et al., LRM 2021)
  4. Breast 2x2 cross-trial DiD (Neo-CheckRay vs 7FL & 756): falsification
     checks, non-collapsibility decomposition, zero-mean saturation, Greenland
     signed bias, p10 tipping point, 1/29 sensitivity, power-prior sweep, &
     144-specification curve
  5. Rectal SCRT/LCRT contrasts + FOWARC power-prior sweep & Altorki bounds
  6. Cross-module forking-paths shrinkage + time-to-event survival HR layer
  7. Fake-data recovery (null & true) + Simulation-Based Calibration (SBC)
  8. 14 standalone 300-DPI figures + `data/summary_metrics.json` + ZIP bundle
================================================================================
"""

from __future__ import annotations

import json
import os
import platform
import sys
import zipfile
from typing import Dict, List, Optional, Tuple

import matplotlib
if os.environ.get("CI") or not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import scipy
import xarray as xr
from scipy.stats import binom, chi2, fisher_exact, gaussian_kde, kstest, norm, rankdata

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 1.0,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "axes.labelsize": 10.6,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.4,
    "ytick.labelsize": 9.4,
    "legend.fontsize": 8.9,
    "xtick.color": "#1e293b",
    "ytick.color": "#1e293b",
    "text.color": "#0f172a",
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.8,
})

DRAWS = 1200
TUNE = 1200
CHAINS = 4
S_EXACT = 20000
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


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def bliss_hazard_np(p: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(1.0 - p, 1e-9, 1.0))


def reflected_kde_01(draws: np.ndarray, grid: np.ndarray, bw_adjust: float = 1.15) -> np.ndarray:
    arr = np.clip(np.asarray(draws, dtype=float).ravel(), 0.0, 1.0)
    reflected = np.concatenate([-arr, arr, 2.0 - arr])
    kd = gaussian_kde(reflected)
    kd.set_bandwidth(kd.factor * bw_adjust)
    return 3.0 * kd(grid)


def add_header(fig, title: str, subtitle: str):
    fig.text(0.025, 0.962, title, fontsize=13.0, fontweight="bold", ha="left", va="top", color="#0f172a")
    fig.text(0.025, 0.910, subtitle, fontsize=9.3, ha="left", va="top", color="#475569")


def save_fig(fig, filename: str):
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
    dens = kde(grid) / (kde(grid).max() + 1e-12) * height

    x_plot = np.exp(grid) if log_scale else grid
    pts = np.exp([lo95, lo66, med, hi66, hi95]) if log_scale else [lo95, lo66, med, hi66, hi95]

    ax.fill_between(x_plot, y, y + dens, color=color, alpha=fill_alpha, lw=0, zorder=2)
    ax.plot(x_plot, y + dens, color=color, lw=1.4 if is_summary else 1.0, ls=linestyle, alpha=0.95, zorder=3)
    ax.plot([pts[0], pts[4]], [y, y], color=color, lw=1.8 if is_summary else 1.4, solid_capstyle="round", zorder=4)
    ax.plot([pts[1], pts[3]], [y, y], color=color, lw=4.8 if is_summary else 3.8, solid_capstyle="round", zorder=5)
    ax.plot(
        pts[2], y, marker="D" if is_summary else "o",
        markersize=7.0 if is_summary else 5.5,
        color="white", markeredgecolor=color, markeredgewidth=2.0, zorder=6,
    )


def draw_lineribbon(ax, x_grid: np.ndarray, y_2d: np.ndarray, color: str, label: str, suffix: str = "(50/80/95% CrI)"):
    q025, q10, q25, q50, q75, q90, q975 = np.percentile(y_2d, [2.5, 10, 25, 50, 75, 90, 97.5], axis=0)
    ax.fill_between(x_grid, q025, q975, color=color, alpha=0.11, lw=0)
    ax.fill_between(x_grid, q10, q90, color=color, alpha=0.19, lw=0)
    ax.fill_between(x_grid, q25, q75, color=color, alpha=0.30, lw=0)
    ax.plot(x_grid, q50, color=color, lw=2.4, label=f"{label} {suffix}".strip())


def diag_metrics(idata: az.InferenceData) -> dict:
    return {
        "div": int(idata.sample_stats["diverging"].sum()),
        "rhat": float(np.nanmax(az.rhat(idata).to_array().values)),
        "bess": float(np.nanmin(az.ess(idata, method="bulk").to_array().values)),
        "tess": float(np.nanmin(az.ess(idata, method="tail").to_array().values)),
        "bfmi": float(np.min(az.bfmi(idata))),
    }


def make_arm_loo_idata(idata: az.InferenceData) -> az.InferenceData:
    ll0 = idata.log_likelihood["k0_obs"].values
    ll1 = idata.log_likelihood["k1_obs"].values
    da = xr.DataArray(np.concatenate([ll0, ll1], axis=2), dims=("chain", "draw", "arm"))
    return az.InferenceData(posterior=idata.posterior, log_likelihood=xr.Dataset({"arm_obs": da}))


def savage_dickey_bf10(post_draws: np.ndarray, prior_mu: float, prior_sd: float, null_val: float = 0.0) -> float:
    prior_d0 = float(norm.pdf(null_val, loc=prior_mu, scale=prior_sd))
    kd = gaussian_kde(np.asarray(post_draws, dtype=float).ravel())
    post_d0 = float(kd(null_val)[0])
    return float(prior_d0 / max(post_d0, 1e-12))


# ==============================================================================
# 2. LOAD MASTER CSV, BUILD-TIME ASSERTIONS & METADATA ARTIFACTS (§1, §11, §16)
# ==============================================================================
def load_and_verify_master_csv() -> pd.DataFrame:
    master_path = os.path.join(DATA_DIR, "master_trial_data_with_sources.csv")
    assert os.path.exists(master_path), f"Missing required source file: {master_path}"
    df = pd.read_csv(master_path)
    SAVED_FILES.append(master_path)

    def get_kn(mod: str, trial: str, ck: str) -> Tuple[int, int]:
        sub = df[(df["module"] == mod) & (df["trial"] == trial) & (df["cell_key"] == ck)]
        assert len(sub) == 1, f"Expected 1 row for {(mod, trial, ck)}, found {len(sub)}"
        return int(sub.iloc[0]["k"]), int(sub.iloc[0]["n"])

    # Verify Neo-CheckRay exact subgroup summation (N = 147 = 91 + 56)
    for ck in ("10", "11", "11d"):
        k_itt, n_itt = get_kn("Breast_ITT", "Neo-CheckRay", ck)
        k_neg, n_neg = get_kn("Breast_PDL1neg", "Neo-CheckRay", ck)
        k_pos, n_pos = get_kn("Breast_PDL1pos", "Neo-CheckRay", ck)
        assert k_itt == k_neg + k_pos and n_itt == n_neg + n_pos

    # Verify pooled 7FL + 756 PD-L1- validation counts (20/304 & 33/308)
    k00_7fl, n00_7fl = get_kn("Breast_PDL1neg", "CheckMate_7FL", "00")
    k00_756, n00_756 = get_kn("Breast_PDL1neg", "KEYNOTE-756", "00")
    k01_7fl, n01_7fl = get_kn("Breast_PDL1neg", "CheckMate_7FL", "01")
    k01_756, n01_756 = get_kn("Breast_PDL1neg", "KEYNOTE-756", "01")
    assert k00_7fl + k00_756 == 20 and n00_7fl + n00_756 == 304
    assert k01_7fl + k01_756 == 33 and n01_7fl + n01_756 == 308

    # Verify Theelen pooled totals (15/76 & 30/72)
    th_01 = df[(df["module"] == "NSCLC_PDL1_Theelen") & (df["cell_key"] == "01")]
    th_11 = df[(df["module"] == "NSCLC_PDL1_Theelen") & (df["cell_key"] == "11")]
    assert int(th_01["k"].sum()) == 15 and int(th_01["n"].sum()) == 76
    assert int(th_11["k"].sum()) == 30 and int(th_11["n"].sum()) == 72

    # Verify CHEERS (11/51 vs 12/45) & FOWARC (10/152)
    assert get_kn("Primary_Abscopal", "CHEERS", "01") == (11, 51)
    assert get_kn("Primary_Abscopal", "CHEERS", "11") == (12, 45)
    assert get_kn("Rectal_Hist_Ext", "FOWARC", "00") == (10, 152)
    return df


def write_identification_and_session():
    id_rows = [
        ("ID-1", "Primary Abscopal (J=5)", "Non-irrad ORR/ARR (CHEERS iRECIST)", "Absent", "5 comparative RCTs", "Absent", "5 comparative RCTs", "p01,p11: observed_randomized | p00,p10: absent", "RT given ICI (01->11)", "RT add-on given ICI; equals interaction ONLY if out-of-field RT-alone = 0", "E5: out-of-field RT monotherapy = 0", "N"),
        ("ID-2", "NSCLC PD-L1 Stratified (Theelen 2021)", "Best non-irrad ARR", "Absent", "Pooled PEMBRO-RT+MDACC", "Absent", "Pooled PEMBRO-RT+MDACC", "p01,p11: observed_randomized (11/arm unknown) | p00,p10: absent", "RT given ICI across PD-L1 strata", "Effect modification of RT add-on by PD-L1 stratum", "MAR missing PD-L1; RT-alone = 0 for interaction", "Y (heterogeneity) / N (MAR)"),
        ("ID-3", "Breast PD-L1- Cross-Trial DiD", "pCR", "7FL SP142- & 756 CPS<1", "7FL SP142- & 756 CPS<1", "Neo-CheckRay No_ICI (1/29)", "Neo-CheckRay Single_ICI (9/32)", "p10,p11: observed_randomized | p00,p01: borrowed_cross_trial", "ICI given iSBRT (within) vs ICI given NACT (borrowed)", "Stratum-specific cross-trial RT x ICI interaction within PD-L1-", "E1 (transportability), E2 (assay equiv), E3 (backbone), E4 (single RT trial)", "N (partial falsification via p10 vs p00)"),
        ("ID-4", "Breast ITT Cross-Trial DiD", "pCR", "7FL & 756 ITT", "7FL & 756 ITT", "Neo-CheckRay No_ICI (8/48)", "Neo-CheckRay Single_ICI (15/51)", "p10,p11: observed_randomized | p00,p01: borrowed_cross_trial", "ICI given iSBRT vs ICI given NACT", "ITT cross-trial RT x ICI interaction", "E1, E3, E4", "N"),
        ("ID-5", "Breast Within-Trial Neo-CheckRay PD-L1", "pCR", "Absent", "Absent", "No_ICI: PD-L1- 1/29 vs PD-L1+ 7/19", "Single_ICI: PD-L1- 9/32 vs PD-L1+ 6/19", "p10,p11: observed_randomized (pre-specified strata)", "ICI given iSBRT across PD-L1 strata", "Within-trial PD-L1 modification of ICI add-on given iSBRT", "Internal randomization only (small n=19/cell)", "Y"),
        ("ID-6", "Rectal pMMR (STELLAR II, SPRING-01, TORCH-iTNT, NRG-GI002)", "Surg pCR / Total CR", "Historical FOWARC (10/152)", "TORCH-iTNT Grp A (19/58 pCR)", "STELLAR II (48/247), SPRING-01 (16/49), NRG-GI002 (20/68)", "STELLAR II (88/211), SPRING-01 (29/49), TORCH (23/52), NRG (22/69)", "p10->p11 & p01->p11: observed_randomized | p00: historical", "ICI given SCRT/LCRT & SCRT given CAPOX+PD-1", "Within-trial add-on effects; interaction vs historical FOWARC only", "E6: Historical FOWARC & cross-trial exchangeability", "N"),
        ("ID-7", "NSCLC Altorki Conditional Bounds", "MPR / pCR", "Absent (assumed 0)", "Altorki Durva (2/30 MPR)", "Absent (MISSILE 22/35 is 54-60Gy ceiling)", "Altorki Durva+SBRT (16/30 MPR)", "p01,p11: observed_randomized | p00,p10: absent", "RT given ICI (01->11)", "Conditional bounds only (curves over unobserved p10, never point estimate)", "Unobserved 8Gyx3 alone MPR/pCR; p00 = 0", "N"),
    ]
    id_cols = ["row_id", "module", "endpoint", "p00_source", "p01_source", "p10_source", "p11_source", "cell_status", "randomization_axis", "identified_estimand", "assumptions_required", "assumption_testable"]
    id_path = os.path.join(DATA_DIR, "identification.csv")
    pd.DataFrame(id_rows, columns=id_cols).to_csv(id_path, index=False)
    SAVED_FILES.append(id_path)

    sess = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "pymc": pm.__version__, "arviz": az.__version__, "numpy": np.__version__,
        "pandas": pd.__version__, "scipy": scipy.__version__, "xarray": xr.__version__,
        "seed": SEED, "draws": DRAWS, "tune": TUNE, "chains": CHAINS,
    }
    sp = os.path.join(DATA_DIR, "session_info.json")
    with open(sp, "w") as f:
        json.dump(sess, f, indent=2)
    SAVED_FILES.append(sp)


# ==============================================================================
# 3. PRIMARY ABSCOPAL META-ANALYSIS, STACKING, SUBGROUP SHRINKAGE & SELECTION
# ==============================================================================
def extract_pairs(df: pd.DataFrame, module_list: List[str], mdacc_12wk: bool = False) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sub = df[df["module"].isin(module_list)]
    trials = list(dict.fromkeys(sub["trial"].tolist()))
    k0, n0, k1, n1 = [], [], [], []
    for tr in trials:
        r0 = sub[(sub["trial"] == tr) & (sub["cell_key"] == "01")].iloc[0]
        r1 = sub[(sub["trial"] == tr) & (sub["cell_key"] == "11")].iloc[0]
        if mdacc_12wk and tr == "MDACC":
            k0.append(7); n0.append(36); k1.append(12); n1.append(36)
        else:
            k0.append(int(r0["k"])); n0.append(int(r0["n"]))
            k1.append(int(r1["k"])); n1.append(int(r1["n"]))
    return trials, np.array(k0), np.array(n0), np.array(k1), np.array(n1)


def fit_abscopal_meta(
    names: List[str], k0: np.ndarray, n0: np.ndarray, k1: np.ndarray, n1: np.ndarray,
    fixed_effect: bool = False, mu_prior: Tuple[float, float] = (0.0, 1.5),
    alpha_sd: float = 1.5, tau_prior: str = "halfnormal", tau_scale: float = 0.75,
    covariate: Optional[np.ndarray] = None, shrink_sub_sd: float = 0.50,
    egger_se: bool = False, with_ppc: bool = False, draws: int = DRAWS, tune: int = TUNE,
    chains: int = CHAINS, seed: int = SEED,
) -> az.InferenceData:
    J = len(names)
    coords = {"study": names}
    with pm.Model(coords=coords):
        alpha = pm.Normal("alpha", 0.0, alpha_sd, shape=J, dims="study")
        mu = pm.Normal("mu", mu_prior[0], mu_prior[1])

        if covariate is not None:
            # Req #8: Hierarchical shrinkage prior on subgroup interaction
            sig_sub = pm.HalfNormal("sig_sub", shrink_sub_sd)
            beta = pm.Deterministic("beta", sig_sub * pm.Normal("z_beta", 0.0, 1.0))
            lin = mu + beta * np.asarray(covariate, dtype=float)
            pm.Deterministic("mu_x0", mu)
            pm.Deterministic("mu_x1", mu + beta)
        elif egger_se:
            # Req #15: Bayesian precision-regressed small-study / selection sensitivity
            se_obs = np.sqrt(1.0 / (k1 + 0.5) + 1.0 / (n1 - k1 + 0.5) + 1.0 / (k0 + 0.5) + 1.0 / (n0 - k0 + 0.5))
            se_c = se_obs - se_obs.min()
            beta_se = pm.Normal("beta_se", 0.0, 1.5)
            lin = mu + beta_se * se_c
        else:
            lin = mu

        if fixed_effect:
            delta = pm.Deterministic("delta", pm.math.ones(J) * lin, dims="study")
        else:
            if tau_prior == "halfnormal":
                tau = pm.HalfNormal("tau", tau_scale)
            elif tau_prior == "halfcauchy":
                tau = pm.HalfCauchy("tau", tau_scale)
            elif tau_prior == "turner":
                # Empirical Turner/Rhodes log-normal prior for pharmacological/semi-objective binary outcomes
                tau = pm.LogNormal("tau", -1.25, 0.70)
            else:
                raise ValueError(tau_prior)
            delta = pm.Deterministic("delta", lin + tau * pm.Normal("z", 0.0, 1.0, shape=J), dims="study")

        alpha_bar = alpha.mean()
        pm.Deterministic("OR_mu", pm.math.exp(mu))
        pm.Deterministic("p0_hat", pm.math.sigmoid(alpha), dims="study")
        pm.Deterministic("p1_hat", pm.math.sigmoid(alpha + delta), dims="study")
        pm.Deterministic("h_bliss_pop", pm.math.log1pexp(alpha_bar + mu) - pm.math.log1pexp(alpha_bar))
        pm.Deterministic("ard_pop_pp", (pm.math.sigmoid(alpha_bar + mu) - pm.math.sigmoid(alpha_bar)) * 100.0)

        pm.Binomial("k0_obs", n=n0, logit_p=alpha, observed=k0, dims="study")
        pm.Binomial("k1_obs", n=n1, logit_p=alpha + delta, observed=k1, dims="study")

        idata = pm.sample(
            draws=draws, tune=tune, chains=chains, target_accept=0.98,
            random_seed=seed, progressbar=False,
        )
        pm.compute_log_likelihood(idata, var_names=["k0_obs", "k1_obs"], progressbar=False)
        if with_ppc:
            idata.extend(pm.sample_prior_predictive(draws=2000, random_seed=seed))
            pm.sample_posterior_predictive(
                idata, var_names=["k0_obs", "k1_obs"],
                extend_inferencedata=True, random_seed=seed, progressbar=False,
            )
    return idata


def summarize_abscopal_row(
    label: str, idata: az.InferenceData, mu_prior: Tuple[float, float],
    mu_var: str = "mu", fixed_effect: bool = False,
) -> dict:
    post = idata.posterior
    mu_arr = post[mu_var].values.ravel()
    or_arr = np.exp(mu_arr)
    rng = np.random.default_rng(SEED)

    if fixed_effect:
        tau_lo = tau_med = tau_hi = 0.0
        pred_or = or_arr
    else:
        tau = post["tau"].values.ravel()
        tau_lo, tau_med, tau_hi = np.percentile(tau, [2.5, 50, 97.5])
        pred_or = np.exp(rng.normal(mu_arr, tau))

    arm_loo = az.loo(make_arm_loo_idata(idata), pointwise=True, var_name="arm_obs")
    lo95, lo66, med, hi66, hi95 = np.percentile(or_arr, [2.5, 17, 50, 83, 97.5])
    p_lo, p_hi = np.percentile(pred_or, [2.5, 97.5])

    if mu_var == "mu":
        hb = post["h_bliss_pop"].values.ravel()
        ard = post["ard_pop_pp"].values.ravel()
        hb_lo, hb_med, hb_hi = np.percentile(hb, [2.5, 50, 97.5])
        ard_lo, ard_med, ard_hi = np.percentile(ard, [2.5, 50, 97.5])
        bf10 = savage_dickey_bf10(mu_arr, mu_prior[0], mu_prior[1], 0.0)
    else:
        abar = post["alpha"].values.mean(axis=2).ravel()
        ard = (sigmoid_np(abar + mu_arr) - sigmoid_np(abar)) * 100.0
        hb_lo = hb_med = hb_hi = np.nan
        ard_lo, ard_med, ard_hi = np.percentile(ard, [2.5, 50, 97.5])
        bf10 = np.nan

    row = {
        "spec": label, "J": idata.posterior.sizes["study"],
        "OR_med": float(med), "OR_lo66": float(lo66), "OR_hi66": float(hi66),
        "OR_lo95": float(lo95), "OR_hi95": float(hi95),
        "P_OR_gt1": float(np.mean(or_arr > 1.0)),
        "P_OR_gt125": float(np.mean(or_arr > 1.25)),
        "P_OR_lt080": float(np.mean(or_arr < 0.80)),
        "P_ROPE": float(np.mean((or_arr >= 0.80) & (or_arr <= 1.25))),
        "ARD_med": float(ard_med), "ARD_lo95": float(ard_lo), "ARD_hi95": float(ard_hi),
        "P_ARD_gt5pp": float(np.mean(ard > 5.0)),
        "Bliss_med": float(hb_med), "Bliss_lo95": float(hb_lo), "Bliss_hi95": float(hb_hi),
        "Pred95_lo": float(p_lo), "Pred95_hi": float(p_hi), "Pred_P_gt1": float(np.mean(pred_or > 1.0)),
        "tau_med": float(tau_med), "tau_lo95": float(tau_lo), "tau_hi95": float(tau_hi),
        "BF10_null": float(bf10),
        "arm_elpd_loo": float(arm_loo.elpd_loo), "arm_pk_gt07": int((np.asarray(arm_loo.pareto_k) > 0.7).sum()),
        "diag": diag_str(idata),
    }
    return row


# ==============================================================================
# 4. FORMAL PD-L1 NSCLC INTERACTION MODULE (§7 — THEELEN ET AL., LRM 2021)
# ==============================================================================
def run_theelen_pdl1_module(df: pd.DataFrame) -> dict:
    sub = df[df["module"] == "NSCLC_PDL1_Theelen"]
    strata = [("Theelen_Pooled_LT1", "PD-L1 <1%", 0),
              ("Theelen_Pooled_1_49", "PD-L1 1–49%", 1),
              ("Theelen_Pooled_GE50", "PD-L1 ≥50%", 2)]
    rng = np.random.default_rng(SEED)

    lors, vars_w, xs, k0s, n0s, k1s, n1s = [], [], [], [], [], [], []
    rows, draws_map = [], {}
    for tr, lbl, xc in strata:
        r0 = sub[(sub["trial"] == tr) & (sub["cell_key"] == "01")].iloc[0]
        r1 = sub[(sub["trial"] == tr) & (sub["cell_key"] == "11")].iloc[0]
        k0, n0, k1, n1 = int(r0["k"]), int(r0["n"]), int(r1["k"]), int(r1["n"])
        k0s.append(k0); n0s.append(n0); k1s.append(k1); n1s.append(n1); xs.append(xc)
        lor = np.log((k1 / (n1 - k1)) / (k0 / (n0 - k0)))
        var = 1.0 / k1 + 1.0 / (n1 - k1) + 1.0 / k0 + 1.0 / (n0 - k0)
        lors.append(lor); vars_w.append(var)

        p0_d = rng.beta(k0 + 0.5, n0 - k0 + 0.5, size=S_EXACT)
        p1_d = rng.beta(k1 + 0.5, n1 - k1 + 0.5, size=S_EXACT)
        or_d = np.exp(logit_np(p1_d) - logit_np(p0_d))
        draws_map[lbl] = or_d
        rows.append({
            "stratum": lbl, "pembro_alone": f"{k0}/{n0} ({100*k0/n0:.1f}%)",
            "pembro_plus_rt": f"{k1}/{n1} ({100*k1/n1:.1f}%)",
            "wald_OR": float(np.exp(lor)),
            "wald_lo95": float(np.exp(lor - 1.96 * np.sqrt(var))),
            "wald_hi95": float(np.exp(lor + 1.96 * np.sqrt(var))),
            "bayes_ARD_pp": float(np.median((p1_d - p0_d) * 100.0)),
            "P_OR_gt125": float(np.mean(or_d > 1.25)),
        })

    # Unknown PD-L1 stratum (1/11 vs 4/11)
    p0_u = rng.beta(1.5, 10.5, size=S_EXACT); p1_u = rng.beta(4.5, 7.5, size=S_EXACT)
    or_u = np.exp(logit_np(p1_u) - logit_np(p0_u))
    draws_map["PD-L1 Unknown (11/arm)"] = or_u
    rows.append({
        "stratum": "PD-L1 Unknown (11/arm)", "pembro_alone": "1/11 (9.1%)", "pembro_plus_rt": "4/11 (36.4%)",
        "wald_OR": float((4/7)/(1/10)),
        "wald_lo95": float(np.exp(np.log((4/7)/(1/10)) - 1.96*np.sqrt(1/4+1/7+1+1/10))),
        "wald_hi95": float(np.exp(np.log((4/7)/(1/10)) + 1.96*np.sqrt(1/4+1/7+1+1/10))),
        "bayes_ARD_pp": float(np.median((p1_u - p0_u) * 100.0)),
        "P_OR_gt125": float(np.mean(or_u > 1.25)),
    })

    y = np.array(lors); w = 1.0 / np.array(vars_w); x = np.array(xs, dtype=float)
    yb = np.sum(w * y) / np.sum(w); xb = np.sum(w * x) / np.sum(w)
    Q = float(np.sum(w * (y - yb) ** 2))
    p_Q = float(1.0 - chi2.cdf(Q, df=2))
    I2 = float(max(0.0, (Q - 2.0) / Q) * 100.0) if Q > 0 else 0.0
    beta_tr = float(np.sum(w * (x - xb) * (y - yb)) / np.sum(w * (x - xb) ** 2))
    se_tr = float(1.0 / np.sqrt(np.sum(w * (x - xb) ** 2)))
    p_tr = float(2.0 * (1.0 - norm.cdf(abs(beta_tr) / se_tr)))

    # Validation assertions (§7)
    assert abs(Q - 0.445) < 0.01 and abs(p_Q - 0.80) < 0.02
    assert abs(beta_tr - (-0.261)) < 0.01 and abs(se_tr - 0.484) < 0.01

    # Hierarchical shrinkage ordinal interaction model (Req #8)
    with pm.Model():
        a_t = pm.Normal("a_t", -1.0, 1.5, shape=3)
        d0 = pm.Normal("d0", 0.0, 1.5)
        sig_b = pm.HalfNormal("sig_b", 0.5)
        b_ord = pm.Deterministic("b_ord", sig_b * pm.Normal("z_b", 0.0, 1.0))
        pm.Binomial("y0", n=np.array(n0s), logit_p=a_t, observed=np.array(k0s))
        pm.Binomial("y1", n=np.array(n1s), logit_p=a_t + d0 + b_ord * x, observed=np.array(k1s))
        id_th = pm.sample(draws=DRAWS, tune=TUNE, chains=CHAINS, target_accept=0.96, random_seed=SEED, progressbar=False)

    b_d = id_th.posterior["b_ord"].values.ravel()

    # Extreme missingness bounds (all 11/arm assigned to <1% vs all to >=50%)
    def calc_q_trend(clist):
        ys, ws = [], []
        for k0, n0, k1, n1 in clist:
            ys.append(np.log((k1 / (n1 - k1)) / (k0 / (n0 - k0))))
            ws.append(1.0 / (1/k1 + 1/(n1-k1) + 1/k0 + 1/(n0-k0)))
        ys, ws = np.array(ys), np.array(ws)
        ybar = np.sum(ws * ys) / np.sum(ws); xbar = np.sum(ws * x) / np.sum(ws)
        qv = float(np.sum(ws * (ys - ybar) ** 2))
        bv = float(np.sum(ws * (x - xbar) * (ys - ybar)) / np.sum(ws * (x - xbar) ** 2))
        sev = float(1.0 / np.sqrt(np.sum(ws * (x - xbar) ** 2)))
        return qv, float(1 - chi2.cdf(qv, 2)), bv, float(2 * (1 - norm.cdf(abs(bv) / sev)))

    miss_neg = calc_q_trend([(7, 47, 15, 40), (3, 14, 9, 19), (5, 15, 6, 13)])
    miss_pos = calc_q_trend([(6, 36, 11, 29), (3, 14, 9, 19), (6, 26, 10, 24)])

    th_path = os.path.join(DATA_DIR, "table3_nsclc_pdl1_theelen.csv")
    pd.DataFrame(rows).to_csv(th_path, index=False)
    SAVED_FILES.append(th_path)

    return {
        "table": pd.DataFrame(rows), "draws_map": draws_map,
        "Q": Q, "p_Q": p_Q, "I2": I2, "beta_tr": beta_tr, "se_tr": se_tr, "p_tr": p_tr,
        "bayes_b_med": float(np.median(b_d)), "bayes_b_lo": float(np.percentile(b_d, 2.5)),
        "bayes_b_hi": float(np.percentile(b_d, 97.5)), "bayes_P_neg": float(np.mean(b_d < 0)),
        "miss_neg": miss_neg, "miss_pos": miss_pos,
    }


# ==============================================================================
# 5. BREAST CROSS-TRIAL 2x2 DiD, FALSIFICATION, SIGNED-BIAS, POWER PRIOR, & 144-SPEC
# ==============================================================================
def run_breast_overhaul(df: pd.DataFrame) -> dict:
    rng = np.random.default_rng(SEED)

    def kn(mod, tr, ck):
        r = df[(df["module"] == mod) & (df["trial"] == tr) & (df["cell_key"] == ck)].iloc[0]
        return int(r["k"]), int(r["n"])

    k00_7fl, n00_7fl = kn("Breast_PDL1neg", "CheckMate_7FL", "00")
    k01_7fl, n01_7fl = kn("Breast_PDL1neg", "CheckMate_7FL", "01")
    k00_756, n00_756 = kn("Breast_PDL1neg", "KEYNOTE-756", "00")
    k01_756, n01_756 = kn("Breast_PDL1neg", "KEYNOTE-756", "01")
    k10_n, n10_n     = kn("Breast_PDL1neg", "Neo-CheckRay", "10")
    k11_n1, n11_n1   = kn("Breast_PDL1neg", "Neo-CheckRay", "11")
    k11_n2, n11_n2   = kn("Breast_PDL1neg", "Neo-CheckRay", "11d")
    k10_p, n10_p     = kn("Breast_PDL1pos", "Neo-CheckRay", "10")
    k11_p1, n11_p1   = kn("Breast_PDL1pos", "Neo-CheckRay", "11")

    k00_itt = kn("Breast_ITT", "CheckMate_7FL", "00")[0] + kn("Breast_ITT", "KEYNOTE-756", "00")[0]
    n00_itt = kn("Breast_ITT", "CheckMate_7FL", "00")[1] + kn("Breast_ITT", "KEYNOTE-756", "00")[1]
    k01_itt = kn("Breast_ITT", "CheckMate_7FL", "01")[0] + kn("Breast_ITT", "KEYNOTE-756", "01")[0]
    n01_itt = kn("Breast_ITT", "CheckMate_7FL", "01")[1] + kn("Breast_ITT", "KEYNOTE-756", "01")[1]
    k10_itt, n10_itt = kn("Breast_ITT", "Neo-CheckRay", "10")
    k11_itt, n11_itt = kn("Breast_ITT", "Neo-CheckRay", "11")

    k00_pl, n00_pl = k00_7fl + k00_756, n00_7fl + n00_756
    k01_pl, n01_pl = k01_7fl + k01_756, n01_7fl + n01_756

    p00_pl  = rng.beta(k00_pl + 0.5, n00_pl - k00_pl + 0.5, size=S_EXACT)
    p01_pl  = rng.beta(k01_pl + 0.5, n01_pl - k01_pl + 0.5, size=S_EXACT)
    p00_7fl = rng.beta(k00_7fl + 0.5, n00_7fl - k00_7fl + 0.5, size=S_EXACT)
    p01_7fl = rng.beta(k01_7fl + 0.5, n01_7fl - k01_7fl + 0.5, size=S_EXACT)
    p00_756 = rng.beta(k00_756 + 0.5, n00_756 - k00_756 + 0.5, size=S_EXACT)
    p01_756 = rng.beta(k01_756 + 0.5, n01_756 - k01_756 + 0.5, size=S_EXACT)
    p10_n   = rng.beta(k10_n + 0.5, n10_n - k10_n + 0.5, size=S_EXACT)
    p11_n1  = rng.beta(k11_n1 + 0.5, n11_n1 - k11_n1 + 0.5, size=S_EXACT)
    p11_n2  = rng.beta(k11_n2 + 0.5, n11_n2 - k11_n2 + 0.5, size=S_EXACT)
    p11_np  = rng.beta(k11_n1 + k11_n2 + 0.5, (n11_n1 + n11_n2) - (k11_n1 + k11_n2) + 0.5, size=S_EXACT)
    p10_p   = rng.beta(k10_p + 0.5, n10_p - k10_p + 0.5, size=S_EXACT)
    p11_p1  = rng.beta(k11_p1 + 0.5, n11_p1 - k11_p1 + 0.5, size=S_EXACT)
    p00_itt = rng.beta(k00_itt + 0.5, n00_itt - k00_itt + 0.5, size=S_EXACT)
    p01_itt = rng.beta(k01_itt + 0.5, n01_itt - k01_itt + 0.5, size=S_EXACT)
    p10_itt = rng.beta(k10_itt + 0.5, n10_itt - k10_itt + 0.5, size=S_EXACT)
    p11_itt = rng.beta(k11_itt + 0.5, n11_itt - k11_itt + 0.5, size=S_EXACT)

    # Validation target assertions (§11)
    ard_v   = ((p11_n1 - p10_n) - (p01_pl - p00_pl)) * 100.0
    bliss_v = (bliss_hazard_np(p11_n1) - bliss_hazard_np(p10_n)) - (bliss_hazard_np(p01_pl) - bliss_hazard_np(p00_pl))
    lror_v  = (logit_np(p11_n1) - logit_np(p10_n)) - (logit_np(p01_pl) - logit_np(p00_pl))
    assert abs(np.median(ard_v) - 19.5) < 1.5
    assert abs(np.median(bliss_v) - 0.239) < 0.015
    assert abs(np.median(np.exp(lror_v)) - 5.6) < 1.2
    assert abs(np.mean(ard_v > 5.0) - 0.95) < 0.03
    assert abs(np.mean(ard_v > 10.0) - 0.86) < 0.04

    # §4 Falsification checks
    or_rt_imp  = np.exp(logit_np(p10_n) - logit_np(p00_pl))
    ard_rt_imp = (p10_n - p00_pl) * 100.0
    _, p_fish_noici = fisher_exact([[k10_n, n10_n - k10_n], [k10_p, n10_p - k10_p]])
    _, p_fish_sici  = fisher_exact([[k11_n1, n11_n1 - k11_n1], [k11_p1, n11_p1 - k11_p1]])
    olec_diff = (p11_n2 - p11_n1) * 100.0

    # §5 Zero-mean bias saturation + Greenland signed bias + p10 clinical tipping curve
    sat_probs = {
        0.0: float(np.mean(lror_v > 0.0)),
        0.5: float(np.mean((lror_v + rng.normal(0.0, 0.5, S_EXACT)) > 0.0)),
        1.0: float(np.mean((lror_v + rng.normal(0.0, 1.0, S_EXACT)) > 0.0)),
    }
    delta_grid = np.linspace(0.0, 2.0, 81)
    pr_signed_gt0  = np.array([float(np.mean((lror_v - d) > 0.0)) for d in delta_grid])
    pr_signed_mcid = np.array([float(np.mean((lror_v - d) > np.log(1.25))) for d in delta_grid])

    p10_grid = np.linspace(0.02, 0.35, 67)
    ard_tip = ((p11_n1[:, None] - p10_grid[None, :]) - (p01_pl - p00_pl)[:, None]) * 100.0
    lror_tip = (logit_np(p11_n1)[:, None] - logit_np(p10_grid)[None, :]) - (logit_np(p01_pl) - logit_np(p00_pl))[:, None]
    pr_ard_tip0 = np.mean(ard_tip > 0.0, axis=0)
    pr_ard_tip5 = np.mean(ard_tip > 5.0, axis=0)
    pr_ror_tip1 = np.mean(lror_tip > 0.0, axis=0)

    # §11 1/29 Event Sensitivity (k10 = 0, 1, 2, 3, 4 out of 29)
    ev_sens_rows = []
    for k_alt in (0, 1, 2, 3, 4):
        p10_a = rng.beta(k_alt + 0.5, 29 - k_alt + 0.5, size=S_EXACT)
        ard_a = ((p11_n1 - p10_a) - (p01_pl - p00_pl)) * 100.0
        lror_a = (logit_np(p11_n1) - logit_np(p10_a)) - (logit_np(p01_pl) - logit_np(p00_pl))
        ev_sens_rows.append({
            "k10_of_29": f"{k_alt}/29 ({100*k_alt/29:.1f}%)",
            "ARD_med_pp": float(np.median(ard_a)), "ARD_lo95": float(np.percentile(ard_a, 2.5)), "ARD_hi95": float(np.percentile(ard_a, 97.5)),
            "Pr_ARD_gt5pp": float(np.mean(ard_a > 5.0)),
            "ROR_med": float(np.median(np.exp(lror_a))), "Pr_ROR_gt1": float(np.mean(lror_a > 0.0)),
        })
    ev_path = os.path.join(DATA_DIR, "breast_event_sensitivity_1_of_29.csv")
    pd.DataFrame(ev_sens_rows).to_csv(ev_path, index=False)
    SAVED_FILES.append(ev_path)

    # §10 Exact Normalized Power-Prior Borrowing Sweep (W in [0, 1]) on verified 7FL+756
    w_grid = [0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0]
    pp_rows = []
    for W in w_grid:
        q00 = rng.beta(W * k00_pl + 0.5, W * (n00_pl - k00_pl) + 0.5, size=S_EXACT)
        q01 = rng.beta(W * k01_pl + 0.5, W * (n01_pl - k01_pl) + 0.5, size=S_EXACT)
        ard_w = ((p11_n1 - p10_n) - (q01 - q00)) * 100.0
        bh_w  = (bliss_hazard_np(p11_n1) - bliss_hazard_np(p10_n)) - (bliss_hazard_np(q01) - bliss_hazard_np(q00))
        lr_w  = (logit_np(p11_n1) - logit_np(p10_n)) - (logit_np(q01) - logit_np(q00))
        pp_rows.append({
            "W_external": W, "eff_n_ext": int(round(W * (n00_pl + n01_pl))),
            "ARD_med": float(np.median(ard_w)), "ARD_lo95": float(np.percentile(ard_w, 2.5)), "ARD_hi95": float(np.percentile(ard_w, 97.5)),
            "Pr_ARD_gt5pp": float(np.mean(ard_w > 5.0)),
            "Bliss_med": float(np.median(bh_w)), "Pr_Bliss_gt0": float(np.mean(bh_w > 0.0)),
            "ROR_med": float(np.median(np.exp(lr_w))), "Pr_ROR_gt1": float(np.mean(lr_w > 0.0)),
        })
    pp_df = pd.DataFrame(pp_rows)
    pp_path = os.path.join(DATA_DIR, "breast_power_prior_sweep.csv")
    pp_df.to_csv(pp_path, index=False)
    SAVED_FILES.append(pp_path)

    # Table 2 Main Summary (with Assumed tau grid: 0.0, 0.35, 0.75, 1.50 — §6)
    def build_row(lbl, a00, a01, a10, a11, tau_a):
        ard = ((a11 - a10) - (a01 - a00)) * 100.0
        bh  = (bliss_hazard_np(a11) - bliss_hazard_np(a10)) - (bliss_hazard_np(a01) - bliss_hazard_np(a00))
        lr  = (logit_np(a11) - logit_np(a10)) - (logit_np(a01) - logit_np(a00))
        if tau_a > 0.0:
            lr  = lr  + rng.normal(0.0, np.sqrt(2.0) * tau_a, size=S_EXACT)
            bh  = bh  + rng.normal(0.0, 0.22 * tau_a, size=S_EXACT)
            ard = ard + rng.normal(0.0, 18.0 * tau_a, size=S_EXACT)
        ror = np.exp(lr)
        return {
            "spec": lbl, "tau_assumed": tau_a,
            "ARD_med": float(np.median(ard)), "ARD_lo66": float(np.percentile(ard, 17)), "ARD_hi66": float(np.percentile(ard, 83)),
            "ARD_lo95": float(np.percentile(ard, 2.5)), "ARD_hi95": float(np.percentile(ard, 97.5)),
            "Pr_ARD_gt0": float(np.mean(ard > 0)), "Pr_ARD_gt5pp": float(np.mean(ard > 5.0)),
            "Pr_ARD_gt10pp": float(np.mean(ard > 10.0)), "Pr_ARD_ROPE": float(np.mean(np.abs(ard) <= 5.0)),
            "Bliss_med": float(np.median(bh)), "Bliss_lo95": float(np.percentile(bh, 2.5)), "Bliss_hi95": float(np.percentile(bh, 97.5)),
            "Pr_Bliss_gt0": float(np.mean(bh > 0)), "Pr_Bliss_gt005": float(np.mean(bh > 0.05)),
            "ROR_med": float(np.median(ror)), "ROR_lo95": float(np.percentile(ror, 2.5)), "ROR_hi95": float(np.percentile(ror, 97.5)),
            "Pr_ROR_gt1": float(np.mean(lr > 0)), "Pr_ROR_gt125": float(np.mean(ror > 1.25)),
        }, {"ard": ard, "bliss": bh, "ror": ror, "lror": lr}

    t2_rows, t2_draws = [], {}
    for lbl, a00, a01, a10, a11, ta in [
        ("ITT — Pooled 7FL+756, Single_ICI (assumed tau=0)",         p00_itt, p01_itt, p10_itt, p11_itt, 0.00),
        ("PD-L1− — Pooled 7FL+756, Single_ICI [Primary FE, tau=0]",  p00_pl,  p01_pl,  p10_n,   p11_n1,  0.00),
        ("PD-L1− — Pooled 7FL+756, Single_ICI (assumed tau=0.35)",   p00_pl,  p01_pl,  p10_n,   p11_n1,  0.35),
        ("PD-L1− — Pooled 7FL+756, Single_ICI (assumed tau=0.75)",   p00_pl,  p01_pl,  p10_n,   p11_n1,  0.75),
        ("PD-L1− — Pooled 7FL+756, Single_ICI (assumed tau=1.50)",   p00_pl,  p01_pl,  p10_n,   p11_n1,  1.50),
        ("PD-L1− — vs CheckMate 7FL SP142− (tau=0)",                 p00_7fl, p01_7fl, p10_n,   p11_n1,  0.00),
        ("PD-L1− — vs KEYNOTE-756 CPS<1 (tau=0)",                    p00_756, p01_756, p10_n,   p11_n1,  0.00),
        ("PD-L1− — Pooled 7FL+756, Single+Double (tau=0)",           p00_pl,  p01_pl,  p10_n,   p11_np,  0.00),
    ]:
        r, d = build_row(lbl, a00, a01, a10, a11, ta)
        t2_rows.append(r); t2_draws[lbl] = d
    t2_df = pd.DataFrame(t2_rows)
    t2_path = os.path.join(DATA_DIR, "table2_breast_multiscale_did.csv")
    t2_df.to_csv(t2_path, index=False)
    SAVED_FILES.append(t2_path)

    # §9 Full 144-Specification Curve
    spec_rows = []
    for c_nm, c00, m00, c01, m01 in [("Pooled 7FL+756", k00_pl, n00_pl, k01_pl, n01_pl),
                                      ("CheckMate 7FL", k00_7fl, n00_7fl, k01_7fl, n01_7fl),
                                      ("KEYNOTE-756", k00_756, n00_756, k01_756, n01_756)]:
        for a_nm, c11, m11 in [("Single_ICI", k11_n1, n11_n1), ("Single+Double", k11_n1 + k11_n2, n11_n1 + n11_n2)]:
            for pr_nm, ap in [("Jeffreys Beta(0.5,0.5)", 0.5), ("Uniform Beta(1,1)", 1.0)]:
                q00 = rng.beta(c00 + ap, m00 - c00 + ap, size=8000)
                q01 = rng.beta(c01 + ap, m01 - c01 + ap, size=8000)
                q10 = rng.beta(k10_n + ap, n10_n - k10_n + ap, size=8000)
                q11 = rng.beta(c11 + ap, m11 - c11 + ap, size=8000)
                b_ard = ((q11 - q10) - (q01 - q00)) * 100.0
                b_bh  = (bliss_hazard_np(q11) - bliss_hazard_np(q10)) - (bliss_hazard_np(q01) - bliss_hazard_np(q00))
                b_lr  = (logit_np(q11) - logit_np(q10)) - (logit_np(q01) - logit_np(q00))
                for ta in (0.0, 0.35, 0.75, 1.50):
                    sa = b_ard + (rng.normal(0, 18.0 * ta, 8000) if ta > 0 else 0)
                    sb = b_bh  + (rng.normal(0, 0.22 * ta, 8000) if ta > 0 else 0)
                    sl = b_lr  + (rng.normal(0, np.sqrt(2.0) * ta, 8000) if ta > 0 else 0)
                    for sc, arr, mcid in [("ARD", sa, 5.0), ("Bliss-Hazard", sb, 0.05), ("Logit ROR", sl, np.log(1.25))]:
                        spec_rows.append({
                            "comparator": c_nm, "arm": a_nm, "prior": pr_nm, "tau_assumed": ta, "scale": sc,
                            "Pr_gt0": float(np.mean(arr > 0)), "Pr_gt_MCID": float(np.mean(arr > mcid)),
                            "is_primary": (c_nm == "Pooled 7FL+756" and a_nm == "Single_ICI" and ap == 0.5 and ta == 0.0 and sc == "ARD"),
                        })
    spec_df = pd.DataFrame(spec_rows)
    assert len(spec_df) == 144
    sp_path = os.path.join(DATA_DIR, "breast_specification_curve.csv")
    spec_df.to_csv(sp_path, index=False)
    SAVED_FILES.append(sp_path)

    return {
        "t2_df": t2_df, "t2_draws": t2_draws, "spec_df": spec_df, "pp_df": pp_df, "ev_df": pd.DataFrame(ev_sens_rows),
        "or_rt_imp": or_rt_imp, "ard_rt_imp": ard_rt_imp,
        "p_fish_noici": p_fish_noici, "p_fish_sici": p_fish_sici, "olec_diff": olec_diff,
        "sat_probs": sat_probs, "delta_grid": delta_grid, "pr_signed_gt0": pr_signed_gt0, "pr_signed_mcid": pr_signed_mcid,
        "p10_grid": p10_grid, "pr_ard_tip0": pr_ard_tip0, "pr_ard_tip5": pr_ard_tip5, "pr_ror_tip1": pr_ror_tip1,
        "lror_sd": float(np.std(lror_v)),
    }


# ==============================================================================
# 6. RECTAL, ALTORKI, SURVIVAL LAYER (§12), FORKING-PATHS (§8), & SBC/RECOVERY (§13)
# ==============================================================================
def run_rectal_and_altorki(df: pd.DataFrame) -> Tuple[dict, dict]:
    rng = np.random.default_rng(SEED)

    def bp(k0, n0, k1, n1):
        p0 = rng.beta(k0 + 0.5, n0 - k0 + 0.5, size=S_EXACT)
        p1 = rng.beta(k1 + 0.5, n1 - k1 + 0.5, size=S_EXACT)
        return p0, p1, np.exp(logit_np(p1) - logit_np(p0))

    p10_st2, p11_st2, or_st2 = bp(48, 247, 88, 211)
    p01_tor, p11_tor, or_tor = bp(19, 58, 23, 52)
    _, _, or_sp1 = bp(16, 49, 29, 49)
    _, _, or_nrg = bp(20, 68, 22, 69)
    ror_st2_nrg = or_st2 / or_nrg
    p11_comb = (211.0 * p11_st2 + 52.0 * p11_tor) / 263.0

    # FOWARC (10/152) Power-Prior Borrowing Sweep (Req #10)
    fow_pp = []
    for W in (0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0):
        p00_w = rng.beta(W * 10 + 0.5, W * 142 + 0.5, size=S_EXACT)
        p00_s = np.minimum(p00_w, np.minimum(p10_st2, p01_tor) - 0.005)
        ard_w = (p11_comb - p10_st2 - p01_tor + p00_s) * 100.0
        bh_w  = (bliss_hazard_np(p11_comb) - bliss_hazard_np(p10_st2)) - (bliss_hazard_np(p01_tor) - bliss_hazard_np(p00_s))
        fow_pp.append({
            "W_external": W, "ARD_med": float(np.median(ard_w)),
            "ARD_lo95": float(np.percentile(ard_w, 2.5)), "ARD_hi95": float(np.percentile(ard_w, 97.5)),
            "Bliss_med": float(np.median(bh_w)), "Pr_Bliss_gt0": float(np.mean(bh_w > 0)),
        })

    p00_grid = np.linspace(0.04, 0.17, 27)
    p00_safe = np.minimum(p00_grid[None, :], np.minimum(p10_st2, p01_tor)[:, None] - 0.005)
    rect_bh  = (bliss_hazard_np(p11_comb)[:, None] - bliss_hazard_np(p10_st2)[:, None]) - (bliss_hazard_np(p01_tor)[:, None] - bliss_hazard_np(p00_safe))
    rect_ard = (p11_comb[:, None] - p10_st2[:, None] - p01_tor[:, None] + p00_safe) * 100.0

    alt = {
        "p01_mpr": rng.beta(2.5, 28.5, size=S_EXACT), "p11_mpr": rng.beta(16.5, 14.5, size=S_EXACT),
        "p01_pcr": rng.beta(0.5, 30.5, size=S_EXACT), "p11_pcr": rng.beta(8.5, 22.5, size=S_EXACT),
        "pmis_mpr": rng.beta(22.5, 13.5, size=S_EXACT),
    }
    return {
        "or_st2": or_st2, "or_tor": or_tor, "or_sp1": or_sp1, "or_nrg": or_nrg, "ror_st2_nrg": ror_st2_nrg,
        "fow_pp_df": pd.DataFrame(fow_pp), "p00_grid": p00_grid, "rect_bh": rect_bh, "rect_ard": rect_ard,
    }, alt


def run_survival_layer() -> dict:
    """Req #12: Time-to-Event Bayesian RE synthesis (Abscopal & Curative Phase III)."""
    # Verified log-HRs & SEs: (name, group, endpoint, hr, lo, hi, ci_z)
    surv_data = [
        ("Theelen Pooled (NSCLC)", "Abscopal_PFS", "PFS", 0.67, 0.45, 0.99, 1.96),
        ("CHEERS (Basket)",        "Abscopal_PFS", "PFS", 0.95, 0.58, 1.53, 1.96),
        ("Schoenfeld HFRT (NSCLC)","Abscopal_PFS", "PFS", 0.81, 0.60, 1.58, 1.645),
        ("Theelen Pooled (NSCLC)", "Abscopal_OS",  "OS",  0.67, 0.54, 0.84, 1.96),
        ("CHEERS (Basket)",        "Abscopal_OS",  "OS",  0.82, 0.48, 1.41, 1.96),
        ("Schoenfeld HFRT (NSCLC)","Abscopal_OS",  "OS",  0.61, 0.30, 1.22, 1.645),
        ("KEYNOTE-867 (SBRT Ph3)", "Curative_EFS", "EFS", 0.92, 0.69, 1.24, 1.96),
        ("I-SABR (SABR Ph2)",      "Curative_EFS", "EFS", 0.38, 0.19, 0.75, 1.96),
        ("JAVELIN HN100 (CRT Ph3)","Curative_EFS", "PFS", 1.21, 0.93, 1.57, 1.96),
        ("KEYNOTE-867 (SBRT Ph3)", "Curative_OS",  "OS",  1.33, 0.93, 1.90, 1.96),
        ("SWOG S1914 (SBRT Ph3)",  "Curative_OS",  "OS",  1.04, 0.69, 1.58, 1.96),
        ("JAVELIN HN100 (CRT Ph3)","Curative_OS",  "OS",  1.31, 0.93, 1.85, 1.96),
    ]
    df_s = pd.DataFrame(surv_data, columns=["trial", "group", "endpoint", "hr", "lo", "hi", "z"])
    df_s["log_hr"] = np.log(df_s["hr"])
    df_s["se"] = (np.log(df_s["hi"]) - np.log(df_s["lo"])) / (2.0 * df_s["z"])

    pooled = {}
    for grp in ("Abscopal_PFS", "Abscopal_OS", "Curative_EFS", "Curative_OS"):
        g = df_s[df_s["group"] == grp]
        with pm.Model():
            mu_h = pm.Normal("mu_h", 0.0, 0.75)
            tau_h = pm.HalfNormal("tau_h", 0.35)
            th_h = mu_h + tau_h * pm.Normal("z_h", 0.0, 1.0, shape=len(g))
            pm.Normal("obs_h", mu=th_h, sigma=g["se"].values, observed=g["log_hr"].values)
            id_h = pm.sample(draws=DRAWS, tune=TUNE, chains=CHAINS, target_accept=0.96, random_seed=SEED, progressbar=False)
        hr_d = np.exp(id_h.posterior["mu_h"].values.ravel())
        pooled[grp] = {
            "draws": hr_d, "med": float(np.median(hr_d)),
            "lo95": float(np.percentile(hr_d, 2.5)), "hi95": float(np.percentile(hr_d, 97.5)),
            "P_lt1": float(np.mean(hr_d < 1.0)), "P_lt085": float(np.mean(hr_d < 0.85)),
        }
    sp = os.path.join(DATA_DIR, "table4_survival_layer.csv")
    df_s.to_csv(sp, index=False)
    SAVED_FILES.append(sp)
    return {"df": df_s, "pooled": pooled}


def run_forking_paths_shrinkage(module_effects: List[Tuple[str, float, float]]) -> pd.DataFrame:
    """Req #8: Shared hyperprior across modules quantifying multiple-comparison shrinkage."""
    names = [x[0] for x in module_effects]
    y = np.array([x[1] for x in module_effects])
    se = np.array([x[2] for x in module_effects])
    with pm.Model():
        mu_all = pm.Normal("mu_all", 0.0, 1.0)
        tau_mod = pm.HalfNormal("tau_mod", 0.75)
        th_m = pm.Deterministic("th_m", mu_all + tau_mod * pm.Normal("z_m", 0.0, 1.0, shape=len(y)))
        pm.Normal("obs_m", mu=th_m, sigma=se, observed=y)
        id_fp = pm.sample(draws=DRAWS, tune=TUNE, chains=CHAINS, target_accept=0.96, random_seed=SEED, progressbar=False)
    th_d = id_fp.posterior["th_m"].values.reshape(-1, len(y))
    rows = []
    for j, nm in enumerate(names):
        rows.append({
            "module": nm, "raw_logOR": float(y[j]), "raw_SE": float(se[j]),
            "shrunk_OR_med": float(np.median(np.exp(th_d[:, j]))),
            "shrunk_OR_lo95": float(np.percentile(np.exp(th_d[:, j]), 2.5)),
            "shrunk_OR_hi95": float(np.percentile(np.exp(th_d[:, j]), 97.5)),
            "shrunk_P_gt1": float(np.mean(th_d[:, j] > 0.0)),
            "shrunk_P_gt125": float(np.mean(np.exp(th_d[:, j]) > 1.25)),
        })
    fp_df = pd.DataFrame(rows)
    fp_path = os.path.join(DATA_DIR, "forking_paths_module_shrinkage.csv")
    fp_df.to_csv(fp_path, index=False)
    SAVED_FILES.append(fp_path)
    return fp_df


def run_fake_data_and_sbc(n0: np.ndarray, n1: np.ndarray) -> dict:
    """Req #13: Fake-data recovery (null mu=0 & true mu=+1.0) + SBC (20 replicates)."""
    rng = np.random.default_rng(SEED + 99)
    fake_res = {}
    for tag, mu_true, tau_true in [("Null (mu=0.0)", 0.0, 0.15), ("True Effect (mu=+1.0)", 1.0, 0.20)]:
        a_tr = rng.normal(-1.2, 0.4, size=len(n0))
        d_tr = rng.normal(mu_true, tau_true, size=len(n0))
        k0_s = rng.binomial(n0, sigmoid_np(a_tr))
        k1_s = rng.binomial(n1, sigmoid_np(a_tr + d_tr))
        id_s = fit_abscopal_meta([f"Sim{i}" for i in range(len(n0))], k0_s, n0, k1_s, n1,
                                 draws=800, tune=800, chains=2, seed=SEED + 1)
        m_d = id_s.posterior["mu"].values.ravel()
        lo, med, hi = np.percentile(m_d, [2.5, 50, 97.5])
        assert lo <= mu_true <= hi, f"Fake-data recovery failed for {tag}: {mu_true} not in [{lo}, {hi}]"
        fake_res[tag] = {"true": mu_true, "med": float(med), "lo95": float(lo), "hi95": float(hi), "draws": m_d}

    # Lightweight SBC (20 prior-predictive draws of primary model)
    R_sbc = 20
    ranks_mu, ranks_tau = [], []
    for r in range(R_sbc):
        a_r = rng.normal(0.0, 1.5, size=len(n0))
        m_r = rng.normal(0.0, 1.0)
        t_r = abs(rng.normal(0.0, 0.5))
        d_r = rng.normal(m_r, t_r, size=len(n0))
        k0_r = rng.binomial(n0, sigmoid_np(a_r))
        k1_r = rng.binomial(n1, sigmoid_np(a_r + d_r))
        id_r = fit_abscopal_meta([f"S{i}" for i in range(len(n0))], k0_r, n0, k1_r, n1,
                                 mu_prior=(0.0, 1.0), tau_scale=0.5, draws=300, tune=300, chains=2, seed=SEED + 100 + r)
        ranks_mu.append(float(np.mean(id_r.posterior["mu"].values.ravel() < m_r)))
        ranks_tau.append(float(np.mean(id_r.posterior["tau"].values.ravel() < t_r)))

    ks_mu = kstest(ranks_mu, "uniform")
    ks_tau = kstest(ranks_tau, "uniform")
    return {
        "fake": fake_res,
        "sbc_ranks_mu": np.array(ranks_mu), "sbc_ranks_tau": np.array(ranks_tau),
        "sbc_ks_p_mu": float(ks_mu.pvalue), "sbc_ks_p_tau": float(ks_tau.pvalue),
    }


# ==============================================================================
# 7. MAIN PIPELINE + 14 STANDALONE 300-DPI FIGURES + JSON EXPORT
# ==============================================================================
if __name__ == "__main__":
    df_master = load_and_verify_master_csv()
    write_identification_and_session()

    # --- MODULE 1: PRIMARY ABSCOPAL (J=5; CHEERS 11/51 vs 12/45) ---
    c5_names, c5_k0, c5_n0, c5_k1, c5_n1 = extract_pairs(df_master, ["Primary_Abscopal"])
    c7_names, c7_k0, c7_n0, c7_k1, c7_n1 = extract_pairs(df_master, ["Primary_Abscopal", "Sens_NonComp_Abscopal"])
    m12_names, m12_k0, m12_n0, m12_k1, m12_n1 = extract_pairs(df_master, ["Primary_Abscopal"], mdacc_12wk=True)
    unp7_df, unp7_or = sample_unpooled_exact_conjugate([
        BinaryRCT(nm, nm.split()[0], int(a), int(b), int(c), int(d))
        for nm, a, b, c, d in zip(c7_names, c7_k0, c7_n0, c7_k1, c7_n1)
    ])

    # 4+ Prior Families + FE + 12-wk MDACC + J=7 + Subgroup Shrinkage + Egger Selection
    id_prim   = fit_abscopal_meta(c5_names, c5_k0, c5_n0, c5_k1, c5_n1, mu_prior=(0.0, 1.5), tau_prior="halfnormal", tau_scale=0.75, with_ppc=True)
    id_skep   = fit_abscopal_meta(c5_names, c5_k0, c5_n0, c5_k1, c5_n1, mu_prior=(0.0, 0.35), tau_prior="halfnormal", tau_scale=0.50)
    id_enth   = fit_abscopal_meta(c5_names, c5_k0, c5_n0, c5_k1, c5_n1, mu_prior=(0.50, 0.50), tau_prior="halfnormal", tau_scale=0.75)
    id_turner = fit_abscopal_meta(c5_names, c5_k0, c5_n0, c5_k1, c5_n1, mu_prior=(0.0, 1.0), tau_prior="turner")
    id_fe5    = fit_abscopal_meta(c5_names, c5_k0, c5_n0, c5_k1, c5_n1, fixed_effect=True, mu_prior=(0.0, 1.5))
    id_12wk   = fit_abscopal_meta(m12_names, m12_k0, m12_n0, m12_k1, m12_n1, mu_prior=(0.0, 1.5), tau_prior="halfnormal", tau_scale=0.75)
    id_j7     = fit_abscopal_meta(c7_names, c7_k0, c7_n0, c7_k1, c7_n1, mu_prior=(0.0, 1.5), tau_prior="halfnormal", tau_scale=0.75)
    id_sub    = fit_abscopal_meta(c5_names, c5_k0, c5_n0, c5_k1, c5_n1, covariate=np.array([1, 1, 0, 0, 0]), shrink_sub_sd=0.50)
    id_egger  = fit_abscopal_meta(c5_names, c5_k0, c5_n0, c5_k1, c5_n1, egger_se=True)

    # Req #7: Bayesian Stacking across RE / FE / Skeptical / Turner via Arm-Level PSIS-LOO
    stack_cmp = az.compare({
        "RE_Primary":  make_arm_loo_idata(id_prim),
        "FE_Null":     make_arm_loo_idata(id_fe5),
        "RE_Skeptical":make_arm_loo_idata(id_skep),
        "RE_Turner":   make_arm_loo_idata(id_turner),
    }, ic="loo", method="stacking", var_name="arm_obs")
    st_weights = stack_cmp["weight"].to_dict()
    rng_st = np.random.default_rng(SEED)
    st_pool_or = []
    for nm, id_m in [("RE_Primary", id_prim), ("FE_Null", id_fe5), ("RE_Skeptical", id_skep), ("RE_Turner", id_turner)]:
        n_take = max(1, int(round(st_weights.get(nm, 0.0) * 6000)))
        draws_m = id_m.posterior["OR_mu"].values.ravel()
        st_pool_or.append(rng_st.choice(draws_m, size=n_take, replace=True))
    stacked_or = np.concatenate(st_pool_or)

    # Prior-only summary (Req #5)
    pr_or = np.exp(id_prim.prior["mu"].values.ravel())
    p_rows = [
        {"spec": "Prior Only: N(0, 1.5)", "J": 0, "OR_med": float(np.median(pr_or)),
         "OR_lo66": float(np.percentile(pr_or, 17)), "OR_hi66": float(np.percentile(pr_or, 83)),
         "OR_lo95": float(np.percentile(pr_or, 2.5)), "OR_hi95": float(np.percentile(pr_or, 97.5)),
         "P_OR_gt1": float(np.mean(pr_or > 1)), "P_OR_gt125": float(np.mean(pr_or > 1.25)),
         "P_OR_lt080": float(np.mean(pr_or < 0.80)), "P_ROPE": float(np.mean((pr_or >= 0.80) & (pr_or <= 1.25))),
         "ARD_med": np.nan, "ARD_lo95": np.nan, "ARD_hi95": np.nan, "P_ARD_gt5pp": np.nan,
         "Bliss_med": np.nan, "Bliss_lo95": np.nan, "Bliss_hi95": np.nan,
         "Pred95_lo": np.nan, "Pred95_hi": np.nan, "Pred_P_gt1": np.nan,
         "tau_med": float(np.median(id_prim.prior["tau"].values)), "tau_lo95": float(np.percentile(id_prim.prior["tau"].values, 2.5)),
         "tau_hi95": float(np.percentile(id_prim.prior["tau"].values, 97.5)), "BF10_null": 1.0,
         "arm_elpd_loo": np.nan, "arm_pk_gt07": 0, "diag": "Prior-only"},
        summarize_abscopal_row("Primary RE: Weakly Inf N(0,1.5), HN(0.75)", id_prim,   (0.0, 1.5)),
        summarize_abscopal_row("Prior Sens: Skeptical N(0,0.35), HN(0.50)", id_skep,   (0.0, 0.35)),
        summarize_abscopal_row("Prior Sens: Enthusiastic N(0.5,0.5)",       id_enth,   (0.5, 0.50)),
        summarize_abscopal_row("Prior Sens: Empirical Turner LN(-1.25)",    id_turner, (0.0, 1.0)),
        summarize_abscopal_row("Model Sens: Fixed-Effect (tau=0)",          id_fe5,    (0.0, 1.5), fixed_effect=True),
        summarize_abscopal_row("Endpoint Sens: MDACC 12-wk ARR (7/36,12/36)", id_12wk, (0.0, 1.5)),
        summarize_abscopal_row("Inclusion Sens: All Randomized (J=7)",      id_j7,     (0.0, 1.5)),
        summarize_abscopal_row("Selection Sens: Precision-Regressed Egger", id_egger,  (0.0, 1.5)),
        summarize_abscopal_row("Exploratory Shrinkage: Other/Refract (x=0)",id_sub,    (0.0, 1.5), mu_var="mu_x0"),
        summarize_abscopal_row("Exploratory Shrinkage: ICI-Naive NSCLC (x=1)", id_sub, (0.0, 1.5), mu_var="mu_x1"),
    ]
    loso_rows, loso_draws = [], {}
    for j, nm in enumerate(c5_names):
        idx_k = [i for i in range(len(c5_names)) if i != j]
        id_l = fit_abscopal_meta([c5_names[i] for i in idx_k], c5_k0[idx_k], c5_n0[idx_k], c5_k1[idx_k], c5_n1[idx_k])
        lbl = f"Excluding {nm}"
        loso_rows.append(summarize_abscopal_row(lbl, id_l, (0.0, 1.5)))
        loso_draws[lbl] = id_l.posterior["OR_mu"].values.ravel()

    t1_path = os.path.join(DATA_DIR, "table1_primary_abscopal_synthesis.csv")
    pd.DataFrame(p_rows + loso_rows).to_csv(t1_path, index=False)
    SAVED_FILES.append(t1_path)

    # --- MODULES 2, 3, 4, SURVIVAL, FORKING PATHS, & SBC/RECOVERY ---
    th_res = run_theelen_pdl1_module(df_master)
    br_res = run_breast_overhaul(df_master)
    rect_res, alt_res = run_rectal_and_altorki(df_master)
    surv_res = run_survival_layer()

    # Req #8: Forking-paths cross-module shrinkage check
    br_neg_lr = br_res["t2_draws"]["PD-L1− — Pooled 7FL+756, Single_ICI [Primary FE, tau=0]"]["lror"]
    br_itt_lr = br_res["t2_draws"]["ITT — Pooled 7FL+756, Single_ICI (assumed tau=0)"]["lror"]
    fp_df = run_forking_paths_shrinkage([
        ("Primary Abscopal (J=5)", float(np.median(id_prim.posterior["mu"].values)), float(np.std(id_prim.posterior["mu"].values))),
        ("Breast PD-L1- DiD",      float(np.median(br_neg_lr)), float(np.std(br_neg_lr))),
        ("Breast ITT DiD",         float(np.median(br_itt_lr)), float(np.std(br_itt_lr))),
        ("Rectal STELLAR II pCR",  float(np.median(np.log(rect_res["or_st2"]))), float(np.std(np.log(rect_res["or_st2"])))),
        ("Rectal NRG-GI002 pCR",   float(np.median(np.log(rect_res["or_nrg"]))), float(np.std(np.log(rect_res["or_nrg"])))),
        ("NSCLC Altorki MPR",      float(np.median(logit_np(alt_res["p11_mpr"]) - logit_np(alt_res["p01_mpr"]))),
                                   float(np.std(logit_np(alt_res["p11_mpr"]) - logit_np(alt_res["p01_mpr"])))),
    ])

    val_res = run_fake_data_and_sbc(c5_n0, c5_n1)

    # ==========================================================================
    # EXPORT AUTO-SYNCED `data/summary_metrics.json` (ZERO HAND-TYPED NUMBERS!)
    # ==========================================================================
    r_pr = p_rows[1]; r_sk = p_rows[2]; r_en = p_rows[3]; r_tu = p_rows[4]; r_fe = p_rows[5]
    r_12 = p_rows[6]; r_j7 = p_rows[7]; r_eg = p_rows[8]; r_x0 = p_rows[9]; r_x1 = p_rows[10]
    b_itt = br_res["t2_df"].iloc[0]; b_fe = br_res["t2_df"].iloc[1]
    b_t35 = br_res["t2_df"].iloc[2]; b_t75 = br_res["t2_df"].iloc[3]; b_t15 = br_res["t2_df"].iloc[4]
    b_7fl = br_res["t2_df"].iloc[5]; b_756 = br_res["t2_df"].iloc[6]

    dm = diag_metrics(id_prim); bfmis = az.bfmi(id_prim)
    or_sens_vals = [r_pr["OR_med"], r_sk["OR_med"], r_en["OR_med"], r_tu["OR_med"]]
    pr_sens_vals = [r_pr["P_OR_gt1"]*100, r_sk["P_OR_gt1"]*100, r_en["P_OR_gt1"]*100, r_tu["P_OR_gt1"]*100]

    grid_alt = np.linspace(0.0, 0.70, 71)
    ibh_m = bliss_hazard_np(alt_res["p11_mpr"])[:, None] - bliss_hazard_np(grid_alt)[None, :] - bliss_hazard_np(alt_res["p01_mpr"])[:, None]
    ibh_p = bliss_hazard_np(alt_res["p11_pcr"])[:, None] - bliss_hazard_np(grid_alt)[None, :] - bliss_hazard_np(alt_res["p01_pcr"])[:, None]
    mpr_p95 = float(grid_alt[np.where(np.percentile(ibh_m, 2.5, axis=0) > 0)[0][-1]] * 100)
    mpr_med_c = float(grid_alt[np.argmin(np.abs(np.median(ibh_m, axis=0)))] * 100)

    idx_fow = int(np.argmin(np.abs(rect_res["p00_grid"] - 0.066)))
    p10_tip50 = float(br_res["p10_grid"][np.argmin(np.abs(br_res["pr_ard_tip0"] - 0.50))] * 100)
    p10_tip5  = float(br_res["p10_grid"][np.argmin(np.abs(br_res["pr_ard_tip5"] - 0.50))] * 100)
    d070_pr = float(br_res["pr_signed_gt0"][np.argmin(np.abs(br_res["delta_grid"] - 0.70))] * 100)
    d100_pr = float(br_res["pr_signed_gt0"][np.argmin(np.abs(br_res["delta_grid"] - 1.00))] * 100)
    d150_pr = float(br_res["pr_signed_gt0"][np.argmin(np.abs(br_res["delta_grid"] - 1.50))] * 100)

    M = {
        "total_specs_run": str(len(p_rows) + len(loso_rows) + len(br_res["spec_df"]) + len(br_res["pp_df"]) + len(br_res["ev_df"]) + 4),
        "prim_or": f"{r_pr['OR_med']:.2f}", "prim_cri66": f"{r_pr['OR_lo66']:.2f}–{r_pr['OR_hi66']:.2f}",
        "prim_cri95": f"{r_pr['OR_lo95']:.2f}–{r_pr['OR_hi95']:.2f}",
        "prim_p_gt1": f"{r_pr['P_OR_gt1']*100:.1f}%", "prim_p_gt125": f"{r_pr['P_OR_gt125']*100:.1f}%",
        "prim_p_rope": f"{r_pr['P_ROPE']*100:.1f}%", "prim_p_lt080": f"{r_pr['P_OR_lt080']*100:.1f}%",
        "prim_ard": f"{r_pr['ARD_med']:+.1f} pp ({r_pr['ARD_lo95']:+.1f} to {r_pr['ARD_hi95']:+.1f})",
        "prim_p_ard5": f"{r_pr['P_ARD_gt5pp']*100:.1f}%",
        "prim_bliss": f"{r_pr['Bliss_med']:+.3f} ({r_pr['Bliss_lo95']:+.3f} to {r_pr['Bliss_hi95']:+.3f})",
        "prim_pred95": f"{r_pr['Pred95_lo']:.2f}–{r_pr['Pred95_hi']:.2f}", "prim_pred_p": f"{r_pr['Pred_P_gt1']*100:.0f}%",
        "prim_tau": f"{r_pr['tau_med']:.2f} ({r_pr['tau_lo95']:.2f}–{r_pr['tau_hi95']:.2f})",
        "prim_bf10": f"{r_pr['BF10_null']:.2f}",
        "prim_prior_range_or": f"{min(or_sens_vals):.2f}–{max(or_sens_vals):.2f}",
        "prim_prior_range_pr": f"{min(pr_sens_vals):.1f}%–{max(pr_sens_vals):.1f}%",
        "stack_or": f"{np.median(stacked_or):.2f} ({np.percentile(stacked_or, 2.5):.2f}–{np.percentile(stacked_or, 97.5):.2f})",
        "stack_p_gt1": f"{np.mean(stacked_or > 1)*100:.1f}%",
        "stack_p_gt125": f"{np.mean(stacked_or > 1.25)*100:.1f}%",
        "stack_weights": ", ".join(f"{k}: {v:.2f}" for k, v in st_weights.items()),
        "mdacc12_or": f"{r_12['OR_med']:.2f} ({r_12['OR_lo95']:.2f}–{r_12['OR_hi95']:.2f})", "mdacc12_p": f"{r_12['P_OR_gt1']*100:.1f}%",
        "egger_or": f"{r_eg['OR_med']:.2f} ({r_eg['OR_lo95']:.2f}–{r_eg['OR_hi95']:.2f})", "egger_p": f"{r_eg['P_OR_gt1']*100:.1f}%",
        "loso_mdacc": f"{loso_rows[1]['OR_med']:.2f} ({loso_rows[1]['OR_lo95']:.2f}–{loso_rows[1]['OR_hi95']:.2f}; Pr>1={loso_rows[1]['P_OR_gt1']*100:.1f}%)",
        "sub_nsclc": f"{r_x1['OR_med']:.2f} ({r_x1['OR_lo95']:.2f}–{r_x1['OR_hi95']:.2f}; Pr>1.25={r_x1['P_OR_gt125']*100:.1f}%)",
        "sub_other": f"{r_x0['OR_med']:.2f} ({r_x0['OR_lo95']:.2f}–{r_x0['OR_hi95']:.2f}; Pr>1.25={r_x0['P_OR_gt125']*100:.1f}%)",
        "sub_beta_p": f"{float(np.mean(id_sub.posterior['beta'].values > 0))*100:.1f}%",
        "theelen_Q": f"{th_res['Q']:.3f}", "theelen_pQ": f"{th_res['p_Q']:.2f}", "theelen_I2": f"{th_res['I2']:.0f}%",
        "theelen_beta": f"{th_res['beta_tr']:+.3f} (SE {th_res['se_tr']:.3f}, p={th_res['p_tr']:.2f})",
        "theelen_bayes_b": f"{th_res['bayes_b_med']:+.2f} ({th_res['bayes_b_lo']:+.2f} to {th_res['bayes_b_hi']:+.2f})",
        "theelen_miss_neg_p": f"{th_res['miss_neg'][3]:.2f}", "theelen_miss_pos_p": f"{th_res['miss_pos'][3]:.2f}",
        "br_itt_ard": f"{b_itt['ARD_med']:+.1f} pp ({b_itt['ARD_lo95']:+.1f} to {b_itt['ARD_hi95']:+.1f})",
        "br_fe_ard": f"{b_fe['ARD_med']:+.1f} pp (66% CrI {b_fe['ARD_lo66']:+.1f} to {b_fe['ARD_hi66']:+.1f}; 95% CrI {b_fe['ARD_lo95']:+.1f} to {b_fe['ARD_hi95']:+.1f})",
        "br_fe_p_ard5": f"{b_fe['Pr_ARD_gt5pp']*100:.1f}%", "br_fe_p_ard10": f"{b_fe['Pr_ARD_gt10pp']*100:.1f}%",
        "br_fe_bliss": f"{b_fe['Bliss_med']:+.3f} ({b_fe['Bliss_lo95']:+.3f} to {b_fe['Bliss_hi95']:+.3f})",
        "br_fe_ror": f"{b_fe['ROR_med']:.2f} ({b_fe['ROR_lo95']:.2f}–{b_fe['ROR_hi95']:.2f})",
        "br_7fl_ard_p": f"{b_7fl['Pr_ARD_gt0']*100:.1f}%", "br_756_ard_p": f"{b_756['Pr_ARD_gt0']*100:.1f}%",
        "br_7fl_ror": f"{b_7fl['ROR_med']:.2f}", "br_756_ror": f"{b_756['ROR_med']:.2f}",
        "br_tau_grid_pr": f"tau=0.35: {b_t35['Pr_ROR_gt1']*100:.1f}%, tau=0.75: {b_t75['Pr_ROR_gt1']*100:.1f}%, tau=1.50: {b_t15['Pr_ROR_gt1']*100:.1f}%",
        "br_rt_imp_or": f"{np.median(br_res['or_rt_imp']):.2f} ({np.percentile(br_res['or_rt_imp'], 2.5):.2f}–{np.percentile(br_res['or_rt_imp'], 97.5):.2f})",
        "br_rt_imp_pr_harm": f"{np.mean(br_res['or_rt_imp'] < 1.0)*100:.0f}%",
        "br_rt_imp_ard": f"{np.median(br_res['ard_rt_imp']):+.1f} pp ({np.percentile(br_res['ard_rt_imp'], 2.5):+.1f} to {np.percentile(br_res['ard_rt_imp'], 97.5):+.1f})",
        "br_fish_noici": f"{br_res['p_fish_noici']:.4f}", "br_fish_sici": f"{br_res['p_fish_sici']:.2f}",
        "br_olec_diff": f"{np.median(br_res['olec_diff']):+.1f} pp ({np.percentile(br_res['olec_diff'], 2.5):+.1f} to {np.percentile(br_res['olec_diff'], 97.5):+.1f})",
        "br_sat_str": f"SD 0→0.5→1.0: {br_res['sat_probs'][0.0]*100:.1f}% → {br_res['sat_probs'][0.5]*100:.1f}% → {br_res['sat_probs'][1.0]*100:.1f}%",
        "br_signed_str": f"δ=0.70 → {d070_pr:.0f}%, δ=1.00 → {d100_pr:.0f}%, δ=1.50 → {d150_pr:.0f}%",
        "br_tip_p10_50": f"{p10_tip50:.1f}%", "br_tip_p10_5pp": f"{p10_tip5:.1f}%",
        "spec_min_pr": f"{br_res['spec_df']['Pr_gt0'].min()*100:.1f}%", "spec_max_pr": f"{br_res['spec_df']['Pr_gt0'].max()*100:.1f}%",
        "spec_min_mcid": f"{br_res['spec_df']['Pr_gt_MCID'].min()*100:.1f}%", "spec_max_mcid": f"{br_res['spec_df']['Pr_gt_MCID'].max()*100:.1f}%",
        "rect_st2_or": f"{np.median(rect_res['or_st2']):.2f} ({np.percentile(rect_res['or_st2'],2.5):.2f}–{np.percentile(rect_res['or_st2'],97.5):.2f})",
        "rect_sp1_or": f"{np.median(rect_res['or_sp1']):.2f} ({np.percentile(rect_res['or_sp1'],2.5):.2f}–{np.percentile(rect_res['or_sp1'],97.5):.2f})",
        "rect_tor_or": f"{np.median(rect_res['or_tor']):.2f} ({np.percentile(rect_res['or_tor'],2.5):.2f}–{np.percentile(rect_res['or_tor'],97.5):.2f})",
        "rect_nrg_or": f"{np.median(rect_res['or_nrg']):.2f} ({np.percentile(rect_res['or_nrg'],2.5):.2f}–{np.percentile(rect_res['or_nrg'],97.5):.2f})",
        "rect_ror_st2_nrg": f"{np.median(rect_res['ror_st2_nrg']):.2f} ({np.percentile(rect_res['ror_st2_nrg'],2.5):.2f}–{np.percentile(rect_res['ror_st2_nrg'],97.5):.2f})",
        "rect_fow_bh": f"{np.median(rect_res['rect_bh'][:, idx_fow]):+.3f}",
        "rect_fow_ard": f"{np.median(rect_res['rect_ard'][:, idx_fow]):+.1f} pp",
        "alt_mpr_p95": f"{mpr_p95:.0f}%", "alt_mpr_cross": f"{mpr_med_c:.0f}%",
        "surv_absc_pfs": f"{surv_res['pooled']['Abscopal_PFS']['med']:.2f} ({surv_res['pooled']['Abscopal_PFS']['lo95']:.2f}–{surv_res['pooled']['Abscopal_PFS']['hi95']:.2f})",
        "surv_absc_os":  f"{surv_res['pooled']['Abscopal_OS']['med']:.2f} ({surv_res['pooled']['Abscopal_OS']['lo95']:.2f}–{surv_res['pooled']['Abscopal_OS']['hi95']:.2f})",
        "surv_cur_efs":  f"{surv_res['pooled']['Curative_EFS']['med']:.2f} ({surv_res['pooled']['Curative_EFS']['lo95']:.2f}–{surv_res['pooled']['Curative_EFS']['hi95']:.2f})",
        "surv_cur_os":   f"{surv_res['pooled']['Curative_OS']['med']:.2f} ({surv_res['pooled']['Curative_OS']['lo95']:.2f}–{surv_res['pooled']['Curative_OS']['hi95']:.2f})",
        "fake_null_rec": f"{val_res['fake']['Null (mu=0.0)']['med']:+.2f} ({val_res['fake']['Null (mu=0.0)']['lo95']:+.2f} to {val_res['fake']['Null (mu=0.0)']['hi95']:+.2f})",
        "fake_true_rec": f"{val_res['fake']['True Effect (mu=+1.0)']['med']:+.2f} ({val_res['fake']['True Effect (mu=+1.0)']['lo95']:+.2f} to {val_res['fake']['True Effect (mu=+1.0)']['hi95']:+.2f})",
        "sbc_p_mu": f"{val_res['sbc_ks_p_mu']:.2f}", "sbc_p_tau": f"{val_res['sbc_ks_p_tau']:.2f}",
        "diag_div": str(dm["div"]), "diag_rhat": f"{dm['rhat']:.3f}",
        "diag_bess": f"{dm['bess']:.0f}", "diag_tess": f"{dm['tess']:.0f}",
        "diag_bfmi": f"{bfmis.min():.2f}–{bfmis.max():.2f}",
    }
    jm_path = os.path.join(DATA_DIR, "summary_metrics.json")
    with open(jm_path, "w") as fj:
        json.dump(M, fj, indent=2)
    SAVED_FILES.append(jm_path)

    # ==========================================================================
    # 14 STANDALONE ZERO-OVERLAP PUBLICATION FIGURES
    # ==========================================================================
    p5 = id_prim.posterior

    # FIG 1: Primary Forest + Stacked BMA + Predictive Slab
    fig, ax = plt.subplots(figsize=(13.8, 7.8))
    fig.subplots_adjust(top=0.80, bottom=0.11, left=0.26, right=0.60)
    add_header(fig, "Figure 1. Primary Analysis: Focal RT Added to ICI in Metastatic Trials (01 → 11)",
               "Comparative RCTs (J=5; CHEERS corrected 11/51 vs 12/45) • Thick=66%, thin=95% CrI • Equals interaction ONLY if RT-alone=0")
    pred5 = np.exp(np.random.default_rng(SEED).normal(p5["mu"].values.ravel(), p5["tau"].values.ravel()))
    ax.axvspan(0.80, 1.25, color="#f1f5f9", zorder=0); ax.axvline(1.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    f_ent = [
        ("Future Trial 95% Predictive Slab", pred5, "#64748b", True, "", True),
        ("Stacked BMA (RE/FE/Skep/Turner)",  stacked_or, "#0f766e", True, "", False),
        ("Primary RE Pooled (J=5)",          p5["OR_mu"].values.ravel(), "#0284c7", True, "", False),
    ]
    for _, r in unp7_df.iloc[::-1].iterrows():
        is_nc = r["study"] in ("TONIC_TNBC", "Pakkala_SCLC")
        f_ent.append((r["study"].replace("_", " "), unp7_or[r["study"]], "#94a3b8" if is_nc else "#1e293b", False, f"{r['ctrl']} → {r['combo']}", False))
    hdr1 = f"{'Control → Combo':<16}  {'OR (95% CrI)':<22}  {'Pr(>1.25)':>8}"
    ax.text(1.03, 1.02, hdr1, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.6, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, arr, col, is_s, arm_t, is_p) in enumerate(f_ent):
        draw_halfeye(ax, arr, idx, color=col, height=0.58, log_scale=True, fill_alpha=0.20 if is_p else (0.34 if is_s else 0.24), is_summary=is_s, linestyle="--" if is_p else "-")
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        hi_s = f"{hi:.1f}" if hi >= 100 else f"{hi:.2f}"
        or_s = f"{med:.2f} ({lo:.2f}–{hi_s})"
        ax.text(1.03, idx + 0.08, f"{arm_t:<16}  {or_s:<22}  {np.mean(arr > 1.25)*100:6.0f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.4, family="monospace", fontweight="bold" if is_s else "normal", color=col, clip_on=False)
    ax.axhline(2.75, color="#cbd5e1", lw=1.3); ax.set_xscale("log"); ax.set_xlim(0.12, 35.0); ax.set_ylim(-0.55, len(f_ent) + 0.15)
    ax.set_yticks(range(len(f_ent))); ax.set_yticklabels([x[0] for x in f_ent], fontweight="bold")
    ax.set_xlabel("Add-On Odds Ratio (Log Scale; Shaded = ROPE [0.80–1.25])"); style_axes(ax, "x")
    save_fig(fig, "fig01_primary_abscopal_forest.png")

    # FIG 2: Prior Sensitivity & Prior-Only Updating (Req #5)
    fig, ax = plt.subplots(figsize=(13.4, 6.2))
    fig.subplots_adjust(top=0.80, bottom=0.13, left=0.30, right=0.62)
    add_header(fig, "Figure 2. Primary Abscopal Prior Sensitivity & Prior-Only Comparison",
               "Compares Weakly Informative, Skeptical N(0, 0.35), Enthusiastic N(0.5, 0.5), Empirical Turner τ, and Fixed-Effect")
    ax.axvspan(0.80, 1.25, color="#f1f5f9", zorder=0); ax.axvline(1.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    ps_ent = [
        ("Fixed-Effect (tau=0)",              id_fe5.posterior["OR_mu"].values.ravel(),    "#475569", False),
        ("Empirical Turner tau ~ LN(-1.25)",  id_turner.posterior["OR_mu"].values.ravel(), "#0f766e", False),
        ("Enthusiastic mu ~ N(0.5, 0.5)",     id_enth.posterior["OR_mu"].values.ravel(),   "#be123c", False),
        ("Skeptical mu ~ N(0, 0.35)",         id_skep.posterior["OR_mu"].values.ravel(),   "#d97706", False),
        ("Primary RE mu ~ N(0, 1.5)",         id_prim.posterior["OR_mu"].values.ravel(),   "#0284c7", True),
        ("Prior Only N(0, 1.5)",              pr_or,                                       "#94a3b8", False),
    ]
    hdr2 = f"{'OR (95% CrI)':<21}  {'Pr(>1)':>6}  {'Pr(>1.25)':>9}"
    ax.text(1.03, 1.02, hdr2, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.7, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, arr, col, is_s) in enumerate(ps_ent):
        draw_halfeye(ax, arr, idx, color=col, height=0.60, log_scale=True, fill_alpha=0.16 if "Prior Only" in lbl else 0.32, is_summary=is_s, linestyle="--" if "Prior Only" in lbl else "-")
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        or_s = f"{med:.2f} ({lo:.2f}–{hi:.2f})"
        ax.text(1.03, idx + 0.10, f"{or_s:<21}  {np.mean(arr>1)*100:5.1f}%  {np.mean(arr>1.25)*100:8.1f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.6, family="monospace", fontweight="bold" if is_s else "normal", color=col, clip_on=False)
    ax.set_xscale("log"); ax.set_xlim(0.20, 12.0); ax.set_ylim(-0.5, len(ps_ent) + 0.05)
    ax.set_yticks(range(len(ps_ent))); ax.set_yticklabels([x[0] for x in ps_ent], fontweight="bold")
    ax.set_xlabel("Pooled Add-On Odds Ratio (Log Scale)"); style_axes(ax, "x")
    save_fig(fig, "fig02_prior_sensitivity_abscopal.png")

    # FIG 3: Heterogeneity tau Prior vs Posterior Side-by-Side (Req #9)
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    fig.subplots_adjust(top=0.75, bottom=0.14, left=0.10, right=0.96)
    add_header(fig, r"Figure 3. Heterogeneity ($\tau$) Prior vs. Posterior Comparison (J=5)",
               r"With J=5 studies, posterior $\tau$ remains strongly shaped by the prior (HalfNormal vs Empirical Turner LogNormal)")
    gt = np.linspace(0.0, 1.8, 240)
    for arr, col, lbl, ls in [
        (id_prim.prior["tau"].values.ravel(),     "#94a3b8", "Prior: HalfNormal(0.75)", "--"),
        (p5["tau"].values.ravel(),                "#0284c7", f"Posterior (HN 0.75): med={r_pr['tau_med']:.2f} ({r_pr['tau_lo95']:.2f}–{r_pr['tau_hi95']:.2f})", "-"),
        (id_turner.posterior["tau"].values.ravel(), "#0f766e", f"Posterior (Turner LN): med={r_tu['tau_med']:.2f} ({r_tu['tau_lo95']:.2f}–{r_tu['tau_hi95']:.2f})", "-"),
    ]:
        kd = gaussian_kde(np.concatenate([-arr, arr])); kd.set_bandwidth(kd.factor * 1.15)
        y_t = 2.0 * kd(gt)
        ax.fill_between(gt, 0, y_t, color=col, alpha=0.16 if ls == "--" else 0.28)
        ax.plot(gt, y_t, color=col, lw=2.2, ls=ls, label=lbl)
    ax.set_xlim(0, 1.6); ax.set_xlabel(r"Between-Study Heterogeneity, $\tau$ (Log-OR SD)"); ax.set_ylabel("Density")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False); style_axes(ax, "both")
    save_fig(fig, "fig03_tau_prior_vs_posterior.png")

    # FIG 4: LOSO & Precision-Regressed Small-Study Sensitivity
    fig, ax = plt.subplots(figsize=(13.0, 6.2))
    fig.subplots_adjust(top=0.80, bottom=0.13, left=0.30, right=0.65)
    add_header(fig, "Figure 4. Leave-One-Study-Out, MDACC 12-wk, and Egger Selection Sensitivity",
               "Highlights fragility to omitting MDACC/PEMBRO-RT and sensitivity to 12-wk ARR & small-study precision")
    ax.axvspan(0.80, 1.25, color="#f1f5f9", zorder=0); ax.axvline(1.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    l_ent = [(r["spec"], loso_draws[r["spec"]], "#0284c7", False) for r in loso_rows] + [
        ("MDACC 12-wk ARR (7/36, 12/36)", id_12wk.posterior["OR_mu"].values.ravel(), "#d97706", True),
        ("Precision-Regressed (Egger)",   id_egger.posterior["OR_mu"].values.ravel(), "#be123c", True),
    ]
    hdr4 = f"{'Pooled OR (95% CrI)':<21}  {'Pr(>1)':>6}  {'Pr(>1.25)':>9}"
    ax.text(1.03, 1.02, hdr4, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.7, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, arr, col, is_s) in enumerate(l_ent):
        draw_halfeye(ax, arr, idx, color=col, height=0.58, log_scale=True, fill_alpha=0.28, is_summary=is_s)
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        or_s = f"{med:.2f} ({lo:.2f}–{hi:.2f})"
        ax.text(1.03, idx + 0.10, f"{or_s:<21}  {np.mean(arr>1)*100:5.1f}%  {np.mean(arr>1.25)*100:8.1f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.6, family="monospace", fontweight="bold" if is_s else "normal", color=col, clip_on=False)
    ax.axhline(4.75, color="#cbd5e1", lw=1.2); ax.set_xscale("log"); ax.set_xlim(0.25, 8.0); ax.set_ylim(-0.5, len(l_ent) + 0.05)
    ax.set_yticks(range(len(l_ent))); ax.set_yticklabels([x[0].replace("_", " ") for x in l_ent], fontweight="bold")
    ax.set_xlabel("Pooled Non-Irradiated Odds Ratio (Log Scale)"); style_axes(ax, "x")
    save_fig(fig, "fig04_loso_and_selection_sensitivity.png")

    # FIG 5: Formal PD-L1 NSCLC Interaction Test (Theelen et al., LRM 2021 — §7)
    fig, ax = plt.subplots(figsize=(13.2, 5.8))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.26, right=0.63)
    add_header(fig, "Figure 5. Formal PD-L1-Stratified NSCLC Interaction Test (Theelen et al., LRM 2021)",
               f"Cochran Q = {th_res['Q']:.3f} (df=2, p={th_res['p_Q']:.2f}, I²={th_res['I2']:.0f}%)  •  Ordered trend β = {th_res['beta_tr']:+.3f} (p={th_res['p_tr']:.2f}) — Null")
    ax.axvspan(0.80, 1.25, color="#f1f5f9", zorder=0); ax.axvline(1.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    th_order = ["PD-L1 Unknown (11/arm)", "PD-L1 ≥50%", "PD-L1 1–49%", "PD-L1 <1%"]
    th_cols  = ["#94a3b8", "#0f766e", "#0284c7", "#be123c"]
    hdr5 = f"{'Pembro → +RT':<16}  {'OR (95% CrI)':<21}  {'Pr(>1.25)':>8}"
    ax.text(1.03, 1.02, hdr5, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.7, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, col) in enumerate(zip(th_order, th_cols)):
        arr = th_res["draws_map"][lbl]
        draw_halfeye(ax, arr, idx, color=col, height=0.62, log_scale=True, fill_alpha=0.28, linestyle="--" if "Unknown" in lbl else "-")
        row_t = th_res["table"][th_res["table"]["stratum"] == lbl].iloc[0]
        arm_s = f"{row_t['pembro_alone'].split()[0]} → {row_t['pembro_plus_rt'].split()[0]}"
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        or_s = f"{med:.2f} ({lo:.2f}–{hi:.2f})"
        ax.text(1.03, idx + 0.12, f"{arm_s:<16}  {or_s:<21}  {np.mean(arr>1.25)*100:6.0f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.6, family="monospace", color=col, clip_on=False)
    ax.axhline(0.75, color="#cbd5e1", lw=1.2); ax.set_xscale("log"); ax.set_xlim(0.20, 45.0); ax.set_ylim(-0.5, 3.95)
    ax.set_yticks(range(len(th_order))); ax.set_yticklabels(th_order, fontweight="bold")
    ax.set_xlabel("Best Abscopal Response Odds Ratio by PD-L1 Stratum (Log Scale)"); style_axes(ax, "x")
    save_fig(fig, "fig05_theelen_nsclc_pdl1_interaction.png")

    # FIG 6: Breast 2x2 DiD on ARD Scale + Implied RT Main Effect Falsification (§4.1, §8)
    fig, ax = plt.subplots(figsize=(13.8, 6.8))
    fig.subplots_adjust(top=0.80, bottom=0.12, left=0.31, right=0.61)
    add_header(fig, "Figure 6. Breast Cross-Trial 2×2 Interaction (ARD) & Implied RT Falsification Check",
               "ARD = sufficient-cause scale (ROPE ±5 pp) • Bottom row: Implied RT main effect p10 vs p00 points negative (falsification flag)")
    ax.axvspan(-5.0, 5.0, color="#f1f5f9", zorder=0); ax.axvline(0.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    b_ent = [("Falsification: Implied RT Main Effect (p10 vs p00)", br_res["ard_rt_imp"], "#d97706", True)]
    for _, r in br_res["t2_df"].iterrows():
        col = "#475569" if r["spec"].startswith("ITT") else "#be123c"
        b_ent.append((r["spec"], br_res["t2_draws"][r["spec"]]["ard"], col, "[Primary" in r["spec"]))
    hdr6 = f"{'ARD (95% CrI, pp)':<23}  {'Pr(>5pp)':>8}  {'Pr(>10pp)':>9}"
    ax.text(1.03, 1.02, hdr6, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, arr, col, is_s) in enumerate(b_ent):
        draw_halfeye(ax, arr, idx, color=col, height=0.58, log_scale=False, fill_alpha=0.30, is_summary=is_s)
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        s_ard = f"{med:+5.1f} ({lo:+5.1f} to {hi:+5.1f})"
        ax.text(1.03, idx + 0.08, f"{s_ard:<23}  {np.mean(arr>5)*100:7.1f}%  {np.mean(arr>10)*100:8.1f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.3, family="monospace", fontweight="bold" if is_s else "normal", color=col, clip_on=False)
    ax.axhline(0.75, color="#cbd5e1", lw=1.3); ax.axhline(1.75, color="#cbd5e1", lw=1.1)
    ax.set_xlim(-35, 65); ax.set_ylim(-0.5, len(b_ent) + 0.05)
    ax.set_yticks(range(len(b_ent))); ax.set_yticklabels([x[0] for x in b_ent], fontsize=8.6, fontweight="bold")
    ax.set_xlabel("Additive Risk Difference Interaction (Percentage Points; Shaded = ±5 pp ROPE)"); style_axes(ax, "x")
    save_fig(fig, "fig06_breast_ard_and_falsification.png")

    # FIG 7: Signed-Bias Tipping Curve (δ Log-OR Offset — §5)
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    fig.subplots_adjust(top=0.75, bottom=0.14, left=0.11, right=0.96)
    add_header(fig, "Figure 7. Greenland Signed-Bias Sensitivity: Breast PD-L1− Cross-Trial Logit DiD",
               f"Zero-mean bias variance saturates ({M['br_sat_str']}); signed bias δ moves posterior probability smoothly")
    ax.plot(br_res["delta_grid"], br_res["pr_signed_gt0"] * 100, color="#be123c", lw=2.6, label="Pr(Interaction ROR > 1.0)")
    ax.plot(br_res["delta_grid"], br_res["pr_signed_mcid"] * 100, color="#0284c7", lw=2.3, ls="--", label="Pr(Interaction ROR > 1.25 [above ROPE])")
    for dv, col in [(0.70, "#d97706"), (1.00, "#64748b"), (1.50, "#0f172a")]:
        ax.axvline(dv, color=col, ls=":", lw=1.6)
    ax.axhline(50.0, color="#0f172a", ls="--", lw=1.1, alpha=0.6)
    ax.set_xlim(0, 2.0); ax.set_ylim(0, 102)
    ax.set_xlabel(r"Constant Unmeasured Confounding Offset, $\delta$ (Log-OR Favouring Neo-CheckRay)")
    ax.set_ylabel("Posterior Probability (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False); style_axes(ax, "both")
    save_fig(fig, "fig07_breast_signed_bias_delta.png")

    # FIG 8: Clinical-Unit Tipping Point Curve (True Neo-CheckRay Control p10 — §5)
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    fig.subplots_adjust(top=0.75, bottom=0.14, left=0.11, right=0.96)
    add_header(fig, r"Figure 8. Clinical Tipping Point: True Neo-CheckRay PD-L1− Control Rate ($p_{10}$)",
               f"Observed No_ICI pCR = 3.4% (1/29) • ARD>5pp drops to 50% at p10 ≈ {M['br_tip_p10_5pp']}; ARD>0 drops to 50% at p10 ≈ {M['br_tip_p10_50']}")
    ax.plot(br_res["p10_grid"] * 100, br_res["pr_ard_tip0"] * 100, color="#be123c", lw=2.5, label="Pr(ARD Interaction > 0 pp)")
    ax.plot(br_res["p10_grid"] * 100, br_res["pr_ard_tip5"] * 100, color="#0284c7", lw=2.3, ls="--", label="Pr(ARD Interaction > +5 pp [MCID])")
    ax.plot(br_res["p10_grid"] * 100, br_res["pr_ror_tip1"] * 100, color="#0f766e", lw=2.1, ls="-.", label="Pr(Logit ROR > 1.0)")
    ax.axvline(3.45, color="#be123c", ls=":", lw=1.8, label="Observed Neo-CheckRay 1/29 (3.4%)")
    ax.axvline(6.6, color="#d97706", ls=":", lw=1.8, label="Pooled 7FL+756 p00 (6.6%)")
    ax.axhline(50.0, color="#0f172a", ls="--", lw=1.1, alpha=0.6)
    ax.set_xlim(2, 35); ax.set_ylim(0, 102)
    ax.set_xlabel(r"Assumed True Neo-CheckRay PD-L1− Control (NACT + iSBRT) pCR Rate, $p_{10}$ (%)")
    ax.set_ylabel("Posterior Probability (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, frameon=False); style_axes(ax, "both")
    save_fig(fig, "fig08_breast_p10_tipping_curve.png")

    # FIG 9: Full 144-Specification Curve (§9)
    fig, ax = plt.subplots(figsize=(12.2, 5.8))
    fig.subplots_adjust(top=0.75, bottom=0.14, left=0.10, right=0.96)
    sdf = br_res["spec_df"].sort_values("Pr_gt0").reset_index(drop=True)
    add_header(fig, "Figure 9. Breast PD-L1− Specification Curve Across All 144 Analytical Combinations",
               f"3 comparators × 2 arm poolings × 2 priors × 4 assumed τ × 3 scales  •  Pr(>0): {M['spec_min_pr']}–{M['spec_max_pr']} | Pr(>MCID): {M['spec_min_mcid']}–{M['spec_max_mcid']}")
    sc_cols = {"ARD": "#be123c", "Bliss-Hazard": "#0284c7", "Logit ROR": "#0f766e"}
    for sc_nm, col in sc_cols.items():
        sub_s = sdf[sdf["scale"] == sc_nm]
        ax.scatter(sub_s.index, sub_s["Pr_gt0"] * 100, color=col, s=24, alpha=0.85, label=f"{sc_nm}: Pr(>0)")
        ax.scatter(sub_s.index, sub_s["Pr_gt_MCID"] * 100, color=col, s=18, marker="x", alpha=0.65, label=f"{sc_nm}: Pr(>MCID)")
    prim_idx = sdf.index[sdf["is_primary"]].tolist()[0]
    ax.scatter([prim_idx], [sdf.loc[prim_idx, "Pr_gt0"] * 100], s=140, facecolors="none", edgecolors="#0f172a", lw=2.2, zorder=8, label="Pre-Specified Primary (ARD, Pooled, Single_ICI, τ=0)")
    ax.axhline(50.0, color="#64748b", ls="--", lw=1.1); ax.set_xlim(-2, 146); ax.set_ylim(45, 102)
    ax.set_xlabel("Specification Rank (Ordered by Pr[Interaction > 0])"); ax.set_ylabel("Posterior Probability (%)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, frameon=False, fontsize=8.0); style_axes(ax, "both")
    save_fig(fig, "fig09_breast_144_specification_curve.png")

    # FIG 10: Power-Prior External Borrowing Sweep (Breast 7FL+756 & Rectal FOWARC — Req #10)
    fig, ax = plt.subplots(figsize=(11.8, 5.8))
    fig.subplots_adjust(top=0.75, bottom=0.14, left=0.10, right=0.96)
    add_header(fig, "Figure 10. Normalized Power-Prior External Borrowing Sweep (W = 0 to 1)",
               "Demonstrates exact identification loss as external weight W → 0 for verified Breast (7FL+756) & Rectal (FOWARC) benchmarks")
    bpp = br_res["pp_df"]; rpp = rect_res["fow_pp_df"]
    ax.plot(bpp["W_external"], bpp["ARD_med"], "-o", color="#be123c", lw=2.4, label="Breast PD-L1− ARD Interaction (7FL+756 borrowed)")
    ax.fill_between(bpp["W_external"], bpp["ARD_lo95"], bpp["ARD_hi95"], color="#be123c", alpha=0.15)
    ax.plot(rpp["W_external"], rpp["ARD_med"], "-s", color="#0284c7", lw=2.4, label="Rectal Surg-pCR ARD Interaction (FOWARC 10/152 borrowed)")
    ax.fill_between(rpp["W_external"], rpp["ARD_lo95"], rpp["ARD_hi95"], color="#0284c7", alpha=0.15)
    ax.axhline(0.0, color="#0f172a", ls="--", lw=1.3, label="Null ARD Interaction (0 pp)")
    ax.set_xlim(-0.02, 1.02); ax.set_xlabel("External Control Power-Prior Weight, W (0 = No Borrowing / Unidentified; 1 = Full Weight)")
    ax.set_ylabel("ARD Interaction (Percentage Points, 95% CrI)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False); style_axes(ax, "both")
    save_fig(fig, "fig10_power_prior_borrowing_sweep.png")

    # FIG 11: Altorki Conditional Bounds (MPR & pCR — Never Point Estimates!)
    fig, ax = plt.subplots(figsize=(11.6, 5.8))
    fig.subplots_adjust(top=0.74, bottom=0.14, left=0.11, right=0.96)
    add_header(fig, "Figure 11. Operable NSCLC (Altorki): Conditional Bliss-Hazard Bounds Only",
               r"Unobserved 8 Gy × 3 monotherapy MPR/pCR ($p_{10}$) — conditional curve only, not an identified estimate • MISSILE = 54–60 Gy ceiling")
    draw_lineribbon(ax, grid_alt * 100, ibh_m, "#be123c", "Altorki MPR (16/30 vs 2/30)")
    draw_lineribbon(ax, grid_alt * 100, ibh_p, "#0284c7", "Altorki pCR (8/30 vs 0/30)")
    ax.axhline(0.0, color="#0f172a", ls="--", lw=1.3, label=r"Bliss Independence ($I_{\mathrm{Bliss}} = 0$)")
    mis_med = float(np.median(alt_res["pmis_mpr"]) * 100)
    ax.axvline(mis_med, color="#334155", ls=":", lw=2.2, label=f"MISSILE-NSCLC Ablative SABR Ceiling ({mis_med:.0f}% MPR)")
    ax.set_xlim(0, 70); ax.set_ylim(-0.85, 1.25)
    ax.set_xlabel(r"Assumed Unobserved 8 Gy $\times$ 3 Monotherapy Response Rate, $p_{10}$ (%)"); ax.set_ylabel(r"Bliss-Hazard Interaction, $I_{\mathrm{Bliss}}$")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False); style_axes(ax, "both")
    save_fig(fig, "fig11_altorki_conditional_bounds.png")

    # FIG 12: Time-to-Event Survival Layer (Req #12 — Response as Surrogate)
    fig, ax = plt.subplots(figsize=(13.4, 6.6))
    fig.subplots_adjust(top=0.80, bottom=0.13, left=0.31, right=0.65)
    add_header(fig, "Figure 12. Time-to-Event Survival Layer: Abscopal Trials vs. Curative Phase III Trials",
               "Binary response is a surrogate  •  Curative Phase III SBRT/CRT trials (KEYNOTE-867, S1914, JAVELIN) show no OS gain")
    ax.axvline(1.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    sp = surv_res["pooled"]
    s_ent = [
        ("Curative Ph2/3 Pooled OS (KN-867, S1914, JAVELIN)", sp["Curative_OS"]["draws"],  "#be123c", True),
        ("Curative Ph2/3 Pooled EFS/PFS (KN-867, I-SABR, JAV)", sp["Curative_EFS"]["draws"], "#d97706", True),
        ("Abscopal Pooled OS (Theelen, CHEERS, Schoenfeld)",   sp["Abscopal_OS"]["draws"],  "#0284c7", True),
        ("Abscopal Pooled PFS (Theelen, CHEERS, Schoenfeld)",  sp["Abscopal_PFS"]["draws"], "#0f766e", True),
    ]
    hdr12 = f"{'Pooled HR (95% CrI)':<21}  {'Pr(HR<1)':>8}"
    ax.text(1.03, 1.02, hdr12, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.9, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, arr, col, is_s) in enumerate(s_ent):
        draw_halfeye(ax, arr, idx, color=col, height=0.62, log_scale=True, fill_alpha=0.32, is_summary=is_s)
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        hr_s = f"{med:.2f} ({lo:.2f}–{hi:.2f})"
        ax.text(1.03, idx + 0.12, f"{hr_s:<21}  {np.mean(arr < 1.0)*100:7.1f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.8, family="monospace", fontweight="bold", color=col, clip_on=False)
    ax.axhline(1.75, color="#cbd5e1", lw=1.3); ax.set_xscale("log"); ax.set_xlim(0.25, 3.0); ax.set_ylim(-0.5, 3.95)
    ax.set_yticks(range(len(s_ent))); ax.set_yticklabels([x[0] for x in s_ent], fontweight="bold")
    ax.set_xlabel("Hazard Ratio (Log Scale; HR < 1 Favors RT + ICI)"); style_axes(ax, "x")
    save_fig(fig, "fig12_survival_surrogacy_layer.png")

    # FIG 13: Arm-Level PSIS-LOO Pareto-k & Arm-Level PPC (Req #13)
    fig, ax = plt.subplots(figsize=(12.2, 5.8))
    fig.subplots_adjust(top=0.74, bottom=0.16, left=0.10, right=0.96)
    add_header(fig, r"Figure 13. Arm-Level PSIS-LOO Pareto $\hat{k}$ Across All 10 Primary RCT Arms",
               f"Stacking weights (arm-level LOO): {M['stack_weights']}")
    arm_names = [f"{n.split()[0]}\n[ICI]" for n in c5_names] + [f"{n.split()[0]}\n[+RT]" for n in c5_names]
    pk_p = np.asarray(az.loo(make_arm_loo_idata(id_prim), pointwise=True, var_name="arm_obs").pareto_k)
    pk_f = np.asarray(az.loo(make_arm_loo_idata(id_fe5),  pointwise=True, var_name="arm_obs").pareto_k)
    xa = np.arange(len(arm_names))
    ax.vlines(xa - 0.15, 0, pk_p, color="#0284c7", lw=2.6); ax.plot(xa - 0.15, pk_p, "o", color="#0284c7", ms=7, label="Primary RE")
    ax.vlines(xa + 0.15, 0, pk_f, color="#64748b", lw=2.6); ax.plot(xa + 0.15, pk_f, "s", color="#64748b", ms=6.5, label="Fixed-Effect")
    ax.axhline(0.5, color="#d97706", ls=":", lw=1.6, label=r"$\hat{k} = 0.5$"); ax.axhline(0.7, color="#dc2626", ls="--", lw=1.6, label=r"$\hat{k} = 0.7$")
    ax.set_xticks(xa); ax.set_xticklabels(arm_names, fontsize=8.4, fontweight="bold")
    ax.set_ylabel(r"Arm-Level Pareto Shape, $\hat{k}$"); ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=4, frameon=False); style_axes(ax, "y")
    save_fig(fig, "fig13_arm_level_psis_loo.png")

    # FIG 14: Fake-Data Recovery & Simulation-Based Calibration (SBC — Req #13)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))
    fig.subplots_adjust(top=0.76, bottom=0.14, left=0.08, right=0.96, wspace=0.30)
    add_header(fig, "Figure 14. Pipeline Validation: Fake-Data Recovery & Simulation-Based Calibration (SBC)",
               f"Numerical validity audit only (does not validate exchangeability) • SBC KS p-values: μ p={val_res['sbc_ks_p_mu']:.2f}, τ p={val_res['sbc_ks_p_tau']:.2f}")

    # Left: Fake-data recovery (True Null vs True Effect)
    axL = axes[0]
    for idx, (tag, col) in enumerate([("Null (mu=0.0)", "#475569"), ("True Effect (mu=+1.0)", "#be123c")]):
        fd = val_res["fake"][tag]
        draw_halfeye(axL, fd["draws"], idx, color=col, height=0.62, log_scale=False, fill_alpha=0.32, is_summary=True)
        axL.plot(fd["true"], idx, "*", color="#0f172a", ms=12, zorder=9, label="True Generating μ" if idx == 0 else None)
    axL.axvline(0.0, color="#64748b", ls="--", lw=1.1); axL.set_yticks([0, 1]); axL.set_yticklabels(["Simulated Null\n(μ = 0.0)", "Simulated Effect\n(μ = +1.0)"], fontweight="bold")
    axL.set_xlabel("Recovered Posterior Log-OR (μ)"); axL.set_title("A. Fake-Data Recovery (Exact n0, n1)", loc="left", fontsize=10.5, fontweight="bold")
    axL.legend(frameon=False, loc="upper left"); style_axes(axL, "x")

    # Right: SBC Rank ECDF Calibration
    axR = axes[1]
    ug = np.linspace(0, 1, 101)
    ec_m = np.mean(val_res["sbc_ranks_mu"][:, None] <= ug[None, :], axis=0)
    ec_t = np.mean(val_res["sbc_ranks_tau"][:, None] <= ug[None, :], axis=0)
    ks_b = 1.358 / np.sqrt(len(val_res["sbc_ranks_mu"]))
    axR.fill_between(ug, np.clip(ug - ks_b, 0, 1), np.clip(ug + ks_b, 0, 1), color="#e2e8f0", alpha=0.85, label="95% KS Band")
    axR.plot([0, 1], [0, 1], "k--", lw=1.2)
    axR.step(ug, ec_m, where="post", color="#0284c7", lw=2.2, label=f"SBC μ (KS p={val_res['sbc_ks_p_mu']:.2f})")
    axR.step(ug, ec_t, where="post", color="#0f766e", lw=2.2, label=f"SBC τ (KS p={val_res['sbc_ks_p_tau']:.2f})")
    axR.set_xlim(0, 1); axR.set_ylim(0, 1); axR.set_xlabel("Normalized Prior Rank"); axR.set_ylabel("Empirical CDF")
    axR.set_title("B. Simulation-Based Calibration (R=20)", loc="left", fontsize=10.5, fontweight="bold")
    axR.legend(frameon=False, loc="upper left"); style_axes(axR, "both")
    save_fig(fig, "fig14_fake_data_and_sbc.png")

    # --- ZIP Archive ---
    zip_name = os.path.join(DL_DIR, "rt_ici_manuscript_figures.zip")
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in SAVED_FILES:
            if os.path.exists(f):
                zf.write(f)
    print(f"Completed Phase 1-3 pipeline. Saved {len(SAVED_FILES)} artifacts into {zip_name}")
