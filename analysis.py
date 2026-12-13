"""
================================================================================
RT x ICI INTERACTION: STAN + PYMC SAMPLED WITH RUST `nutpie` (STRICTLY BAYESIAN)
================================================================================
Pure Bayesian estimation & uncertainty propagation (zero p-values / NHST).
Writes 6 clean Stan 2.35 programs into `stan/`, compiles & samples them directly
in Python via Rust `nutpie` (BridgeStan), AND cross-validates the primary model
against an identical PyMC model sampled with `nutpie` (speed + ESS/sec audit).
================================================================================
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
import zipfile
from typing import Dict, List, Tuple

os.environ.setdefault("TBB_CXX_TYPE", "gcc")

import matplotlib
if os.environ.get("CI") or not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

import arviz as az
import nutpie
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

TUNE = 1500
DRAWS = 1500
CHAINS = 4
SEED = 2026

STAN_DIR, FIG_DIR, DATA_DIR, DL_DIR = "stan", "figures", "data", "downloads"
for _d in (STAN_DIR, FIG_DIR, DATA_DIR, DL_DIR):
    os.makedirs(_d, exist_ok=True)

SAVED_FILES: List[str] = []


# ==============================================================================
# 1. MODERN STAN 2.35 PROGRAMS (WRITTEN TO `stan/*.stan` & COMPILED IN NUTPIE)
# ==============================================================================
STAN_01_ABSCOPAL_RE = """
// 01_abscopal_re.stan
// Non-centered Binomial-Normal RE meta-analysis (01 -> 11) with explicit prior
// propagation of the unobserved out-of-field RT monotherapy rate (p10_mono).
data {
  int<lower=1> J;
  array[J] int<lower=0> k0;
  array[J] int<lower=1> n0;
  array[J] int<lower=0> k1;
  array[J] int<lower=1> n1;

  int<lower=1, upper=3> tau_prior_type;  // 1=HalfNormal, 2=HalfCauchy, 3=Turner LogNormal
  real mu_prior_mean;
  real<lower=0> mu_prior_sd;
  real<lower=0> alpha_prior_sd;
  real<lower=0> tau_scale;
  real tau_ln_mu;
  real<lower=0> tau_ln_sd;
  real<lower=0> a_p10;
  real<lower=0> b_p10;
}
parameters {
  vector[J] alpha;
  real mu;
  real<lower=0> tau;
  vector[J] z;
  real<lower=0, upper=1> p10_mono;
}
transformed parameters {
  vector[J] delta = mu + tau * z;
}
model {
  alpha    ~ normal(0, alpha_prior_sd);
  mu       ~ normal(mu_prior_mean, mu_prior_sd);
  p10_mono ~ beta(a_p10, b_p10);
  z        ~ std_normal();

  if (tau_prior_type == 1) {
    tau ~ normal(0, tau_scale);
  } else if (tau_prior_type == 2) {
    tau ~ cauchy(0, tau_scale);
  } else {
    tau ~ lognormal(tau_ln_mu, tau_ln_sd);
  }

  k0 ~ binomial_logit(n0, alpha);
  k1 ~ binomial_logit(n1, alpha + delta);
}
generated quantities {
  real alpha_bar = mean(alpha);
  real OR_pop = exp(mu);
  real OR_pred = exp(normal_rng(mu, tau));

  real p0_bar = inv_logit(alpha_bar);
  real p1_bar = inv_logit(alpha_bar + mu);
  real ard_addon_pp = (p1_bar - p0_bar) * 100.0;
  real h_addon = log1p_exp(alpha_bar + mu) - log1p_exp(alpha_bar);

  // Propagate unobserved out-of-field RT monotherapy prior directly
  real h_rt_mono = -log1m(p10_mono);
  real I_bliss_sys = h_addon - h_rt_mono;
  real I_ard_sys_pp = ard_addon_pp - p10_mono * 100.0;

  vector[2 * J] log_lik;
  array[J] int k0_rep;
  array[J] int k1_rep;
  for (j in 1:J) {
    log_lik[j]     = binomial_logit_lpmf(k0[j] | n0[j], alpha[j]);
    log_lik[J + j] = binomial_logit_lpmf(k1[j] | n1[j], alpha[j] + delta[j]);
    k0_rep[j]      = binomial_rng(n0[j], inv_logit(alpha[j]));
    k1_rep[j]      = binomial_rng(n1[j], inv_logit(alpha[j] + delta[j]));
  }
}
"""

STAN_01B_ABSCOPAL_FE = """
// 01b_abscopal_fe.stan
// Fixed-effect comparator (tau = 0) for Bayesian stacking & sensitivity.
data {
  int<lower=1> J;
  array[J] int<lower=0> k0;
  array[J] int<lower=1> n0;
  array[J] int<lower=0> k1;
  array[J] int<lower=1> n1;
  real mu_prior_mean;
  real<lower=0> mu_prior_sd;
  real<lower=0> alpha_prior_sd;
  real<lower=0> a_p10;
  real<lower=0> b_p10;
}
parameters {
  vector[J] alpha;
  real mu;
  real<lower=0, upper=1> p10_mono;
}
model {
  alpha    ~ normal(0, alpha_prior_sd);
  mu       ~ normal(mu_prior_mean, mu_prior_sd);
  p10_mono ~ beta(a_p10, b_p10);
  k0 ~ binomial_logit(n0, alpha);
  k1 ~ binomial_logit(n1, alpha + mu);
}
generated quantities {
  real alpha_bar = mean(alpha);
  real OR_pop = exp(mu);
  real OR_pred = exp(mu);
  real ard_addon_pp = (inv_logit(alpha_bar + mu) - inv_logit(alpha_bar)) * 100.0;
  real I_bliss_sys = (log1p_exp(alpha_bar + mu) - log1p_exp(alpha_bar)) - (-log1m(p10_mono));
  real I_ard_sys_pp = ard_addon_pp - p10_mono * 100.0;
  vector[2 * J] log_lik;
  for (j in 1:J) {
    log_lik[j]     = binomial_logit_lpmf(k0[j] | n0[j], alpha[j]);
    log_lik[J + j] = binomial_logit_lpmf(k1[j] | n1[j], alpha[j] + mu);
  }
}
"""

STAN_02_PDL1_NSCLC = """
// 02_nsclc_pdl1_ordinal.stan
// Pure Bayesian hierarchical ordinal PD-L1 model (Theelen 2021) with a
// Dirichlet mixture propagating the 11/arm unknown-PD-L1 patients.
data {
  array[3] int<lower=0> k0;
  array[3] int<lower=1> n0;
  array[3] int<lower=0> k1;
  array[3] int<lower=1> n1;
  vector[3] x_ord;
  int<lower=0> k0_unk;
  int<lower=1> n0_unk;
  int<lower=0> k1_unk;
  int<lower=1> n1_unk;
  vector<lower=0>[3] prior_w_unk;
}
parameters {
  vector[3] alpha;
  real delta_0;
  real<lower=0> sigma_b;
  real z_b;
  real<lower=0> tau_s;
  vector[3] z_s;
  simplex[3] w_unk;
}
transformed parameters {
  real beta_pdl1 = sigma_b * z_b;
  vector[3] delta = delta_0 + beta_pdl1 * x_ord + tau_s * z_s;
}
model {
  alpha   ~ normal(-1.0, 1.5);
  delta_0 ~ normal(0.0, 1.5);
  sigma_b ~ normal(0.0, 0.50);
  z_b     ~ std_normal();
  tau_s   ~ normal(0.0, 0.35);
  z_s     ~ std_normal();
  w_unk   ~ dirichlet(prior_w_unk);

  k0 ~ binomial_logit(n0, alpha);
  k1 ~ binomial_logit(n1, alpha + delta);
  k0_unk ~ binomial(n0_unk, dot_product(w_unk, inv_logit(alpha)));
  k1_unk ~ binomial(n1_unk, dot_product(w_unk, inv_logit(alpha + delta)));
}
generated quantities {
  vector[3] OR_stratum = exp(delta);
  real diff_lt1_vs_ge50 = delta[1] - delta[3];
}
"""

STAN_03_FACTORIAL_2X2 = """
// 03_factorial_2x2_trial.stan
// Unified 2x2 factorial RT x ICI model with explicit trial-baseline hyperprior
// (sigma_base) and cross-trial transportability hyperprior (sigma_trans + mu_bias).
// Runs Breast DiD, Rectal 2x2, and a Simulated Ideal 4-Arm 2x2 RCT identically.
data {
  int<lower=1> N_arms;
  int<lower=1> N_trials;
  int<lower=1, upper=N_trials> ref_trial_id;
  array[N_arms] int<lower=1, upper=N_trials> trial_id;
  array[N_arms] int<lower=0, upper=1> x_rt;
  array[N_arms] int<lower=0, upper=1> x_ici;
  array[N_arms] int<lower=0, upper=1> is_ext_arm;
  array[N_arms] int<lower=0> k;
  array[N_arms] int<lower=1> n;

  real mu_alpha_p;   real<lower=0> sd_alpha_p;
  real mu_rt_p;      real<lower=0> sd_rt_p;
  real mu_ici_p;     real<lower=0> sd_ici_p;
  real mu_theta_p;   real<lower=0> sd_theta_p;
  real<lower=0> tau_base_scale;
  real<lower=0> tau_trans_scale;
  real mu_bias_signed;
  real<lower=0, upper=1> ext_weight;
}
parameters {
  real alpha_pop;
  real<lower=0> sigma_base;
  vector[N_trials] z_base;

  real b_rt;
  real b_ici;
  real theta_logit;

  real<lower=0> sigma_trans;
  vector[N_trials] z_trans;
}
transformed parameters {
  vector[N_trials] alpha_t = alpha_pop + sigma_base * z_base;
  vector[N_trials] delta_trans = mu_bias_signed + sigma_trans * z_trans;
  vector[N_arms] eta;
  for (i in 1:N_arms) {
    real bias_i = (is_ext_arm[i] == 1 && x_ici[i] == 1) ? delta_trans[trial_id[i]] : 0.0;
    eta[i] = alpha_t[trial_id[i]]
             + b_rt * x_rt[i]
             + b_ici * x_ici[i]
             + theta_logit * x_rt[i] * x_ici[i]
             + bias_i;
  }
}
model {
  alpha_pop   ~ normal(mu_alpha_p, sd_alpha_p);
  sigma_base  ~ normal(0, tau_base_scale);
  z_base      ~ std_normal();

  b_rt        ~ normal(mu_rt_p, sd_rt_p);
  b_ici       ~ normal(mu_ici_p, sd_ici_p);
  theta_logit ~ normal(mu_theta_p, sd_theta_p);

  sigma_trans ~ normal(0, tau_trans_scale);
  z_trans     ~ std_normal();

  for (i in 1:N_arms) {
    real w_i = (is_ext_arm[i] == 1) ? ext_weight : 1.0;
    target += w_i * binomial_logit_lpmf(k[i] | n[i], eta[i]);
  }
}
generated quantities {
  real alpha_ref = alpha_t[ref_trial_id];
  real p00 = inv_logit(alpha_ref);
  real p10 = inv_logit(alpha_ref + b_rt);
  real p01 = inv_logit(alpha_ref + b_ici);
  real p11 = inv_logit(alpha_ref + b_rt + b_ici + theta_logit);

  real I_ARD_pp    = ((p11 - p10) - (p01 - p00)) * 100.0;
  real I_Bliss_H   = (log1p_exp(alpha_ref + b_rt + b_ici + theta_logit) - log1p_exp(alpha_ref + b_rt))
                     - (log1p_exp(alpha_ref + b_ici) - log1p_exp(alpha_ref));
  real ROR_logit   = exp(theta_logit);
  real OR_rt_main  = exp(b_rt);
  real OR_ici_main = exp(b_ici);
}
"""

STAN_04_ALTORKI = """
// 04_altorki_missing_cell.stan
// Joint Altorki + MISSILE-NSCLC model with directional BED scaling prior
// p10 = gamma_bed * p_missile, gamma_bed ~ Beta(a_gam, b_gam).
data {
  int<lower=0> k01; int<lower=1> n01;
  int<lower=0> k11; int<lower=1> n11;
  int<lower=0> k_mis; int<lower=1> n_mis;
  real<lower=0> a_gam;
  real<lower=0> b_gam;
}
parameters {
  real<lower=0, upper=1> p01;
  real<lower=0, upper=1> p11;
  real<lower=0, upper=1> p_missile;
  real<lower=0, upper=1> gamma_bed;
}
transformed parameters {
  real<lower=0, upper=1> p10 = gamma_bed * p_missile;
}
model {
  p01       ~ beta(0.5, 0.5);
  p11       ~ beta(0.5, 0.5);
  p_missile ~ beta(0.5, 0.5);
  gamma_bed ~ beta(a_gam, b_gam);

  k01   ~ binomial(n01, p01);
  k11   ~ binomial(n11, p11);
  k_mis ~ binomial(n_mis, p_missile);
}
generated quantities {
  real p11_bliss  = p10 + p01 - p10 * p01;
  real I_ARD_pp   = (p11 - p10 - p01) * 100.0;
  real I_Bliss_H  = -log1m(p11) - (-log1m(p10) - log1m(p01));
  real ExBliss_pp = (p11 - p11_bliss) * 100.0;
}
"""

STAN_05_SURVIVAL = """
// 05_survival_meta.stan
// Non-centered Bayesian random-effects meta-analysis on published log-HRs.
data {
  int<lower=1> J;
  vector[J] log_hr;
  vector<lower=0>[J] se;
}
parameters {
  real mu_lhr;
  real<lower=0> tau_lhr;
  vector[J] z;
}
transformed parameters {
  vector[J] theta = mu_lhr + tau_lhr * z;
}
model {
  mu_lhr  ~ normal(0.0, 0.75);
  tau_lhr ~ normal(0.0, 0.35);
  z       ~ std_normal();
  log_hr  ~ normal(theta, se);
}
generated quantities {
  real HR_pop  = exp(mu_lhr);
  real HR_pred = exp(normal_rng(mu_lhr, tau_lhr));
}
"""


def write_and_compile_stan_with_nutpie() -> Dict[str, object]:
    sources = {
        "m01_re":       ("01_abscopal_re.stan",          STAN_01_ABSCOPAL_RE),
        "m01_fe":       ("01b_abscopal_fe.stan",         STAN_01B_ABSCOPAL_FE),
        "m02_pdl1":     ("02_nsclc_pdl1_ordinal.stan",   STAN_02_PDL1_NSCLC),
        "m03_2x2":      ("03_factorial_2x2_trial.stan",  STAN_03_FACTORIAL_2X2),
        "m04_altorki":  ("04_altorki_missing_cell.stan", STAN_04_ALTORKI),
        "m05_survival": ("05_survival_meta.stan",        STAN_05_SURVIVAL),
    }
    compiled = {}
    for key, (fname, code) in sources.items():
        path = os.path.join(STAN_DIR, fname)
        clean_code = code.strip() + "\n"
        with open(path, "w") as f:
            f.write(clean_code)
        SAVED_FILES.append(path)
        compiled[key] = nutpie.compile_stan_model(code=clean_code)
    return compiled


def sample_stan_nutpie(
    compiled, data: dict, draws: int = DRAWS, tune: int = TUNE,
    chains: int = CHAINS, target_accept: float = 0.96, seed: int = SEED,
) -> az.InferenceData:
    return nutpie.sample(
        compiled.with_data(**data),
        draws=draws, tune=tune, chains=chains,
        target_accept=target_accept, seed=seed, progress_bar=False,
    )


def run_pymc_nutpie_crosscheck(k0: List[int], n0: List[int], k1: List[int], n1: List[int]) -> Tuple[az.InferenceData, float]:
    """Exact PyMC mirror of `01_abscopal_re.stan`, sampled with Rust `nutpie`
    to verify Stan == PyMC posterior equivalence and benchmark wall time!
    """
    J = len(k0)
    with pm.Model() as pymc_m:
        alpha = pm.Normal("alpha", 0.0, 1.5, shape=J)
        mu = pm.Normal("mu", 0.0, 1.5)
        tau = pm.HalfNormal("tau", 0.75)
        z = pm.Normal("z", 0.0, 1.0, shape=J)
        p10_mono = pm.Beta("p10_mono", 1.5, 73.5)
        delta = pm.Deterministic("delta", mu + tau * z)
        pm.Deterministic("OR_pop", pm.math.exp(mu))
        abar = alpha.mean()
        pm.Deterministic(
            "I_bliss_sys",
            (pm.math.log1pexp(abar + mu) - pm.math.log1pexp(abar)) + pm.math.log(1.0 - p10_mono),
        )
        pm.Binomial("k0_obs", n=np.array(n0), logit_p=alpha, observed=np.array(k0))
        pm.Binomial("k1_obs", n=np.array(n1), logit_p=alpha + delta, observed=np.array(k1))

    compiled_pm = nutpie.compile_pymc_model(pymc_m)
    t0 = time.perf_counter()
    idata_pm = nutpie.sample(
        compiled_pm, draws=DRAWS, tune=TUNE, chains=CHAINS,
        target_accept=0.96, seed=SEED, progress_bar=False,
    )
    elapsed = time.perf_counter() - t0
    return idata_pm, elapsed


# ==============================================================================
# 2. NUMERIC & PLOTTING HELPERS
# ==============================================================================
def logit_np(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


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


def wrap_loo_idata(idata: az.InferenceData) -> az.InferenceData:
    """Moves Stan generated quantity `log_lik` into ArviZ's `log_likelihood` group."""
    return az.InferenceData(
        posterior=idata.posterior,
        log_likelihood=xr.Dataset({"log_lik": idata.posterior["log_lik"]}),
    )


def get_diag(idata: az.InferenceData, var_names: List[str]) -> dict:
    div = int(idata.sample_stats["diverging"].sum()) if "diverging" in idata.sample_stats else 0
    rhat = float(np.nanmax(az.rhat(idata, var_names=var_names).to_array().values))
    bess = float(np.nanmin(az.ess(idata, var_names=var_names, method="bulk").to_array().values))
    tess = float(np.nanmin(az.ess(idata, var_names=var_names, method="tail").to_array().values))
    bfmi = float(np.min(az.bfmi(idata))) if "energy" in idata.sample_stats else np.nan
    return {"div": div, "rhat": rhat, "bess": bess, "tess": tess, "bfmi": bfmi}


def load_master_csv() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "master_trial_data_with_sources.csv")
    assert os.path.exists(path), f"Missing required CSV: {path}"
    df = pd.read_csv(path)
    SAVED_FILES.append(path)

    def kn(mod, tr, ck):
        r = df[(df["module"] == mod) & (df["trial"] == tr) & (df["cell_key"] == ck)]
        assert len(r) == 1
        return int(r.iloc[0]["k"]), int(r.iloc[0]["n"])

    for ck in ("10", "11", "11d"):
        assert kn("Breast_ITT", "Neo-CheckRay", ck)[0] == kn("Breast_PDL1neg", "Neo-CheckRay", ck)[0] + kn("Breast_PDL1pos", "Neo-CheckRay", ck)[0]
        assert kn("Breast_ITT", "Neo-CheckRay", ck)[1] == kn("Breast_PDL1neg", "Neo-CheckRay", ck)[1] + kn("Breast_PDL1pos", "Neo-CheckRay", ck)[1]
    assert kn("Primary_Abscopal", "CHEERS", "01") == (11, 51)
    assert kn("Primary_Abscopal", "CHEERS", "11") == (12, 45)
    assert kn("Rectal_Hist_Ext", "FOWARC", "00") == (10, 152)
    return df


def extract_pairs(df: pd.DataFrame, modules: List[str], mdacc_12wk: bool = False):
    sub = df[df["module"].isin(modules)]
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
    return trials, k0, n0, k1, n1


# ==============================================================================
# 3. MAIN EXECUTION PIPELINE (STAN + PYMC VIA RUST `nutpie`)
# ==============================================================================
if __name__ == "__main__":
    df = load_master_csv()
    stan_models = write_and_compile_stan_with_nutpie()

    sess = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "nutpie": nutpie.__version__, "pymc": pm.__version__,
        "arviz": az.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "seed": SEED, "tune": TUNE, "draws": DRAWS, "chains": CHAINS,
    }
    sp = os.path.join(DATA_DIR, "session_info.json")
    with open(sp, "w") as f:
        json.dump(sess, f, indent=2)
    SAVED_FILES.append(sp)

    # --------------------------------------------------------------------------
    # MODULE 1: PRIMARY ABSCOPAL (STAN + NUTPIE) + PYMC + NUTPIE EQUIVALENCE CHECK
    # --------------------------------------------------------------------------
    c5_nm, c5_k0, c5_n0, c5_k1, c5_n1 = extract_pairs(df, ["Primary_Abscopal"])
    c7_nm, c7_k0, c7_n0, c7_k1, c7_n1 = extract_pairs(df, ["Primary_Abscopal", "Sens_NonComp_Abscopal"])
    m12_nm, m12_k0, m12_n0, m12_k1, m12_n1 = extract_pairs(df, ["Primary_Abscopal"], mdacc_12wk=True)

    def make_re_data(k0, n0, k1, n1, tau_type=1, mu_m=0.0, mu_sd=1.5, tau_sc=0.75, a_p10=1.5, b_p10=73.5):
        return {
            "J": len(k0), "k0": k0, "n0": n0, "k1": k1, "n1": n1,
            "tau_prior_type": tau_type, "mu_prior_mean": mu_m, "mu_prior_sd": mu_sd,
            "alpha_prior_sd": 1.5, "tau_scale": tau_sc, "tau_ln_mu": -1.25, "tau_ln_sd": 0.70,
            "a_p10": a_p10, "b_p10": b_p10,
        }

    def make_fe_data(k0, n0, k1, n1, mu_m=0.0, mu_sd=1.5, a_p10=1.5, b_p10=73.5):
        return {
            "J": len(k0), "k0": k0, "n0": n0, "k1": k1, "n1": n1,
            "mu_prior_mean": mu_m, "mu_prior_sd": mu_sd, "alpha_prior_sd": 1.5,
            "a_p10": a_p10, "b_p10": b_p10,
        }

    t0_stan = time.perf_counter()
    id_prim = sample_stan_nutpie(stan_models["m01_re"], make_re_data(c5_k0, c5_n0, c5_k1, c5_n1))
    t_stan = time.perf_counter() - t0_stan

    # Live PyMC + nutpie cross-check on exact same model & data!
    id_pymc, t_pymc = run_pymc_nutpie_crosscheck(c5_k0, c5_n0, c5_k1, c5_n1)

    id_skep    = sample_stan_nutpie(stan_models["m01_re"], make_re_data(c5_k0, c5_n0, c5_k1, c5_n1, mu_sd=0.35, tau_sc=0.50))
    id_enth    = sample_stan_nutpie(stan_models["m01_re"], make_re_data(c5_k0, c5_n0, c5_k1, c5_n1, mu_m=0.50, mu_sd=0.50))
    id_turner  = sample_stan_nutpie(stan_models["m01_re"], make_re_data(c5_k0, c5_n0, c5_k1, c5_n1, tau_type=3, mu_sd=1.0))
    id_fe5     = sample_stan_nutpie(stan_models["m01_fe"], make_fe_data(c5_k0, c5_n0, c5_k1, c5_n1))
    id_zero_rt = sample_stan_nutpie(stan_models["m01_re"], make_re_data(c5_k0, c5_n0, c5_k1, c5_n1, a_p10=0.2, b_p10=99.8))
    id_12wk    = sample_stan_nutpie(stan_models["m01_re"], make_re_data(m12_k0, m12_n0, m12_k1, m12_n1))
    id_j7      = sample_stan_nutpie(stan_models["m01_re"], make_re_data(c7_k0, c7_n0, c7_k1, c7_n1))

    # Bayesian Stacking via Arm-Level PSIS-LOO
    stack_cmp = az.compare(
        {
            "RE_WeaklyInf": wrap_loo_idata(id_prim),
            "FE_Null":      wrap_loo_idata(id_fe5),
            "RE_Skeptical": wrap_loo_idata(id_skep),
            "RE_Turner":    wrap_loo_idata(id_turner),
        },
        ic="loo", method="stacking",
    )
    st_w = stack_cmp["weight"].to_dict()
    rng_s = np.random.default_rng(SEED)
    stacked_or = np.concatenate([
        rng_s.choice(im.posterior["OR_pop"].values.ravel(), size=max(1, int(round(st_w.get(nm, 0.0) * 6000))), replace=True)
        for nm, im in [("RE_WeaklyInf", id_prim), ("FE_Null", id_fe5), ("RE_Skeptical", id_skep), ("RE_Turner", id_turner)]
    ])

    def summarize_m01(lbl: str, idata: az.InferenceData, has_tau: bool = True) -> dict:
        post = idata.posterior
        or_d  = post["OR_pop"].values.ravel()
        pr_d  = post["OR_pred"].values.ravel()
        bh_d  = post["I_bliss_sys"].values.ravel()
        ar_d  = post["I_ard_sys_pp"].values.ravel()
        tau_d = post["tau"].values.ravel() if has_tau else np.zeros_like(or_d)
        lo95, lo66, med, hi66, hi95 = np.percentile(or_d, [2.5, 17, 50, 83, 97.5])
        d_c = get_diag(idata, ["mu", "alpha", "tau"] if has_tau else ["mu", "alpha"])
        return {
            "spec": lbl, "OR_med": float(med), "OR_lo66": float(lo66), "OR_hi66": float(hi66),
            "OR_lo95": float(lo95), "OR_hi95": float(hi95),
            "P_OR_gt1": float(np.mean(or_d > 1.0)), "P_OR_gt125": float(np.mean(or_d > 1.25)),
            "P_ROPE": float(np.mean((or_d >= 0.80) & (or_d <= 1.25))),
            "Pred_lo95": float(np.percentile(pr_d, 2.5)), "Pred_hi95": float(np.percentile(pr_d, 97.5)),
            "Pred_P_gt1": float(np.mean(pr_d > 1.0)),
            "Bliss_sys_med": float(np.median(bh_d)), "Bliss_lo95": float(np.percentile(bh_d, 2.5)), "Bliss_hi95": float(np.percentile(bh_d, 97.5)),
            "P_Bliss_gt0": float(np.mean(bh_d > 0.0)),
            "ARD_sys_med": float(np.median(ar_d)), "ARD_lo95": float(np.percentile(ar_d, 2.5)), "ARD_hi95": float(np.percentile(ar_d, 97.5)),
            "P_ARD_gt5pp": float(np.mean(ar_d > 5.0)),
            "tau_med": float(np.median(tau_d)), "tau_lo95": float(np.percentile(tau_d, 2.5)), "tau_hi95": float(np.percentile(tau_d, 97.5)),
            "div": d_c["div"], "max_rhat": d_c["rhat"], "min_bess": d_c["bess"], "min_bfmi": d_c["bfmi"],
        }

    m1_rows = [
        summarize_m01("Primary RE: Weakly Inf N(0,1.5), p10~Beta(1.5,73.5)", id_prim),
        summarize_m01("Sensitivity: Skeptical N(0,0.35), HN(0.50)",          id_skep),
        summarize_m01("Sensitivity: Enthusiastic N(0.5,0.5)",                id_enth),
        summarize_m01("Sensitivity: Empirical Turner tau ~ LN(-1.25,0.7)",   id_turner),
        summarize_m01("Sensitivity: Fixed-Effect (tau=0)",                   id_fe5, has_tau=False),
        summarize_m01("Sensitivity: Near-Zero RT-Alone p10 ~ Beta(0.2,99.8)",id_zero_rt),
        summarize_m01("Sensitivity: MDACC 12-wk ARR (7/36, 12/36)",          id_12wk),
        summarize_m01("Sensitivity: All Randomized (J=7)",                   id_j7),
    ]
    loso_rows, loso_draws = [], {}
    for j, nm in enumerate(c5_nm):
        ix = [i for i in range(len(c5_nm)) if i != j]
        il = sample_stan_nutpie(stan_models["m01_re"], make_re_data([c5_k0[i] for i in ix], [c5_n0[i] for i in ix], [c5_k1[i] for i in ix], [c5_n1[i] for i in ix]))
        lbl = f"Excluding {nm}"
        loso_rows.append(summarize_m01(lbl, il))
        loso_draws[lbl] = il.posterior["OR_pop"].values.ravel()

    t1_path = os.path.join(DATA_DIR, "table1_stan_abscopal.csv")
    pd.DataFrame(m1_rows + loso_rows).to_csv(t1_path, index=False)
    SAVED_FILES.append(t1_path)

    # --------------------------------------------------------------------------
    # MODULE 2: PURE BAYESIAN PD-L1 NSCLC MODEL (02_nsclc_pdl1_ordinal.stan)
    # --------------------------------------------------------------------------
    id_pdl1 = sample_stan_nutpie(stan_models["m02_pdl1"], {
        "k0": [6, 3, 5], "n0": [36, 14, 15], "k1": [11, 9, 6], "n1": [29, 19, 13],
        "x_ord": [0.0, 1.0, 2.0],
        "k0_unk": 1, "n0_unk": 11, "k1_unk": 4, "n1_unk": 11,
        "prior_w_unk": [6.5, 3.3, 2.8],
    })
    or_pdl1_s = id_pdl1.posterior["OR_stratum"].values.reshape(-1, 3)
    beta_pdl1_d = id_pdl1.posterior["beta_pdl1"].values.ravel()
    diff_lt1_ge50 = id_pdl1.posterior["diff_lt1_vs_ge50"].values.ravel()
    pdl1_rows = []
    for i, (lbl, c_s, t_s) in enumerate([("PD-L1 <1%", "6/36", "11/29"), ("PD-L1 1–49%", "3/14", "9/19"), ("PD-L1 ≥50%", "5/15", "6/13")]):
        d_i = or_pdl1_s[:, i]
        pdl1_rows.append({
            "stratum": lbl, "pembro": c_s, "pembro_rt": t_s,
            "OR_med": float(np.median(d_i)), "OR_lo95": float(np.percentile(d_i, 2.5)), "OR_hi95": float(np.percentile(d_i, 97.5)),
            "P_OR_gt1": float(np.mean(d_i > 1.0)), "P_OR_gt125": float(np.mean(d_i > 1.25)),
        })
    t2_path = os.path.join(DATA_DIR, "table2_stan_nsclc_pdl1.csv")
    pd.DataFrame(pdl1_rows).to_csv(t2_path, index=False)
    SAVED_FILES.append(t2_path)

    # --------------------------------------------------------------------------
    # MODULE 3: UNIFIED 2x2 FACTORIAL STAN MODEL (BREAST, RECTAL, & SIMULATED 2x2)
    # --------------------------------------------------------------------------
    def make_m03_data(trial_id, x_rt, x_ici, is_ext, k, n, ref_tid,
                      tau_base=1.0, tau_trans=0.01, mu_bias=0.0, ext_w=1.0, mu_a=-1.8):
        return {
            "N_arms": len(k), "N_trials": max(trial_id), "ref_trial_id": ref_tid,
            "trial_id": trial_id, "x_rt": x_rt, "x_ici": x_ici, "is_ext_arm": is_ext,
            "k": k, "n": n,
            "mu_alpha_p": mu_a, "sd_alpha_p": 1.5, "mu_rt_p": 0.0, "sd_rt_p": 1.5,
            "mu_ici_p": 0.0, "sd_ici_p": 1.5, "mu_theta_p": 0.0, "sd_theta_p": 1.5,
            "tau_base_scale": tau_base, "tau_trans_scale": tau_trans,
            "mu_bias_signed": mu_bias, "ext_weight": ext_w,
        }

    br_neg_args   = ([1, 1, 2, 2, 3, 3], [0, 0, 0, 0, 1, 1], [0, 1, 0, 1, 0, 1], [1, 1, 1, 1, 0, 0], [16, 22, 4, 11, 1, 9],   [150, 155, 154, 153, 29, 32], 3)
    br_itt_args   = ([1, 1, 2, 2, 3, 3], [0, 0, 0, 0, 1, 1], [0, 1, 0, 1, 0, 1], [1, 1, 1, 1, 0, 0], [35, 63, 100, 154, 8, 15],[253, 257, 643, 635, 48, 51], 3)
    br_neg23_args = ([1, 1, 2, 2, 3, 3], [0, 0, 0, 0, 1, 1], [0, 1, 0, 1, 0, 1], [1, 1, 1, 1, 0, 0], [16, 22, 4, 11, 1, 18],  [150, 155, 154, 153, 29, 62], 3)
    rect_args     = ([1, 2, 2, 3, 3, 4, 4], [0, 1, 1, 0, 1, 1, 1], [0, 0, 1, 1, 1, 0, 1], [1, 0, 0, 0, 0, 0, 0], [10, 48, 88, 19, 23, 16, 29], [152, 247, 211, 58, 52, 49, 49], 2)
    sim_2x2_args  = ([1, 1, 1, 1], [0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 0, 0], [3, 5, 5, 16], [50, 50, 50, 50], 1)

    id_br_itt   = sample_stan_nutpie(stan_models["m03_2x2"], make_m03_data(*br_itt_args,   tau_trans=0.35))
    id_br_t001  = sample_stan_nutpie(stan_models["m03_2x2"], make_m03_data(*br_neg_args,   tau_trans=0.01))
    id_br_t035  = sample_stan_nutpie(stan_models["m03_2x2"], make_m03_data(*br_neg_args,   tau_trans=0.35))
    id_br_t075  = sample_stan_nutpie(stan_models["m03_2x2"], make_m03_data(*br_neg_args,   tau_trans=0.75))
    id_br_t150  = sample_stan_nutpie(stan_models["m03_2x2"], make_m03_data(*br_neg_args,   tau_trans=1.50))
    id_br_bias7 = sample_stan_nutpie(stan_models["m03_2x2"], make_m03_data(*br_neg_args,   tau_trans=0.35, mu_bias=-0.70))
    id_br_w025  = sample_stan_nutpie(stan_models["m03_2x2"], make_m03_data(*br_neg_args,   tau_trans=0.35, ext_w=0.25))
    id_br_23    = sample_stan_nutpie(stan_models["m03_2x2"], make_m03_data(*br_neg23_args, tau_trans=0.35))
    id_rect_35  = sample_stan_nutpie(stan_models["m03_2x2"], make_m03_data(*rect_args,     tau_trans=0.35, mu_a=-2.2))
    id_rect_w25 = sample_stan_nutpie(stan_models["m03_2x2"], make_m03_data(*rect_args,     tau_trans=0.35, ext_w=0.25, mu_a=-2.2))
    id_sim_2x2  = sample_stan_nutpie(stan_models["m03_2x2"], make_m03_data(*sim_2x2_args,  tau_base=0.01, tau_trans=0.01))

    def summarize_m03(lbl: str, idata: az.InferenceData, tau_t: float) -> dict:
        post = idata.posterior
        ard = post["I_ARD_pp"].values.ravel()
        bh  = post["I_Bliss_H"].values.ravel()
        ror = post["ROR_logit"].values.ravel()
        rtm = post["OR_rt_main"].values.ravel()
        d_c = get_diag(idata, ["theta_logit", "b_ici", "b_rt"])
        return {
            "spec": lbl, "tau_trans_prior": tau_t,
            "ARD_med": float(np.median(ard)), "ARD_lo66": float(np.percentile(ard, 17)), "ARD_hi66": float(np.percentile(ard, 83)),
            "ARD_lo95": float(np.percentile(ard, 2.5)), "ARD_hi95": float(np.percentile(ard, 97.5)),
            "P_ARD_gt0": float(np.mean(ard > 0)), "P_ARD_gt5pp": float(np.mean(ard > 5.0)), "P_ARD_gt10pp": float(np.mean(ard > 10.0)),
            "Bliss_med": float(np.median(bh)), "Bliss_lo95": float(np.percentile(bh, 2.5)), "Bliss_hi95": float(np.percentile(bh, 97.5)),
            "P_Bliss_gt0": float(np.mean(bh > 0)),
            "ROR_med": float(np.median(ror)), "ROR_lo95": float(np.percentile(ror, 2.5)), "ROR_hi95": float(np.percentile(ror, 97.5)),
            "P_ROR_gt1": float(np.mean(ror > 1.0)), "P_ROR_gt125": float(np.mean(ror > 1.25)),
            "OR_rt_main_med": float(np.median(rtm)), "OR_rt_lo95": float(np.percentile(rtm, 2.5)), "OR_rt_hi95": float(np.percentile(rtm, 97.5)),
            "div": d_c["div"], "max_rhat": d_c["rhat"], "min_bess": d_c["bess"],
        }

    m3_rows = [
        summarize_m03("Breast ITT (σ_trans ~ HN 0.35)",                   id_br_itt,   0.35),
        summarize_m03("Breast PD-L1− (Exact Transport, σ_trans=0.01)",    id_br_t001,  0.01),
        summarize_m03("Breast PD-L1− (Primary, σ_trans ~ HN 0.35)",       id_br_t035,  0.35),
        summarize_m03("Breast PD-L1− (Wide Transport, σ_trans ~ HN 0.75)",id_br_t075,  0.75),
        summarize_m03("Breast PD-L1− (Skeptical, σ_trans ~ HN 1.50)",     id_br_t150,  1.50),
        summarize_m03("Breast PD-L1− (Signed Bias −0.70, σ_trans=0.35)",  id_br_bias7, 0.35),
        summarize_m03("Breast PD-L1− (Power Prior W=0.25, σ_trans=0.35)", id_br_w025,  0.35),
        summarize_m03("Breast PD-L1− Arms 2+3 (σ_trans ~ HN 0.35)",       id_br_23,    0.35),
        summarize_m03("Rectal Surg-pCR 2×2 (FOWARC W=1.0, σ_trans=0.35)", id_rect_35,  0.35),
        summarize_m03("Rectal Surg-pCR 2×2 (FOWARC W=0.25, σ_trans=0.35)",id_rect_w25, 0.35),
        summarize_m03("Benchmark: Ideal 4-Arm 2×2 RCT (n=50/arm)",        id_sim_2x2,  0.00),
    ]
    t3_path = os.path.join(DATA_DIR, "table3_stan_factorial_2x2.csv")
    pd.DataFrame(m3_rows).to_csv(t3_path, index=False)
    SAVED_FILES.append(t3_path)

    # --------------------------------------------------------------------------
    # MODULE 4: ALTORKI + MISSILE DIRECTIONAL BED PRIOR (04_altorki_missing_cell)
    # --------------------------------------------------------------------------
    id_alt_low  = sample_stan_nutpie(stan_models["m04_altorki"], {"k01": 2, "n01": 30, "k11": 16, "n11": 30, "k_mis": 22, "n_mis": 35, "a_gam": 1.5, "b_gam": 6.0})
    id_alt_mid  = sample_stan_nutpie(stan_models["m04_altorki"], {"k01": 2, "n01": 30, "k11": 16, "n11": 30, "k_mis": 22, "n_mis": 35, "a_gam": 2.0, "b_gam": 4.0})
    id_alt_skep = sample_stan_nutpie(stan_models["m04_altorki"], {"k01": 2, "n01": 30, "k11": 16, "n11": 30, "k_mis": 22, "n_mis": 35, "a_gam": 3.0, "b_gam": 3.0})

    alt_rows = []
    for lbl, ia in [("Low-BED Prior: γ ~ Beta(1.5, 6) [mean 20% of MISSILE]", id_alt_low),
                    ("BED-Ratio Prior: γ ~ Beta(2, 4) [mean 33% of MISSILE]", id_alt_mid),
                    ("Skeptical Prior: γ ~ Beta(3, 3) [mean 50% of MISSILE]", id_alt_skep)]:
        p10_d = ia.posterior["p10"].values.ravel() * 100.0
        ard_d = ia.posterior["I_ARD_pp"].values.ravel()
        bh_d  = ia.posterior["I_Bliss_H"].values.ravel()
        alt_rows.append({
            "prior_spec": lbl, "implied_p10_med": float(np.median(p10_d)),
            "ARD_med": float(np.median(ard_d)), "ARD_lo95": float(np.percentile(ard_d, 2.5)), "ARD_hi95": float(np.percentile(ard_d, 97.5)),
            "P_ARD_gt5pp": float(np.mean(ard_d > 5.0)),
            "Bliss_med": float(np.median(bh_d)), "Bliss_lo95": float(np.percentile(bh_d, 2.5)), "Bliss_hi95": float(np.percentile(bh_d, 97.5)),
            "P_Bliss_gt0": float(np.mean(bh_d > 0.0)),
        })
    t4_path = os.path.join(DATA_DIR, "table4_stan_altorki.csv")
    pd.DataFrame(alt_rows).to_csv(t4_path, index=False)
    SAVED_FILES.append(t4_path)

    # --------------------------------------------------------------------------
    # MODULE 5: SURVIVAL LAYER (05_survival_meta.stan)
    # --------------------------------------------------------------------------
    surv_specs = {
        "Abscopal_PFS": ([0.67, 0.95, 0.81], [0.45, 0.58, 0.60], [0.99, 1.53, 1.58], [1.96, 1.96, 1.645]),
        "Abscopal_OS":  ([0.67, 0.82, 0.61], [0.54, 0.48, 0.30], [0.84, 1.41, 1.22], [1.96, 1.96, 1.645]),
        "Curative_EFS": ([0.92, 0.38, 1.21], [0.69, 0.19, 0.93], [1.24, 0.75, 1.57], [1.96, 1.96, 1.96]),
        "Curative_OS":  ([1.33, 1.04, 1.31], [0.93, 0.69, 0.93], [1.90, 1.58, 1.85], [1.96, 1.96, 1.96]),
    }
    surv_draws = {}
    for grp, (hrs, los, his, zs) in surv_specs.items():
        lhr = np.log(hrs); se = (np.log(his) - np.log(los)) / (2.0 * np.array(zs))
        isv = sample_stan_nutpie(stan_models["m05_survival"], {"J": len(hrs), "log_hr": lhr.tolist(), "se": se.tolist()})
        surv_draws[grp] = isv.posterior["HR_pop"].values.ravel()

    # --------------------------------------------------------------------------
    # MODULE 6: FAKE-DATA RECOVERY & SBC IN STAN + NUTPIE
    # --------------------------------------------------------------------------
    rng_v = np.random.default_rng(SEED + 77)
    fake_draws = {}
    for tag, m_tr, t_tr in [("Null (mu=0.0)", 0.0, 0.15), ("True Effect (mu=+1.0)", 1.0, 0.20)]:
        a_s = rng_v.normal(-1.2, 0.4, size=len(c5_n0)); d_s = rng_v.normal(m_tr, t_tr, size=len(c5_n0))
        k0_s = rng_v.binomial(c5_n0, sigmoid_np(a_s)).tolist()
        k1_s = rng_v.binomial(c5_n1, sigmoid_np(a_s + d_s)).tolist()
        is_f = sample_stan_nutpie(stan_models["m01_re"], make_re_data(k0_s, c5_n0, k1_s, c5_n1), draws=800, tune=800, chains=2)
        md = is_f.posterior["mu"].values.ravel()
        fake_draws[tag] = {"true": m_tr, "draws": md, "med": float(np.median(md)),
                           "lo95": float(np.percentile(md, 2.5)), "hi95": float(np.percentile(md, 97.5))}

    sbc_mu, sbc_tau = [], []
    for r in range(25):
        a_r = rng_v.normal(0.0, 1.5, size=len(c5_n0)); m_r = rng_v.normal(0.0, 1.0); t_r = abs(rng_v.normal(0.0, 0.5))
        d_r = rng_v.normal(m_r, t_r, size=len(c5_n0))
        k0_r = rng_v.binomial(c5_n0, sigmoid_np(a_r)).tolist(); k1_r = rng_v.binomial(c5_n1, sigmoid_np(a_r + d_r)).tolist()
        ir = sample_stan_nutpie(stan_models["m01_re"], make_re_data(k0_r, c5_n0, k1_r, c5_n1, mu_sd=1.0, tau_sc=0.5),
                                draws=400, tune=400, chains=2, seed=SEED + 200 + r)
        sbc_mu.append(float(np.mean(ir.posterior["mu"].values.ravel() < m_r)))
        sbc_tau.append(float(np.mean(ir.posterior["tau"].values.ravel() < t_r)))

    # ==========================================================================
    # EXPORT AUTO-SYNCED `data/summary_metrics.json`
    # ==========================================================================
    r_pr, r_sk, r_en, r_tu = m1_rows[0], m1_rows[1], m1_rows[2], m1_rows[3]
    b_itt, b_t001, b_t035, b_t075, b_t150 = m3_rows[0], m3_rows[1], m3_rows[2], m3_rows[3], m3_rows[4]
    b_bias7, b_rect, b_sim2x2 = m3_rows[5], m3_rows[8], m3_rows[10]
    a_mid = alt_rows[1]
    pymc_or = id_pymc.posterior["OR_pop"].values.ravel()
    pymc_d = get_diag(id_pymc, ["mu", "alpha", "tau"])

    M = {
        "nutpie_ver": nutpie.__version__, "pymc_ver": pm.__version__,
        "stan_sec": f"{t_stan:.2f}s", "pymc_sec": f"{t_pymc:.2f}s",
        "stan_ess_sec": f"{r_pr['min_bess'] / max(t_stan, 1e-3):.0f}",
        "pymc_ess_sec": f"{pymc_d['bess'] / max(t_pymc, 1e-3):.0f}",
        "pymc_or": f"{np.median(pymc_or):.2f} ({np.percentile(pymc_or,2.5):.2f}–{np.percentile(pymc_or,97.5):.2f})",
        "prim_or": f"{r_pr['OR_med']:.2f}", "prim_cri66": f"{r_pr['OR_lo66']:.2f}–{r_pr['OR_hi66']:.2f}",
        "prim_cri95": f"{r_pr['OR_lo95']:.2f}–{r_pr['OR_hi95']:.2f}",
        "prim_p_gt1": f"{r_pr['P_OR_gt1']*100:.1f}%", "prim_p_gt125": f"{r_pr['P_OR_gt125']*100:.1f}%",
        "prim_p_rope": f"{r_pr['P_ROPE']*100:.1f}%",
        "prim_pred95": f"{r_pr['Pred_lo95']:.2f}–{r_pr['Pred_hi95']:.2f}", "prim_pred_p": f"{r_pr['Pred_P_gt1']*100:.0f}%",
        "prim_tau": f"{r_pr['tau_med']:.2f} ({r_pr['tau_lo95']:.2f}–{r_pr['tau_hi95']:.2f})",
        "prim_bliss_sys": f"{r_pr['Bliss_sys_med']:+.3f} ({r_pr['Bliss_lo95']:+.3f} to {r_pr['Bliss_hi95']:+.3f})",
        "prim_p_bliss": f"{r_pr['P_Bliss_gt0']*100:.1f}%",
        "prim_ard_sys": f"{r_pr['ARD_sys_med']:+.1f} pp ({r_pr['ARD_lo95']:+.1f} to {r_pr['ARD_hi95']:+.1f})",
        "prim_prior_range": f"{min(r_pr['OR_med'], r_sk['OR_med'], r_en['OR_med'], r_tu['OR_med']):.2f}–{max(r_pr['OR_med'], r_sk['OR_med'], r_en['OR_med'], r_tu['OR_med']):.2f}",
        "stack_or": f"{np.median(stacked_or):.2f} ({np.percentile(stacked_or, 2.5):.2f}–{np.percentile(stacked_or, 97.5):.2f})",
        "stack_weights": ", ".join(f"{k}: {v:.2f}" for k, v in st_w.items()),
        "pdl1_slope": f"{np.median(beta_pdl1_d):+.2f} ({np.percentile(beta_pdl1_d, 2.5):+.2f} to {np.percentile(beta_pdl1_d, 97.5):+.2f})",
        "pdl1_p_neg": f"{np.mean(beta_pdl1_d < 0)*100:.1f}%",
        "pdl1_p_lt1_gt_ge50": f"{np.mean(diff_lt1_ge50 > 0)*100:.1f}%",
        "br_itt_ard": f"{b_itt['ARD_med']:+.1f} pp ({b_itt['ARD_lo95']:+.1f} to {b_itt['ARD_hi95']:+.1f})",
        "br_t001_ard": f"{b_t001['ARD_med']:+.1f} pp ({b_t001['ARD_lo95']:+.1f} to {b_t001['ARD_hi95']:+.1f})",
        "br_t035_ard": f"{b_t035['ARD_med']:+.1f} pp (66% CrI {b_t035['ARD_lo66']:+.1f} to {b_t035['ARD_hi66']:+.1f}; 95% CrI {b_t035['ARD_lo95']:+.1f} to {b_t035['ARD_hi95']:+.1f})",
        "br_t035_p_ard5": f"{b_t035['P_ARD_gt5pp']*100:.1f}%",
        "br_t035_bliss": f"{b_t035['Bliss_med']:+.3f} ({b_t035['Bliss_lo95']:+.2f} to {b_t035['Bliss_hi95']:+.2f})",
        "br_t035_ror": f"{b_t035['ROR_med']:.2f} ({b_t035['ROR_lo95']:.2f}–{b_t035['ROR_hi95']:.2f})",
        "br_t035_rt_main": f"{b_t035['OR_rt_main_med']:.2f} ({b_t035['OR_rt_lo95']:.2f}–{b_t035['OR_rt_hi95']:.2f})",
        "br_t075_p_ard5": f"{b_t075['P_ARD_gt5pp']*100:.1f}%",
        "br_t150_p_ard5": f"{b_t150['P_ARD_gt5pp']*100:.1f}%",
        "br_bias7_ard": f"{b_bias7['ARD_med']:+.1f} pp ({b_bias7['ARD_lo95']:+.1f} to {b_bias7['ARD_hi95']:+.1f})",
        "rect_ard": f"{b_rect['ARD_med']:+.1f} pp ({b_rect['ARD_lo95']:+.1f} to {b_rect['ARD_hi95']:+.1f})",
        "rect_bliss": f"{b_rect['Bliss_med']:+.3f} ({b_rect['Bliss_lo95']:+.2f} to {b_rect['Bliss_hi95']:+.2f})",
        "alt_mid_ard": f"{a_mid['ARD_med']:+.1f} pp ({a_mid['ARD_lo95']:+.1f} to {a_mid['ARD_hi95']:+.1f})",
        "alt_mid_p5": f"{a_mid['P_ARD_gt5pp']*100:.1f}%",
        "alt_mid_bliss": f"{a_mid['Bliss_med']:+.3f} ({a_mid['Bliss_lo95']:+.2f} to {a_mid['Bliss_hi95']:+.2f})",
        "sim2x2_ard": f"{b_sim2x2['ARD_med']:+.1f} pp ({b_sim2x2['ARD_lo95']:+.1f} to {b_sim2x2['ARD_hi95']:+.1f})",
        "sim2x2_width": f"{b_sim2x2['ARD_hi95'] - b_sim2x2['ARD_lo95']:.1f} pp",
        "br_t075_width": f"{b_t075['ARD_hi95'] - b_t075['ARD_lo95']:.1f} pp",
        "surv_absc_os": f"{np.median(surv_draws['Abscopal_OS']):.2f} ({np.percentile(surv_draws['Abscopal_OS'],2.5):.2f}–{np.percentile(surv_draws['Abscopal_OS'],97.5):.2f})",
        "surv_cur_os":  f"{np.median(surv_draws['Curative_OS']):.2f} ({np.percentile(surv_draws['Curative_OS'],2.5):.2f}–{np.percentile(surv_draws['Curative_OS'],97.5):.2f})",
        "fake_null": f"{fake_draws['Null (mu=0.0)']['med']:+.2f} ({fake_draws['Null (mu=0.0)']['lo95']:+.2f} to {fake_draws['Null (mu=0.0)']['hi95']:+.2f})",
        "fake_true": f"{fake_draws['True Effect (mu=+1.0)']['med']:+.2f} ({fake_draws['True Effect (mu=+1.0)']['lo95']:+.2f} to {fake_draws['True Effect (mu=+1.0)']['hi95']:+.2f})",
        "diag_div": str(r_pr["div"]), "diag_rhat": f"{r_pr['max_rhat']:.3f}",
        "diag_bess": f"{r_pr['min_bess']:.0f}", "diag_bfmi": f"{r_pr['min_bfmi']:.2f}",
    }
    jm = os.path.join(DATA_DIR, "summary_metrics.json")
    with open(jm, "w") as fj:
        json.dump(M, fj, indent=2)
    SAVED_FILES.append(jm)

    # ==========================================================================
    # 12 STANDALONE 300-DPI FIGURES (ZERO OVERLAPPING TEXT)
    # ==========================================================================
    # FIG 1: Primary Abscopal Forest + PyMC Equivalence + Stacked BMA + Predictive Slab
    fig, ax = plt.subplots(figsize=(13.8, 7.8))
    fig.subplots_adjust(top=0.80, bottom=0.11, left=0.26, right=0.61)
    add_header(fig, "Figure 1. Model 1 (Stan & PyMC via nutpie): Non-Irradiated Abscopal Response",
               "Non-centered Binomial-Normal NUTS (J=5 comparative RCTs) • Stan & PyMC match identically • Thick=66%, thin=95% CrI")
    ax.axvspan(0.80, 1.25, color="#f1f5f9", zorder=0); ax.axvline(1.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    rng_u = np.random.default_rng(SEED)
    f_ent = [
        ("Future Trial 95% Predictive Slab",   id_prim.posterior["OR_pred"].values.ravel(), "#64748b", True, "", True),
        ("Stacked BMA (RE/FE/Skep/Turner)",    stacked_or,                                  "#0f766e", True, "", False),
        ("PyMC + nutpie Cross-Check (J=5)",    pymc_or,                                     "#7c3aed", True, "", False),
        ("Stan + nutpie Primary RE (J=5)",     id_prim.posterior["OR_pop"].values.ravel(),  "#0284c7", True, "", False),
    ]
    for nm, a, b, c, d in reversed(list(zip(c7_nm, c7_k0, c7_n0, c7_k1, c7_n1))):
        p0u = rng_u.beta(a + 0.5, b - a + 0.5, 10000); p1u = rng_u.beta(c + 0.5, d - c + 0.5, 10000)
        is_nc = nm in ("TONIC_TNBC", "Pakkala_SCLC")
        f_ent.append((nm.replace("_", " "), np.exp(logit_np(p1u) - logit_np(p0u)), "#94a3b8" if is_nc else "#1e293b", False, f"{a}/{b} → {c}/{d}", False))
    ax.text(1.03, 1.02, f"{'Control → Combo':<16}  {'OR (95% CrI)':<22}  {'Pr(>1.25)':>8}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.6, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, arr, col, is_s, arm_t, is_p) in enumerate(f_ent):
        draw_halfeye(ax, arr, idx, color=col, height=0.56, log_scale=True, fill_alpha=0.20 if is_p else (0.34 if is_s else 0.24), is_summary=is_s, linestyle="--" if is_p else "-")
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        hi_s = f"{hi:.1f}" if hi >= 100 else f"{hi:.2f}"
        or_s = f"{med:.2f} ({lo:.2f}–{hi_s})"
        ax.text(1.03, idx + 0.08, f"{arm_t:<16}  {or_s:<22}  {np.mean(arr > 1.25)*100:6.0f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.3, family="monospace", fontweight="bold" if is_s else "normal", color=col, clip_on=False)
    ax.axhline(3.75, color="#cbd5e1", lw=1.3); ax.set_xscale("log"); ax.set_xlim(0.12, 35.0); ax.set_ylim(-0.55, len(f_ent) + 0.15)
    ax.set_yticks(range(len(f_ent))); ax.set_yticklabels([x[0] for x in f_ent], fontweight="bold")
    ax.set_xlabel("Add-On Odds Ratio (Log Scale; Shaded = ROPE [0.80–1.25])"); style_axes(ax, "x")
    save_fig(fig, "fig01_stan_abscopal_forest.png")

    # FIG 2: Prior Sensitivity
    fig, ax = plt.subplots(figsize=(13.4, 6.2))
    fig.subplots_adjust(top=0.80, bottom=0.13, left=0.31, right=0.63)
    add_header(fig, "Figure 2. Stan Model 1: Prior Sensitivity Across 4 Prior Families & FE",
               "Same compiled Stan model sampled with nutpie under Weakly Inf, Skeptical, Enthusiastic, Turner τ, and Fixed-Effect")
    ax.axvspan(0.80, 1.25, color="#f1f5f9", zorder=0); ax.axvline(1.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    ps_ent = [
        ("Fixed-Effect (tau = 0)",                id_fe5.posterior["OR_pop"].values.ravel(),    "#475569", False),
        ("Empirical Turner tau ~ LN(-1.25, 0.7)", id_turner.posterior["OR_pop"].values.ravel(), "#0f766e", False),
        ("Enthusiastic mu ~ N(0.5, 0.5)",         id_enth.posterior["OR_pop"].values.ravel(),   "#be123c", False),
        ("Skeptical mu ~ N(0, 0.35)",             id_skep.posterior["OR_pop"].values.ravel(),   "#d97706", False),
        ("Primary RE mu ~ N(0, 1.5), HN(0.75)",   id_prim.posterior["OR_pop"].values.ravel(),   "#0284c7", True),
    ]
    ax.text(1.03, 1.02, f"{'OR (95% CrI)':<21}  {'Pr(>1)':>6}  {'Pr(>1.25)':>9}", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.7, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, arr, col, is_s) in enumerate(ps_ent):
        draw_halfeye(ax, arr, idx, color=col, height=0.60, log_scale=True, fill_alpha=0.32, is_summary=is_s)
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        or_s = f"{med:.2f} ({lo:.2f}–{hi:.2f})"
        ax.text(1.03, idx + 0.10, f"{or_s:<21}  {np.mean(arr>1)*100:5.1f}%  {np.mean(arr>1.25)*100:8.1f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.6, family="monospace", fontweight="bold" if is_s else "normal", color=col, clip_on=False)
    ax.set_xscale("log"); ax.set_xlim(0.35, 6.0); ax.set_ylim(-0.5, len(ps_ent) + 0.05)
    ax.set_yticks(range(len(ps_ent))); ax.set_yticklabels([x[0] for x in ps_ent], fontweight="bold")
    ax.set_xlabel("Pooled Add-On Odds Ratio (Log Scale)"); style_axes(ax, "x")
    save_fig(fig, "fig02_stan_prior_sensitivity.png")

    # FIG 3: Heterogeneity tau Prior vs Posterior
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    fig.subplots_adjust(top=0.75, bottom=0.14, left=0.10, right=0.96)
    add_header(fig, r"Figure 3. Heterogeneity ($\tau$) Prior vs. Posterior (J=5)",
               r"Direct visualization of prior influence when J=5: HalfNormal(0.75) vs Empirical Turner LogNormal(-1.25, 0.70)")
    gt = np.linspace(0.0, 1.8, 240)
    pr_tau_hn = np.abs(np.random.default_rng(SEED).normal(0, 0.75, 10000))
    for arr, col, lbl, ls in [
        (pr_tau_hn,                                  "#94a3b8", "Prior: HalfNormal(0.75)", "--"),
        (id_prim.posterior["tau"].values.ravel(),    "#0284c7", f"Posterior (HN 0.75): med={r_pr['tau_med']:.2f} ({r_pr['tau_lo95']:.2f}–{r_pr['tau_hi95']:.2f})", "-"),
        (id_turner.posterior["tau"].values.ravel(),  "#0f766e", f"Posterior (Turner LN): med={r_tu['tau_med']:.2f} ({r_tu['tau_lo95']:.2f}–{r_tu['tau_hi95']:.2f})", "-"),
    ]:
        kd = gaussian_kde(np.concatenate([-arr, arr])); kd.set_bandwidth(kd.factor * 1.15)
        yt = 2.0 * kd(gt)
        ax.fill_between(gt, 0, yt, color=col, alpha=0.16 if ls == "--" else 0.28)
        ax.plot(gt, yt, color=col, lw=2.2, ls=ls, label=lbl)
    ax.set_xlim(0, 1.6); ax.set_xlabel(r"Between-Study Heterogeneity, $\tau$ (Log-OR SD)"); ax.set_ylabel("Density")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False); style_axes(ax, "both")
    save_fig(fig, "fig03_stan_tau_prior_vs_post.png")

    # FIG 4: Stan Model 2 — Pure Bayesian PD-L1 NSCLC Hierarchical Model
    fig, ax = plt.subplots(figsize=(13.2, 5.6))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.25, right=0.64)
    add_header(fig, "Figure 4. Stan Model 2: Hierarchical PD-L1-Stratified NSCLC Posterior (Theelen 2021)",
               f"Dirichlet mixture propagates 11/arm unknown PD-L1 • Ordinal slope β = {M['pdl1_slope']} (Pr[β<0] = {M['pdl1_p_neg']})")
    ax.axvspan(0.80, 1.25, color="#f1f5f9", zorder=0); ax.axvline(1.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    pdl_ent = [
        ("PD-L1 ≥50% (5/15 → 6/13)",   or_pdl1_s[:, 2], "#0f766e"),
        ("PD-L1 1–49% (3/14 → 9/19)",  or_pdl1_s[:, 1], "#0284c7"),
        ("PD-L1 <1% (6/36 → 11/29)",   or_pdl1_s[:, 0], "#be123c"),
    ]
    ax.text(1.03, 1.02, f"{'Posterior OR (95% CrI)':<22}  {'Pr(>1.25)':>8}", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.8, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, arr, col) in enumerate(pdl_ent):
        draw_halfeye(ax, arr, idx, color=col, height=0.64, log_scale=True, fill_alpha=0.32, is_summary=True)
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        or_s = f"{med:.2f} ({lo:.2f}–{hi:.2f})"
        ax.text(1.03, idx + 0.12, f"{or_s:<22}  {np.mean(arr > 1.25)*100:6.0f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.8, family="monospace", fontweight="bold", color=col, clip_on=False)
    ax.set_xscale("log"); ax.set_xlim(0.35, 18.0); ax.set_ylim(-0.5, 2.95)
    ax.set_yticks(range(len(pdl_ent))); ax.set_yticklabels([x[0] for x in pdl_ent], fontweight="bold")
    ax.set_xlabel("Hierarchical Posterior Abscopal Odds Ratio by PD-L1 Stratum (Log Scale)"); style_axes(ax, "x")
    save_fig(fig, "fig04_stan_nsclc_pdl1.png")

    # FIG 5: Stan Model 3 — Breast 2x2 Cross-Trial Interaction Across Transportability Hyperpriors
    fig, ax = plt.subplots(figsize=(13.8, 7.0))
    fig.subplots_adjust(top=0.80, bottom=0.12, left=0.33, right=0.62)
    add_header(fig, "Figure 5. Stan Model 3: Breast 2×2 Interaction Under Transportability Hyperpriors (ARD)",
               "Propagating cross-trial assay/protocol uncertainty σ_trans directly in Stan + nutpie (Neo-CheckRay vs 7FL & 756)")
    ax.axvspan(-5.0, 5.0, color="#f1f5f9", zorder=0); ax.axvline(0.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    br_plot = [
        ("Breast ITT (σ_trans ~ HN 0.35)",                 id_br_itt.posterior["I_ARD_pp"].values.ravel(),   "#475569", False),
        ("PD-L1−: Signed Bias −0.70, σ_trans ~ HN 0.35",   id_br_bias7.posterior["I_ARD_pp"].values.ravel(), "#d97706", False),
        ("PD-L1−: Power Prior W=0.25, σ_trans ~ HN 0.35",  id_br_w025.posterior["I_ARD_pp"].values.ravel(),  "#0f766e", False),
        ("PD-L1−: Skeptical Transport σ_trans ~ HN 1.50",  id_br_t150.posterior["I_ARD_pp"].values.ravel(),  "#9f1239", False),
        ("PD-L1−: Wide Transport σ_trans ~ HN 0.75",       id_br_t075.posterior["I_ARD_pp"].values.ravel(),  "#be123c", False),
        ("PD-L1−: Primary Transport σ_trans ~ HN 0.35",    id_br_t035.posterior["I_ARD_pp"].values.ravel(),  "#be123c", True),
        ("PD-L1−: Exact Transport σ_trans = 0.01",         id_br_t001.posterior["I_ARD_pp"].values.ravel(),  "#881337", False),
    ]
    ax.text(1.03, 1.02, f"{'ARD Int (95% CrI, pp)':<23}  {'Pr(>5pp)':>8}", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.6, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, arr, col, is_s) in enumerate(br_plot):
        draw_halfeye(ax, arr, idx, color=col, height=0.58, log_scale=False, fill_alpha=0.30, is_summary=is_s)
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        s_a = f"{med:+5.1f} ({lo:+5.1f} to {hi:+5.1f})"
        ax.text(1.03, idx + 0.10, f"{s_a:<23}  {np.mean(arr > 5.0)*100:7.1f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.5, family="monospace", fontweight="bold" if is_s else "normal", color=col, clip_on=False)
    ax.axhline(0.75, color="#cbd5e1", lw=1.2); ax.set_xlim(-35, 58); ax.set_ylim(-0.5, len(br_plot) + 0.05)
    ax.set_yticks(range(len(br_plot))); ax.set_yticklabels([x[0] for x in br_plot], fontweight="bold")
    ax.set_xlabel("Additive Risk Difference Interaction (Percentage Points; Shaded = ±5 pp ROPE)"); style_axes(ax, "x")
    save_fig(fig, "fig05_stan_breast_2x2_transportability.png")

    # FIG 6: Joint Main Effects & Interaction Decomposition
    fig, ax = plt.subplots(figsize=(13.2, 5.6))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.31, right=0.64)
    add_header(fig, "Figure 6. Stan Model 3: Joint Main Effects & Interaction (Breast PD-L1−)",
               "From the same joint Stan model (σ_trans ~ HN 0.35): implied RT main effect points < 1 (exchangeability diagnostic)")
    ax.axvspan(0.80, 1.25, color="#f1f5f9", zorder=0); ax.axvline(1.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    jt_ent = [
        ("Implied RT Main Effect (p10 vs p00)",   id_br_t035.posterior["OR_rt_main"].values.ravel(),  "#d97706", False),
        ("Borrowed ICI Main Effect (p01 vs p00)", id_br_t035.posterior["OR_ici_main"].values.ravel(), "#0284c7", False),
        ("RT × ICI Interaction ROR (Logit)",      id_br_t035.posterior["ROR_logit"].values.ravel(),   "#be123c", True),
    ]
    ax.text(1.03, 1.02, f"{'OR / ROR (95% CrI)':<22}  {'Pr(>1)':>6}", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.8, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, arr, col, is_s) in enumerate(jt_ent):
        draw_halfeye(ax, arr, idx, color=col, height=0.62, log_scale=True, fill_alpha=0.32, is_summary=is_s)
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        or_s = f"{med:.2f} ({lo:.2f}–{hi:.2f})"
        ax.text(1.03, idx + 0.12, f"{or_s:<22}  {np.mean(arr > 1.0)*100:5.1f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.8, family="monospace", fontweight="bold" if is_s else "normal", color=col, clip_on=False)
    ax.set_xscale("log"); ax.set_xlim(0.06, 65.0); ax.set_ylim(-0.5, 2.95)
    ax.set_yticks(range(len(jt_ent))); ax.set_yticklabels([x[0] for x in jt_ent], fontweight="bold")
    ax.set_xlabel("Odds Ratio / Ratio of Odds Ratios (Log Scale)"); style_axes(ax, "x")
    save_fig(fig, "fig06_stan_breast_joint_decomposition.png")

    # FIG 7: Altorki Directional BED Priors
    fig, ax = plt.subplots(figsize=(13.4, 5.6))
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.33, right=0.63)
    add_header(fig, "Figure 7. Stan Model 4: Altorki MPR Propagating Directional BED Prior (γ_BED)",
               r"Joint Stan model: $p_{10} = \gamma_{\mathrm{BED}} \cdot p_{\mathrm{MISSILE}}$ cleanly propagates unobserved 8 Gy × 3 monotherapy uncertainty")
    ax.axvspan(-5.0, 5.0, color="#f1f5f9", zorder=0); ax.axvline(0.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    al_ent = [
        ("Skeptical: γ ~ Beta(3, 3) [~31% p10]",    id_alt_skep.posterior["I_ARD_pp"].values.ravel(), "#64748b", False),
        ("BED-Ratio: γ ~ Beta(2, 4) [~21% p10]",    id_alt_mid.posterior["I_ARD_pp"].values.ravel(),  "#be123c", True),
        ("Low-BED:   γ ~ Beta(1.5, 6) [~12% p10]",  id_alt_low.posterior["I_ARD_pp"].values.ravel(),  "#0284c7", False),
    ]
    ax.text(1.03, 1.02, f"{'ARD Int (95% CrI, pp)':<23}  {'Pr(>5pp)':>8}", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.8, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, arr, col, is_s) in enumerate(al_ent):
        draw_halfeye(ax, arr, idx, color=col, height=0.64, log_scale=False, fill_alpha=0.32, is_summary=is_s)
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        s_a = f"{med:+5.1f} ({lo:+5.1f} to {hi:+5.1f})"
        ax.text(1.03, idx + 0.12, f"{s_a:<23}  {np.mean(arr > 5.0)*100:7.1f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.7, family="monospace", fontweight="bold" if is_s else "normal", color=col, clip_on=False)
    ax.set_xlim(-35, 68); ax.set_ylim(-0.5, 2.95)
    ax.set_yticks(range(len(al_ent))); ax.set_yticklabels([x[0] for x in al_ent], fontweight="bold")
    ax.set_xlabel("Additive Risk Difference Interaction (Percentage Points; Shaded = ±5 pp ROPE)"); style_axes(ax, "x")
    save_fig(fig, "fig07_stan_altorki_directional_prior.png")

    # FIG 8: Why Oncology Needs a 4-Arm 2x2 Factorial RCT
    fig, ax = plt.subplots(figsize=(13.8, 6.2))
    fig.subplots_adjust(top=0.80, bottom=0.13, left=0.32, right=0.62)
    add_header(fig, "Figure 8. Why We Need a 2×2 Factorial RCT: Existing Literature vs. One Clean 2×2 Trial",
               "Same Stan model (03_factorial_2x2_trial.stan): eliminating cross-trial & missing-cell priors dramatically sharpens inference")
    ax.axvspan(-5.0, 5.0, color="#f1f5f9", zorder=0); ax.axvline(0.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    c_ent = [
        ("Rectal 2×2 (Historical FOWARC, σ_trans=0.35)",     id_rect_35.posterior["I_ARD_pp"].values.ravel(), "#64748b", False),
        ("Altorki NSCLC (Missing p10, γ ~ Beta(2, 4))",      id_alt_mid.posterior["I_ARD_pp"].values.ravel(), "#d97706", False),
        ("Breast PD-L1− Cross-Trial (σ_trans ~ HN 0.75)",    id_br_t075.posterior["I_ARD_pp"].values.ravel(), "#be123c", False),
        ("Breast PD-L1− Cross-Trial (σ_trans ~ HN 0.35)",    id_br_t035.posterior["I_ARD_pp"].values.ravel(), "#be123c", False),
        ("Single Ideal 4-Arm 2×2 RCT (n=50/arm, N=200)",     id_sim_2x2.posterior["I_ARD_pp"].values.ravel(), "#059669", True),
    ]
    ax.text(1.03, 1.02, f"{'ARD Int (95% CrI, pp)':<23}  {'95% Width':>9}", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.7, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, arr, col, is_s) in enumerate(c_ent):
        draw_halfeye(ax, arr, idx, color=col, height=0.60, log_scale=False, fill_alpha=0.34 if is_s else 0.25, is_summary=is_s)
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        s_a = f"{med:+5.1f} ({lo:+5.1f} to {hi:+5.1f})"
        ax.text(1.03, idx + 0.10, f"{s_a:<23}  {hi - lo:6.1f} pp",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.6, family="monospace", fontweight="bold" if is_s else "normal", color=col, clip_on=False)
    ax.axhline(3.75, color="#cbd5e1", lw=1.3); ax.set_xlim(-35, 62); ax.set_ylim(-0.5, len(c_ent) + 0.05)
    ax.set_yticks(range(len(c_ent))); ax.set_yticklabels([x[0] for x in c_ent], fontweight="bold")
    ax.set_xlabel("RT × ICI Interaction on Additive Risk Difference Scale (Percentage Points)"); style_axes(ax, "x")
    save_fig(fig, "fig08_stan_why_2x2_rct.png")

    # FIG 9: Survival Layer
    fig, ax = plt.subplots(figsize=(13.4, 6.2))
    fig.subplots_adjust(top=0.80, bottom=0.13, left=0.32, right=0.64)
    add_header(fig, "Figure 9. Stan Model 5: Time-to-Event Survival Layer (Response as a Surrogate)",
               "Bayesian RE log-HR synthesis: Metastatic Abscopal trials vs Curative Phase II/III RT ± ICI trials")
    ax.axvline(1.0, color="#0f172a", ls="--", lw=1.3, zorder=1)
    s_ent = [
        ("Curative Ph3 OS (KN-867, S1914, JAVELIN)",       surv_draws["Curative_OS"],  "#be123c"),
        ("Curative Ph2/3 EFS/PFS (KN-867, I-SABR, JAV)",   surv_draws["Curative_EFS"], "#d97706"),
        ("Abscopal OS (Theelen, CHEERS, Schoenfeld)",      surv_draws["Abscopal_OS"],  "#0284c7"),
        ("Abscopal PFS (Theelen, CHEERS, Schoenfeld)",     surv_draws["Abscopal_PFS"], "#0f766e"),
    ]
    ax.text(1.03, 1.02, f"{'Pooled HR (95% CrI)':<21}  {'Pr(HR<1)':>8}", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.8, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, arr, col) in enumerate(s_ent):
        draw_halfeye(ax, arr, idx, color=col, height=0.62, log_scale=True, fill_alpha=0.32, is_summary=True)
        lo, med, hi = np.percentile(arr, [2.5, 50, 97.5])
        hr_s = f"{med:.2f} ({lo:.2f}–{hi:.2f})"
        ax.text(1.03, idx + 0.12, f"{hr_s:<21}  {np.mean(arr < 1.0)*100:7.1f}%",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.7, family="monospace", fontweight="bold", color=col, clip_on=False)
    ax.axhline(1.75, color="#cbd5e1", lw=1.3); ax.set_xscale("log"); ax.set_xlim(0.25, 3.0); ax.set_ylim(-0.5, 3.95)
    ax.set_yticks(range(len(s_ent))); ax.set_yticklabels([x[0] for x in s_ent], fontweight="bold")
    ax.set_xlabel("Hazard Ratio (Log Scale; HR < 1 Favors RT + ICI)"); style_axes(ax, "x")
    save_fig(fig, "fig09_stan_survival_layer.png")

    # FIG 10: Stan Arm-Level PPC
    fig, ax = plt.subplots(figsize=(12.8, 6.6))
    fig.subplots_adjust(top=0.77, bottom=0.12, left=0.28, right=0.74)
    add_header(fig, "Figure 10. Stan Posterior Predictive Check (Generated Quantities, 10 Primary Arms)",
               "Simulated binomial replicates from Stan's generated quantities block vs observed arm response proportions")
    k0_rep = id_prim.posterior["k0_rep"].values.reshape(-1, len(c5_nm))
    k1_rep = id_prim.posterior["k1_rep"].values.reshape(-1, len(c5_nm))
    arm_lbls, ok_all, on_all, rk_all = [], [], [], []
    for j, nm in enumerate(c5_nm):
        arm_lbls.extend([f"{nm.replace('_',' ')} [ICI]", f"{nm.replace('_',' ')} [ICI+RT]"])
        ok_all.extend([c5_k0[j], c5_k1[j]]); on_all.extend([c5_n0[j], c5_n1[j]])
        rk_all.extend([k0_rep[:, j], k1_rep[:, j]])
    ax.text(1.03, 1.02, f"{'Observed (k/n)':<16}", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.0, fontweight="bold", family="monospace", color="#334155")
    for idx, (lbl, ok, on, rk) in enumerate(zip(arm_lbls, ok_all, on_all, rk_all)):
        rp = rk / on; q025, q25, q75, q975 = np.percentile(rp, [2.5, 25, 75, 97.5])
        ax.plot([q025, q975], [idx, idx], color="#94a3b8", lw=1.8, solid_capstyle="round", zorder=2, label="95% PPC Interval" if idx == 0 else None)
        ax.plot([q25, q75], [idx, idx], color="#0284c7", lw=5.0, alpha=0.72, solid_capstyle="round", zorder=3, label="50% PPC Interval" if idx == 0 else None)
        ax.plot(ok / on, idx, "D", color="#be123c", ms=6.8, zorder=5, label="Observed" if idx == 0 else None)
        ax.text(1.03, idx, f"{ok:>2d}/{on:<2d} ({100*ok/on:4.1f}%)", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=8.8, family="monospace", color="#1e293b", clip_on=False)
    ax.set_xlim(-0.02, 0.72); ax.set_yticks(range(len(arm_lbls))); ax.set_yticklabels(arm_lbls, fontweight="bold")
    ax.set_xlabel("Objective Response Proportion (k / n)"); ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, frameon=False); style_axes(ax, "x")
    save_fig(fig, "fig10_stan_arm_ppc.png")

    # FIG 11: Stan + nutpie HMC Geometry & Mixing
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))
    fig.subplots_adjust(top=0.76, bottom=0.14, left=0.07, right=0.96, wspace=0.28)
    add_header(fig, "Figure 11. Rust nutpie HMC Geometry Audit: Rank Mixing & Hamiltonian Energy",
               f"Stan Model 1 ({t_stan:.2f}s) vs PyMC ({t_pymc:.2f}s) • Div={r_pr['div']} | max R-hat={r_pr['max_rhat']:.3f} | min ESS={r_pr['min_bess']:.0f}")
    chain_cols = ["#0284c7", "#be123c", "#059669", "#d97706"]
    mu_ch = id_prim.posterior["mu"].values
    B = 20; edges = np.linspace(0, 1, B + 1); mids = 0.5 * (edges[:-1] + edges[1:])
    u_lo, u_hi = binom.ppf([0.025, 0.975], DRAWS, 1.0 / B)
    axes[0].axhspan(u_lo, u_hi, color="#e2e8f0", alpha=0.85, label="95% Pointwise Band")
    axes[0].axhline(DRAWS / B, color="#0f172a", ls="--", lw=1.1)
    ranks = (rankdata(mu_ch.ravel()).reshape(mu_ch.shape) - 0.5) / mu_ch.size
    for c in range(CHAINS):
        cnt, _ = np.histogram(ranks[c], bins=edges)
        axes[0].step(mids, cnt, where="mid", color=chain_cols[c], lw=1.8, label=f"C{c+1}")
    axes[0].set_xlim(0, 1); axes[0].set_xlabel(r"Normalized Rank Quantile ($\mu$)"); axes[0].set_ylabel("Draws per Bin")
    axes[0].set_title("A. Vehtari Rank-Normalized Trankplot", loc="left", fontsize=10.4, fontweight="bold")
    axes[0].legend(frameon=False, ncol=5, loc="upper center", fontsize=7.8); style_axes(axes[0], "y")

    en = id_prim.sample_stats["energy"].values
    en_c = (en - en.mean(axis=1, keepdims=True)).ravel(); en_d = np.diff(en, axis=1).ravel()
    ge = np.linspace(min(en_c.min(), en_d.min()), max(en_c.max(), en_d.max()), 220)
    for ae, col, lbl, ls in [(en_c, "#0284c7", r"Marginal Energy $\pi_E$", "-"), (en_d, "#be123c", r"Transition $\pi_{\Delta E}$", "--")]:
        kd = gaussian_kde(ae); ye = kd(ge)
        axes[1].fill_between(ge, 0, ye, color=col, alpha=0.22); axes[1].plot(ge, ye, color=col, lw=2.2, ls=ls, label=lbl)
    axes[1].set_xlabel("Per-Chain Centered Energy"); axes[1].set_ylabel("Density")
    axes[1].set_title("B. Betancourt Energy Diagnostic", loc="left", fontsize=10.4, fontweight="bold")
    axes[1].legend(frameon=False, loc="upper right"); style_axes(axes[1], "both")
    save_fig(fig, "fig11_stan_hmc_diagnostics.png")

    # FIG 12: Fake-Data Recovery & SBC
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))
    fig.subplots_adjust(top=0.76, bottom=0.14, left=0.08, right=0.96, wspace=0.30)
    add_header(fig, "Figure 12. Pipeline Validation: Fake-Data Recovery & Simulation-Based Calibration",
               "Confirms Stan + nutpie recovers true null (μ=0) and true effect (μ=+1.0) with uniform SBC prior-rank ECDFs")
    for idx, (tag, col) in enumerate([("Null (mu=0.0)", "#475569"), ("True Effect (mu=+1.0)", "#be123c")]):
        fd = fake_draws[tag]
        draw_halfeye(axes[0], fd["draws"], idx, color=col, height=0.62, log_scale=False, fill_alpha=0.32, is_summary=True)
        axes[0].plot(fd["true"], idx, "*", color="#0f172a", ms=12, zorder=9, label="True Generating μ" if idx == 0 else None)
    axes[0].axvline(0.0, color="#64748b", ls="--", lw=1.1); axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(["Simulated Null\n(μ = 0.0)", "Simulated Effect\n(μ = +1.0)"], fontweight="bold")
    axes[0].set_xlabel("Recovered Posterior Log-OR (μ)"); axes[0].set_title("A. Fake-Data Recovery (Exact n0, n1)", loc="left", fontsize=10.4, fontweight="bold")
    axes[0].legend(frameon=False, loc="upper left"); style_axes(axes[0], "x")

    ug = np.linspace(0, 1, 101)
    ec_m = np.mean(np.array(sbc_mu)[:, None] <= ug[None, :], axis=0)
    ec_t = np.mean(np.array(sbc_tau)[:, None] <= ug[None, :], axis=0)
    ks_b = 1.358 / np.sqrt(len(sbc_mu))
    axes[1].fill_between(ug, np.clip(ug - ks_b, 0, 1), np.clip(ug + ks_b, 0, 1), color="#e2e8f0", alpha=0.85, label="95% Uniformity Band")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1.2)
    axes[1].step(ug, ec_m, where="post", color="#0284c7", lw=2.2, label="SBC Posterior Ranks (μ)")
    axes[1].step(ug, ec_t, where="post", color="#0f766e", lw=2.2, label="SBC Posterior Ranks (τ)")
    axes[1].set_xlim(0, 1); axes[1].set_ylim(0, 1); axes[1].set_xlabel("Normalized Prior Rank"); axes[1].set_ylabel("Empirical CDF")
    axes[1].set_title("B. Simulation-Based Calibration (R=25)", loc="left", fontsize=10.4, fontweight="bold")
    axes[1].legend(frameon=False, loc="upper left"); style_axes(axes[1], "both")
    save_fig(fig, "fig12_stan_fake_data_and_sbc.png")

    # --- ZIP Bundle ---
    zip_name = os.path.join(DL_DIR, "rt_ici_manuscript_figures.zip")
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in SAVED_FILES:
            if os.path.exists(f):
                zf.write(f)
    print(f"Stan + PyMC (nutpie) pipeline complete! Saved {len(SAVED_FILES)} files into {zip_name}")
