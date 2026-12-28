#!/usr/bin/env python3
"""
Section IV (Results) for the simulated BLE implant-link study.

Runs the experiment exactly as Section III (Methodology) describes it and writes every
table and figure that Sections 4.1, 4.2 and 4.3 need into one output folder.

    python section4_results.py                # full experiment, seed 2026
    python section4_results.py --quick        # small test run (100 sessions) to check the code
    python section4_results.py --out results  # choose the output folder (default: results)

Needs Python 3.10 or later with numpy, pandas, scipy, scikit-learn and matplotlib.

What it writes (all in the output folder):
  4.1  table4_1_check1_equations.csv     equations vs per-attempt Monte Carlo (Check 1)
       table4_2_check2_fu.csv             mean transmissions vs Fu et al. (2014) formula (Check 2, Table IV)
       table4_3_check3_sim_side.csv       simulation side of the CRAWDAD comparison (Check 3)
       table4_4_class_balance.csv         share of bad batches per cutoff and set, and persistence
       table4_5_by_interference.csv       mean of each measurement with and without interference
       table4_6_spearman.csv              rank correlation between the four measurements
       fig4_1_link_behaviour.png
  4.2  table4_7_model_comparison.csv      every model x cutoff x group, with 95% session-bootstrap CIs
       table4_8_difference_vs_rule.csv    paired differences from the threshold rule
       table4_9_sensitivity.csv           PR-AUC at each interference probability p (5% cutoff)
       fig4_2_pr_curves.png, fig4_3_sensitivity.png
  4.3  table4_10_importance.csv           permutation, drop-column and single-measurement importance
       fig4_4_importance.png
       section4_tables.md                 the key tables formatted for pasting into the paper
       run_summary.json                   chosen settings, rule measurement, run time
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ---------------------------------------------------------------------------
# Table I: simulation parameters (Section III-B)
# ---------------------------------------------------------------------------
F_MHZ = 2440.0          # carrier frequency
P_TX = 0.0              # dBm
L_BODY = 20.0           # dB, tissue and implant-antenna loss
N_COEF = 28.0           # dB per decade
SIGMA_SHADOW = 8.0      # dB
B_HZ = 1e6
NF_DB = 10.0
INR_DB = 10.0
L_BITS = 376            # data packet + acknowledgement
M_ATTEMPTS = 4          # one plus three retransmissions
T_CI = 30.0             # ms, connection interval
T_EX = 0.526            # ms, exchange time
N_PKT = 100             # packets per batch
N_BATCH = 100           # batches per session
N_SESSIONS = 1000
SIGMA_RSSI = 2.0        # dB, Eq. 8
N0_DBM = -174 + 10 * math.log10(B_HZ) + NF_DB       # -104 dBm (Eq. 4)

CUTOFFS = (0.02, 0.05, 0.10)    # Eq. 12
MAIN_CUTOFF = 0.05
P_MAIN = 0.2
P_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
LR_C_GRID = (0.01, 0.1, 1, 10)
RF_LEAF_GRID = (1, 10, 50, 200)
SEED = 2026

FEATURES = ["rssi", "retx", "delay", "loss"]
NAMES = {"rssi": "Signal strength", "retx": "Retransmissions", "delay": "Delay",
         "loss": "Packet loss", "retx+delay": "Retransmissions + delay together"}
RULE_SIGN = {"rssi": -1.0, "retx": 1.0, "delay": 1.0, "loss": 1.0}   # alarm when low RSSI or high others
MODEL_LABEL = {"rule": "Threshold rule", "lr": "Logistic regression", "rf": "Random forest",
               "oracle": "Oracle (knows true signal)"}
GROUP_LABEL = {"all": "All test examples", "good": "Current batch good"}
STYLE = {  # colour + marker + line style, so models differ without colour too
    "rule": dict(color="#6B6B6B", marker="s", ls="-"),
    "lr": dict(color="#0072B2", marker="o", ls="-"),
    "rf": dict(color="#D55E00", marker="^", ls="-"),
    "oracle": dict(color="#000000", marker=None, ls="--"),
}


# ---------------------------------------------------------------------------
# Link model (Section III-B, (1)-(7))
# ---------------------------------------------------------------------------
def path_loss_db(d):
    """Eq. 1: ITU-R P.1238-3, same floor."""
    return 20 * np.log10(F_MHZ) + N_COEF * np.log10(d) - 28


def _attempt_failure_exact(gamma_lin, L=L_BITS):
    """1 - P_s (Eq. 6) for one attempt, with u = g*gamma/2 so high SINR stays accurate."""
    h = lambda u: -np.expm1(L * np.log1p(-0.5 * np.exp(-u)))      # 1 - (1 - e^-u / 2)^L
    f = lambda u: np.exp(-2.0 * u / gamma_lin) * h(u)
    knots = [0.0, 1e-3, 1e-2, 0.1, 1.0, math.log(L / 2), 10.0, 40.0]
    total = sum(integrate.quad(f, a, b, limit=200)[0] for a, b in zip(knots[:-1], knots[1:]))
    total += integrate.quad(f, knots[-1], np.inf, limit=200)[0]
    return min(1.0, 2.0 / gamma_lin * total)


_GRID_DB = np.arange(-30.0, 75.0001, 0.05)
_LOG_FAIL = None


def attempt_failure(gamma_db):
    """1 - P_s at SINR gamma_db (dB), interpolated from a fine grid on a log scale."""
    global _LOG_FAIL
    if _LOG_FAIL is None:
        vals = np.array([_attempt_failure_exact(10 ** (g / 10)) for g in _GRID_DB])
        _LOG_FAIL = np.log(np.clip(vals, 1e-300, 1.0))
    g = np.clip(np.asarray(gamma_db, dtype=float), _GRID_DB[0], _GRID_DB[-1])
    return np.exp(np.interp(g, _GRID_DB, _LOG_FAIL))


def outcome_probs(gamma_db, M=M_ATTEMPTS):
    """Eq. 7: P(delivered on attempt 1..M) and P(lost), last column."""
    fail = attempt_failure(gamma_db)
    k = np.arange(1, M + 1)
    deliver = (1 - fail)[..., None] * fail[..., None] ** (k - 1)
    return np.concatenate([deliver, (fail ** M)[..., None]], axis=-1)


def mean_transmissions(gamma_db, M=M_ATTEMPTS):
    """Mean attempts per packet; a lost packet uses all M attempts."""
    pr = outcome_probs(np.atleast_1d(gamma_db), M)
    return pr @ np.r_[np.arange(1, M + 1), M]


# ---------------------------------------------------------------------------
# Simulation and measurements (Sections 3.2-3.3, Equations 8-11)
# ---------------------------------------------------------------------------
def simulate(p, n_sessions=N_SESSIONS, M=M_ATTEMPTS, seed=SEED):
    rng = np.random.default_rng(seed)
    d = rng.uniform(1, 20, n_sessions)
    shadow = rng.normal(0, SIGMA_SHADOW, n_sessions)
    S = P_TX - L_BODY - path_loss_db(d) - shadow                      # Eq. 2
    nb = n_sessions * N_BATCH
    S_b = np.repeat(S, N_BATCH)
    interf = rng.random(nb) < p                                       # Eq. 3
    sinr = S_b - N0_DBM - 10 * np.log10(1 + interf * 10 ** (INR_DB / 10))   # Eq. 4
    counts = rng.multinomial(N_PKT, outcome_probs(sinr, M))           # Eq. 7
    lost = counts[:, M]
    delivered = N_PKT - lost
    retx_delivered = counts[:, :M] @ np.arange(M)                     # attempts - 1
    retx = (retx_delivered + (M - 1) * lost) / N_PKT                  # Eq. 9
    wait = rng.uniform(0, T_CI, (nb, N_PKT))
    wait_sum = np.where(np.arange(N_PKT) < delivered[:, None], wait, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        delay = (wait_sum + T_CI * retx_delivered + T_EX * delivered) / delivered   # Eq. 10
    delay = np.where(delivered > 0, delay, M * T_CI + T_EX)
    rssi = np.round(S_b + rng.normal(0, SIGMA_RSSI, nb))              # Eq. 8
    return pd.DataFrame({
        "session": np.repeat(np.arange(1, n_sessions + 1), N_BATCH),
        "batch": np.tile(np.arange(1, N_BATCH + 1), n_sessions),
        # true state: for checking only, never given to a model
        "distance": np.repeat(d, N_BATCH), "shadow": np.repeat(shadow, N_BATCH),
        "signal": S_b, "interference": interf, "sinr": sinr,
        # the four measurements (Table II)
        "rssi": rssi, "retx": retx, "delay": delay, "loss": lost / N_PKT,      # Eq. 11
        "lost": lost,
    })


def make_examples(df, theta):
    """Eq. 12-13: measurements of batch b, label = status of batch b+1 (within a session)."""
    k = int(round(theta * N_PKT))
    nxt = df.groupby("session")["lost"].shift(-1)
    ex = df.loc[nxt.notna()].copy()
    ex["y"] = (nxt[nxt.notna()] > k).astype(int).values
    ex["current_bad"] = (ex["lost"] > k).astype(int)
    return ex.reset_index(drop=True)


def split(ex, n_sessions):
    a, b = int(0.6 * n_sessions), int(0.8 * n_sessions)      # Table III: 1-600, 601-800, 801-1000
    return (ex[ex.session <= a], ex[(ex.session > a) & (ex.session <= b)], ex[ex.session > b])


# ---------------------------------------------------------------------------
# Metrics (Section III-H)
# ---------------------------------------------------------------------------
def pr_auc(y, s):
    """Average precision, as sklearn.metrics.average_precision_score."""
    y = np.asarray(y); s = np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last = np.r_[np.flatnonzero(np.diff(s)), y.size - 1]
    tps = np.cumsum(y)[last]
    if tps[-1] == 0:
        return np.nan
    precision = tps / (last + 1)
    recall = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def roc_auc(y, s):
    y = np.asarray(y)
    n1 = y.sum(); n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def f1_alarm_level(y, s):
    """Alarm level with the highest F1 (chosen on validation sessions)."""
    prec, rec, thr = precision_recall_curve(y, s)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1))])


def alarm_metrics(y, s, level):
    y = np.asarray(y); a = np.asarray(s) >= level
    tp = int((a & (y == 1)).sum()); fp = int((a & (y == 0)).sum())
    fn = int((~a & (y == 1)).sum()); tn = int((~a & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (tp and prec + rec) else 0.0
    far = fp / (fp + tn) if fp + tn else np.nan
    return dict(precision=prec, recall=rec, f1=f1, false_alarm_rate=far)


def session_bootstrap(df, scores, n_boot, seed, with_roc=True):
    """Resample whole test sessions (Field and Welsh, 2007). Same draws for every model: paired."""
    _, inv = np.unique(df.session.values, return_inverse=True)
    groups = [np.flatnonzero(inv == i) for i in range(inv.max() + 1)]
    rng = np.random.default_rng(seed)
    y = df.y.values
    out = {m: {"pr": np.full(n_boot, np.nan), "roc": np.full(n_boot, np.nan)} for m in scores}
    for b in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        for m, s in scores.items():
            out[m]["pr"][b] = pr_auc(yb, s[idx])
            if with_roc:
                out[m]["roc"][b] = roc_auc(yb, s[idx])
    return out


def ci(a):
    return float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))


# ---------------------------------------------------------------------------
# Models (Section III-G)
# ---------------------------------------------------------------------------
def fit_rule(tr):
    per = {f: pr_auc(tr.y, RULE_SIGN[f] * tr[f].values) for f in FEATURES}
    return {"measurement": max(per, key=per.get), "train_pr_auc": per}


def rule_scores(rule, df):
    return RULE_SIGN[rule["measurement"]] * df[rule["measurement"]].values


def fit_lr(C, tr, feats=FEATURES):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(
        tr[feats].values, tr.y.values)


def fit_rf(leaf, tr, feats=FEATURES, seed=SEED):
    return RandomForestClassifier(n_estimators=200, max_features=min(2, len(feats)),
                                  min_samples_leaf=leaf, random_state=seed, n_jobs=-1).fit(
        tr[feats].values, tr.y.values)


def prob(model, df, feats=FEATURES):
    return model.predict_proba(df[feats].values)[:, 1]


def oracle_prob(signal_dbm, theta, p, M=M_ATTEMPTS):
    """Best possible score: P(next batch bad | true signal), since the next batch's interference
    is independent of everything measured now. A reference ceiling, not a usable model."""
    k = int(round(theta * N_PKT))
    total = np.zeros_like(signal_dbm, dtype=float)
    for interf, w in ((0, 1 - p), (1, p)):
        if w == 0:
            continue
        sinr = signal_dbm - N0_DBM - 10 * np.log10(1 + interf * 10 ** (INR_DB / 10))
        total += w * stats.binom.sf(k, N_PKT, attempt_failure(sinr) ** M)
    return total


def fit_all(tr, va, C=None, leaf=None):
    """Fit the three models; choose C and leaf size on validation PR-AUC unless given."""
    rule = fit_rule(tr)
    if C is None:
        C = max(LR_C_GRID, key=lambda c: pr_auc(va.y, prob(fit_lr(c, tr), va)))
    if leaf is None:
        leaf = max(RF_LEAF_GRID, key=lambda m: pr_auc(va.y, prob(fit_rf(m, tr), va)))
    return {"rule": rule, "lr": fit_lr(C, tr), "rf": fit_rf(leaf, tr), "C": C, "leaf": leaf}


def all_scores(models, df, theta, p):
    return {"rule": rule_scores(models["rule"], df), "lr": prob(models["lr"], df),
            "rf": prob(models["rf"], df), "oracle": oracle_prob(df.signal.values, theta, p)}


# ---------------------------------------------------------------------------
# 4.1 Checks of the simulated data
# ---------------------------------------------------------------------------
def check1_equations(n_packets, seed):
    """Equations 5-7 against a direct simulation of each attempt's fading and errors."""
    rng = np.random.default_rng(seed)
    rows = []
    for g_db in (0, 5, 10, 15, 20, 25, 30):
        gam = 10 ** (g_db / 10)
        attempts = np.zeros(n_packets, dtype=int)
        done = np.zeros(n_packets, dtype=bool)
        for k in range(1, M_ATTEMPTS + 1):
            todo = ~done
            g = rng.exponential(1.0, todo.sum())                        # Rayleigh power gain
            ok = rng.random(todo.sum()) < (1 - 0.5 * np.exp(-g * gam / 2)) ** L_BITS
            attempts[todo] = k
            done[np.flatnonzero(todo)[ok]] = True
        rows.append({"sinr_db": g_db,
                     "loss_equations": float(outcome_probs(np.array([g_db]))[0, -1]),
                     "loss_monte_carlo": float((~done).mean()),
                     "attempts_equations": float(mean_transmissions(g_db)[0]),
                     "attempts_monte_carlo": float(attempts.mean())})
    t = pd.DataFrame(rows)
    t["loss_diff"] = (t.loss_equations - t.loss_monte_carlo).abs()
    t["attempts_diff"] = (t.attempts_equations - t.attempts_monte_carlo).abs()
    return t


def check2_fu(payload_bytes=27):
    fu = lambda snr: 1 + 0.02 * payload_bytes * np.exp(-0.18 * snr)   # Eq. 14
    snrs = np.array([10, 15, 20, 25, 30])
    t = pd.DataFrame({"snr_db": snrs, "simulation": mean_transmissions(snrs), "fu_2014": fu(snrs)})
    need_sim = optimize.brentq(lambda x: mean_transmissions(x)[0] - 1.1, 0, 60)
    need_fu = optimize.brentq(lambda x: fu(x) - 1.1, 0, 60)
    return t, need_sim, need_fu


def batch_summary_for_comparison(df):
    """Spearman correlations and median loss per 5-dB SNR bin, as Check 3 specifies.
    SNR is measured signal strength minus the noise floor, as a receiver would report it."""
    rho = df[FEATURES].corr(method="spearman")
    pairs = [(a, b, rho.loc[a, b]) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:]]
    snr = df.rssi - N0_DBM
    bins = (np.floor(snr / 5) * 5).astype(int)
    med = df.groupby(bins)["loss"].agg(["median", "size"]).reset_index()
    med.columns = ["snr_bin_low_db", "median_loss", "n_batches"]
    return pd.DataFrame(pairs, columns=["measurement_1", "measurement_2", "spearman_rho"]), med


def crawdad_measurements(packets):
    """For your CRAWDAD comparison (Check 3). Build `packets` yourself from the dataset, one row
    per packet, after selecting runs and removing queue drops as Section III-F says, with columns:
        run (id of a 300-packet run), seq (order within the run), tries (1-5),
        acked (True/False), delay_ms (NaN when not acked), rssi_dbm, noise_dbm
    Returns one row per batch of 100 packets with the four measurements and SNR, ready for
    batch_summary_for_comparison() after renaming snr -> rssi - N0 as needed."""
    p = packets.sort_values(["run", "seq"]).copy()
    p["batch"] = p.groupby("run").cumcount() // N_PKT
    g = p.groupby(["run", "batch"])
    out = pd.DataFrame({
        "rssi": g.rssi_dbm.mean(),
        "retx": g.tries.mean() - 1,
        "delay": g.delay_ms.mean(),
        "loss": 1 - g.acked.mean(),
        "snr_db": (g.rssi_dbm.mean() - g.noise_dbm.mean()),
        "n": g.size(),
    }).reset_index()
    return out[out.n == N_PKT]


# ---------------------------------------------------------------------------
# Figures (one IEEE column, 3.38 in wide; text 8 pt at that size)
# ---------------------------------------------------------------------------
FIG_W = 3.38


def set_style():
    have = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if f in have)
    plt.rcParams.update({"font.family": font, "mathtext.fontset": "stix",
                         "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 600, "axes.titlelocation": "left",
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.labelpad": 2, "axes.titlepad": 3,
                         "legend.columnspacing": 1.2, "legend.handletextpad": 0.5, "legend.labelspacing": 0.25})


def save_fig(fig, path):
    fig.savefig(path)
    plt.close(fig)


def fig_link_behaviour(df, path):
    """Packet loss and signal strength against distance, with and without interference."""
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 1.95), layout="constrained")
    bins = np.clip(np.floor(df.distance).astype(int), 1, 19)
    for interf, lab, st in ((False, "No interference", dict(color="#0072B2", marker="o", ls="-")),
                            (True, "Interference", dict(color="#D55E00", marker="^", ls="--"))):
        sub = df[df.interference == interf]
        for ax, col, scale in ((axes[0], "loss", 100), (axes[1], "rssi", 1)):
            q = sub.groupby(bins[sub.index])[col].quantile([0.25, 0.5, 0.75]).unstack() * scale
            x = q.index + 0.5
            ax.fill_between(x, q[0.25], q[0.75], color=st["color"], alpha=0.18, lw=0)
            ax.plot(x, q[0.5], label=lab, ms=2.2, lw=1, **st)
    for i, th in enumerate(CUTOFFS):
        axes[0].axhline(th * 100, color="#6B6B6B", lw=0.6, ls=":",
                        label="Cutoffs (2%, 5%, 10%)" if i == 0 else None)
    axes[0].set(xlabel="Distance (m)", ylabel="Packet loss per batch (%)", title="(a) Packet loss")
    axes[1].set(xlabel="Distance (m)", ylabel="Signal strength (dBm)", title="(b) Signal strength")
    for ax in axes:
        ax.set_xlim(0.5, 20.5); ax.set_xticks([5, 10, 15, 20]); ax.margins(y=0.04)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save_fig(fig, path)


def fig_pr_curves(curves, prevalence, path):
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.15), layout="constrained", sharey=True)
    for ax, grp, letter in zip(axes, ("all", "good"), "ab"):
        for m in ("rule", "lr", "rf", "oracle"):
            y, s = curves[grp]["y"], curves[grp]["scores"][m]
            prec, rec, _ = precision_recall_curve(y, s)
            st = STYLE[m]
            ax.plot(rec, prec, color=st["color"], ls=st["ls"], lw=1.1 if m != "oracle" else 0.8,
                    label=MODEL_LABEL[m])
        ax.axhline(prevalence[grp], color="#8C8C8C", lw=0.9, ls=":", label="No skill (share bad)")
        ax.set(xlabel="Recall", title=f"({letter}) {GROUP_LABEL[grp]}", xlim=(0, 1), ylim=(0, 1.02))
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    axes[0].set_ylabel("Precision")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save_fig(fig, path)


def fig_sensitivity(sens, path):
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.15), layout="constrained", sharey=True)
    offs = {"rule": -0.014, "lr": 0.0, "rf": 0.014}
    for ax, grp, letter in zip(axes, ("all", "good"), "ab"):
        s = sens[sens.group == grp]
        for m in ("rule", "lr", "rf"):
            r = s[s.model == m].sort_values("p")
            st = STYLE[m]
            ax.errorbar(r.p + offs[m], r.pr_auc, yerr=[r.pr_auc - r.pr_lo, r.pr_hi - r.pr_auc],
                        color=st["color"], marker=st["marker"], ms=2.8, lw=0.8, capsize=1.4,
                        elinewidth=0.7, capthick=0.7, label=MODEL_LABEL[m])
        o = s[s.model == "oracle"].sort_values("p")
        ax.plot(o.p, o.pr_auc, color="black", ls="--", lw=0.8, label=MODEL_LABEL["oracle"])
        ax.plot(o.p, o.share_bad, color="#8C8C8C", ls=":", lw=0.9, label="No skill (share bad)")
        ax.set(xlabel="Interference probability $p$", title=f"({letter}) {GROUP_LABEL[grp]}", ylim=(0, 1.02))
        ax.set_xticks(P_GRID, [f"{p:g}" for p in P_GRID])
    axes[0].set_ylabel("PR-AUC (5% cutoff)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save_fig(fig, path)


def fig_importance(imp, path):
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.0), layout="constrained", sharey=True)
    items = FEATURES + ["retx+delay"]
    names = {**NAMES, "retx+delay": "Retransmissions\nand delay together"}
    ypos = np.arange(len(items))[::-1]
    for ax, grp, letter in zip(axes, ("all", "good"), "ab"):
        s = imp[(imp.group == grp) & (imp.method == "permutation")]
        for m, dy in (("lr", 0.16), ("rf", -0.16)):
            r = s[s.model == m].set_index("measurement").loc[items]
            st = STYLE[m]
            ax.errorbar(r.drop_in_pr_auc, ypos + dy, xerr=r.sd, color=st["color"], marker=st["marker"],
                        ms=3, lw=0, elinewidth=0.8, capsize=1.6, capthick=0.7, label=MODEL_LABEL[m])
        ax.axvline(0, color="#6B6B6B", lw=0.6)
        ax.set(xlabel="Drop in PR-AUC", title=f"({letter}) {GROUP_LABEL[grp]}")
        ax.margins(x=0.1)
    axes[0].set_yticks(ypos, [names[i] for i in items])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save_fig(fig, path)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def fmt_ci(v, lo, hi, nd=2):
    return f"{v:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def run(out, n_sessions=N_SESSIONS, n_boot=1000, n_perm=30, mc_packets=200_000, log=print):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    set_style()
    t0 = time.time()
    summary = {"seed": SEED, "n_sessions": n_sessions, "n_boot": n_boot, "n_perm": n_perm}

    # ---- 4.1 -------------------------------------------------------------
    log("4.1 checks ...")
    check1_equations(mc_packets, SEED + 100).to_csv(out / "table4_1_check1_equations.csv", index=False)
    t2, need_sim, need_fu = check2_fu()
    t2.to_csv(out / "table4_2_check2_fu.csv", index=False)
    summary["snr_for_1.1_transmissions"] = {"simulation": need_sim, "fu_2014": need_fu}

    df = simulate(P_MAIN, n_sessions)
    df5 = simulate(P_MAIN, n_sessions, M=5, seed=SEED + 200)       # Check 3: five attempts
    rho5, med5 = batch_summary_for_comparison(df5)
    pd.concat([rho5.assign(table="spearman"), med5.assign(table="median_loss_by_snr")]).to_csv(
        out / "table4_3_check3_sim_side.csv", index=False)

    n_tr = int(0.6 * n_sessions); n_va = int(0.8 * n_sessions)
    rows = []
    for th in CUTOFFS:
        ex = make_examples(df, th)
        sets = {"train": ex.session <= n_tr, "validation": (ex.session > n_tr) & (ex.session <= n_va),
                "test": ex.session > n_va}
        r = {"cutoff": th, "share_bad_batches_all": float((df.lost > round(th * N_PKT)).mean())}
        for k, msk in sets.items():
            r[f"share_bad_next_{k}"] = float(ex.y[msk].mean())
        r["p_bad_next_given_current_good"] = float(ex.y[ex.current_bad == 0].mean())
        r["p_bad_next_given_current_bad"] = float(ex.y[ex.current_bad == 1].mean())
        r["n_test"] = int(sets["test"].sum())
        r["n_test_current_good"] = int((sets["test"] & (ex.current_bad == 0)).sum())
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "table4_4_class_balance.csv", index=False)

    by_int = df.groupby("interference")[FEATURES].agg(["mean", "std"])
    by_int.index = ["No interference", "Interference"]
    by_int.to_csv(out / "table4_5_by_interference.csv")
    df[FEATURES].corr(method="spearman").to_csv(out / "table4_6_spearman.csv")
    fig_link_behaviour(df, out / "fig4_1_link_behaviour.png")
    log(f"   done ({time.time() - t0:.0f} s)")

    # ---- 4.2 -------------------------------------------------------------
    comp, diffs, chosen = [], [], {}
    for ci_idx, th in enumerate(CUTOFFS):
        log(f"4.2 cutoff {th:.0%}: fitting ...")
        ex = make_examples(df, th)
        tr, va, te = split(ex, n_sessions)
        models = fit_all(tr, va)
        chosen[th] = {"rule_measurement": models["rule"]["measurement"], "lr_C": models["C"],
                      "rf_min_leaf": models["leaf"], "rule_train_pr_auc": models["rule"]["train_pr_auc"]}
        va_scores = all_scores(models, va, th, P_MAIN)
        levels = {m: f1_alarm_level(va.y.values, va_scores[m]) for m in ("rule", "lr", "rf")}
        for grp in ("all", "good"):
            g = te if grp == "all" else te[te.current_bad == 0]
            sc = all_scores(models, g, th, P_MAIN)
            boot = session_bootstrap(g, sc, n_boot, SEED + 10 * ci_idx + (grp == "good"))
            for m in ("rule", "lr", "rf", "oracle"):
                row = {"cutoff": th, "group": grp, "model": m, "n": len(g),
                       "share_bad": float(g.y.mean()),
                       "pr_auc": pr_auc(g.y, sc[m]), "roc_auc": roc_auc(g.y, sc[m])}
                row["pr_lo"], row["pr_hi"] = ci(boot[m]["pr"])
                row["roc_lo"], row["roc_hi"] = ci(boot[m]["roc"])
                if m in levels:
                    row.update(alarm_metrics(g.y.values, sc[m], levels[m]))
                if m in ("lr", "rf", "oracle"):
                    row["brier"] = float(np.mean((sc[m] - g.y.values) ** 2))
                comp.append(row)
            for m in ("lr", "rf"):
                dpr = boot[m]["pr"] - boot["rule"]["pr"]
                droc = boot[m]["roc"] - boot["rule"]["roc"]
                lo, hi = ci(dpr)
                diffs.append({"cutoff": th, "group": grp, "model": m,
                              "diff_pr_auc": pr_auc(g.y, sc[m]) - pr_auc(g.y, sc["rule"]),
                              "diff_pr_lo": lo, "diff_pr_hi": hi,
                              "diff_roc_auc": roc_auc(g.y, sc[m]) - roc_auc(g.y, sc["rule"]),
                              "diff_roc_lo": ci(droc)[0], "diff_roc_hi": ci(droc)[1],
                              "better_than_rule": bool(lo > 0)})
        if th == MAIN_CUTOFF:
            main = {"models": models, "tr": tr, "te": te}
            curves, prevalence = {}, {}
            for grp in ("all", "good"):
                g = te if grp == "all" else te[te.current_bad == 0]
                curves[grp] = {"y": g.y.values, "scores": all_scores(models, g, th, P_MAIN)}
                prevalence[grp] = float(g.y.mean())
        log(f"   done ({time.time() - t0:.0f} s)")
    comp = pd.DataFrame(comp); diffs = pd.DataFrame(diffs)
    comp.to_csv(out / "table4_7_model_comparison.csv", index=False)
    diffs.to_csv(out / "table4_8_difference_vs_rule.csv", index=False)
    fig_pr_curves(curves, prevalence, out / "fig4_2_pr_curves.png")
    summary["chosen_settings"] = {f"{k:.0%}": v for k, v in chosen.items()}

    # Sensitivity to interference (5% cutoff, settings from the main experiment)
    sens = []
    C5, leaf5 = chosen[MAIN_CUTOFF]["lr_C"], chosen[MAIN_CUTOFF]["rf_min_leaf"]
    for i, p in enumerate(P_GRID):
        log(f"4.2 sensitivity p = {p} ...")
        dfp = df if p == P_MAIN else simulate(p, n_sessions, seed=SEED + 1000 + i)
        ex = make_examples(dfp, MAIN_CUTOFF)
        tr, va, te = split(ex, n_sessions)
        models = fit_all(tr, va, C=C5, leaf=leaf5)
        for grp in ("all", "good"):
            g = te if grp == "all" else te[te.current_bad == 0]
            sc = all_scores(models, g, MAIN_CUTOFF, p)
            boot = session_bootstrap(g, sc, n_boot, SEED + 500 + i, with_roc=False)
            for m in sc:
                lo, hi = ci(boot[m]["pr"])
                sens.append({"p": p, "group": grp, "model": m, "n": len(g), "share_bad": float(g.y.mean()),
                             "pr_auc": pr_auc(g.y, sc[m]), "pr_lo": lo, "pr_hi": hi,
                             "rule_measurement": models["rule"]["measurement"]})
    sens = pd.DataFrame(sens)
    sens.to_csv(out / "table4_9_sensitivity.csv", index=False)
    fig_sensitivity(sens, out / "fig4_3_sensitivity.png")
    log(f"   done ({time.time() - t0:.0f} s)")

    # ---- 4.3 -------------------------------------------------------------
    log("4.3 importance ...")
    rng = np.random.default_rng(SEED + 300)
    models, tr, te = main["models"], main["tr"], main["te"]
    items = {f: [f] for f in FEATURES}
    items["retx+delay"] = ["retx", "delay"]
    imp = []
    reduced = {}
    for name, cols in items.items():          # drop-column: refit without the measurement(s)
        keep = [f for f in FEATURES if f not in cols]
        reduced[name] = {"lr": fit_lr(models["C"], tr, keep), "rf": fit_rf(models["leaf"], tr, keep), "feats": keep}
    for grp in ("all", "good"):
        g = te if grp == "all" else te[te.current_bad == 0]
        X = g[FEATURES].values; y = g.y.values
        for m in ("lr", "rf"):
            base = pr_auc(y, models[m].predict_proba(X)[:, 1])
            for name, cols in items.items():
                j = [FEATURES.index(c) for c in cols]
                drops = []
                for _ in range(n_perm):
                    Xp = X.copy()
                    Xp[:, j] = X[rng.permutation(len(X))][:, j]    # shuffle together, keeps their link
                    drops.append(base - pr_auc(y, models[m].predict_proba(Xp)[:, 1]))
                imp.append({"group": grp, "model": m, "method": "permutation", "measurement": name,
                            "drop_in_pr_auc": float(np.mean(drops)), "sd": float(np.std(drops, ddof=1)),
                            "full_pr_auc": base})
                red = reduced[name]
                rp = pr_auc(y, red[m].predict_proba(g[red["feats"]].values)[:, 1])
                imp.append({"group": grp, "model": m, "method": "drop_column", "measurement": name,
                            "drop_in_pr_auc": base - rp, "sd": np.nan, "full_pr_auc": base})
        for f in FEATURES:                     # each measurement on its own, as the rule would use it
            imp.append({"group": grp, "model": "single", "method": "single_measurement", "measurement": f,
                        "drop_in_pr_auc": np.nan, "sd": np.nan,
                        "full_pr_auc": pr_auc(y, RULE_SIGN[f] * g[f].values)})
    imp = pd.DataFrame(imp)
    imp.to_csv(out / "table4_10_importance.csv", index=False)
    fig_importance(imp, out / "fig4_4_importance.png")

    # ---- tables formatted for the paper ------------------------------------
    md = ["# Section 4 tables (generated)", ""]
    for grp in ("all", "good"):
        md += [f"## Model comparison: {GROUP_LABEL[grp].lower()}", "",
               "| Cutoff | Model | Share bad | PR-AUC [95% CI] | ROC-AUC [95% CI] | Precision | Recall | F1 | False alarm rate | Brier |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in comp[comp.group == grp].iterrows():
            f = lambda k: "" if pd.isna(r.get(k)) else f"{r[k]:.2f}"
            md.append(f"| {r.cutoff:.0%} | {MODEL_LABEL[r.model]} | {r.share_bad:.3f} | "
                      f"{fmt_ci(r.pr_auc, r.pr_lo, r.pr_hi)} | {fmt_ci(r.roc_auc, r.roc_lo, r.roc_hi)} | "
                      f"{f('precision')} | {f('recall')} | {f('f1')} | {f('false_alarm_rate')} | "
                      f"{'' if pd.isna(r.get('brier')) else f'{r.brier:.3f}'} |")
        md.append("")
    md += ["## Difference from the threshold rule (PR-AUC)", "",
           "| Cutoff | Group | Model | Difference [95% CI] | Better than rule |", "|---|---|---|---|---|"]
    for _, r in diffs.iterrows():
        md.append(f"| {r.cutoff:.0%} | {GROUP_LABEL[r.group]} | {MODEL_LABEL[r.model]} | "
                  f"{fmt_ci(r.diff_pr_auc, r.diff_pr_lo, r.diff_pr_hi, 3)} | {'yes' if r.better_than_rule else 'no'} |")
    (out / "section4_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    summary["runtime_s"] = round(time.time() - t0, 1)
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log(f"All done in {summary['runtime_s']} s. Files are in {out.resolve()}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="100 sessions, 50 bootstraps: a code check only")
    a = ap.parse_args()
    if a.quick:
        run(a.out, n_sessions=100, n_boot=50, n_perm=5, mc_packets=20_000)
    else:
        run(a.out)