"""
Robustness checks for Sections 6.2 and 6.4. Uses section4_results.py unchanged.

1. Tissue loss: the full experiment at 16, 20 and 22 dB. The seed is the same (2026), so every
   session keeps its distance and shadowing and only the tissue loss changes.
2. Seeds: the full experiment on five independently simulated datasets (20 dB).

In every run the settings and alarm levels are chosen again on that run's validation sessions.

Run:    python extra_robustness.py      (in the same folder as section4_results.py; several minutes)
Writes: robustness_runs.csv     one row per run x cutoff x group x model
        robustness_summary.csv  5% cutoff, spread over the five seeds
"""
import pandas as pd
import section4_results as s4

SEEDS = (2026, 2027, 2028, 2029, 2030)
RUNS = [("tissue loss", loss, 2026) for loss in (16.0, 20.0, 22.0)] + [("seed", 20.0, s) for s in SEEDS]


def one_run(loss, seed, n_boot=1000):
    s4.L_BODY = loss
    df = s4.simulate(s4.P_MAIN, seed=seed)
    rows = []
    for i, cut in enumerate(s4.CUTOFFS):
        tr, va, te = s4.split(s4.make_examples(df, cut), s4.N_SESSIONS)
        m = s4.fit_all(tr, va)
        va_s = s4.all_scores(m, va, cut, s4.P_MAIN)
        level = {k: s4.f1_alarm_level(va.y.values, va_s[k]) for k in ("rule", "lr", "rf")}
        for grp in ("all", "good"):
            g = te if grp == "all" else te[te.current_bad == 0]
            sc = s4.all_scores(m, g, cut, s4.P_MAIN)
            boot = s4.session_bootstrap(g, sc, n_boot, seed + 10 * i + (grp == "good"), with_roc=False)
            base = s4.pr_auc(g.y, sc["rule"])
            for k in sc:
                pr = s4.pr_auc(g.y, sc[k])
                lo, hi = s4.ci(boot[k]["pr"] - boot["rule"]["pr"])
                row = dict(cutoff=cut, group=grp, model=k, n=len(g), share_bad=g.y.mean(), pr_auc=pr,
                           diff_vs_rule=pr - base, diff_lo=lo, diff_hi=hi,
                           rule_uses=m["rule"]["measurement"], lr_C=m["C"], rf_leaf=m["leaf"])
                if k in level:
                    row.update(s4.alarm_metrics(g.y.values, sc[k], level[k]))
                rows.append(row)
    return rows


done, out = {}, []
for kind, loss, seed in RUNS:
    if (loss, seed) not in done:
        done[loss, seed] = one_run(loss, seed)
        print(kind, loss, seed, "done", flush=True)
    out += [dict(check=kind, tissue_loss_db=loss, seed=seed, **r) for r in done[loss, seed]]
s4.L_BODY = 20.0
t = pd.DataFrame(out)
t.to_csv("robustness_runs.csv", index=False)

five = t[(t.check == "seed") & (t.cutoff == 0.05)]
s = five.groupby(["group", "model"])[["share_bad", "pr_auc", "diff_vs_rule", "recall", "precision", "f1"]].agg(
    ["mean", "min", "max"])
s.columns = ["_".join(c) for c in s.columns]
s.reset_index().to_csv("robustness_summary.csv", index=False)
pd.set_option("display.width", 220, "display.max_columns", 40)
print(t[t.cutoff == 0.05][["check", "tissue_loss_db", "seed", "group", "model", "share_bad", "pr_auc", "diff_vs_rule",
                           "diff_lo", "diff_hi", "recall", "precision", "rule_uses"]].round(3).to_string(index=False))
