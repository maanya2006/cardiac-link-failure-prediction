"""
Two extra checks on the Section IV results. Uses section4_results.py unchanged, same seeds.

1. In the "current batch good" group, are the models still ahead when the baseline is
   retransmissions alone, instead of the signal-strength rule chosen in training?
2. How many failures that start from a good batch does each alarm actually catch?

Run:    python extra_baseline_check.py      (in the same folder as section4_results.py)
Writes: extra_vs_retransmissions.csv, extra_alarm_counts.csv, extra_share_bad_by_set.csv
"""
import numpy as np
import pandas as pd
import section4_results as s4

df = s4.simulate(s4.P_MAIN)
vs, counts, share = [], [], []
for i, th in enumerate(s4.CUTOFFS):
    ex = s4.make_examples(df, th)
    tr, va, te = s4.split(ex, s4.N_SESSIONS)
    models = s4.fit_all(tr, va, C=10, leaf=50)          # settings chosen in run_summary.json
    va_s = s4.all_scores(models, va, th, s4.P_MAIN)
    level = {m: s4.f1_alarm_level(va.y.values, va_s[m]) for m in ("rule", "lr", "rf")}

    g = te[te.current_bad == 0]
    sc = s4.all_scores(models, g, th, s4.P_MAIN)
    for m in level:
        a = sc[m] >= level[m]
        counts.append(dict(cutoff=th, model=m, failures=int(g.y.sum()), caught=int((a & (g.y == 1)).sum()),
                           alarms=int(a.sum()), false_alarms=int((a & (g.y == 0)).sum())))
    sc = {"retx": g.retx.values, "lr": sc["lr"], "rf": sc["rf"]}
    boot = s4.session_bootstrap(g, sc, 1000, s4.SEED + 10 * i + 1, with_roc=False)
    for m in ("lr", "rf"):
        lo, hi = s4.ci(boot[m]["pr"] - boot["retx"]["pr"])
        vs.append(dict(cutoff=th, model=m, pr_auc=s4.pr_auc(g.y, sc[m]),
                       retransmissions_alone=s4.pr_auc(g.y, sc["retx"]),
                       difference=s4.pr_auc(g.y, sc[m]) - s4.pr_auc(g.y, sc["retx"]), lo=lo, hi=hi))

    # how far the share of bad batches moves by chance between sets of 600 or 200 sessions
    by_s = ex.groupby("session").y.mean().values
    rng = np.random.default_rng(s4.SEED)
    for name, part, n in (("training", tr, 600), ("validation", va, 200), ("test", te, 200)):
        draws = [rng.choice(by_s, n).mean() for _ in range(5000)]
        share.append(dict(cutoff=th, set=name, share_bad=part.y.mean(),
                          chance_lo=np.percentile(draws, 2.5), chance_hi=np.percentile(draws, 97.5)))

for name, rows in (("extra_vs_retransmissions", vs), ("extra_alarm_counts", counts),
                   ("extra_share_bad_by_set", share)):
    t = pd.DataFrame(rows)
    t.to_csv(name + ".csv", index=False)
    print(name, t.round(4).to_string(index=False), "", sep="\n")
