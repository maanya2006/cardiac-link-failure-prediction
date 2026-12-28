"""
Where do the failures that follow a GOOD batch come from? (5% cutoff, test sessions)
Uses section4_results.py unchanged, same seeds. Supports the last part of Section IV-B and Section V-A.

Run:    python extra_failure_sources.py      (in the same folder as section4_results.py)
Writes: extra_failures_by_link.csv, extra_failures_by_p.csv, extra_alarm_level.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
import section4_results as s4

CUT = 0.05
by_p = []
for i, p in enumerate(s4.P_GRID):
    df = s4.simulate(p) if p == s4.P_MAIN else s4.simulate(p, seed=s4.SEED + 1000 + i)
    df["next_interference"] = df.groupby("session")["interference"].shift(-1)
    ex = s4.make_examples(df, CUT)
    tr, va, te = s4.split(ex, s4.N_SESSIONS)
    g = te[te.current_bad == 0].copy()
    g["true_chance"] = s4.oracle_prob(g.signal.values, CUT, p)
    fail = g[g.y == 1]
    by_p.append(dict(p=p, good_batches=len(g), failures=len(fail),
                     failures_with_interference=int(fail.next_interference.astype(bool).sum()),
                     share=fail.next_interference.astype(bool).mean(),
                     oracle_pr_auc=s4.pr_auc(g.y, g.true_chance)))
    if p == s4.P_MAIN:
        main = (df, tr, va, te, g)

df, tr, va, te, g = main
g["snr"] = g.signal - s4.N0_DBM
rows = []
for name, lo, hi in (("under 1%", 0, .01), ("1% to 19%", .01, .19), ("19% to 21%", .19, .21), ("over 21%", .21, 1.01)):
    m = (g.true_chance >= lo) & (g.true_chance < hi)
    rows.append(dict(true_chance=name, sessions=g.session[m].nunique(), good_batches=int(m.sum()),
                     failures=int(g.y[m].sum()), share_of_failures=g.y[m].sum() / g.y.sum(),
                     failure_rate=g.y[m].mean(), snr_low=g.snr[m].min(), snr_high=g.snr[m].max()))
links = pd.DataFrame(rows)

models = s4.fit_all(tr, va, C=10, leaf=50)
va_s, te_s = (s4.all_scores(models, d, CUT, s4.P_MAIN) for d in (va, g))
y = g.y.values
alarm = []
for m in ("lr", "rf"):
    level = s4.f1_alarm_level(va.y.values, va_s[m])
    P, R, T = precision_recall_curve(y, te_s[m])
    k = np.where(R >= 0.8)[0][-1]
    alarm.append(dict(model=m, chosen_level=level, median_score_before_failure=np.median(te_s[m][y == 1]),
                      level_for_80pct_recall=T[k], precision_there=P[k],
                      share_of_good_batches_alarmed=(te_s[m] >= T[k]).mean()))

for name, t in (("extra_failures_by_link", links), ("extra_failures_by_p", pd.DataFrame(by_p)),
                ("extra_alarm_level", pd.DataFrame(alarm))):
    t.to_csv(name + ".csv", index=False)
    print(name, t.round(3).to_string(index=False), "", sep="\n")
print("test failures:", int(te.y.sum()), " of which after an already bad batch:", int(te.y[te.current_bad == 1].sum()))
hit = df[df.interference]
print("median loss with interference, by metre:",
      hit.groupby(np.floor(hit.distance).astype(int)).loss.median().head(8).to_dict())
