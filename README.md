# Predicting communication failures on a simulated cardiac implant link

This code simulates a short-range radio link like the one between a cardiac implant and a phone, and tests whether measurements from one batch of 100 packets can predict that the next batch will fail. It compares a threshold rule, logistic regression, and a random forest.

All data are simulated. Nothing here comes from a patient or a real device, and the results say nothing about the reliability or safety of any medical device.

## How to run it

You need Python 3.13 (it was tested with 3.13.18).

```
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
```

The full run took 13 minutes on a two-core machine. Every table and figure goes into the `results/` folder, which already holds the output used in the paper. The seeds are fixed, so a rerun with the same package versions should give the same tables. The figures show the same data, though their font can differ from one computer to another.

For a quick check that the code works, run `python section4_results.py --quick --out quick_test`. Its numbers are not the paper's.

## The scripts

| Script | What it does |
|---|---|
| `section4_results.py` | The simulation, the models, and the main experiment |
| `extra_baseline_check.py` | Compares the models with retransmissions alone and counts the failures each alarm caught |
| `extra_failure_sources.py` | Works out where the failures that follow a good batch come from |
| `extra_robustness.py` | Repeats the experiment at three tissue losses and on five datasets |
| `run_all.py` | Runs all four in order |

## Which file is which table or figure

| In the paper | File in `results/` |
|---|---|
| Section IV-A, agreement with the equations | `table4_1_check1_equations.csv` |
| Table IV | `table4_2_check2_fu.csv` |
| Section IV-A, comparison with the CRAWDAD data (simulation side) | `table4_3_check3_sim_side.csv` |
| Table V | `table4_4_class_balance.csv` |
| Section IV-A, range expected by chance | `extra_share_bad_by_set.csv` |
| Table VI | `table4_5_by_interference.csv` |
| Section IV-A, rank correlations between measurements | `table4_6_spearman.csv` |
| Tables VII and VIII | `table4_7_model_comparison.csv` |
| Section IV-B, failures caught by each alarm | `extra_alarm_counts.csv` |
| Table IX | `table4_8_difference_vs_rule.csv` |
| Section IV-B, comparison with retransmissions alone | `extra_vs_retransmissions.csv` |
| Section IV-B, where the failures came from | `extra_failures_by_link.csv`, `extra_failures_by_p.csv`, `extra_alarm_level.csv` |
| Table X | `table4_10_importance.csv` |
| Table XI | `robustness_runs.csv`, `robustness_summary.csv` |
| Fig. 1 | `fig4_1_link_behaviour.png` |
| Fig. 2 | `fig4_2_pr_curves.png` |
| Fig. 3 | `fig4_3_sensitivity.png`, with its numbers in `table4_9_sensitivity.csv` |
| Fig. 4 | `fig4_4_importance.png` |
| Table XIV, chosen settings | `run_summary.json` |

`section4_tables.md` holds the main tables formatted for pasting.

## License

MIT. See `LICENSE`.
