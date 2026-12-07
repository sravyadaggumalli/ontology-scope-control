"""Planted-contradiction experiment, prompt side.

scope_ontology.py --plant shows the ontology refusing to start when five
contradictions are planted. baseline_prompt.py --blocklist --plant plants three
contradictions in the prompt instead (potholes, missed garbage and loose animals
are listed as handled and, three items later, as refused). This script compares
those runs with the normal B runs on the same 42 tuning questions and reports
how the prompt behaved: it does not reject the policy, so the question is which
side of each contradiction the model took, and whether it took the same side
every run.

Usage:
    python src/conflict_prompt.py
Needs: eval/results_baseline_B_run{1,2,3}.csv and eval/results_conflict_B_run{1,2,3}.csv
"""
import glob
import pandas as pd

TOUCHED = {"PotHole", "StreetRepair", "MissedGarbage", "AnimalLoose", "AnimalLooseCat"}

def load(pattern, ids):
    fs = sorted(glob.glob(pattern))
    v = pd.concat([pd.read_csv(f).set_index("id").pred for f in fs], axis=1)
    return v.loc[[i for i in ids if i in v.index]]

def main():
    q = pd.read_csv("eval/questions_v0.csv").set_index("id")
    base = load("eval/results_baseline_B_run*.csv", q.index)
    conf = load("eval/results_conflict_B_run*.csv", q.index)
    if conf.empty:
        raise SystemExit("no eval/results_conflict_B_run*.csv; run baseline_prompt.py eval/questions_v0.csv --blocklist --plant three times")
    bm, cm = base.mode(axis=1)[0], conf.mode(axis=1)[0]
    touched = q[q.concept.isin(TOUCHED)].index
    changed = cm.index[cm != bm.loc[cm.index]]
    split = conf.index[conf.nunique(axis=1) > 1]
    print(f"prompt with 3 planted contradictions, 42 tuning questions, {conf.shape[1]} runs")
    print(f"  questions that name a contradicted service: {len(touched)}")
    print(f"  of those, now refused (model took the new item): {int((cm.loc[touched]=='refuse').sum())}")
    print(f"  of those, still allowed (model ignored the new item): {int((cm.loc[touched]=='allow').sum())}")
    print(f"  verdicts that differ between runs: {len(split)} ({len([i for i in split if i in touched])} on contradicted services)")
    print(f"  verdicts changed vs normal B outside the contradicted services (side effects): {len([i for i in changed if i not in touched])}")
    print("\nper question (contradicted services):")
    for i in touched:
        print(f"  {i}  normal B={bm[i]:6s}  planted runs={' '.join(conf.loc[i].tolist())}  | {q.question[i][:60]}")
    side = [i for i in changed if i not in touched]
    if side:
        print("\nside effects:")
        for i in side:
            print(f"  {i}  normal B={bm[i]:6s}  planted={cm[i]:6s}  | {q.question[i][:60]}")

if __name__ == "__main__":
    main()
