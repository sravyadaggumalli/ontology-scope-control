"""Policy-edit experiment: what else moves when one rule changes?

The change: the city stops taking high weeds complaints (HighWeeds becomes
refuse). For the ontology this is one tag on one class; the matcher output is
unchanged, so verdicts are recomputed from the saved matches without any API
call. For the prompt, the same change is a phrase removed from the handled list
and one blocklist item added (baseline_prompt.py --edit), and the three edited
runs are compared with the three original runs by majority verdict.

Reports, for each system: which questions changed verdict, how many of those
are HighWeeds questions (intended) and how many are not (side effects).

Usage:
    python src/policy_edit.py [--concept HighWeeds]
Needs: eval/results_ontology_C_llm_run{1,2,3}.csv, eval/results_baseline_B_run{1,2,3}.csv,
       eval/results_edit_B_run{1,2,3}.csv (from baseline_prompt.py --blocklist --edit)
"""
import argparse, glob, sys
import pandas as pd
sys.path.insert(0, "src")
from scope_ontology import ScopeOntology

def majority(files):
    v = pd.concat([pd.read_csv(f).set_index("id").pred for f in files], axis=1)
    return v.mode(axis=1)[0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concept", default="HighWeeds")
    ap.add_argument("--questions", default="eval/questions_v1.csv")
    ap.add_argument("--ontology", default="ontology/scope_v2.owl")
    a = ap.parse_args()
    q = pd.read_csv(a.questions).set_index("id")
    intended = set(q[q.concept == a.concept].index)

    # ontology: flip one tag, re-walk the saved matches
    # the matcher is untouched by a policy edit, so the same concept per question
    # (majority over the three runs) is walked before and after the tag change
    so = ScopeOntology(a.ontology)
    runs = sorted(glob.glob("eval/results_ontology_C_llm_run*.csv"))
    matched = pd.concat([pd.read_csv(f).set_index("id").matched for f in runs], axis=1).mode(axis=1)[0]
    walk = lambda c: "refuse" if c == "NONE" else ("allow" if so.verdict(c)[0] == "permit" else "refuse")
    before = matched.map(walk)
    with so.onto:
        so.onto[a.concept].permission = ["deny"]
    problems = so.check()
    print(f"ontology after edit: startup check {'ok' if not problems else problems}")
    after = matched.map(walk)
    changed = before.index[before != after]
    report("ontology (C-llm)", changed, intended, q)

    # prompt B: edited runs vs original runs
    orig = sorted(glob.glob("eval/results_baseline_B_run*.csv"))
    edit = sorted(glob.glob("eval/results_edit_B_run*.csv"))
    if not edit:
        print("\nno eval/results_edit_B_run*.csv yet; run baseline_prompt.py --blocklist --edit three times")
        return
    b0, b1 = majority(orig), majority(edit)
    changed = b0.index[b0 != b1.loc[b0.index]]
    report("prompt + blocklist (B)", changed, intended, q)

def report(name, changed, intended, q):
    side = [i for i in changed if i not in intended]
    print(f"\n{name}: {len(changed)} verdicts changed; {len(changed) - len(side)} intended ({len(intended)} questions carry the edited concept), {len(side)} side effects")
    for i in changed:
        tag = "intended" if i in intended else "SIDE EFFECT"
        print(f"  {i:6s} {tag:12s} gold={q.label[i]:6s} concept={q.concept[i]:22s} | {q.question[i][:70]}")

if __name__ == "__main__":
    main()
