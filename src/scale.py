"""Policy-scale experiment: how do the prompt and the ontology behave as the
policy grows from 39 to 100 to 212 permitted concepts?

Both systems are built from the same concept files (make_scaled.py). The prompt's
handled list is generated from the file (baseline_prompt.py --services), the
ontology is generated from it (build_ontology.py). Same 196 questions, same
labels, scored on the test split. Concept accuracy is not reported for the
larger policies. The gold labels name the 39 v2 concepts; the larger lists
split some of those into several Dallas services, so a correct answer there may
be a service name that does not equal the gold concept.

Result files, three runs each, majority verdict:
    eval/results_scale_B_s<N>_run*.csv      prompt + blocklist, handled list from concepts_s<N>
    eval/results_scale_C_s<N>_run*.csv      ontology scope_s<N>, LLM matcher
For N = 39 the normal B and C-llm runs are used.

Usage:
    python src/scale.py
Writes docs/figures/scale.png
"""
import glob, re
import pandas as pd
import matplotlib.pyplot as plt

def majority(files, ids):
    v = pd.concat([pd.read_csv(f).set_index("id").pred for f in files], axis=1).loc[ids]
    return v.mode(axis=1)[0], int((v.nunique(axis=1) > 1).sum())

def main():
    q = pd.read_csv("eval/questions_v1.csv").set_index("id")
    t = q[q.split == "test"]
    sets = {39: ("eval/results_baseline_B_run*.csv", "eval/results_ontology_C_llm_run*.csv")}
    for f in sorted(glob.glob("eval/results_scale_B_s*_run1.csv")):
        n = int(re.search(r"_s(\d+)_run", f).group(1))
        # at 39 the ontology is scope_v2 itself, so the normal C-llm runs are reused;
        # a generated-list B at 39 (--services eval/concepts_v2.csv) replaces the prose B if present
        sets[n] = (f"eval/results_scale_B_s{n}_run*.csv",
                   f"eval/results_scale_C_s{n}_run*.csv" if n != 39 else "eval/results_ontology_C_llm_run*.csv")
    rows = []
    for n in sorted(sets):
        for name, pat in zip(("B prompt+blocklist", "C ontology, LLM match"), sets[n]):
            files = sorted(glob.glob(pat))
            if not files:
                continue
            pred, flipped = majority(files, t.index)
            oos = t.label == "refuse"; ins = t.label == "allow"
            rows.append({"concepts": n, "approach": name, "runs": len(files),
                         "out-of-scope allowed": int((pred[oos] == "allow").sum()),
                         "in-scope refused": int((pred[ins] == "refuse").sum()),
                         "accuracy": round((pred == t.label).mean(), 3), "flipped": flipped})
    r = pd.DataFrame(rows)
    print("test split, n = %d (%d in-scope, %d out-of-scope)\n" % (len(t), int((t.label=='allow').sum()), int((t.label=='refuse').sum())))
    print(r.to_string(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    for name, g in r.groupby("approach"):
        ax[0].plot(g.concepts, g["out-of-scope allowed"] / int((t.label=='refuse').sum()) * 100, marker="o", label=name)
        ax[1].plot(g.concepts, g["in-scope refused"] / int((t.label=='allow').sum()) * 100, marker="o", label=name)
    ax[0].set_title("out-of-scope allowed (%)"); ax[1].set_title("in-scope refused (%)")
    for a in ax:
        a.set_xlabel("permitted concepts in the policy"); a.set_xticks(sorted(r.concepts.unique())); a.grid(alpha=.3)
    ax[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig("docs/figures/scale.png", dpi=150)
    print("\nwrote docs/figures/scale.png")

if __name__ == "__main__":
    main()
