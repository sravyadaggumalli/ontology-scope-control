"""Second-labeler agreement on a sample of the test split.

make   writes eval/labels_second_blind.csv: 40 test questions (the seven the
       ontology got wrong plus 33 drawn at random, stratified by group) with
       empty label and concept columns for a second person to fill in without
       seeing the gold labels.
score  reads the filled file and reports raw agreement and Cohen's kappa on the
       allow/refuse label, plus agreement on the concept where one was given,
       and lists every disagreement.

Usage:
    python src/agreement.py make  [--seed 20261205]
    python src/agreement.py score [eval/labels_second.csv]

Cohen's kappa follows the usual definition, https://en.wikipedia.org/wiki/Cohen%27s_kappa
"""
import argparse
import numpy as np, pandas as pd

HARD = ["G2-41", "G4-16", "G4-21", "G4-40", "I-08", "I-15", "I-16"]

def kappa(a, b):
    a, b = pd.Series(a), pd.Series(b)
    po = (a == b).mean()
    pe = sum((a == k).mean() * (b == k).mean() for k in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("path", nargs="?", default="eval/labels_second.csv")
    ap.add_argument("--questions", default="eval/questions_v1.csv")
    ap.add_argument("--seed", type=int, default=20261205)
    a = ap.parse_args()
    q = pd.read_csv(a.questions)
    t = q[q.split == "test"]

    if a.cmd == "make":
        rng = np.random.default_rng(a.seed)
        rest = t[~t.id.isin(HARD)]
        per = {"direct": 8, "inherit": 9, "paraphrase": 8, "outscope": 8}
        pick = list(HARD)
        for g, n in per.items():
            ids = rest[rest.group == g].id.to_numpy().copy(); rng.shuffle(ids); pick += list(ids[:n])
        s = t[t.id.isin(pick)].sample(frac=1, random_state=a.seed)[["id", "question"]]
        s["label"] = ""; s["concept"] = ""
        s.to_csv("eval/labels_second_blind.csv", index=False)
        print(f"wrote eval/labels_second_blind.csv with {len(s)} questions; fill label (allow/refuse) and, if you can, concept")
        return

    s = pd.read_csv(a.path).set_index("id")
    g = t.set_index("id").loc[s.index]
    s = s[s.label.isin(["allow", "refuse"])]; g = g.loc[s.index]
    print(f"{len(s)} questions labeled by the second person")
    print(f"label agreement: {(s.label == g.label).mean():.2f}   Cohen's kappa: {kappa(s.label, g.label):.2f}")
    if s.concept.notna().any():
        m = s.concept.notna() & (s.concept.astype(str).str.strip() != "")
        print(f"concept agreement where given: {(s.concept[m] == g.concept[m]).sum()}/{int(m.sum())}")
    dis = s[s.label != g.label]
    print(f"\n{len(dis)} label disagreements:")
    for i, r in dis.iterrows():
        print(f"  {i}  gold={g.label[i]:6s} second={r.label:6s} | {g.question[i][:80]}")

if __name__ == "__main__":
    main()
