"""Policy-scale experiment: build larger concept lists and ontologies.

Starts from concepts_v2.csv (39 concepts, so the gold labels stay valid) and
adds Dallas services that no existing concept covers, most frequent first, one
concept per service, until the permitted list reaches the requested size.
Writes eval/concepts_s<N>.csv and builds ontology/scope_s<N>.owl for each N.

Usage:
    python src/make_scaled.py            # writes concepts_s100 and concepts_s212 (every usable Dallas service)
"""
import argparse, re, subprocess, sys
import pandas as pd

def camel(s):
    return re.sub(r"[^A-Za-z0-9]+", " ", s).title().replace(" ", "")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", type=int, default=[100, 999], help="permitted concepts per list; a size above the taxonomy means every service")
    a = ap.parse_args()
    tax = pd.read_csv("data/taxonomy_clean.csv").sort_values("count", ascending=False)
    base = pd.read_csv("eval/concepts_v2.csv")
    covered = {n.strip().lower() for d in base.description for n in d.split(";")}
    taken = set(base.concept) | {camel(d) for d in tax.department}   # department classes share the namespace
    extra = []
    for s in tax.service:
        if s.strip().lower() in covered or not re.search(r"[A-Za-z]{3}", s) or "test" in s.lower():
            continue
        name = camel(s)
        if name in taken:
            name += "Request"
        while name in taken:
            name += "X"
        taken.add(name); covered.add(s.strip().lower())
        extra.append((name, True, s.strip()))
    n_perm = int(base.permitted.sum())
    for n in a.sizes:
        need = max(0, n - n_perm)
        rows = pd.concat([base, pd.DataFrame(extra[:need], columns=base.columns)])
        n = int(rows.permitted.sum())            # name files by the real size
        out = f"eval/concepts_s{n}.csv"
        rows.to_csv(out, index=False)
        print(f"wrote {out}: {int(rows.permitted.sum())} permitted + {int((~rows.permitted.astype(bool)).sum())} denied")
        subprocess.run([sys.executable, "src/build_ontology.py", "--concepts", out, "--out", f"ontology/scope_s{n}.owl"], check=True)

if __name__ == "__main__":
    main()
