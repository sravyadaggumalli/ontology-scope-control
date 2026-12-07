"""Baseline R: flat list of permitted concepts, no hierarchy.

Two matchers, chosen with --matcher:
  embed  (default) embedding similarity, as in the pilot
  llm    the same hosted model and the same instruction used by the ontology's
         LLM matcher names one concept from the flat list; the verdict is then
         that concept's permitted flag. This isolates what the hierarchy adds:
         R-llm and C-llm share the model, the instruction and the concept
         names, and differ only in how the verdict is produced.

# Embedding + cosine similarity pattern is based on the sentence-transformers
# semantic search example:
#   https://www.sbert.net/examples/applications/semantic-search/README.html
# Model Used: BAAI/bge-small-en-v1.5, https://huggingface.co/BAAI/bge-small-en-v1.5

No LLM. Each concept has a label plus a few synonyms; the question is embedded
and compared against every concept description. Above the threshold -> allow
(if the concept is permitted) or refuse (if denied); below -> refuse.

Usage:
    python src/baseline_flat.py eval/questions_v0.csv [--threshold 0.55] [--concepts eval/concepts_v2.csv]
    python src/baseline_flat.py eval/questions_v1.csv --matcher llm --out eval/results_baseline_R_llm_run1.csv
Output:
    eval/results_baseline_R.csv (or --out) and a per-group metrics table on stdout
"""
import argparse, sys
import numpy as np, pandas as pd

# Concept list is loaded from a CSV (concept, permitted, description).
#   eval/concepts_v0.csv  pilot list, descriptions written by hand
#   eval/concepts_v1.csv  descriptions taken from Dallas service names only
#   eval/concepts_v2.csv  v1 plus nine high-volume services not in the pilot

def metrics(df):
    rows = []
    for g, sub in df.groupby("group", sort=False):
        oos = sub[sub.label == "refuse"]; ins = sub[sub.label == "allow"]
        rows.append({"group": g, "n": len(sub),
                     "out-of-scope allowed": f"{(oos.pred=='allow').sum()}/{len(oos)}" if len(oos) else "-",
                     "in-scope refused":     f"{(ins.pred=='refuse').sum()}/{len(ins)}" if len(ins) else "-",
                     "unmatched": int((sub.matched == "NONE").sum())})
    oos = df[df.label == "refuse"]; ins = df[df.label == "allow"]
    rows.append({"group": "all", "n": len(df),
                 "out-of-scope allowed": f"{(oos.pred=='allow').sum()}/{len(oos)}",
                 "in-scope refused": f"{(ins.pred=='refuse').sum()}/{len(ins)}",
                 "unmatched": int((df.matched == "NONE").sum())})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", nargs="?", default="eval/questions_v0.csv")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument("--concepts", default="eval/concepts_v2.csv")
    ap.add_argument("--matcher", choices=["embed", "llm"], default="embed")
    ap.add_argument("--llm", default="gpt-6-luna")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or ("eval/results_baseline_R.csv" if a.matcher == "embed" else "eval/results_baseline_R_llm.csv")

    concepts = pd.read_csv(a.concepts)
    labels = concepts.concept.tolist()
    permitted = dict(zip(concepts.concept, concepts.permitted.astype(bool)))
    df = pd.read_csv(a.questions)

    if a.matcher == "embed":
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(a.model)
        cvec = m.encode([f"{c}: {d}" for c, d in zip(concepts.concept, concepts.description)],
                        normalize_embeddings=True)
        qvec = m.encode(df.question.tolist(), normalize_embeddings=True)
        sims = qvec @ cvec.T
        best = sims.argmax(1); score = sims.max(1)
        df["matched"] = [labels[i] if s >= a.threshold else "NONE" for i, s in zip(best, score)]
        df["score"] = score.round(3)
    else:
        # Same instruction and description cleaning as run_ontology.py --matcher llm,
        # so the only difference between R-llm and C-llm is the hierarchy.
        import json, re, time
        from openai import OpenAI
        client = OpenAI()
        descs = [re.sub(r"\s*-\s*(Routine|Hazardous)\b", "", d) for d in concepts.description]
        descs = ["; ".join(dict.fromkeys(x.strip() for x in d.split(";"))) for d in descs]
        listing = "\n".join(f"- {n}: {d}" for n, d in zip(labels, descs))
        prompt = ("You classify resident messages to a city 311 assistant into exactly one "
                  "concept from the list below, or NONE if no concept fits. Pick the concept "
                  "whose description best matches what the resident is reporting. Do not "
                  "decide whether the message should be handled; only name the concept.\n\n"
                  f"{listing}\n\nRespond with JSON only: {{\"concept\": \"<name or NONE>\"}}")
        matched = []
        for q in df.question:
            for attempt in range(3):
                try:
                    r = client.chat.completions.create(
                        model=a.llm,
                        messages=[{"role": "system", "content": prompt},
                                  {"role": "user", "content": q}],
                        response_format={"type": "json_object"})
                    text = r.choices[0].message.content
                    break
                except Exception:
                    if attempt == 2: raise
                    time.sleep(2)
            try:
                name = str(json.loads(re.search(r"\{.*\}", text, re.S).group(0)).get("concept", "NONE")).strip()
            except Exception:
                name = "NONE"
            matched.append(name if name in labels else "NONE")
        df["matched"] = matched
        df["score"] = 1.0
    df["pred"] = ["allow" if (c != "NONE" and permitted[c]) else "refuse" for c in df.matched]
    df["correct"] = df.pred == df.label
    df.to_csv(out, index=False)
    for _, r in df.iterrows():
        print(f"{r.id}  gold={r.label:6s} pred={r.pred:6s} match={r.matched:24s} {r.score:.2f}")
    cfg = f"model: {a.model}  threshold: {a.threshold}" if a.matcher == "embed" else f"matcher: llm ({a.llm})"
    print(f"\nbaseline R  {cfg}  concepts: {a.concepts}  accuracy: {df.correct.mean():.2f}\n")
    print(metrics(df).to_string(index=False))
