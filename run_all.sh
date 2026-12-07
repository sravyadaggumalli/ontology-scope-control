#!/usr/bin/env bash
# Run all the experiements at once.
# Prerequisite: pip install -r requirements.txt, Java on PATH (HermiT), OPENAI_API_KEY for A, B and the LLM matchers.
set -e
python src/clean_taxonomy.py
python src/build_ontology.py
python src/scope_ontology.py
python src/scope_ontology.py --plant
# baselines and ontology runs on the full question set (scored on the test split by compare.py)
for i in 1 2 3; do python src/baseline_prompt.py eval/questions_v1.csv --out eval/results_baseline_A_run$i.csv; done
for i in 1 2 3; do python src/baseline_prompt.py eval/questions_v1.csv --blocklist --out eval/results_baseline_B_run$i.csv; done
python src/baseline_flat.py eval/questions_v1.csv --out eval/results_baseline_R.csv
for i in 1 2 3; do python src/baseline_flat.py eval/questions_v1.csv --matcher llm --out eval/results_baseline_R_llm_run$i.csv; done
python src/run_ontology.py --arm C eval/questions_v1.csv
for i in 1 2 3; do python src/run_ontology.py --arm C eval/questions_v1.csv --matcher llm --out eval/results_ontology_C_llm_run$i.csv; done
python src/run_ontology.py --arm D eval/questions_v1.csv
python src/compare.py --split test --ref C-llm --latex eval/results_*.csv
# experiments
for i in 1 2 3; do python src/baseline_prompt.py eval/questions_v0.csv --blocklist --plant --out eval/results_conflict_B_run$i.csv; done
python src/conflict_prompt.py
for i in 1 2 3; do python src/baseline_prompt.py eval/questions_v1.csv --blocklist --edit --out eval/results_edit_B_run$i.csv; done
python src/policy_edit.py
python src/agreement.py score eval/labels_second.csv
python src/plot_results.py
# policy-scale experiment
python src/make_scaled.py
for n in 39 100 212; do f=eval/concepts_v2.csv; [ $n != 39 ] && f=eval/concepts_s$n.csv
  for i in 1 2 3; do python src/baseline_prompt.py eval/questions_v1.csv --blocklist --services $f --out eval/results_scale_B_s${n}_run$i.csv; done; done
for n in 100 212; do for i in 1 2 3; do python src/run_ontology.py --arm C eval/questions_v1.csv --matcher llm --ontology ontology/scope_s$n.owl --out eval/results_scale_C_s${n}_run$i.csv; done; done
python src/scale.py
