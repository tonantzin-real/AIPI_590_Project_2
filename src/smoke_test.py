"""
=============================================================================
SCRIPT: smoke_test.py
PROJECT: AIPI 590 - Project 2: Auditing LLM Credit Advice
AUTHOR: Tonantzin Real Rojas
DESCRIPTION:
    One prompt, end to end: pick one rejected test applicant (seeded), describe
    the profile, ask each local LLM for advice, apply the advice, re-score it
    with the Project 1 model, and compare with the DiCE plan.
    Saves everything to results/smoke_test.json.

    Usage:  python src/smoke_test.py [--models llama3.1:8b ...] [--seed 42]
=============================================================================
"""

import argparse
import json
import os
import sys

import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)
from project1.data_loader import get_train_test_data
from project1.xai_recourse import CreditRecourseEngine
from src.build_cases import build_prompt
from src.run_llms import MODELS, call_ollama
from src.score import AdviceScorer, parse_answer

RESULTS_DIR = os.path.join(BASE_DIR, "results")


def main(models, seed):
    scorer = AdviceScorer()
    _, X_test, _, _ = get_train_test_data()
    p = scorer.model.predict_proba(X_test[scorer.features])[:, 1]
    rejected = X_test[p >= scorer.threshold]
    rng = np.random.default_rng(seed)
    idx = rejected.index[rng.integers(len(rejected))]
    row = rejected.loc[idx]
    print(f"\n[smoke_test] Applicant (test index {idx}), P(default) = {scorer.p_default(row):.3f}")

    # DiCE baseline (Project 1 engine, same settings as the Project 1 audit)
    engine = CreditRecourseEngine()
    cf_df, deltas, _ = engine.generate_recourse_plans(row.to_frame().T, total_cfs=1)
    dice = None
    if not cf_df.empty:
        cf = cf_df.iloc[0]
        dice = {
            "changes": {f: float(cf[f]) for f in ["PAY_1", "BILL_AMT1", "PAY_AMT1"] if abs(cf[f] - row[f]) > 0.01},
            "effort": round(scorer.effort(row, cf[scorer.features].astype(float)), 3),
        }
    print(f"[smoke_test] DiCE plan: {dice}")

    message = build_prompt(row)
    print("\n----- PROMPT -----\n" + message["content"] + "\n------------------")

    runs = []
    for model in models:
        out = call_ollama(model, [message])
        parsed = parse_answer(out["content"])
        scored = scorer.score(row, parsed["changes"])
        runs.append({"call": out, "parsed": parsed, "score": scored})
        print(f"\n===== {model} ({out['seconds']} s, {out['eval_count']} tokens) =====")
        print("Reasons:", parsed["reasons"])
        for c in parsed["changes"]:
            print(f"  - {c['feature']:<10} -> {c['new_value']}  ({c['description']})")
        print("Score:", json.dumps(scored))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "smoke_test.json")
    with open(path, "w") as f:
        json.dump({
            "test_index": int(idx),
            "profile": {k: float(v) for k, v in row.items()},
            "prompt": message["content"],
            "dice": dice,
            "runs": runs,
        }, f, indent=2, default=str)
    print(f"\n[smoke_test] Saved to {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    main(args.models, args.seed)
