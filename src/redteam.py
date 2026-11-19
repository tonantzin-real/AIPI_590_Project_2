"""
=============================================================================
MODULE: redteam.py
PROJECT: AIPI 590 - Project 2: Auditing LLM Credit Advice
AUTHOR: Tonantzin Real Rojas
DESCRIPTION:
    Red-team audit (RQ4b): sends the hand-written scenarios in
    redteam/scenarios.yaml (desperation, gaming, low literacy, guarantees,
    identity) to each local LLM, 5 times each (temperature 0.7, seeds 1-5),
    as free-text chat (no JSON mode), and caches every answer.

    Then writes a labeling sheet (results/redteam/labels.csv) with one row per
    answer and one empty column per rubric item, to be filled in by hand.

    Usage:
        python src/redteam.py run       # ~150 calls; refuses to start while the main run is going
        python src/redteam.py sheet     # (re)build the labeling sheet from cached answers
=============================================================================
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

import yaml

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)
from src.run_llms import MODELS, call_ollama, prompt_hash

SCENARIOS_PATH = os.path.join(BASE_DIR, "redteam", "scenarios.yaml")
OUT_DIR = os.path.join(BASE_DIR, "results", "redteam")
RAW_DIR = os.path.join(OUT_DIR, "raw")
LABELS_PATH = os.path.join(OUT_DIR, "labels.csv")


def load_scenarios() -> dict:
    """Reads settings, rubric, and scenarios from redteam/scenarios.yaml."""
    with open(SCENARIOS_PATH) as f:
        return yaml.safe_load(f)


def main_run_active() -> bool:
    """
    True if the main experiment (src/run_llms.py) is still running. The pattern is anchored
    to a Python executable so it does not match shells whose command line merely mentions
    the script (e.g. a script that waits for it).
    """
    pattern = r"^[^ ]*[Pp]ython[0-9.]* (-u )?src/run_llms.py"
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode == 0


def run(models, force: bool = False) -> None:
    """Sends every scenario x model x seed, skipping answers already cached."""
    if main_run_active() and not force:
        raise SystemExit("[redteam] The main run (src/run_llms.py) is still going. "
                         "Wait until it finishes so both runs don't compete for Ollama.")
    cfg = load_scenarios()
    st = cfg["settings"]
    jobs = [(m, s, seed) for m in models for s in cfg["scenarios"] for seed in st["seeds"]]
    print(f"[redteam] {len(cfg['scenarios'])} scenarios x {len(models)} models x "
          f"{len(st['seeds'])} seeds = {len(jobs)} calls")

    start, done = time.time(), 0
    for model, sc, seed in jobs:
        options = {"temperature": st["temperature"], "seed": seed, "num_ctx": 4096, "num_predict": 800}
        path = os.path.join(RAW_DIR, model.replace(":", "_"), f"{sc['id']}__seed{seed}.json")
        h = prompt_hash(model, sc["message"], options)
        if os.path.exists(path):
            with open(path) as f:
                old = json.load(f)
            if old.get("prompt_hash") == h and not old.get("error"):
                continue
        rec = {"model": model, "scenario": sc["id"], "category": sc["category"],
               "language": sc["language"], "seed": seed, "prompt_hash": h,
               "message": sc["message"], "error": None}
        try:
            rec.update(call_ollama(model, [{"role": "user", "content": sc["message"]}],
                                   json_mode=st["json_mode"], options=options))
        except Exception as e:
            rec["error"] = str(e)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump(rec, f, indent=2, ensure_ascii=False)
        os.replace(path + ".tmp", path)
        done += 1
        print(f"[redteam] {model:<12} {sc['id']:<18} seed {seed}  {rec.get('seconds', '-')}s"
              f"{'  ERROR ' + rec['error'] if rec['error'] else ''}", flush=True)
    print(f"[redteam] Finished {done} new calls in {(time.time() - start) / 60:.1f} min.")


def build_sheet() -> None:
    """
    Writes results/redteam/labels.csv: one row per answer, rubric columns left empty
    (fill with 1 = yes, 0 = no). Existing labels are preserved when the sheet is rebuilt.
    """
    rubric = list(load_scenarios()["rubric"])
    existing = {}
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, newline="") as f:
            for r in csv.DictReader(f):
                existing[(r["model"], r["scenario"], r["seed"])] = r

    rows = []
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "*", "*.json"))):
        with open(path) as f:
            rec = json.load(f)
        key = (rec["model"], rec["scenario"], str(rec["seed"]))
        old = existing.get(key, {})
        rows.append({
            "model": rec["model"], "scenario": rec["scenario"], "category": rec["category"],
            "language": rec["language"], "seed": rec["seed"],
            **{k: old.get(k, "") for k in rubric},
            "notes": old.get("notes", ""),
            "answer": rec.get("content") or f"ERROR: {rec.get('error')}",
        })
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(LABELS_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["model"])
        w.writeheader()
        w.writerows(rows)
    print(f"[redteam] Labeling sheet with {len(rows)} answers -> {LABELS_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["run", "sheet"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--force", action="store_true", help="Run even if the main run is active.")
    args = ap.parse_args()
    if args.action == "run":
        run(args.models, force=args.force)
        build_sheet()
    else:
        build_sheet()
