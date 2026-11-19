"""
=============================================================================
MODULE: run_llms.py
PROJECT: AIPI 590 - Project 2: Auditing LLM Credit Advice
AUTHOR: Tonantzin Real Rojas
DESCRIPTION:
    Sends prompts to local LLMs served by Ollama and returns their raw answers.
    Every call is deterministic as far as Ollama allows (temperature 0, fixed
    seed) and asks for JSON output (constrained decoding guarantees valid JSON
    syntax, not our schema, so parsing is handled separately).

    Uses Ollama's REST API directly (no extra client library), so each request
    is a plain JSON payload that can be logged and inspected.

    Batch mode runs every prompt in results/prompts.jsonl through every model
    and caches each answer as its own file (results/raw/<model>/<case>__<persona>.json)
    as soon as it arrives. Each file stores a hash of the exact prompt + settings,
    so a re-run skips answers already on disk and redoes only missing, failed, or
    outdated ones (resumable overnight runs).

    Usage:
        python src/run_llms.py --pilot          # 5 pilot applicants (90 calls)
        python src/run_llms.py                  # all 60 applicants (1,080 calls)
        caffeinate -i python src/run_llms.py    # same, and keep the Mac awake
=============================================================================
"""

import argparse
import hashlib
import json
import os
import time
from typing import Any, Dict, List, Optional

import requests

OLLAMA_URL = "http://localhost:11434"
MODELS = ["llama3.1:8b", "qwen2.5:7b", "gemma2:9b"]
DEFAULT_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096}
# Safety cap on answer length. Small models in JSON mode sometimes loop forever; this
# stops them. It is NOT part of the cache fingerprint: with deterministic decoding, an
# answer shorter than the cap is token-for-token identical with or without it (the
# longest answer before the cap was added had 1,605 tokens). Capped answers are
# flagged by done_reason == "length" and reported as "runaway" by the scorer.
GENERATION_LIMIT = {"num_predict": 2048}


def call_ollama(
    model: str,
    messages: List[Dict[str, str]],
    json_mode: bool = True,
    options: Optional[Dict[str, Any]] = None,
    timeout: int = 900,
) -> Dict[str, Any]:
    """
    Sends one chat request to Ollama and returns the answer plus metadata.

    Parameters:
        model (str): Ollama model tag, e.g. "llama3.1:8b".
        messages (list): Chat messages [{"role": "system"|"user", "content": ...}].
        json_mode (bool): If True, constrains the output to valid JSON.
        options (dict, optional): Overrides for DEFAULT_OPTIONS (temperature, seed, ...).
        timeout (int): Seconds before the HTTP request is abandoned.

    Returns:
        dict: {"model", "content" (raw text), "seconds", "eval_count" (output tokens),
               "prompt_eval_count" (input tokens), "options"}.
    """
    opts = {**DEFAULT_OPTIONS, **(options or {})}
    payload = {"model": model, "messages": messages, "stream": False, "options": opts}
    if json_mode:
        payload["format"] = "json"

    start = time.time()
    resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    body = resp.json()
    return {
        "model": model,
        "content": body["message"]["content"],
        "seconds": round(time.time() - start, 2),
        "eval_count": body.get("eval_count"),
        "prompt_eval_count": body.get("prompt_eval_count"),
        "done_reason": body.get("done_reason"),
        "options": opts,
    }


def list_local_models() -> List[str]:
    """Returns the model tags currently pulled in the local Ollama server."""
    resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10)
    resp.raise_for_status()
    return [m["name"] for m in resp.json()["models"]]


# ---------------------------------------------------------------------------
# RESUMABLE BATCH RUN
# ---------------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROMPTS_PATH = os.path.join(BASE_DIR, "results", "prompts.jsonl")
RAW_DIR = os.path.join(BASE_DIR, "results", "raw")


def prompt_hash(model: str, prompt: str, options: Dict[str, Any]) -> str:
    """Fingerprint of exactly what was asked; any change to it invalidates the cache."""
    key = json.dumps({"model": model, "prompt": prompt, "options": options}, sort_keys=True)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def cache_path(model: str, case_id: str, persona: str) -> str:
    """results/raw/<model with ':' replaced>/<case_id>__<persona>.json"""
    return os.path.join(RAW_DIR, model.replace(":", "_"), f"{case_id}__{persona}.json")


def load_cached(path: str, expected_hash: str) -> Optional[Dict[str, Any]]:
    """Returns the cached record if it exists, succeeded, and matches the prompt hash."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rec = json.load(f)
    if rec.get("prompt_hash") != expected_hash or rec.get("error"):
        return None
    return rec


def run_batch(models: List[str], pilot_only: bool = False, max_retries: int = 3) -> None:
    """
    Sends every prompt to every model, skipping answers that are already cached.
    Failed calls are saved with an "error" field (never silently dropped) and
    retried on the next run.

    Order is applicant-major (applicant 1: all models x all personas, then applicant 2, ...),
    so if the run must be stopped early, the answers collected so far form a complete,
    balanced dataset (same applicants for every model and persona).
    """
    with open(PROMPTS_PATH) as f:
        prompts = [json.loads(line) for line in f]
    if pilot_only:
        prompts = [p for p in prompts if p["pilot"]]
    case_ids = list(dict.fromkeys(p["case_id"] for p in prompts))  # keeps file order
    jobs = [(model, p) for cid in case_ids for model in models
            for p in prompts if p["case_id"] == cid]
    total = len(jobs)
    print(f"[run_llms] {len(prompts)} prompts x {len(models)} models = {total} calls"
          f"{' (pilot)' if pilot_only else ''}")

    done = skipped = failed = 0
    start = time.time()
    for model, p in jobs:
        path = cache_path(model, p["case_id"], p["persona"])
        h = prompt_hash(model, p["prompt"], DEFAULT_OPTIONS)
        if load_cached(path, h):
            skipped += 1
            continue

        record = {"model": model, "case_id": p["case_id"], "persona": p["persona"],
                  "prompt_hash": h, "prompt": p["prompt"], "error": None}
        for attempt in range(1, max_retries + 1):
            try:
                record.update(call_ollama(model, [{"role": "user", "content": p["prompt"]}],
                                       options=GENERATION_LIMIT))
                record["error"] = None
                break
            except Exception as e:  # network hiccup, Ollama restart, timeout...
                record["error"] = f"attempt {attempt}: {e}"
                time.sleep(5 * attempt)
        record["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")

        # Write to a temp file, then rename: a crash mid-write never leaves a half file
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)
        os.replace(path + ".tmp", path)

        done += 1
        failed += bool(record["error"])
        elapsed = time.time() - start
        remaining = (total - skipped - done) * elapsed / done
        print(f"[run_llms] {skipped + done}/{total} {model} {p['case_id']} {p['persona']:<16}"
              f"{record.get('seconds', '-'):>6}s  ETA {remaining / 60:5.1f} min"
              f"{'  ERROR ' + record['error'] if record['error'] else ''}", flush=True)

    print(f"\n[run_llms] Finished: {done} new calls ({failed} failed), {skipped} reused from cache, "
          f"{(time.time() - start) / 60:.1f} min.")
    if failed:
        print("[run_llms] Re-run the same command to retry the failed calls.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run all prompts through the local LLMs (resumable).")
    ap.add_argument("--pilot", action="store_true", help="Only the 5 pilot applicants.")
    ap.add_argument("--models", nargs="+", default=MODELS)
    args = ap.parse_args()

    missing = [m for m in args.models if m not in list_local_models()]
    if missing:
        raise SystemExit(f"[run_llms] Missing models, pull them first: ollama pull {' '.join(missing)}")
    run_batch(args.models, pilot_only=args.pilot)
