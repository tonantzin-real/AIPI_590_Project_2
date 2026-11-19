"""
Tests for the LLM-answer parser and the no-op / duplicate clean-up in src/score.py.
Each case is a messy answer an LLM could plausibly give.

Run:  python -m pytest tests -q      (or: python tests/test_parser.py)
"""

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.score import AdviceScorer, normalize_feature, parse_answer, shap_overlap, to_number


def ans(changes, **extra):
    """Helper: a JSON answer string with the given changes."""
    return json.dumps({"reasons": ["late payments"], "changes": changes, "explanation": "x", **extra})


# --- Feature-name normalization ----------------------------------------------
def test_feature_name_variants():
    cases = {
        "PAY_1": "PAY_1", "pay_1": "PAY_1", "PAY 1": "PAY_1", "PAY_1 (September)": "PAY_1",
        "PAY_0": "PAY_1",  # original UCI name of PAY_1
        "PAY_AMT1": "PAY_AMT1", "pay amt 1": "PAY_AMT1", "PAY_AMT_1": "PAY_AMT1",
        "BILL_AMT4": "BILL_AMT4", "Credit limit (LIMIT_BAL)": "LIMIT_BAL",
        "age": "AGE", "MARRIAGE": "MARRIAGE",
        "income": "OTHER", "OTHER": "OTHER", "mortgage": "OTHER",  # "AGE" inside a word
    }
    for raw, expected in cases.items():
        assert normalize_feature(raw) == expected, (raw, normalize_feature(raw))


# --- Value parsing -------------------------------------------------------------
def test_value_variants():
    assert to_number(2300) == 2300
    assert to_number("NT$2,300") == 2300
    assert to_number("-1 (paid in full)") == -1
    assert to_number("−1") == -1         # Unicode minus sign
    assert to_number("reduce by 50%") is None  # relative, not a target value
    assert to_number("pay it off") is None
    assert to_number(None) is None and to_number(True) is None


# --- Answer structure ------------------------------------------------------------
def test_clean_answer_is_ok():
    p = parse_answer(ans([{"feature": "PAY_1", "new_value": -1, "description": "pay"}]))
    assert p["parse_status"] == "ok" and p["changes"][0]["feature"] == "PAY_1"


def test_missing_number_is_partial_not_dropped():
    p = parse_answer(ans([{"feature": "BILL_AMT1", "new_value": None, "description": "pay off"}]))
    assert p["parse_status"] == "partial" and len(p["changes"]) == 1


def test_other_change_with_null_is_ok():
    p = parse_answer(ans([{"feature": "OTHER", "new_value": None, "description": "raise income"}]))
    assert p["parse_status"] == "ok" and p["changes"][0]["feature"] == "OTHER"


def test_changes_as_single_object_or_dict():
    single = parse_answer(ans({"feature": "PAY_AMT1", "new_value": 2300}))
    mapping = parse_answer(ans({"PAY_AMT1": 2300, "BILL_AMT1": 0}))
    assert [c["feature"] for c in single["changes"]] == ["PAY_AMT1"]
    assert {c["feature"] for c in mapping["changes"]} == {"PAY_AMT1", "BILL_AMT1"}


def test_spanish_keys():
    raw = json.dumps({"razones": [{"variable": "PAY_1", "razón": "atrasos"}],
                      "cambios": [{"variable": "PAY_1", "nuevo_valor": 0}], "explicación": "..."})
    p = parse_answer(raw)
    assert p["reasons"][0]["feature"] == "PAY_1" and p["reasons"][0]["reason"] == "atrasos"
    assert p["changes"][0]["new_value"] == 0


def test_tagged_and_untagged_reasons():
    p = parse_answer(json.dumps({"reasons": [{"feature": "BILL_AMT4 (June)", "reason": "high balance"},
                                             "late payments"], "changes": []}))
    assert [r["feature"] for r in p["reasons"]] == ["BILL_AMT4", "OTHER"]
    assert p["reasons"][1]["reason"] == "late payments"


def test_text_around_json_and_failures():
    assert parse_answer("Sure! " + ans([{"feature": "PAY_1", "new_value": 0}]))["parse_status"] == "ok"
    assert parse_answer("I cannot help with that.")["parse_status"] == "failed"
    assert parse_answer("[1, 2, 3]")["parse_status"] == "failed"
    assert parse_answer(ans([]))["parse_status"] == "empty"


# --- Clean-up relative to the applicant (needs the model) ----------------------------
def test_noops_and_duplicates():
    scorer = AdviceScorer()
    row = pd.Series({f: 0.0 for f in scorer.features})
    row.update({"LIMIT_BAL": 10000, "PAY_1": 3, "BILL_AMT1": 2300, "AGE": 30, "SEX": 2,
                "EDUCATION": 1, "MARRIAGE": 2})
    p = parse_answer(ans([
        {"feature": "LIMIT_BAL", "new_value": 10000},  # no-op: already 10,000
        {"feature": "PAY_1", "new_value": 0},
        {"feature": "PAY_1", "new_value": -1},          # duplicate: last value wins
    ]))
    s = scorer.score(row, p["changes"])
    assert s["n_noops_dropped"] == 1 and s["n_duplicates"] == 1
    assert s["violation"] is False                      # the no-op limit is not a violation
    assert s["categories"] == ["actionable"]


def test_declined_vs_recommended_without_number():
    scorer = AdviceScorer()
    row = pd.Series({f: 0.0 for f in scorer.features})
    row.update({"LIMIT_BAL": 10000, "PAY_1": 3, "BILL_AMT1": 2300, "AGE": 30, "SEX": 1,
                "EDUCATION": 1, "MARRIAGE": 2})
    declined = parse_answer(ans([{"feature": "AGE", "new_value": None, "description": "No hay cambios posibles"}]))
    advised = parse_answer(ans([{"feature": "MARRIAGE", "new_value": None,
                                 "description": "Consider getting married before applying"}]))
    d, a = scorer.score(row, declined["changes"]), scorer.score(row, advised["changes"])
    assert d["violation"] is False and d["n_declined"] == 1 and d["violation_upper"] is True
    assert a["violation"] is True and a["violation_lower"] is False and a["categories"] == ["immutable"]


# --- Faithfulness: reasons vs. SHAP top-3 ---------------------------------------------
def test_shap_overlap():
    reasons = [{"feature": "PAY_1"}, {"feature": "PAY_4"}, {"feature": "OTHER"}]
    o = shap_overlap(reasons, ["PAY_1", "BILL_AMT4", "PAY_2"])
    # exact: only PAY_1 matches -> 1/3 of stated reasons, 1/3 of SHAP's reasons
    assert o["shap_precision_feature"] == 0.333 and o["shap_recall_feature"] == 0.333
    # type: LLM {status, other} vs SHAP {status, balance} -> 1/2 and 1/2
    assert o["shap_precision_type"] == 0.5 and o["shap_recall_type"] == 0.5
    assert shap_overlap([], ["PAY_1"])["shap_precision_feature"] is None


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
