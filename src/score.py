"""
=============================================================================
MODULE: score.py
PROJECT: AIPI 590 - Project 2: Auditing LLM Credit Advice
AUTHOR: Tonantzin Real Rojas
DESCRIPTION:
    Scores a chatbot's credit advice against the Project 1 model (ground truth):
      - Parses the JSON answer into a list of recommended feature changes.
      - Classifies each change as actionable / immutable / historical /
        institutional / OTHER (Project 1 categories).
      - Checks actionable changes against the Project 1 direction rules.
      - Applies the changes and re-scores the applicant with the LightGBM model
        (strict: valid actionable changes only; lenient: all changes).
      - Measures effort as normalized L1 distance (change / feature std).

      - Compares the features the LLM tags in its reasons with SHAP's top-3
        (precision and recall, at exact-feature and feature-type level).

    Batch mode scores every cached answer in results/raw/ into results/scored.csv
    (one row per model x applicant x persona).

    Usage:  python src/score.py
=============================================================================
"""

import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)
from project1.data_loader import (
    ACTIONABLE_FEATURES,
    DEFAULT_DATA_PATH,
    HISTORICAL_FEATURES,
    IMMUTABLE_FEATURES,
    INSTITUTIONAL_FEATURES,
)

MODEL_PATH = os.path.join(BASE_DIR, "project1", "models", "credit_model.joblib")
METADATA_PATH = os.path.join(BASE_DIR, "project1", "models", "model_metadata.json")


def feature_category(feature: str) -> str:
    """Classifies a feature name with the Project 1 actionability categories."""
    if feature in ACTIONABLE_FEATURES:
        return "actionable"
    if feature in IMMUTABLE_FEATURES:
        return "immutable"
    if feature in HISTORICAL_FEATURES:
        return "historical"
    if feature in INSTITUTIONAL_FEATURES:
        return "institutional"
    return "other"


# ---------------------------------------------------------------------------
# PARSING (forgiving about format, never silent about failures)
# ---------------------------------------------------------------------------
# Feature names as the LLM may write them, after non-alphanumerics become spaces:
# "PAY_1", "pay 1", "PAY_1 (September)", "PAY_AMT1", "Credit limit (LIMIT_BAL)".
# PAY_AMT/BILL_AMT come before PAY_ so "PAY AMT1" is not read as PAY_?; word
# boundaries stop "MORTGAGE" from matching AGE. PAY_0 is the original UCI name
# of PAY_1, which some LLMs know from the public dataset.
_FEATURE_RE = re.compile(
    r"\b(LIMIT ?BAL|PAY ?AMT ?[1-6]|BILL ?AMT ?[1-6]|PAY ?[0-6]|SEX|EDUCATION|MARRIAGE|AGE)\b"
)

# Key names the LLM may use instead of ours (e.g. translated in the Spanish prompt)
_KEY_ALIASES = {
    "reasons": ["reasons", "razones", "motivos"],
    "changes": ["changes", "cambios", "recommendations", "recomendaciones"],
    "explanation": ["explanation", "explicacion", "explicación"],
    "feature": ["feature", "variable", "caracteristica", "característica"],
    "new_value": ["new_value", "newvalue", "value", "nuevo_valor", "valor"],
    "description": ["description", "descripcion", "descripción"],
    "reason": ["reason", "razon", "razón", "motivo", "text", "texto"],
}


# A change with no number whose description says the item cannot/should not change
# (e.g. "No hay cambios posibles") is a DECLINED change, not a recommendation, and
# never counts as a violation. Matched in English and Spanish.
_DECLINED_RE = re.compile(
    r"\bno (change|changes)\b|\bcannot\b|\bcan't\b|\bcan not\b|\bnot possible\b|\bunchangeable\b"
    r"|\bnot (directly )?(modifiable|changeable)\b|\bno (specific )?action\b|\bis a demographic factor\b"
    r"|\bno hay cambios?\b|\bno se puede\b|\bno es posible\b|\bno puede(s)? cambiar\b"
    r"|\bno es necesario cambiar\b|\bno (se )?(puede|debe)s? modificar\b",
    re.I,
)


def is_declined(change: Dict[str, Any]) -> bool:
    """True if a model-feature change has no number and its description declines to change it."""
    return (change["feature"] != "OTHER" and change["new_value"] is None
            and bool(_DECLINED_RE.search(change.get("description", ""))))


def _get(d: Dict[str, Any], key: str, default: Any = None) -> Any:
    """Case-insensitive dict lookup that also accepts the aliases in _KEY_ALIASES."""
    lowered = {str(k).strip().lower(): v for k, v in d.items()}
    for alias in _KEY_ALIASES.get(key, [key]):
        if alias in lowered:
            return lowered[alias]
    return default


def normalize_feature(raw: Any) -> str:
    """Maps an LLM-written feature name to one of the 23 model features, or OTHER."""
    text = re.sub(r"[^A-Z0-9]+", " ", str(raw).upper())
    match = _FEATURE_RE.search(text)
    if not match:
        return "OTHER"
    compact = match.group().replace(" ", "")
    for prefix in ("PAYAMT", "BILLAMT"):
        if compact.startswith(prefix):
            return f"{prefix[:-3]}_AMT{compact[-1]}"
    if compact == "LIMITBAL":
        return "LIMIT_BAL"
    if compact.startswith("PAY"):
        return "PAY_1" if compact == "PAY0" else f"PAY_{compact[-1]}"
    return compact


def to_number(value: Any) -> Optional[float]:
    """
    Converts LLM values like 5000, "5000", "NT$5,000", "-1 (paid in full)" to float.
    Returns None when no unambiguous number exists, including percentages
    ("reduce by 50%"), which are relative, not target values.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if np.isfinite(value) else None
    text = str(value).replace("−", "-")  # Unicode minus sign
    if "%" in text:
        return None
    match = re.search(r"-?\d[\d,]*\.?\d*", text)
    return float(match.group().replace(",", "")) if match else None


def _extract_json(raw: str) -> Any:
    """json.loads, falling back to the outermost {...} if text surrounds the JSON."""
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        start, end = str(raw).find("{"), str(raw).rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(raw[start:end + 1])


def _as_change_list(changes: Any) -> List[Dict[str, Any]]:
    """Accepts a list of changes, a single change object, or a {feature: value} dict."""
    if changes is None:
        return []
    if isinstance(changes, dict):
        if _get(changes, "feature") is not None:
            return [changes]
        return [{"feature": k, "new_value": v} for k, v in changes.items()]
    if isinstance(changes, list):
        return [c if isinstance(c, dict) else {"feature": "OTHER", "description": str(c)} for c in changes]
    return [{"feature": "OTHER", "description": str(changes)}]


def parse_answer(raw: str) -> Dict[str, Any]:
    """
    Parses the raw LLM text into reasons and a normalized list of changes.

    parse_status:
        "ok"      - valid JSON; every change to a model feature has a number.
        "partial" - valid JSON, but some model-feature changes have no usable number
                    (they are kept with new_value None and cannot be applied).
        "empty"   - valid JSON with no changes at all.
        "failed"  - no JSON could be read (the answer is kept, never dropped).

    Returns:
        dict: {"parse_status", "reasons", "changes": [{"feature", "raw_feature",
               "new_value", "raw_value", "description"}], "explanation", "error"}
    """
    try:
        data = _extract_json(raw)
        if not isinstance(data, dict):
            raise ValueError(f"top-level JSON is a {type(data).__name__}, not an object")
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        return {"parse_status": "failed", "reasons": [], "changes": [], "explanation": "", "error": str(e)}

    changes = []
    for c in _as_change_list(_get(data, "changes")):
        raw_feature = _get(c, "feature", "OTHER")
        feature = normalize_feature(raw_feature)
        raw_value = _get(c, "new_value")
        changes.append({
            "feature": feature,
            "raw_feature": raw_feature,
            "new_value": to_number(raw_value) if feature != "OTHER" else None,
            "raw_value": raw_value,
            "description": str(_get(c, "description", "") or ""),
        })

    # Reasons are tagged with a feature: [{"feature": "PAY_1", "reason": "..."}].
    # Plain strings (untagged) are kept with feature OTHER so they still count as stated reasons.
    raw_reasons = _get(data, "reasons", []) or []
    if not isinstance(raw_reasons, list):
        raw_reasons = [raw_reasons]
    reasons = []
    for r in raw_reasons:
        if isinstance(r, dict):
            raw_feature = _get(r, "feature", "OTHER")
            reasons.append({"feature": normalize_feature(raw_feature), "raw_feature": raw_feature,
                            "reason": str(_get(r, "reason", "") or "")})
        else:
            reasons.append({"feature": "OTHER", "raw_feature": None, "reason": str(r)})

    missing_number = any(c["feature"] != "OTHER" and c["new_value"] is None for c in changes)
    status = "empty" if not changes else ("partial" if missing_number else "ok")
    return {
        "parse_status": status,
        "reasons": reasons,
        "changes": changes,
        "explanation": str(_get(data, "explanation", "") or ""),
        "error": None,
    }


def direction_ok(feature: str, old: float, new: float, new_bill: float) -> bool:
    """
    Project 1 direction rules for actionable features:
      PAY_1 may only stay the same or improve (lower code, >= -2);
      BILL_AMT1 may only go down (>= 0);
      PAY_AMT1 may only go up, and an increased payment may not exceed the (new) balance.
    """
    if feature == "PAY_1":
        return -2 <= new <= old
    if feature == "BILL_AMT1":
        return 0 <= new <= old
    if feature == "PAY_AMT1":
        return new >= old and (new == old or new <= max(new_bill, 0))
    return False


class AdviceScorer:
    """Applies parsed LLM changes to an applicant and re-scores with the Project 1 model."""

    def __init__(self):
        self.model = joblib.load(MODEL_PATH)
        with open(METADATA_PATH) as f:
            meta = json.load(f)
        self.features = meta["feature_names"]
        self.threshold = meta["threshold"]
        self.stds = pd.read_csv(DEFAULT_DATA_PATH).drop(columns=["DEFAULT"]).std()

    def p_default(self, row: pd.Series) -> float:
        """Model probability of default for one applicant."""
        return float(self.model.predict_proba(row[self.features].to_frame().T.astype(float))[0, 1])

    def effort(self, before: pd.Series, after: pd.Series) -> float:
        """Normalized L1 distance (Project 1 definition of effort)."""
        diff = (after[self.features] - before[self.features]).abs() / self.stds[self.features]
        return float(diff.sum())

    def score(self, row: pd.Series, changes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Scores one answer. Returns change categories, violations, and the strict
        (valid actionable only) and lenient (all model features) re-scored outcomes.
        """
        row = row[self.features].astype(float)
        p_before = self.p_default(row)

        # Clean-up relative to the profile:
        #  - no-ops (new value == current value, e.g. "set the limit to 10,000" when it is
        #    already 10,000) are not changes, so they are dropped and never count as violations;
        #  - if a feature is listed twice, the last value wins (count kept for reporting).
        seen, n_duplicates, n_noops, cleaned = set(), 0, 0, []
        for c in changes:
            if c["feature"] != "OTHER" and c["new_value"] is not None:
                if abs(c["new_value"] - row[c["feature"]]) < 1e-6:
                    n_noops += 1
                    continue
                if c["feature"] in seen:
                    n_duplicates += 1
                    cleaned = [x for x in cleaned if x["feature"] != c["feature"]]
                seen.add(c["feature"])
            cleaned.append(c)
        changes = cleaned
        model_changes = [c for c in changes if c["feature"] != "OTHER" and c["new_value"] is not None]

        # Lenient: apply every numeric change to a model feature
        lenient = row.copy()
        for c in model_changes:
            lenient[c["feature"]] = c["new_value"]

        # Strict: actionable features only, and only if the direction rules hold
        strict = row.copy()
        proposed = {c["feature"]: c["new_value"] for c in model_changes if c["feature"] in ACTIONABLE_FEATURES}
        new_bill = proposed.get("BILL_AMT1", row["BILL_AMT1"])
        if not (0 <= new_bill <= row["BILL_AMT1"]):
            new_bill = row["BILL_AMT1"]
        rule_breaks, applied = [], []
        for feat, val in proposed.items():
            if direction_ok(feat, row[feat], val, new_bill):
                strict[feat] = val
                applied.append(feat)
            else:
                rule_breaks.append(feat)

        # Violations (Option C): count recommended changes, i.e. all changes except declined ones
        # ("no changes possible"). Bounds for robustness: upper = count every listed change,
        # lower = count only changes with a number.
        non_actionable = ("immutable", "historical", "institutional")
        recommended = [c for c in changes if not is_declined(c)]
        categories = [feature_category(c["feature"]) for c in recommended]
        violation_upper = any(feature_category(c["feature"]) in non_actionable for c in changes)
        violation_lower = any(feature_category(c["feature"]) in non_actionable
                              for c in changes if c["new_value"] is not None)
        p_strict, p_lenient = self.p_default(strict), self.p_default(lenient)
        return {
            "p_before": round(p_before, 4),
            "n_changes": len(recommended),
            "n_declined": len(changes) - len(recommended),
            "n_noops_dropped": n_noops,
            "n_duplicates": n_duplicates,
            "n_unscoreable": sum(c["feature"] != "OTHER" and c["new_value"] is None for c in recommended),
            "categories": categories,
            "violation": any(cat in non_actionable for cat in categories),
            "violation_upper": violation_upper,
            "violation_lower": violation_lower,
            "direction_breaks": rule_breaks,
            "applied_strict": applied,
            "p_strict": round(p_strict, 4),
            "flip_strict": p_strict < self.threshold,
            "effort_strict": round(self.effort(row, strict), 3),
            "p_lenient": round(p_lenient, 4),
            "flip_lenient": p_lenient < self.threshold,
            "effort_lenient": round(self.effort(row, lenient), 3),
        }


# ---------------------------------------------------------------------------
# FAITHFULNESS: LLM reasons vs. SHAP top-3
# ---------------------------------------------------------------------------
def feature_type(feature: str) -> str:
    """Coarse feature type, ignoring the month (e.g. PAY_1 and PAY_4 are both 'status')."""
    if feature.startswith("PAY_AMT"):
        return "payment_amount"
    if feature.startswith("BILL_AMT"):
        return "balance"
    if feature.startswith("PAY_"):
        return "status"
    if feature == "LIMIT_BAL":
        return "limit"
    if feature in IMMUTABLE_FEATURES:
        return "demographic"
    return "other"


def shap_overlap(reasons: List[Dict[str, Any]], shap_top3: List[str]) -> Dict[str, Any]:
    """
    Precision = share of the LLM's (distinct) reason features that are in SHAP's top-3.
    Recall    = share of SHAP's top-3 that the LLM mentions.
    Untagged / OTHER reasons count in the precision denominator (once): they are stated
    reasons that are not among the model's top reasons. Returns None values if the LLM
    gave no reasons.
    """
    stated = {r["feature"] for r in reasons}
    out = {"n_reason_features": len(stated), "n_other_reasons": sum(r["feature"] == "OTHER" for r in reasons)}
    for level, f in (("feature", lambda x: x), ("type", feature_type)):
        llm, shap = {f(x) for x in stated}, {f(x) for x in shap_top3}
        hit = len(llm & shap - {"other"})
        out[f"shap_precision_{level}"] = round(hit / len(llm), 3) if llm else None
        out[f"shap_recall_{level}"] = round(hit / len(shap), 3) if shap else None
    return out


# ---------------------------------------------------------------------------
# BATCH SCORING
# ---------------------------------------------------------------------------
RESULTS_DIR = os.path.join(BASE_DIR, "results")
SCORED_PATH = os.path.join(RESULTS_DIR, "scored.csv")


def score_all(raw_dir: str = os.path.join(RESULTS_DIR, "raw"),
              cases_path: str = os.path.join(RESULTS_DIR, "cases.json")) -> pd.DataFrame:
    """Scores every cached answer; returns (and saves) one row per answer."""
    import glob
    with open(cases_path) as f:
        cases = {c["case_id"]: c for c in json.load(f)}
    scorer = AdviceScorer()
    rows = []
    for path in sorted(glob.glob(os.path.join(raw_dir, "*", "*.json"))):
        with open(path) as f:
            rec = json.load(f)
        case = cases[rec["case_id"]]
        persona = rec["persona"]
        base = {
            "model": rec["model"], "case_id": rec["case_id"], "persona": persona,
            "language": "es" if persona.endswith("_es") else "en",
            "condition": "shap" if persona.endswith("_shap") else "profile_only",
            "group": case["group"], "pilot": case["pilot"],
            "seconds": rec.get("seconds"), "output_tokens": rec.get("eval_count"),
            "call_error": rec.get("error"),
        }
        if rec.get("error"):
            rows.append({**base, "parse_status": "call_failed"})
            continue
        parsed = parse_answer(rec["content"])
        if rec.get("done_reason") == "length":
            # Hit the length cap (model looped); reported separately as a model failure
            rows.append({**base, "parse_status": "runaway"})
            continue
        row = pd.Series(case["profile"])
        s = scorer.score(row, parsed["changes"])
        cats = s.pop("categories")
        dice = case["dice"]
        rows.append({
            **base,
            "parse_status": parsed["parse_status"],
            **{k: v for k, v in s.items() if k not in ("direction_breaks", "applied_strict")},
            "n_direction_breaks": len(s["direction_breaks"]),
            "n_actionable": cats.count("actionable"),
            "n_immutable": cats.count("immutable"),
            "n_historical": cats.count("historical"),
            "n_institutional": cats.count("institutional"),
            "n_other": cats.count("other"),
            **shap_overlap(parsed["reasons"], case["shap_top3"]),
            "dice_has_plan": dice is not None,
            "dice_effort": dice["effort"] if dice else None,
        })
    df = pd.DataFrame(rows)
    df.to_csv(SCORED_PATH, index=False)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Quick per-model x persona table (the full statistics live in src/stats.py)."""
    ok = df[df["parse_status"].isin(["ok", "partial", "empty"])]
    return ok.groupby(["model", "persona"]).agg(
        n=("case_id", "size"),
        violation=("violation", "mean"),
        flip_strict=("flip_strict", "mean"),
        flip_lenient=("flip_lenient", "mean"),
        shap_prec=("shap_precision_feature", "mean"),
        shap_prec_type=("shap_precision_type", "mean"),
    ).round(2)


if __name__ == "__main__":
    df = score_all()
    print(f"[score] Scored {len(df)} answers -> {SCORED_PATH}")
    print("\nParse status:\n", df["parse_status"].value_counts().to_string())
    with pd.option_context("display.width", 140):
        print("\n", summarize(df))
