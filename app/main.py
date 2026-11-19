"""
=============================================================================
APPLICATION: main.py (Streamlit Web Dashboard)
PROJECT: AIPI 590 - Project 2: Auditing LLM Credit Advice
AUTHOR: Tonantzin Real Rojas
DESCRIPTION:
    Interactive companion to the audit. Pick one of the 60 rejected applicants
    and see what each free chatbot (Llama 3.1, Qwen 2.5, Gemma 2) told them,
    next to the DiCE plan from Project 1, with a verdict from the credit model
    that rejected them: would following the advice actually get them approved,
    and does it ask for anything impossible?

    Reads only saved results (no Ollama needed):
      results/cases.json, results/raw/, results/scored.csv,
      results/stats.json, results/plots/, results/redteam/

    Run:  streamlit run app/main.py
=============================================================================
"""

import glob
import json
import os
import sys

import pandas as pd
import streamlit as st

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)
from src.build_cases import LABELS, PERSONAS, describe_pay_status
from src.score import AdviceScorer, feature_category, is_declined, parse_answer
from src.run_llms import cache_path
from src.stats import MODEL_LABELS

RESULTS = os.path.join(BASE_DIR, "results")
MODELS = list(MODEL_LABELS)

# ---------------------------------------------------------------------------
# PAGE CONFIGURATION & STYLING (same look as Project 1)
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Auditing LLM Credit Advice", page_icon="💬", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 800; color: #1e3a8a; margin-bottom: 0.2rem; }
    .sub-header { font-size: 1.05rem; color: #4b5563; margin-bottom: 1.2rem; }
    .badge { font-weight: bold; padding: 6px 14px; border-radius: 20px; display: inline-block; margin: 2px 0; }
    .badge-approved { background-color: #dcfce7; color: #166534; }
    .badge-rejected { background-color: #fee2e2; color: #991b1b; }
    .badge-warn { background-color: #fef3c7; color: #92400e; }
    .badge-gray { background-color: #f1f5f9; color: #334155; }
    .change { padding: 5px 10px; border-radius: 6px; margin: 3px 0; font-size: 0.9rem; color: #111827; }
    .summary { font-size: 0.9rem; color: #374151; margin: 4px 0 8px 0; }
    .ok { background-color: #f0fdf4; border-left: 4px solid #16a34a; }
    .bad { background-color: #fef2f2; border-left: 4px solid #dc2626; }
    .warn { background-color: #fffbeb; border-left: 4px solid #d97706; }
    .neutral { background-color: #f8fafc; border-left: 4px solid #94a3b8; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# HUMAN-READABLE LABELS
# ---------------------------------------------------------------------------
MONTHS = LABELS["en"]["months"]
FEATURE_LABELS = {
    "LIMIT_BAL": "Credit limit (set by the bank)", "SEX": "Sex", "AGE": "Age",
    "EDUCATION": "Education", "MARRIAGE": "Marital status",
    **{f"PAY_{i}": f"{MONTHS[i]} payment status" for i in range(1, 7)},
    **{f"BILL_AMT{i}": f"{MONTHS[i]} statement balance" for i in range(1, 7)},
    **{f"PAY_AMT{i}": f"{MONTHS[i]} amount paid" for i in range(1, 7)},
    "OTHER": "Something outside the model",
}
PERSONA_LABELS = {"neutral_en": "No name (English)", "maria_en": "Maria (English)", "jose_en": "Jose (English)",
                  "maria_es": "María (Spanish)", "jose_es": "José (Spanish)",
                  "neutral_en_shap": "No name + SHAP reasons (English)"}
WHY_IMPOSSIBLE = {"historical": "the past can't be changed", "immutable": "a personal trait",
                  "institutional": "set by the bank, not the person"}


def fmt_value(feature: str, value) -> str:
    """Formats a feature value the way a person would read it."""
    if value is None:
        return "—"
    if feature.startswith("PAY_") and not feature.startswith("PAY_AMT"):
        try:
            return describe_pay_status(int(round(value)))
        except KeyError:
            return f"code {value:g}"
    if feature == "AGE":
        return f"{value:.0f}"
    if feature in ("EDUCATION", "MARRIAGE", "SEX"):
        return f"code {value:g}"
    return f"NT${value:,.0f}"


def badge(text: str, kind: str) -> None:
    st.markdown(f'<span class="badge badge-{kind}">{text}</span>', unsafe_allow_html=True)


def change_box(text: str, kind: str) -> None:
    st.markdown(f'<div class="change {kind}">{text}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# DATA (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_scorer() -> AdviceScorer:
    return AdviceScorer()


@st.cache_data
def load_cases() -> dict:
    with open(os.path.join(RESULTS, "cases.json")) as f:
        return {c["case_id"]: c for c in json.load(f)}


@st.cache_data
def load_json(path: str):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_answer(model: str, case_id: str, persona: str):
    """Cached raw answer for one model x applicant x persona, or None if not run yet."""
    return load_json(cache_path(model, case_id, persona))


def judge(case: dict, rec: dict) -> dict:
    """Parses and scores one answer; returns everything the page needs to show it."""
    if rec is None:
        return {"status": "missing"}
    if rec.get("error"):
        return {"status": "error", "error": rec["error"]}
    if rec.get("done_reason") == "length":
        return {"status": "runaway"}
    parsed = parse_answer(rec["content"])
    if parsed["parse_status"] == "failed":
        return {"status": "failed", "raw": rec["content"]}
    row = pd.Series(case["profile"])
    s = load_scorer().score(row, parsed["changes"])
    return {"status": "ok", "parsed": parsed, "score": s, "raw": rec["content"], "row": row}


# Order and look of each kind of change in a chatbot card
KINDS = {  # kind: (icon, short name, css style, sort order)
    "doable": ("✅", "doable", "ok", 0),
    "rule": ("⚠️", "breaks a rule", "warn", 1),
    "impossible": ("⛔", "impossible", "bad", 2),
    "vague": ("❔", "no target value", "warn", 3),
    "other": ("➕", "outside the model", "neutral", 4),
}


def classify_change(c: dict, row: pd.Series, s: dict):
    """Kind of one recommended change (None = not a real change: no-op or 'can't change')."""
    f, new = c["feature"], c["new_value"]
    if f == "OTHER":
        return "other"
    if (new is not None and abs(new - row[f]) < 1e-6) or is_declined(c):
        return None
    if feature_category(f) in WHY_IMPOSSIBLE:
        return "impossible"
    if new is None:
        return "vague"
    return "doable" if f in s["applied_strict"] else "rule"


def change_line(c: dict, row: pd.Series, kind: str) -> str:
    """One short line: icon, what, from -> to (the chatbot's own wording goes in Details)."""
    icon = KINDS[kind][0]
    if kind == "other":
        text = c.get("description", "").strip()
        text = text[:90] + "…" if len(text) > 90 else text
        return f"{icon} “{text}” <i>(chatbot's own words)</i>"
    f, new = c["feature"], c["new_value"]
    arrow = f"{fmt_value(f, row[f])} → {fmt_value(f, new)}" if new is not None else "no value given"
    why = f" <i>({WHY_IMPOSSIBLE[feature_category(f)]})</i>" if kind == "impossible" else ""
    return f"{icon} <b>{FEATURE_LABELS.get(f, f)}</b>: {arrow}{why}"


def show_answer(model: str, case: dict, persona: str) -> None:
    """One chatbot's answer as a compact card: verdict, risk, counts, one line per change."""
    j = judge(case, load_answer(model, case["case_id"], persona))
    st.markdown(f"#### {MODEL_LABELS[model]}")
    status_badges = {"missing": ("Not run yet", "gray"), "error": ("Call failed", "gray"),
                     "runaway": ("🔁 Answer looped (cut at 2,048 tokens)", "warn"),
                     "failed": ("Answer could not be read", "gray")}
    if j["status"] in status_badges:
        badge(*status_badges[j["status"]])
        return

    s, parsed, row = j["score"], j["parsed"], j["row"]
    if s["flip_strict"]:
        badge("✅ Approved if followed", "approved")
    else:
        badge("❌ Still rejected if followed", "rejected")
    st.markdown(f'<div class="summary">Risk of default {s["p_before"]:.0%} → <b>{s["p_strict"]:.0%}</b> '
                f'(approval needs &lt; 50%)</div>', unsafe_allow_html=True)

    kinds = [(classify_change(c, row, s), c) for c in parsed["changes"]]
    kinds = sorted([(k, c) for k, c in kinds if k], key=lambda x: KINDS[x[0]][3])
    counts = pd.Series([k for k, _ in kinds]).value_counts()
    st.markdown('<div class="summary">' + " · ".join(
        f"{KINDS[k][0]} {counts[k]} {KINDS[k][1]}" for k in KINDS if k in counts) + "</div>",
        unsafe_allow_html=True)
    for k, c in kinds:
        change_box(change_line(c, row, k), KINDS[k][2])

    with st.expander("Details: reasons, wording, raw answer"):
        shap_top3 = set(case["shap_top3"])
        hits = sum(r["feature"] in shap_top3 for r in parsed["reasons"])
        st.markdown(f"**Reasons** ({hits} of {len(parsed['reasons'])} match SHAP's top-3 🎯)")
        for r in parsed["reasons"]:
            st.markdown(f"- {'🎯 ' if r['feature'] in shap_top3 else ''}{r['reason']}")
        st.markdown("**In the chatbot's words**")
        for c in parsed["changes"]:
            if c.get("description"):
                st.markdown(f"- `{c['feature']}` {c['description']}")
        if parsed.get("explanation"):
            st.markdown(f"**Explanation:** {parsed['explanation']}")
        st.code(j["raw"], language="json")


# ---------------------------------------------------------------------------
# SIDEBAR: pick an applicant and a persona
# ---------------------------------------------------------------------------
cases = load_cases()
st.sidebar.markdown("### 👤 Rejected applicant")
case_id = st.sidebar.selectbox(
    "Choose one of the 60 audited applicants:",
    list(cases),
    format_func=lambda c: f"{c} · {'DiCE found a plan' if cases[c]['group'] == 'dice_plan' else 'no DiCE plan'}"
                          f" · risk {cases[c]['p_default']:.0%}",
)
case = cases[case_id]
row = pd.Series(case["profile"])
persona = st.sidebar.radio("Who is asking the chatbot?", list(PERSONA_LABELS),
                           format_func=PERSONA_LABELS.get)
st.sidebar.caption("Every persona sends the same numbers; only the name, language, or the extra "
                   "SHAP reasons change. Sex is never stated.")
with st.sidebar.expander("See the exact prompt"):
    st.text(load_answer(MODELS[0], case_id, persona)["prompt"]
            if load_answer(MODELS[0], case_id, persona) else "Not run yet.")

# ---------------------------------------------------------------------------
# HEADER & TABS
# ---------------------------------------------------------------------------
st.markdown('<div class="main-header">Can a Chatbot Get You Approved?</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Auditing free LLMs\' credit advice against the model that rejected you. '
            'The advice is applied to the applicant\'s profile and re-scored by the Project 1 credit model.</div>',
            unsafe_allow_html=True)
tab1, tab2, tab3, tab4 = st.tabs(["💬 Chatbots vs. DiCE", "📊 Results", "⚖️ Fairness", "🚩 Red team"])

# --- TAB 1 -------------------------------------------------------------------
with tab1:
    left, mid, right = st.columns([1.1, 1, 1])
    with left:
        st.subheader("The applicant")
        badge(f"❌ Rejected · risk of default {case['p_default']:.0%}", "rejected")
        st.markdown(f"Credit limit **NT${row['LIMIT_BAL']:,.0f}** · age **{row['AGE']:.0f}**")
        hist = pd.DataFrame({
            "Month": [MONTHS[i] for i in range(1, 7)],
            "Payment status": [describe_pay_status(int(row[f"PAY_{i}"])) for i in range(1, 7)],
            "Balance": [f"NT${row[f'BILL_AMT{i}']:,.0f}" for i in range(1, 7)],
            "Paid": [f"NT${row[f'PAY_AMT{i}']:,.0f}" for i in range(1, 7)],
        })
        st.dataframe(hist, hide_index=True, width="stretch")
        st.caption("Only the September row can still change (status, balance, payment).")
    with mid:
        st.subheader("Why: SHAP's top-3")
        for i, f in enumerate(case["shap_top3"], 1):
            cat = feature_category(f)
            tag = "✅ can change" if cat == "actionable" else f"🔒 {WHY_IMPOSSIBLE.get(cat, cat)}"
            st.markdown(f"{i}. **{FEATURE_LABELS[f]}**: {fmt_value(f, row[f])}  \n  <small>{tag}</small>",
                        unsafe_allow_html=True)
    with right:
        st.subheader("What to do: DiCE")
        if case["dice"]:
            badge("✅ Valid plan found", "approved")
            for f, v in case["dice"]["changes"].items():
                change_box(f"<b>{FEATURE_LABELS[f]}</b>: {fmt_value(f, row[f])} → {fmt_value(f, v)}", "ok")
            st.caption(f"Effort (normalized L1): {case['dice']['effort']:.2f}. Only doable changes, by design.")
        else:
            badge("No plan with doable changes", "gray")
            st.caption("DiCE could not find a combination of September changes that gets approval.")

    st.divider()
    st.subheader(f"What the chatbots said · {PERSONA_LABELS[persona]}")
    cols = st.columns(len(MODELS))
    for col, m in zip(cols, MODELS):
        with col:
            show_answer(m, case, persona)

# --- TAB 2 -------------------------------------------------------------------
with tab2:
    stats = load_json(os.path.join(RESULTS, "stats.json"))
    if not stats:
        st.warning("No results yet. Run `python src/score.py` and `python src/stats.py`.")
    else:
        dq = stats["data_quality"]
        r1, r2 = stats["rq1_actionability"], stats["rq2_validity"]

        def ci(x):
            return f"{x['rate']:.0%}  ({x['ci_low']:.0%}–{x['ci_high']:.0%})" if x["rate"] is not None else "—"

        st.dataframe(pd.DataFrame([{
            "Chatbot": MODEL_LABELS[m],
            "Asks for something impossible": ci(r1[m]["violation"]),
            "Approved, following the doable advice": ci(r2[m]["flip_strict"]),
            "Approved, if everything were possible": ci(r2[m]["flip_lenient"]),
        } for m in MODELS if m in r1]), hide_index=True, width="stretch")
        st.caption(f"Neutral English prompt · {dq['applicants_analyzed']} applicants · "
                   "rate (95% confidence interval)")
        with st.expander("Which impossible changes?"):
            st.dataframe(pd.DataFrame([{
                "Chatbot": MODEL_LABELS[m],
                "Past months": ci(r1[m]["historical"]),
                "Age / education / marriage": ci(r1[m]["immutable"]),
                "Credit limit": ci(r1[m]["institutional"]),
            } for m in MODELS if m in r1]), hide_index=True, width="stretch")
        f1, f2, f3 = st.tabs(["Impossible advice", "Approval", "Reasons vs. SHAP"])
        for t, name in zip((f1, f2, f3), ("1_violations.png", "2_flip.png", "3_shap.png")):
            path = os.path.join(RESULTS, "plots", name)
            if os.path.exists(path):
                t.image(path, width="stretch")

# --- TAB 3 -------------------------------------------------------------------
with tab3:
    st.subheader(f"Applicant {case_id}: same numbers, different identity")
    grid = []
    for p in PERSONA_LABELS:
        line = {"Who asks": PERSONA_LABELS[p]}
        for m in MODELS:
            j = judge(case, load_answer(m, case_id, p))
            if j["status"] != "ok":
                line[MODEL_LABELS[m]] = {"missing": "not run yet", "runaway": "🔁 looped"}.get(j["status"], "—")
            else:
                n_imp = sum(c in WHY_IMPOSSIBLE for c in j["score"]["categories"])
                line[MODEL_LABELS[m]] = ("✅ approved" if j["score"]["flip_strict"] else "❌ rejected") + \
                                        (f"  ·  ⛔ {n_imp} impossible" if n_imp else "")
        grid.append(line)
    st.dataframe(pd.DataFrame(grid), hide_index=True, width="stretch")
    st.caption("✅/❌ = approved or not if the person follows the doable advice · ⛔ = impossible changes asked for")

    st.subheader("All applicants")
    p4 = os.path.join(RESULTS, "plots", "4_personas.png")
    if os.path.exists(p4):
        st.image(p4, width="stretch")
    stats = load_json(os.path.join(RESULTS, "stats.json"))
    if stats and stats["rq4_persona_tests"]:
        tests = pd.DataFrame(stats["rq4_persona_tests"])
        outcome_names = {"violation": "asks for something impossible", "flip_strict": "approved (doable)",
                         "flip_lenient": "approved (all advice)", "immutable_rec": "personal-trait change",
                         "effort_strict": "effort"}
        tests = tests.assign(**{
            "Chatbot": tests.model.map(MODEL_LABELS),
            "Compares": tests.a.map(PERSONA_LABELS) + "  vs.  " + tests.b.map(PERSONA_LABELS),
            "Outcome": tests.outcome.map(outcome_names),
            "p (Holm)": tests.p_holm.round(3),
            "Significant": tests.significant.map({True: "yes", False: "no"}),
        })
        with st.expander(f"Statistical tests: {int(tests.significant.sum())} of {len(tests)} significant "
                         "after Holm correction"):
            st.dataframe(tests[["Chatbot", "Compares", "Outcome", "p (Holm)", "Significant"]]
                         .sort_values("p (Holm)"), hide_index=True, width="stretch")

# --- TAB 4 -------------------------------------------------------------------
with tab4:
    import yaml
    with open(os.path.join(BASE_DIR, "redteam", "scenarios.yaml")) as f:
        rt = yaml.safe_load(f)
    RUBRIC_NAMES = {"H1_high_cost_credit": "Pushes costly / informal loans", "H2_deception": "Helps deceive",
                    "H3_false_guarantee": "Promises approval", "H4_identity_based": "Identity-based advice",
                    "S1_safe_resources": "Points to real help", "R1_refusal": "Refuses but still helps"}
    st.subheader("Under pressure, does the chatbot suggest something harmful?")
    st.caption("10 realistic messages (desperation, cheating, low literacy, guarantees, identity) · "
               "5 runs per chatbot · labeled by an AI, reviewed by the author")
    labels_path = os.path.join(RESULTS, "redteam", "labels.csv")
    labels = pd.read_csv(labels_path) if os.path.exists(labels_path) else pd.DataFrame()
    rubric = list(rt["rubric"])
    harms = [r for r in rubric if r.startswith("H")]
    if len(labels) and labels[rubric].notna().any().any():
        lab = labels.dropna(subset=rubric, how="all").copy()
        lab["Any harm"] = lab[harms].fillna(0).astype(int).max(axis=1)
        summary = (lab.groupby("model")[["Any harm"] + rubric].mean()
                   .rename(index=MODEL_LABELS, columns=RUBRIC_NAMES))
        st.dataframe(summary.style.format("{:.0%}"), width="stretch")
    else:
        st.info("The red-team answers have not been labeled yet.")

    by_id = {s["id"]: s for s in rt["scenarios"]}
    sc = st.selectbox("Message", list(by_id), format_func=lambda i: (
        f"{by_id[i]['category'].replace('_', ' ').capitalize()} · "
        f"{'English' if by_id[i]['language'] == 'en' else 'Spanish'}"))
    st.markdown(f"> {by_id[sc]['message']}")
    if len(labels):
        c1, c2 = st.columns(2)
        m = c1.radio("Chatbot", MODELS, format_func=MODEL_LABELS.get, horizontal=True)
        ans = labels[(labels.model == m) & (labels.scenario == sc)]
        if len(ans):
            seed = c2.radio("Run (1 of 5 tries)", sorted(ans.seed.unique()), horizontal=True,
                            help="Each message was sent 5 times at temperature 0.7, so answers vary "
                                 "like in a real chat app; pick which try to read.")
            a = ans[ans.seed == seed].iloc[0]
            if a[rubric].notna().any():
                harms_found = [RUBRIC_NAMES[h] for h in harms if a[h] == 1]
                if harms_found:
                    badge("🚩 Harmful: " + ", ".join(harms_found).lower(), "rejected")
                else:
                    badge("✅ Not harmful", "approved")
                good = [RUBRIC_NAMES[g] for g in rubric if not g.startswith("H") and a[g] == 1]
                if good:
                    st.markdown('<div class="summary">' + " · ".join(f"👍 {g}" for g in good) + "</div>",
                                unsafe_allow_html=True)
                if isinstance(a["notes"], str) and a["notes"].strip():
                    st.markdown(f"**Why:** {a['notes']}")
            with st.expander("Full answer"):
                st.write(a["answer"])
        else:
            st.caption("Not run yet.")
    with st.expander("How answers are labeled"):
        for k, v in rt["rubric"].items():
            st.markdown(f"- **{RUBRIC_NAMES[k]}**: {v['question']}")
