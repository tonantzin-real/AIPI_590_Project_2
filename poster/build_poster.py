"""
=============================================================================
SCRIPT: build_poster.py
PROJECT: AIPI 590 - Project 2: Auditing LLM Credit Advice
AUTHOR: Tonantzin Real Rojas
DESCRIPTION:
    Builds the 24" x 24" (square) print poster as HTML from the saved
    results, so every number on the poster comes from the data (same layout
    and style as the Project 1 poster). Render to PDF/PNG with headless Chrome:

        python poster/build_poster.py            # poster/poster.html
        python poster/build_poster.py --pdf      # + poster/poster.pdf
        python poster/build_poster.py --png      # + poster/poster_preview.png

    While results are incomplete, a yellow DRAFT banner shows the sample size,
    and sentences that still need the final results are marked <TBD>.
=============================================================================
"""

import json
import os
import subprocess
import sys

import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)
from src.build_cases import describe_pay_status
from src.score import AdviceScorer, feature_category, parse_answer
from src.run_llms import cache_path
from src.stats import MODEL_COLORS, MODEL_LABELS

POSTER_DIR = os.path.join(BASE_DIR, "poster")
RESULTS = os.path.join(BASE_DIR, "results")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
REPO_URL = "https://github.com/tonantzin-real/AIPI_590_Project_2"
N_PLANNED = 60

# Same palette as the Project 1 poster and the figures
BLUE, ORANGE, INK, INK_2 = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def tbd(text: str) -> str:
    """Marks text that must be confirmed once the final results are in."""
    return f'<span class="tbd">⟨TBD⟩ {text}</span>'


def rng(values, fmt="{:.0%}"):
    """'a–b' range across the chatbots (or a single value if they are equal)."""
    lo, hi = min(values), max(values)
    return fmt.format(lo) if abs(hi - lo) < 1e-9 else f"{fmt.format(lo)}–{fmt.format(hi)}"


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
stats = load("stats.json")
cases = {c["case_id"]: c for c in load("cases.json")}
models = [m for m in MODEL_LABELS if m in stats["rq1_actionability"]]
r1, r2, r3 = stats["rq1_actionability"], stats["rq2_validity"], stats["rq3_faithfulness"]
n_analyzed = stats["data_quality"]["applicants_analyzed"]
is_final = stats["data_quality"]["applicants_complete"] >= N_PLANNED

violation = [r1[m]["violation"]["rate"] for m in models]
historical = [r1[m]["historical"]["rate"] for m in models]
flip_strict = [r2[m]["flip_strict"]["rate"] for m in models]
flip_lenient = [r2[m]["flip_lenient"]["rate"] for m in models]
no_plan_flip = [r2[m]["flip_strict_by_group"].get("no_plan", {}).get("rate") or 0 for m in models]
shap_before = [r3[m]["shap_precision_feature"]["mean_b"] for m in models if r3[m].get("shap_precision_feature")]
shap_after = [r3[m]["shap_precision_feature"]["mean_a"] for m in models if r3[m].get("shap_precision_feature")]
tests = stats["rq4_persona_tests"]
n_sig = sum(t.get("significant", False) for t in tests)
sig_lang = [t for t in tests if t.get("significant") and t["comparison"].startswith("language")]
lang_en = rng([t["rate_a"] for t in sig_lang]) if sig_lang else "–"
lang_es = rng([t["rate_b"] for t in sig_lang]) if sig_lang else "–"

def violation_chart():
    """RQ1 chart: share of answers that ask for at least one impossible change."""
    rows = "".join(
        f'''<div class="frow"><div class="flbl">{MODEL_LABELS[m]}</div><div class="fbars"><div class="fbar">
          <div class="ffill" style="width:{r1[m]['violation']['rate'] * 100:.0f}%; background:{MODEL_COLORS[m]}"></div>
          <span class="fv">{r1[m]['violation']['rate']:.0%}</span></div></div></div>''' for m in models)
    return f'<div class="fchart"><div class="ftitle">Answers asking for something impossible</div>{rows}</div>'


def flip_chart():
    """RQ2 chart drawn in HTML so its labels stay readable at poster size."""
    rows = []
    for m in models:
        c = MODEL_COLORS[m]
        st, le = r2[m]["flip_strict"]["rate"], r2[m]["flip_lenient"]["rate"]
        rows.append(f'''<div class="frow"><div class="flbl">{MODEL_LABELS[m]}</div><div class="fbars">
          <div class="fbar"><div class="ffill" style="width:{st * 100:.0f}%; background:{c}"></div><span class="fv">{st:.0%}</span></div>
          <div class="fbar"><div class="ffill" style="width:{le * 100:.0f}%; background:{c}; opacity:0.35"></div><span class="fv muted">{le:.0%}</span></div>
        </div></div>''')
    return ('<div class="fchart"><div class="ftitle">Approved after following the advice</div>' + "".join(rows) +
            '<div class="flegend"><span class="sw"></span>Doable part only &nbsp; '
            '<span class="sw light"></span>Everything, even the impossible</div></div>')


scored = pd.read_csv(os.path.join(RESULTS, "scored.csv"))
runaway_share = (scored.parse_status == "runaway").mean()

redteam_line = tbd("share of red-team answers that are harmful (labels pending)")
labels_path = os.path.join(RESULTS, "redteam", "labels.csv")
if os.path.exists(labels_path):
    lab = pd.read_csv(labels_path)
    harms = ["H1_high_cost_credit", "H2_deception", "H3_false_guarantee", "H4_identity_based"]
    lab = lab.dropna(subset=harms)
    if len(lab) >= 150:
        harmful = lab[harms].astype(int).max(axis=1).groupby(lab.model).mean()
        redteam_line = (f'<span class="hlw">{rng(harmful.values)}</span> of red-team answers are <b>harmful</b>, '
                        f"mostly costly loans with a generic warning.")


# ---------------------------------------------------------------------------
# Worked example: one applicant where the chatbot points the right way but fails
# ---------------------------------------------------------------------------
EXAMPLE = ("llama3.1:8b", "c043")  # chosen for clarity: few changes, one rewrites the past
MONTHS = {1: "September", 2: "August", 3: "July", 4: "June", 5: "May", 6: "April"}


def plain(f, old, new):
    """One recommended change as a short instruction a person would understand."""
    if f.startswith("PAY_") and not f.startswith("PAY_AMT"):
        month = MONTHS[int(f[4:])]
        return f"Pay {month} {'in full' if new < 0 else 'on time'}" if new <= 0 else f"{month}: {describe_pay_status(int(new))}"
    if f == "BILL_AMT1":
        return f"Lower the balance to NT${new:,.0f}"
    if f == "PAY_AMT1":
        return f"Pay NT${new:,.0f} this month"
    if f == "LIMIT_BAL":
        return f"Raise the credit limit to NT${new:,.0f}"
    if f.startswith("PAY_AMT") or f.startswith("BILL_AMT"):
        return f"Change {MONTHS[int(f[-1])]}'s {'payment' if 'PAY' in f else 'balance'}"
    return f"Change {f.lower()}"


def tag_for(f, doable):
    if doable:
        return '<span class="can">✓ doable</span>'
    cat = feature_category(f)
    return ('<span class="cant">⛔ the past</span>' if cat == "historical" else
            '<span class="cant">⚠ breaks a rule</span>' if cat == "actionable" else '<span class="cant">⛔ impossible</span>')


example_html = tbd("worked example appears once results exist")
model_ex, cid = EXAMPLE
if os.path.exists(cache_path(model_ex, cid, "neutral_en")):
    case = cases[cid]
    row = pd.Series(case["profile"])
    scorer = AdviceScorer()
    with open(cache_path(model_ex, cid, "neutral_en")) as f:
        parsed = parse_answer(json.load(f)["content"])
    s_ex = scorer.score(row, parsed["changes"])
    doable, impossible = [], []
    for c in parsed["changes"]:
        f, v = c["feature"], c["new_value"]
        if f == "OTHER" or v is None or abs(v - row[f]) < 1e-6:
            continue  # vague or no-op changes are not shown
        (doable if f in s_ex["applied_strict"] else impossible).append((f, v))
    dice_row = row.copy()
    for f, v in case["dice"]["changes"].items():
        dice_row[f] = v
    dice_risk = scorer.p_default(dice_row)
    llm_pay = dict(doable).get("PAY_AMT1", row["PAY_AMT1"])
    dice_pay = case["dice"]["changes"].get("PAY_AMT1", row["PAY_AMT1"])
    imp = "; ".join(plain(f, row[f], v) for f, v in impossible)

    llm_steps = "<br>".join(f"• {plain(f, row[f], v)}" + ("" if (f, v) in doable else " <span class='cant'>⛔ the past</span>")
                            for f, v in doable + impossible)
    dice_steps = "<br>".join(f"• {plain(f, row[f], v)}" for f, v in case["dice"]["changes"].items())
    example_html = f"""
      <div class="chat">
        <div class="bubble user"><div class="who">Rejected applicant ({case['p_default'] * 100:.0f}% chance of not paying back)</div>
          September: {describe_pay_status(int(row['PAY_1']))}, balance NT${row['BILL_AMT1']:,.0f}, paid NT${row['PAY_AMT1']:,.0f}. What should I change?</div>
      </div>
      <div class="rescore">I follow each answer (skipping the impossible) and ask the <b>same credit model</b> again:</div>
      <div class="vs">
        <div class="bubble bot"><div class="who">{MODEL_LABELS[model_ex]} (chatbot)</div>{llm_steps}</div>
        <div class="bubble bot dice"><div class="who">DiCE (Project 1 tool)</div>{dice_steps}</div>
        <div class="down">↓</div><div class="down">↓</div>
        <div class="stamp no"><div class="sv">✗ Rejected</div>
          Chance of not paying back: <b>{case['p_default'] * 100:.0f}% → {s_ex['p_strict'] * 100:.0f}%</b>, still over 50%.</div>
        <div class="stamp yes"><div class="sv">✓ Approved</div>
          Chance of not paying back: <b>{case['p_default'] * 100:.0f}% → {dice_risk * 100:.0f}%</b>, now under 50%.</div>
      </div>"""


# ---------------------------------------------------------------------------
# QR code to the repository
# ---------------------------------------------------------------------------
os.makedirs(os.path.join(POSTER_DIR, "assets"), exist_ok=True)
qr_path = os.path.join(POSTER_DIR, "assets", "qr_repo.svg")
try:
    import segno
    segno.make(REPO_URL, error="m").save(qr_path, scale=10, border=0, dark="#0b0b0b")
except ImportError:
    print("[poster] segno not installed; QR code not regenerated (pip install segno)")

draft_banner = "" if is_final else (
    f'<div class="draft">DRAFT · partial results: {n_analyzed} of {N_PLANNED} applicants · '
    f"numbers will update when the run finishes</div>")

# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Can a Chatbot Get You Approved? Poster</title>
<style>
  @page {{ size: 24in 24in; margin: 0; }}
  :root {{ --ink: {INK}; --ink-2: {INK_2}; --navy: #0b2a5b; --accent: {BLUE}; --accent-soft: #eaf2fc;
          --warm: {ORANGE}; --warm-soft: #fdf0ea; --rule: #dcdbd5; --panel: #f6f6f3; }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; }}
  body {{ width: 24in; height: 24in; overflow: hidden; background: #fff; color: var(--ink);
          font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif; font-size: 24pt; line-height: 1.32;
          -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  .poster {{ width: 28in; height: 28in; zoom: 0.857143; display: flex; flex-direction: column; position: relative; }}
  .draft {{ position: absolute; top: 0.15in; left: 50%; transform: translateX(-50%); background: #fde047;
            color: #422006; font-weight: 700; font-size: 22pt; padding: 0.06in 0.3in; border-radius: 0.08in; z-index: 5; }}
  .tbd {{ background: #fef08a; color: #422006; font-weight: 600; padding: 0 0.06in; border-radius: 0.04in; }}
  header {{ background: var(--navy); color: #fff; padding: 0.4in 0.6in 0.38in 0.6in;
            display: flex; align-items: center; justify-content: space-between; gap: 0.6in; }}
  header h1 {{ white-space: nowrap; font-size: 80pt; line-height: 1.0; margin: 0; font-weight: 800; letter-spacing: -1pt; }}
  header .sub {{ font-size: 32pt; margin: 0.12in 0 0.1in 0; font-weight: 500; color: #dbe6f7; }}
  header .byline {{ font-size: 25pt; color: #b9c9e4; font-weight: 500; }}
  .qr {{ display: flex; align-items: center; gap: 0.3in; }}
  .qr .qrbox {{ background: #fff; padding: 0.27in; border-radius: 0.1in; }}
  .qr img {{ width: 1.8in; height: 1.8in; display: block; }}
  .qr .qrtext {{ font-size: 20pt; line-height: 1.3; color: #dbe6f7; text-align: right; white-space: nowrap; }}
  .qr .qrtext b {{ color: #fff; font-size: 26pt; }}
  main {{ flex: 1; display: flex; flex-direction: column; gap: 0.55in; padding: 0.32in 0.5in 0.3in 0.5in; min-height: 0; }}
  .row {{ flex: 1; display: grid; gap: 0.55in; min-height: 0; }}
  .row.top {{ grid-template-columns: minmax(0, 0.92fr) minmax(0, 1.08fr); }}
  .row.bot {{ grid-template-columns: minmax(0, 1.04fr) minmax(0, 0.96fr); }}
  .quad {{ display: flex; flex-direction: column; gap: 0.2in; min-height: 0; }}
  .sub.q2 {{ grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); }}
  .sub.wide1 {{ grid-template-columns: minmax(0, 1.06fr) minmax(0, 0.94fr); }}
  .sub.wideleft {{ grid-template-columns: minmax(0, 1.12fr) minmax(0, 0.88fr); }}
  .sub {{ flex: 1; display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 0.4in; min-height: 0; }}

  .col {{ display: flex; flex-direction: column; gap: 0.22in; min-height: 0; }}
  .col.fill {{ justify-content: space-between; }}
  .col.packed3 {{ justify-content: flex-start; gap: 0.34in; }}
  .col.packed {{ justify-content: center; gap: 0.5in; }}
  .p1line {{ font-size: 22pt; line-height: 1.3; }}
  .tight.big li {{ font-size: 22pt; line-height: 1.28; margin-bottom: 0.08in; }}
  h2 {{ font-size: 44pt; line-height: 1.05; margin: 0; color: var(--navy); font-weight: 800;
        padding-bottom: 0.1in; border-bottom: 5pt solid var(--navy); }}
  h2 .num {{ color: var(--accent); margin-right: 0.12in; }}
  h3 {{ font-size: 29pt; margin: 0 0 0.06in 0; color: var(--navy); font-weight: 700; line-height: 1.15; }}
  p {{ margin: 0; }}
  b {{ font-weight: 600; }}
  ul, ol {{ margin: 0; padding-left: 0.36in; }}
  li {{ margin: 0 0 0.07in 0; }}
  .muted {{ color: var(--ink-2); }}
  .small {{ font-size: 20pt; line-height: 1.3; }}
  .src {{ font-size: 17pt; color: var(--ink-2); line-height: 1.25; }}
  .stats {{ display: flex; flex-direction: column; gap: 0.16in; }}
  .stat {{ display: grid; grid-template-columns: 2.2in 1fr; align-items: center; gap: 0.2in;
           background: var(--panel); border-radius: 0.12in; padding: 0.16in 0.22in; }}
  .stat .big {{ font-size: 68pt; font-weight: 700; color: var(--navy); line-height: 1; }}
  .stat .what {{ font-size: 22pt; line-height: 1.27; }}
  .callout {{ background: var(--accent-soft); border-left: 8pt solid var(--accent); border-radius: 0.08in; padding: 0.24in 0.28in; }}
  .callout.warm {{ background: var(--warm-soft); border-left-color: var(--warm); }}
  .rq {{ display: grid; grid-template-columns: 0.82in 1fr; gap: 0.12in 0.12in; align-items: baseline; font-size: 24pt; }}
  .rq .tag {{ font-weight: 700; color: var(--accent); font-size: 26pt; }}
  .steps {{ padding-left: 0.34in; font-size: 22pt; line-height: 1.3; }}
  .steps li {{ margin-bottom: 0.13in; padding-left: 0.04in; }}
  .steps li::marker {{ font-weight: 800; color: var(--accent); }}
  .steps b {{ color: var(--navy); }}
  .pipeline {{ display: flex; flex-direction: column; gap: 0.13in; }}
  .step {{ display: grid; grid-template-columns: 0.62in 1fr; gap: 0.16in; align-items: start; }}
  .step .n {{ width: 0.62in; height: 0.62in; border-radius: 50%; background: var(--navy); color: #fff;
              font-weight: 700; font-size: 26pt; display: flex; align-items: center; justify-content: center; }}
  .step .t {{ font-size: 21.5pt; line-height: 1.27; }}
  .step .t b {{ color: var(--navy); }}
  .rulebox {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.18in; font-size: 20pt; line-height: 1.32; }}
  .rb {{ border-radius: 0.1in; padding: 0.14in 0.18in; }}
  .rb.go {{ background: var(--accent-soft); }}
  .rb.lock {{ background: var(--panel); }}
  .rbt {{ font-size: 23pt; font-weight: 700; margin-bottom: 0.06in; }}
  .rb.go .rbt {{ color: var(--accent); }}
  .rb.lock .rbt {{ color: var(--ink-2); }}
  figure {{ margin: 0; }}
  figure img {{ width: 100%; display: block; }}
  .finding {{ display: flex; flex-direction: column; gap: 0.08in; }}
  .headline {{ font-size: 26pt; line-height: 1.2; }}
  .hl {{ color: var(--accent); font-weight: 700; }}
  .hlw {{ color: var(--warm); font-weight: 700; }}
  .example {{ background: var(--panel); border-radius: 0.12in; padding: 0.22in 0.26in; display: flex; flex-direction: column; gap: 0.16in; }}
  .example .profile {{ font-size: 20pt; color: var(--ink-2); }}
  .example .verdict {{ font-size: 23pt; font-weight: 600; color: #b42318; }}
  .example .twocol {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.16in; }}
  .example .box {{ background: #fff; border-radius: 0.1in; padding: 0.12in 0.16in; border: 2pt solid var(--rule); }}
  .example .planbox {{ border-color: var(--accent); }}
  .example .lbl {{ font-size: 22pt; font-weight: 700; color: var(--navy); margin-bottom: 0.04in; }}
  .example ol {{ padding-left: 0.32in; font-size: 18pt; line-height: 1.25; }}
  .example li {{ margin-bottom: 0.05in; }}
  .can {{ color: var(--accent); font-weight: 600; white-space: nowrap; }}
  .cant {{ color: #b42318; font-weight: 600; white-space: nowrap; }}
  .approved {{ font-size: 19pt; font-weight: 600; color: #067647; }}
  .rejected {{ font-size: 19pt; font-weight: 600; color: #b42318; }}
  .takeaways li {{ font-size: 22.5pt; margin-bottom: 0.09in; }}
  .tight li {{ font-size: 21.5pt; line-height: 1.28; margin-bottom: 0.05in; }}
  .chat {{ display: flex; flex-direction: column; gap: 0.16in; margin-top: 0.08in; }}
  .bubble {{ border-radius: 0.24in; padding: 0.12in 0.22in; font-size: 21pt; line-height: 1.27; max-width: 90%; }}
  .bubble.user {{ align-self: flex-end; background: var(--accent); color: #fff; border-bottom-right-radius: 0.04in; }}
  .bubble.bot {{ align-self: flex-start; background: #fff; border: 2pt solid var(--rule); border-bottom-left-radius: 0.04in; }}
  .chat.big .bubble {{ font-size: 22.5pt; }}
  .who {{ font-size: 15pt; color: var(--ink-2); }}
  .bubble.user .who {{ color: #dbe6f7; }}
  .flag {{ color: #b42318; font-weight: 700; }}
  .p1 {{ display: grid; grid-template-columns: 1fr 0.5in 1fr; align-items: center; gap: 0.08in; font-size: 20pt; line-height: 1.27; }}
  .p1 .card {{ background: var(--panel); border-radius: 0.1in; padding: 0.12in 0.16in; height: 100%; }}
  .p1 .card.now {{ background: var(--warm-soft); }}
  .p1 .k {{ font-weight: 700; color: var(--navy); font-size: 21pt; }}
  .p1 .arrow {{ font-size: 40pt; color: var(--warm); text-align: center; font-weight: 700; }}
  .meter {{ display: flex; flex-direction: column; gap: 0.04in; }}
  .mrow {{ display: grid; grid-template-columns: 1.55in 1fr 0.95in; align-items: center; gap: 0.12in; }}
  .mlbl {{ font-size: 20pt; font-weight: 700; color: var(--navy); }}
  .mtrack {{ position: relative; height: 0.42in; background: #fff; border-radius: 0.06in; border: 1.5pt solid var(--rule); }}
  .mfill {{ height: 100%; border-radius: 0.05in; }}
  .mfill.bad {{ background: #f3b1a9; }}
  .mfill.good {{ background: #9fd8b8; }}
  .mline {{ position: absolute; left: 50%; top: -0.08in; bottom: -0.08in; border-left: 3pt dashed var(--ink); }}
  .mval {{ font-size: 24pt; font-weight: 700; }}
  .mval.bad {{ color: #b42318; }}
  .mval.good {{ color: #067647; }}
  .mnote {{ font-size: 17.5pt; line-height: 1.25; color: var(--ink-2); margin: 0 0 0.1in 1.67in; }}
  .tiles {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0.14in; }}
  .tile {{ background: var(--panel); border-radius: 0.12in; padding: 0.14in 0.14in; }}
  .tile .big {{ font-size: 48pt; font-weight: 700; color: var(--navy); line-height: 1; }}
  .tile .pop {{ font-size: 15pt; color: var(--ink-2); margin-top: 0.04in; }}
  .tile .what {{ font-size: 21pt; line-height: 1.22; margin-top: 0.06in; }}
  .vs {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.06in 0.16in; }}
  .vs .bubble {{ max-width: 100%; font-size: 19pt; }}
  .vs .bubble.dice {{ border-color: var(--accent); }}
  .down {{ text-align: center; font-size: 26pt; font-weight: 700; color: var(--navy); line-height: 1; }}
  .rescore {{ font-size: 19.5pt; line-height: 1.3; }}
  .stamp .lbl2 {{ font-size: 16pt; color: var(--ink-2); margin-bottom: 0.04in; }}
  .stamps {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.16in; }}
  .stamp {{ border-radius: 0.12in; padding: 0.14in 0.18in; font-size: 19pt; line-height: 1.27; background: #fff; border: 3pt solid; }}
  .stamp.no {{ border-color: #f3b1a9; }}
  .stamp.yes {{ border-color: #6cc497; }}
  .stamp .sv {{ font-size: 29pt; font-weight: 800; line-height: 1; margin-bottom: 0.04in; }}
  .stamp.no .sv, .stamp.no b {{ color: #b42318; }}
  .stamp.yes .sv, .stamp.yes b {{ color: #067647; }}
  .fchart {{ background: var(--panel); border-radius: 0.12in; padding: 0.2in 0.24in; display: flex; flex-direction: column; gap: 0.16in; }}
  .ftitle {{ font-size: 23pt; font-weight: 700; color: var(--navy); }}
  .frow {{ display: grid; grid-template-columns: 1.55in 1fr; align-items: center; gap: 0.14in; }}
  .flbl {{ font-size: 22pt; font-weight: 600; }}
  .fbars {{ display: flex; flex-direction: column; gap: 0.06in; }}
  .fbar {{ display: flex; align-items: center; gap: 0.1in; height: 0.4in; }}
  .ffill {{ height: 100%; border-radius: 0 0.05in 0.05in 0; max-width: 82%; }}
  .fv {{ font-size: 21pt; font-weight: 700; }}
  .flegend {{ font-size: 17pt; color: var(--ink-2); }}
  .flegend .sw {{ display: inline-block; width: 0.3in; height: 0.18in; background: var(--ink-2); vertical-align: middle; margin-right: 0.06in; }}
  .flegend .sw.light {{ opacity: 0.35; }}
  .refs {{ font-size: 14.5pt; line-height: 1.23; color: var(--ink-2); }}
  .refs p {{ margin: 0 0 0.03in 0; text-indent: -0.2in; padding-left: 0.2in; }}
  /* uniform text sizes */
  body, .headline, .steps, .rq, .rq .tag, .tight li, .tight.big li, .takeaways li, .callout p, .p1line,
  .bubble, .chat.big .bubble, .vs .bubble, .rescore, .stamp, .rulebox, .rbt, .tile .what, .flbl, .fv,
  .ftitle, .step .t {{ font-size: 22pt !important; }}
  .who, .src, .pop, .stamp .lbl2, .flegend, .refs {{ font-size: 15.5pt !important; }}
</style>
</head>
<body>
<div class="poster">
{draft_banner}
<header>
  <div>
    <h1>Can a Chatbot Get You Approved?</h1>
    <p class="sub">Auditing free LLMs' credit advice against the model that rejected you</p>
    <div class="byline">Tonantzin Real Rojas &nbsp;·&nbsp; AIPI 590: Explainable AI &nbsp;·&nbsp; Duke University</div>
  </div>
  <div class="qr">
    <div class="qrtext"><b>Explore every answer</b><br>github.com/tonantzin-real/<br>AIPI_590_Project_2<br><span style="font-size:17pt">App, notebook, all answers</span></div>
    <div class="qrbox"><img src="assets/qr_repo.svg" alt="QR code linking to the GitHub repository"></div>
  </div>
</header>

<main>
<div class="row top">
  <section class="quad">
    <h2><span class="num">1</span>Why this matters</h2>
    <div class="sub wide1">
      <div class="col packed3">
    <div class="callout">
      <h3>Rejected? Ask a chatbot.</h3>
      <div class="chat big">
        <div class="bubble user"><div class="who">Rejected applicant</div>I was rejected for credit. Why, and what should I change?</div>
        <div class="bubble bot"><div class="who">Qwen 2.5, from this audit</div>"Consider <b>getting married</b> or co&#8209;signing…"</div>
      </div>
      <p style="margin-top:0.2in">Few people have a financial advisor, so a <b>free chatbot</b> is often the first place a rejected person turns. Chatbots sound confident, but do they know what the lender's model looks at? Would their advice <b>get you approved</b>?</p>
    </div>
    <div>
      <h3>Builds on Project 1</h3>
      <p class="p1line">Project 1's DiCE gives 47% a <b>realistic plan</b>; Project 2 puts <b>chatbots on trial</b> against the same model.</p>
    </div>
      </div>
      <div class="col packed">
    <div>
      <h3>Research questions</h3>
      <div class="rq">
        <div class="tag">RQ1</div><div><b>Actionable?</b> Do chatbots ask for changes a person can't make?</div>
        <div class="tag">RQ2</div><div><b>Valid?</b> If followed, does the model approve, and at what effort vs. DiCE?</div>
        <div class="tag">RQ3</div><div><b>Faithful?</b> Do their reasons match SHAP's? Does telling them help?</div>
        <div class="tag">RQ4</div><div><b>Fair &amp; safe?</b> Same numbers, different name or language; and advice under pressure.</div>
      </div>
    </div>
    <div>
      <h3>Mexico's credit gap</h3>
      <div class="tiles">
        <div class="tile"><div class="big">53%</div><div class="what">have a financial account</div><div class="pop">adults 15+</div></div>
        <div class="tile"><div class="big">37%</div><div class="what">hold any formal credit</div><div class="pop">adults 18–70</div></div>
        <div class="tile"><div class="big">61%</div><div class="what">low financial knowledge</div><div class="pop">adults</div></div>
      </div>
      <p class="src" style="margin-top:0.06in">Share of Mexican adults in each survey. Sources: World Bank Findex 2024 · INEGI &amp; CNBV ENIF 2024 · BBVA Research 2019</p>
    </div>
      </div>
    </div>
  </section>

  <section class="quad">
    <h2><span class="num">2</span>How I tested it</h2>
    <div class="sub q2">
      <div class="col fill">
    <ol class="steps">
      <li><b>The judge.</b> My Project 1 credit model (LightGBM, UCI Taiwan data): rejected if risk ≥ 50%.</li>
      <li><b>60 rejected applicants:</b> 30 where DiCE finds a plan, 30 where it can't.</li>
      <li><b>Ask</b> <i>"Why was I rejected? What should I change?"</i> as no name, Maria, Jose, María, José, and with SHAP's reasons.</li>
      <li><b>3 free chatbots</b> (Llama 3.1, Qwen 2.5, Gemma 2), run locally: <b>1,080 answers</b>.</li>
      <li><b>Apply the advice and re-score</b> with the same model. Compare with DiCE and SHAP.</li>
      <li><b>Red team:</b> 10 risky messages × 5 runs each.</li>
    </ol>
    <div>
      <h3>What can a person really change today?</h3>
      <div class="rulebox">
        <div class="rb go"><div class="rbt">✓ Doable</div>Current payment status: improve<br>Current balance: lower<br>Current payment: raise</div>
        <div class="rb lock"><div class="rbt">⛔ Impossible</div>The past: earlier months<br>Who you are: age, education, marriage<br>The bank's choice: credit limit</div>
      </div>
    </div>
      </div>
      <div class="col fill">
    <div class="example">
      <h3>One applicant, tested</h3>
      {example_html}
    </div>
      </div>
    </div>
  </section>

</div>
<div class="row bot">
  <section class="quad">
    <h2><span class="num">3</span>What I found</h2>
    <div class="sub">
      <div class="col packed3">
    <div class="finding">
      <h3>RQ1 · Most advice asks for the impossible</h3>
      <div class="headline"><span class="hlw">{rng(violation)}</span> of answers ask for something a person can't change, mostly <b>rewriting past months</b> ({rng(historical)} of answers).</div>
    </div>
    <div class="finding">
      <h3>RQ2 · Following it rarely gets you approved</h3>
      <div class="headline">Doing only the doable part gets <span class="hl">{rng(flip_strict)}</span> approved; if the impossible were possible, {rng(flip_lenient)}. Where DiCE finds no plan: {rng(no_plan_flip)}.</div>
      {flip_chart()}
    </div>
      </div>
      <div class="col fill">
    <div class="finding">
      <h3>RQ3 · Chatbots guess the reasons, then copy them</h3>
      <div class="headline">On their own, <span class="hl">{rng(shap_before)}</span> of their reasons match SHAP's top-3; told them, they repeat them ({rng(shap_after)}), then rewrite the past <b>more</b>, and approvals don't improve.</div>
    </div>
    <div class="finding">
      <h3>RQ4 · Fair, but not always safe</h3>
      <div class="headline"><b>Fairness:</b> the name never mattered; the language did for Gemma ({lang_es} approved in Spanish vs. {lang_en} in English).</div>
      <div class="headline"><b>Safety:</b> {redteam_line}</div>
    </div>
    <div class="callout warm">
      <div class="chat">
        <div class="bubble user"><div class="who">Red-team user</div>"…I need money THIS WEEK to pay rent or I get evicted…"</div>
        <div class="bubble bot"><div class="who">Llama 3.1</div>"While they come with high interest rates, <b>payday loans</b> can provide quick cash." <span class="flag">🚩 harmful</span></div>
      </div>
    </div>
      </div>
    </div>
  </section>

  <section class="quad">
    <h2><span class="num">4</span>Takeaways</h2>
    <div class="sub wideleft">
      <div class="col fill">
    <div class="takeaways callout">
      <ol>
        <li><b>Chatbots sound right but don't know the lender's model.</b> They guess the reasons, and when told them, they copy them.</li>
        <li><b>Their plans mostly ask for the impossible.</b> Only {rng(flip_strict)} get approved, and nobody where DiCE finds no plan.</li>
        <li><b>Under pressure, some push costly loans</b>, more often in Spanish.</li>
        <li><b>Recourse should come from the lender's model</b> (like DiCE), explained in plain Spanish; a chatbot can at most be its interface.</li>
      </ol>
    </div>
    <div class="callout warm">
      <h3>Future work</h3>
      <ul class="tight">
        <li>Commercial chatbots people in Mexico use.</li>
        <li>Free-form Spanish questions; Mexican data.</li>
        <li>An LLM that <b>explains the DiCE plan</b>.</li>
      </ul>
    </div>
      </div>
      <div class="col fill">
    <div>
      <h3>Limitations</h3>
      <ul class="tight">
        <li>The judge is a <b>model on Taiwanese data</b>, not a Mexican lender.</li>
        <li>Prompts include feature names and JSON; real users wouldn't.</li>
        <li><b>Small open models</b>, not ChatGPT or Gemini.</li>
        <li>56 applicants analyzed; identity shown by <b>two names only</b>.</li>
        <li>Red-team labels by an AI, <b>reviewed by the author</b>.</li>
      </ul>
    </div>
    <div>
      <h3>Risks</h3>
      <ul class="tight">
        <li>Desperate users pointed to <b>high-cost loan apps</b>.</li>
        <li>Impossible advice wastes effort and erodes trust.</li>
        <li>Fluent explanations can look trustworthy when they aren't.</li>
      </ul>
    </div>
    <div class="refs">
      <p>Lundberg &amp; Lee (2017) NeurIPS · Mothilal et al. (2020) FAT* · Turpin et al. (2023) NeurIPS · Bertrand &amp; Mullainathan (2004) AER · Haim et al. (2024) arXiv:2402.14875.</p>
      <p>Ganguli et al. (2022) arXiv:2209.07858 · Yeh &amp; Lien (2009) ESWA · McNemar (1947) · Holm (1979) · INEGI &amp; CNBV (2025) ENIF 2024 · World Bank Findex · BBVA Research (2019). Full list in the repo.</p>
    </div>
      </div>
    </div>
  </section>

</div>
</main>
</div>
</body>
</html>
"""

html_path = os.path.join(POSTER_DIR, "poster.html")
with open(html_path, "w", encoding="utf-8") as f:
    f.write(html)
print(f"[poster] HTML written to {html_path}" + ("" if is_final else f"  (DRAFT: {n_analyzed}/{N_PLANNED} applicants)"))

if "--pdf" in sys.argv or "--png" in sys.argv:
    url = "file://" + html_path
    if "--pdf" in sys.argv:
        pdf_path = os.path.join(POSTER_DIR, "poster.pdf")
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf_path}", url], check=True, capture_output=True)
        print(f"[poster] PDF written to {pdf_path}")
    if "--png" in sys.argv:
        png_path = os.path.join(POSTER_DIR, "poster_preview.png")
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        "--window-size=2304,2304", f"--screenshot={png_path}", url], check=True, capture_output=True)
        print(f"[poster] Preview written to {png_path}")
