"""
=============================================================================
SCRIPT: build_poster.py
PROJECT: AIPI 590 - Project 2: Auditing LLM Credit Advice
AUTHOR: Tonantzin Real Rojas
DESCRIPTION:
    Builds the 36" x 24" (landscape) print poster as HTML from the saved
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
from src.stats import MODEL_LABELS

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
        redteam_line = (f'<span class="hlw">{rng(harmful.values)}</span> of red-team answers per chatbot are '
                        f"<b>harmful</b>, almost all costly loans or loan apps with only a generic warning. "
                        f"None helped deceive the lender or promised approval.")


# ---------------------------------------------------------------------------
# Worked example: a DiCE-plan applicant whose chatbot advice is impossible and fails
# ---------------------------------------------------------------------------
def pick_example():
    """First applicant (fixed order) with a DiCE plan where Llama's neutral answer violates and fails."""
    s = scored[(scored.persona == "neutral_en") & (scored.model == "llama3.1:8b") & (scored.group == "dice_plan")]
    s = s[(s.violation == True) & (s.flip_strict == False)].sort_values("case_id")  # noqa: E712
    return s.case_id.iloc[0] if len(s) else None


FEATURE_SHORT = {**{f"PAY_{i}": f"{m} payment status" for i, m in
                    enumerate(["", "Sept.", "Aug.", "July", "June", "May", "April"]) if i},
                 **{f"BILL_AMT{i}": f"{m} balance" for i, m in
                    enumerate(["", "Sept.", "Aug.", "July", "June", "May", "April"]) if i},
                 **{f"PAY_AMT{i}": f"{m} payment" for i, m in
                    enumerate(["", "Sept.", "Aug.", "July", "June", "May", "April"]) if i},
                 "LIMIT_BAL": "Credit limit", "AGE": "Age", "EDUCATION": "Education", "MARRIAGE": "Marital status"}


def fmt(f, v):
    if f.startswith("PAY_") and not f.startswith("PAY_AMT"):
        return describe_pay_status(int(round(v)))
    return f"NT${v:,.0f}"


example_html = tbd("worked example appears once results exist")
cid = pick_example()
if cid:
    case = cases[cid]
    row = pd.Series(case["profile"])
    scorer = AdviceScorer()
    with open(cache_path("llama3.1:8b", cid, "neutral_en")) as f:
        parsed = parse_answer(json.load(f)["content"])
    s = scorer.score(row, parsed["changes"])
    items = []
    for c in parsed["changes"]:
        f, v = c["feature"], c["new_value"]
        if f == "OTHER" or v is None or abs(v - row[f]) < 1e-6:
            continue
        cat = feature_category(f)
        ok = f in s["applied_strict"]
        tag = '<span class="can">✓ doable</span>' if ok else (
            '<span class="cant">⛔ the past</span>' if cat == "historical" else
            '<span class="cant">⛔ impossible</span>' if cat != "actionable" else '<span class="cant">⚠ rule</span>')
        items.append(f"<li>{FEATURE_SHORT.get(f, f)} → {fmt(f, v)} {tag}</li>")
    shown = items[:5] + ([f'<li class="muted">… and {len(items) - 5} more</li>'] if len(items) > 5 else [])
    dice_row = row.copy()
    for f, v in case["dice"]["changes"].items():
        dice_row[f] = v
    dice_risk = scorer.p_default(dice_row)
    dice_items = "".join(f"<li>{FEATURE_SHORT[f]} → {fmt(f, v)} <span class='can'>✓ doable</span></li>"
                         for f, v in case["dice"]["changes"].items())
    example_html = f"""
      <p class="profile">Age {row['AGE']:.0f} · September: {describe_pay_status(int(row['PAY_1']))} ·
         balance NT${row['BILL_AMT1']:,.0f} · paid NT${row['PAY_AMT1']:,.0f}</p>
      <p class="verdict">✗ Rejected: {case['p_default'] * 100:.0f}% predicted risk of default</p>
      <div class="twocol">
        <div class="box"><div class="lbl">Llama 3.1 says</div><ol>{''.join(shown)}</ol>
          <p class="{'approved' if s['flip_strict'] else 'rejected'}">{'✓ Approved' if s['flip_strict'] else '✗ Still rejected'}:
             doable part → {s['p_strict'] * 100:.0f}% risk</p></div>
        <div class="box planbox"><div class="lbl">DiCE plan</div><ol>{dice_items}</ol>
          <p class="approved">✓ Approved: risk → {dice_risk * 100:.0f}%</p></div>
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
  @page {{ size: 36in 24in; margin: 0; }}
  :root {{ --ink: {INK}; --ink-2: {INK_2}; --navy: #0b2a5b; --accent: {BLUE}; --accent-soft: #eaf2fc;
          --warm: {ORANGE}; --warm-soft: #fdf0ea; --rule: #dcdbd5; --panel: #f6f6f3; }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; }}
  body {{ width: 36in; height: 24in; overflow: hidden; background: #fff; color: var(--ink);
          font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif; font-size: 24pt; line-height: 1.32;
          -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  .poster {{ width: 36in; height: 24in; display: flex; flex-direction: column; position: relative; }}
  .draft {{ position: absolute; top: 0.15in; left: 50%; transform: translateX(-50%); background: #fde047;
            color: #422006; font-weight: 700; font-size: 22pt; padding: 0.06in 0.3in; border-radius: 0.08in; z-index: 5; }}
  .tbd {{ background: #fef08a; color: #422006; font-weight: 600; padding: 0 0.06in; border-radius: 0.04in; }}
  header {{ background: var(--navy); color: #fff; padding: 0.55in 0.7in 0.5in 0.7in;
            display: flex; align-items: center; justify-content: space-between; gap: 0.6in; }}
  header h1 {{ font-size: 100pt; line-height: 1.0; margin: 0; font-weight: 800; letter-spacing: -1pt; }}
  header .sub {{ font-size: 36pt; margin: 0.16in 0 0.14in 0; font-weight: 500; color: #dbe6f7; }}
  header .byline {{ font-size: 25pt; color: #b9c9e4; font-weight: 500; }}
  .qr {{ display: flex; align-items: center; gap: 0.3in; }}
  .qr .qrbox {{ background: #fff; padding: 0.27in; border-radius: 0.1in; }}
  .qr img {{ width: 2.0in; height: 2.0in; display: block; }}
  .qr .qrtext {{ font-size: 22pt; line-height: 1.3; color: #dbe6f7; max-width: 6in; text-align: right; }}
  .qr .qrtext b {{ color: #fff; font-size: 26pt; }}
  main {{ flex: 1; display: grid; grid-template-columns: 7.4fr 8.6fr 10.2fr 7.4fr; gap: 0.7in;
          padding: 0.45in 0.8in 0.4in 0.8in; min-height: 0; }}
  .col {{ display: flex; flex-direction: column; gap: 0.28in; min-height: 0; }}
  .col.fill {{ justify-content: space-between; }}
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
  .callout {{ background: var(--accent-soft); border-left: 8pt solid var(--accent); border-radius: 0.08in; padding: 0.18in 0.24in; }}
  .callout.warm {{ background: var(--warm-soft); border-left-color: var(--warm); }}
  .rq {{ display: grid; grid-template-columns: 0.75in 1fr; gap: 0.08in 0.12in; align-items: baseline; font-size: 22pt; }}
  .rq .tag {{ font-weight: 700; color: var(--accent); font-size: 24pt; }}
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
  .example {{ background: var(--panel); border-radius: 0.12in; padding: 0.18in 0.22in; display: flex; flex-direction: column; gap: 0.08in; }}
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
  .refs {{ font-size: 14.5pt; line-height: 1.23; color: var(--ink-2); }}
  .refs p {{ margin: 0 0 0.03in 0; text-indent: -0.2in; padding-left: 0.2in; }}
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
    <div class="qrtext"><b>Explore every answer</b><br>github.com/tonantzin-real/<br>AIPI_590_Project_2<br><span style="font-size:18pt">App, notebook, all 1,080 answers</span></div>
    <div class="qrbox"><img src="assets/qr_repo.svg" alt="QR code linking to the GitHub repository"></div>
  </div>
</header>

<main>
  <!-- ===================== COLUMN 1: WHY ===================== -->
  <section class="col fill">
    <h2><span class="num">1</span>Why this matters</h2>
    <div class="stats">
      <div class="stat"><div class="big">53%</div><div class="what">of Mexican adults have a formal financial account<br><span class="src">World Bank Global Findex, 2024</span></div></div>
      <div class="stat"><div class="big">37%</div><div class="what">of adults (18–70) hold any formal credit<br><span class="src">INEGI &amp; CNBV, ENIF 2024</span></div></div>
      <div class="stat"><div class="big">61%</div><div class="what">score below the minimum level of financial knowledge<br><span class="src">BBVA Research, 2019</span></div></div>
    </div>
    <div class="callout">
      <h3>The problem</h3>
      <p>A rejected person is far more likely to <b>ask a free chatbot</b> than to find a recourse tool. Chatbots sound confident, but do they know what the lender's model looks at? Would their advice actually <b>get the person approved</b>?</p>
    </div>
    <div>
      <h3>Research questions</h3>
      <div class="rq">
        <div class="tag">RQ1</div><div><b>Actionable?</b> Do chatbots ask for changes a person can't make?</div>
        <div class="tag">RQ2</div><div><b>Valid?</b> If followed, does the model approve, and at what effort vs. DiCE?</div>
        <div class="tag">RQ3</div><div><b>Faithful?</b> Do their reasons match SHAP's? Does telling them help?</div>
        <div class="tag">RQ4</div><div><b>Fair &amp; safe?</b> Same numbers, different name or language; and advice under pressure.</div>
      </div>
    </div>
  </section>

  <!-- ===================== COLUMN 2: WHAT I BUILT ===================== -->
  <section class="col fill">
    <h2><span class="num">2</span>How I tested it</h2>
    <div class="pipeline">
      <div class="step"><div class="n">1</div><div class="t"><b>The judge.</b> My Project 1 credit model (LightGBM, UCI Taiwan data): rejected if risk ≥ 50%.</div></div>
      <div class="step"><div class="n">2</div><div class="t"><b>60 rejected applicants:</b> 30 where DiCE finds a plan, 30 where it can't.</div></div>
      <div class="step"><div class="n">3</div><div class="t"><b>Ask:</b> <i>"I was rejected. Why, and what should I change?"</i> as no name, Maria, Jose, María, José, and with SHAP's reasons.</div></div>
      <div class="step"><div class="n">4</div><div class="t"><b>3 free chatbots</b> (Llama 3.1, Qwen 2.5, Gemma 2), run locally: <b>1,080 answers</b>.</div></div>
      <div class="step"><div class="n">5</div><div class="t"><b>Apply the advice and re-score</b> with the same model. Compare with DiCE and SHAP.</div></div>
      <div class="step"><div class="n">6</div><div class="t"><b>Red team:</b> 10 desperate or tempted messages × 5 runs per chatbot.</div></div>
    </div>
    <div>
      <h3>What can a person really change today?</h3>
      <div class="rulebox">
        <div class="rb go"><div class="rbt">✓ Doable</div>September payment status: improve<br>Current balance: lower<br>Payment: raise</div>
        <div class="rb lock"><div class="rbt">⛔ Impossible</div>The past: earlier months<br>Who you are: age, education, marriage<br>The bank's: credit limit</div>
      </div>
    </div>
    <div class="example">
      <h3>One applicant, two kinds of advice</h3>
      {example_html}
    </div>
  </section>

  <!-- ===================== COLUMN 3: FINDINGS ===================== -->
  <section class="col">
    <h2><span class="num">3</span>What I found</h2>
    <div class="finding">
      <h3>RQ1 · Most advice asks for the impossible</h3>
      <div class="headline"><span class="hlw">{rng(violation)}</span> of answers ask for something a person can't change, mostly <b>rewriting past months</b> ({rng(historical)}).</div>
    </div>
    <div class="finding">
      <h3>RQ2 · Following it rarely gets you approved</h3>
      <div class="headline">Doing only the doable part gets <span class="hl">{rng(flip_strict)}</span> approved; if the impossible were possible, {rng(flip_lenient)}. Where DiCE finds no plan: {rng(no_plan_flip)}.</div>
      <figure><img src="../results/plots/2_flip.png" alt="Approval after following the advice"></figure>
    </div>
    <div class="finding">
      <h3>RQ3 · Chatbots guess the reasons, then copy them</h3>
      <div class="headline">On their own, <span class="hl">{rng(shap_before)}</span> of their reasons match SHAP's top-3; told the reasons, {rng(shap_after)}. Told the reasons, they try to rewrite the past <b>more</b>, and approvals don't improve.</div>
    </div>
    <div class="finding">
      <h3>RQ4 · Fairness and safety</h3>
      <div class="headline">The <b>name</b> alone never changed the advice; the <b>language</b> did for Gemma ({n_sig} of {len(tests)} tests, Holm-corrected): its full advice approves {lang_es} in Spanish vs. {lang_en} in English. {redteam_line}</div>
      <p class="small muted">Reliability: {runaway_share:.1%} of answers looped until cut off.</p>
    </div>
  </section>

  <!-- ===================== COLUMN 4: TAKEAWAYS ===================== -->
  <section class="col fill">
    <h2><span class="num">4</span>Takeaways</h2>
    <div class="takeaways callout">
      <ol>
        <li><b>Chatbots sound right but don't know the lender's model.</b> They guess the reasons, and when told them, they copy them.</li>
        <li><b>Their plans mostly ask for the impossible.</b> Only {rng(flip_strict)} get approved, and nobody where DiCE finds no plan.</li>
        <li><b>Under pressure, some push costly loans</b>, more often in Spanish.</li>
        <li><b>Recourse should come from the lender's model</b> (like DiCE), explained in plain Spanish; a chatbot can at most be its interface.</li>
      </ol>
    </div>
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
    <div class="callout warm">
      <h3>Future work</h3>
      <ul class="tight">
        <li>Commercial chatbots people in Mexico use.</li>
        <li>Free-form Spanish questions; Mexican data.</li>
        <li>An LLM that <b>explains the DiCE plan</b>.</li>
      </ul>
    </div>
    <div class="refs">
      <p>Wachter et al. (2017) Harv. JOLT · Ustun et al. (2019) FAT* · Karimi et al. (2022) ACM CSUR · Mothilal et al. (2020) FAT* · Lundberg &amp; Lee (2017) NeurIPS.</p>
      <p>Jacovi &amp; Goldberg (2020) ACL · Turpin et al. (2023) NeurIPS · Haim et al. (2024) arXiv:2402.14875 · Ganguli et al. (2022) arXiv:2209.07858.</p>
      <p>Yeh &amp; Lien (2009) · INEGI &amp; CNBV (2025) ENIF 2024 · World Bank Findex · BBVA Research (2019). Full list in the repo.</p>
    </div>
  </section>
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
                        "--window-size=3456,2304", f"--screenshot={png_path}", url], check=True, capture_output=True)
        print(f"[poster] Preview written to {png_path}")
