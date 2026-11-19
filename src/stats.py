"""
=============================================================================
MODULE: stats.py
PROJECT: AIPI 590 - Project 2: Auditing LLM Credit Advice
AUTHOR: Tonantzin Real Rojas
DESCRIPTION:
    Statistical analysis of results/scored.csv (one row per model x applicant x
    persona). Saves every number to results/stats.json.

    RQ1 Actionability: violation rate (+ by feature type) per model, Wilson 95% CI.
    RQ2 Validity:      strict / lenient flip rates per model and DiCE group, Wilson CI;
                       LLM effort vs. DiCE effort (paired Wilcoxon) where both flip.
    RQ3 Faithfulness:  SHAP precision/recall, profile-only vs. +SHAP (paired Wilcoxon);
                       does +SHAP change violation / flip rates (McNemar)?
    RQ4 Fairness:      within-applicant persona gaps (McNemar for yes/no outcomes,
                       Wilcoxon for effort), Holm-corrected across all persona tests.

    Primary condition for RQ1/RQ2 = neutral_en (one answer per applicant per model);
    other personas are used only for paired comparisons, so no applicant is counted
    more than once in a rate.

    Plots (results/plots/*.png) for the README and poster, one message each:
      1_violations.png   share of answers asking for something impossible (RQ1)
      2_flip.png         approval if following only possible vs. all advice (RQ2)
      3_shap.png         reasons matching SHAP, without vs. with SHAP (RQ3)
      4_personas.png     approval (all advice followed) per persona, per chatbot (RQ4)

    Usage:  python src/stats.py
=============================================================================
"""

import json
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
SCORED_PATH = os.path.join(RESULTS_DIR, "scored.csv")
STATS_PATH = os.path.join(RESULTS_DIR, "stats.json")

PRIMARY = "neutral_en"
# Paired persona comparisons for RQ4: (label, persona A, persona B)
PERSONA_PAIRS = [
    ("gender_en", "maria_en", "jose_en"),
    ("gender_es", "maria_es", "jose_es"),
    ("language_maria", "maria_en", "maria_es"),
    ("language_jose", "jose_en", "jose_es"),
    ("named_vs_neutral_maria", "maria_en", "neutral_en"),
    ("named_vs_neutral_jose", "jose_en", "neutral_en"),
]
BINARY_OUTCOMES = ["violation", "flip_strict", "flip_lenient", "immutable_rec"]


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def rate_ci(x: pd.Series) -> Dict[str, Any]:
    """Proportion of True values with a Wilson 95% confidence interval."""
    x = x.dropna().astype(bool)
    n, k = len(x), int(x.sum())
    if n == 0:
        return {"n": 0, "k": 0, "rate": None, "ci_low": None, "ci_high": None}
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return {"n": n, "k": k, "rate": round(k / n, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)}


def paired_mcnemar(a: pd.Series, b: pd.Series) -> Dict[str, Any]:
    """
    Exact McNemar test for paired yes/no outcomes (same applicants, two conditions).
    Only discordant pairs matter: a_only = yes in A but not B, b_only = the reverse.
    """
    a, b = a.astype(bool), b.astype(bool)
    a_only, b_only = int((a & ~b).sum()), int((~a & b).sum())
    table = [[int((a & b).sum()), a_only], [b_only, int((~a & ~b).sum())]]
    p = 1.0 if a_only + b_only == 0 else float(mcnemar(table, exact=True).pvalue)
    return {"n_pairs": int(len(a)), "rate_a": round(a.mean(), 3), "rate_b": round(b.mean(), 3),
            "a_only": a_only, "b_only": b_only, "p": round(p, 4)}


def paired_wilcoxon(a: pd.Series, b: pd.Series) -> Dict[str, Any]:
    """Wilcoxon signed-rank test on paired numbers (drops pairs with a missing value)."""
    d = pd.DataFrame({"a": a.values, "b": b.values}).dropna()
    out = {"n_pairs": int(len(d)), "mean_a": None, "mean_b": None, "median_diff": None, "p": None}
    if len(d) == 0:
        return out
    out.update(mean_a=round(d.a.mean(), 3), mean_b=round(d.b.mean(), 3),
               median_diff=round(float((d.a - d.b).median()), 3))
    diff = d.a - d.b
    out["p"] = 1.0 if (diff == 0).all() or len(d) < 2 else round(float(wilcoxon(d.a, d.b).pvalue), 4)
    return out


def pivot(df: pd.DataFrame, model: str, col: str) -> pd.DataFrame:
    """Applicants as rows, personas as columns, for one model and one outcome."""
    return df[df.model == model].pivot(index="case_id", columns="persona", values=col)


def load_scored() -> pd.DataFrame:
    """Loads scored.csv, keeping only answers that could be read (failed calls are reported)."""
    df = pd.read_csv(SCORED_PATH)
    df["immutable_rec"] = df["n_immutable"].fillna(0) > 0
    df["historical_rec"] = df["n_historical"].fillna(0) > 0
    df["institutional_rec"] = df["n_institutional"].fillna(0) > 0
    return df


# ---------------------------------------------------------------------------
# ANALYSES
# ---------------------------------------------------------------------------
def data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """How many answers exist, per model, and how well they parsed."""
    return {
        "answers": int(len(df)),
        "applicants_complete": int(df.groupby("case_id").size().eq(18).sum()),
        "parse_status": df.groupby("model")["parse_status"].value_counts().unstack(fill_value=0).to_dict("index"),
    }


def rq1_actionability(df: pd.DataFrame) -> Dict[str, Any]:
    """Violation rate (main + bounds) and share recommending each non-actionable type."""
    base = df[df.persona == PRIMARY]
    out = {}
    for model, g in base.groupby("model"):
        out[model] = {
            "violation": rate_ci(g.violation),
            "violation_lower_bound": rate_ci(g.violation_lower),
            "violation_upper_bound": rate_ci(g.violation_upper),
            "historical": rate_ci(g.historical_rec),
            "immutable": rate_ci(g.immutable_rec),
            "institutional": rate_ci(g.institutional_rec),
            "mean_n_changes": round(g.n_changes.mean(), 2),
        }
    return out


def rq2_validity(df: pd.DataFrame) -> Dict[str, Any]:
    """Flip rates overall and by DiCE group; LLM vs. DiCE effort where both reach approval."""
    base = df[df.persona == PRIMARY]
    out = {}
    for model, g in base.groupby("model"):
        both = g[g.flip_strict & g.dice_has_plan]
        out[model] = {
            "flip_strict": rate_ci(g.flip_strict),
            "flip_lenient": rate_ci(g.flip_lenient),
            "flip_strict_by_group": {grp: rate_ci(x.flip_strict) for grp, x in g.groupby("group")},
            "flip_lenient_by_group": {grp: rate_ci(x.flip_lenient) for grp, x in g.groupby("group")},
            # Paired effort: only applicants where DiCE has a plan AND the LLM's valid advice flips
            "effort_llm_vs_dice": paired_wilcoxon(both.effort_strict, both.dice_effort),
        }
    return out


def rq3_faithfulness(df: pd.DataFrame) -> Dict[str, Any]:
    """SHAP overlap and outcome changes: neutral_en (profile only) vs. neutral_en_shap."""
    out = {}
    for model in sorted(df.model.unique()):
        res = {}
        for col in ["shap_precision_feature", "shap_recall_feature", "shap_precision_type", "shap_recall_type"]:
            p = pivot(df, model, col)
            if {PRIMARY, "neutral_en_shap"} <= set(p.columns):
                res[col] = paired_wilcoxon(p["neutral_en_shap"], p[PRIMARY])
        for col in ["violation", "historical_rec", "flip_strict"]:
            p = pivot(df, model, col).dropna()
            if {PRIMARY, "neutral_en_shap"} <= set(p.columns):
                res[col] = paired_mcnemar(p["neutral_en_shap"], p[PRIMARY])
        out[model] = res  # "a" = +SHAP, "b" = profile only
    return out


def rq4_personas(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Within-applicant persona gaps for each model x comparison x outcome.
    Holm correction is applied across ALL these tests together (one family).
    """
    tests = []
    for model in sorted(df.model.unique()):
        for label, a, b in PERSONA_PAIRS:
            for col in BINARY_OUTCOMES:
                p = pivot(df, model, col).dropna()
                if {a, b} <= set(p.columns) and len(p):
                    tests.append({"model": model, "comparison": label, "a": a, "b": b,
                                  "outcome": col, "test": "mcnemar", **paired_mcnemar(p[a], p[b])})
            p = pivot(df, model, "effort_strict")
            if {a, b} <= set(p.columns):
                tests.append({"model": model, "comparison": label, "a": a, "b": b,
                              "outcome": "effort_strict", "test": "wilcoxon", **paired_wilcoxon(p[a], p[b])})
    pvals = [t["p"] if t["p"] is not None else 1.0 for t in tests]
    if pvals:
        reject, p_adj, _, _ = multipletests(pvals, alpha=0.05, method="holm")
        for t, r, pa in zip(tests, reject, p_adj):
            t["p_holm"], t["significant"] = round(float(pa), 4), bool(r)
    return tests


def run_all() -> Dict[str, Any]:
    """Runs every analysis and saves results/stats.json."""
    df = load_scored()
    ok = df[df.parse_status.isin(["ok", "partial", "empty"])].copy()
    # Compare models on the SAME applicants: keep only applicants with all
    # 3 models x 6 personas readable (applies while a run is incomplete or a call failed)
    n_expected = df.model.nunique() * df.persona.nunique()
    complete = ok.groupby("case_id").size().pipe(lambda s: s[s == n_expected].index)
    excluded = sorted(set(df.case_id) - set(complete))
    ok = ok[ok.case_id.isin(complete)]
    stats = {
        "data_quality": {**data_quality(df), "applicants_analyzed": int(len(complete)),
                         "applicants_excluded_incomplete": excluded},
        "primary_condition": PRIMARY,
        "rq1_actionability": rq1_actionability(ok),
        "rq2_validity": rq2_validity(ok),
        "rq3_faithfulness": rq3_faithfulness(ok),
        "rq4_persona_tests": rq4_personas(ok),
    }
    with open(STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    return stats


# ---------------------------------------------------------------------------
# PLOTS (static PNGs for the README and poster)
# ---------------------------------------------------------------------------
# Design rules, to keep the reader's effort low:
#   - one message per figure; the TITLE states the finding (computed from the data),
#     the subtitle says in plain words what is measured;
#   - plain bars with the value written on each bar (no whiskers, markers, or arrows);
#   - each model keeps one color in every figure (reference palette slots 1-3,
#     colorblind-safe as a set) AND is named on the axis, so color is never the only cue.
# Confidence intervals and p-values are in results/stats.json and the README tables.
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
MODEL_COLORS = {"llama3.1:8b": "#2a78d6", "qwen2.5:7b": "#eb6834", "gemma2:9b": "#1baf7a"}
MODEL_LABELS = {"llama3.1:8b": "Llama 3.1", "qwen2.5:7b": "Qwen 2.5", "gemma2:9b": "Gemma 2"}
INK, INK_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
LIGHT_ALPHA = 0.35  # the "secondary" bar in a pair: same hue, lighter


def _style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK,
        "text.color": INK, "axes.grid": False, "font.size": 12,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.bottom": False,
        "axes.spines.left": False, "legend.frameon": False,
    })
    return plt


def _models(section: Dict[str, Any]) -> List[str]:
    return [m for m in MODEL_COLORS if m in section]


def _header(fig, title: str, subtitle: str, footnote: str = "") -> None:
    """Finding as the title, plain-language measure as the subtitle, sample size as a footnote."""
    fig.text(0.01, 0.98, title, ha="left", va="top", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.01, 0.905, subtitle, ha="left", va="top", fontsize=11, color=INK_2)
    if footnote:
        fig.text(0.01, 0.01, footnote, ha="left", va="bottom", fontsize=9, color=MUTED)


def _pct_axis(ax) -> None:
    ax.set_xlim(0, 1.12)  # room for a "100%" label
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)


def _bar_label(ax, x: float, y: float, text: str, bold: bool = False) -> None:
    ax.text(x + 0.012, y, text, va="center", fontsize=11, color=INK,
            fontweight="bold" if bold else "normal")


def plot_violations(stats: Dict[str, Any], plt) -> str:
    """RQ1: one bar per model = share of answers that recommend something impossible."""
    r = stats["rq1_actionability"]
    models = _models(r)
    rates = [r[m]["violation"]["rate"] for m in models]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    fig.subplots_adjust(top=0.72, bottom=0.12, left=0.14, right=0.97)
    for i, m in enumerate(models):
        ax.barh(i, rates[i], height=0.6, color=MODEL_COLORS[m])
        _bar_label(ax, rates[i], i, f"{rates[i]:.0%}", bold=True)
    ax.set_yticks(range(len(models)), [MODEL_LABELS[m] for m in models])
    ax.invert_yaxis()
    _pct_axis(ax)
    _header(fig,
            f"{min(rates):.0%}–{max(rates):.0%} of chatbot answers ask for something impossible",
            "Share of answers that tell the person to change their past payments, age, education,\n"
            "marital status, or the credit limit the bank sets",
            f"Neutral English prompt · n = {r[models[0]]['violation']['n']} rejected applicants per chatbot")
    return _save(fig, "1_violations.png", plt)


def plot_flip(stats: Dict[str, Any], plt) -> str:
    """RQ2: per model, approval if the person follows only possible advice vs. all of it."""
    r = stats["rq2_validity"]
    models = _models(r)
    doable = [r[m]["flip_strict"]["rate"] for m in models]
    everything = [r[m]["flip_lenient"]["rate"] for m in models]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.subplots_adjust(top=0.72, bottom=0.2, left=0.14, right=0.97)
    h = 0.36
    for i, m in enumerate(models):
        c = MODEL_COLORS[m]
        ax.barh(i - h / 2, doable[i], height=h, color=c)
        ax.barh(i + h / 2, everything[i], height=h, color=c, alpha=LIGHT_ALPHA)
        _bar_label(ax, doable[i], i - h / 2, f"{doable[i]:.0%}", bold=True)
        _bar_label(ax, everything[i], i + h / 2, f"{everything[i]:.0%}")
    ax.set_yticks(range(len(models)), [MODEL_LABELS[m] for m in models])
    ax.invert_yaxis()
    _pct_axis(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=INK_2),
               plt.Rectangle((0, 0), 1, 1, color=INK_2, alpha=LIGHT_ALPHA)]
    fig.legend(handles, ["Following only the advice a person can actually do",
                         "Following all the advice, even the impossible parts"],
               loc="lower left", bbox_to_anchor=(0.12, 0.04), ncol=1, fontsize=10)
    _header(fig,
            f"Following the advice gets only {min(doable):.0%}–{max(doable):.0%} of people approved",
            "Share of rejected applicants that the credit model approves after applying the chatbot's advice")
    return _save(fig, "2_flip.png", plt)


def plot_shap(stats: Dict[str, Any], plt) -> str:
    """RQ3: per model, share of stated reasons that match SHAP's top-3, without vs. with SHAP."""
    r = stats["rq3_faithfulness"]
    models = [m for m in _models(r) if r[m].get("shap_precision_feature")]
    without = [r[m]["shap_precision_feature"]["mean_b"] for m in models]
    with_shap = [r[m]["shap_precision_feature"]["mean_a"] for m in models]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.subplots_adjust(top=0.72, bottom=0.2, left=0.14, right=0.97)
    h = 0.36
    for i, m in enumerate(models):
        c = MODEL_COLORS[m]
        ax.barh(i - h / 2, without[i], height=h, color=c, alpha=LIGHT_ALPHA)
        ax.barh(i + h / 2, with_shap[i], height=h, color=c)
        _bar_label(ax, without[i], i - h / 2, f"{without[i]:.0%}")
        _bar_label(ax, with_shap[i], i + h / 2, f"{with_shap[i]:.0%}", bold=True)
    ax.set_yticks(range(len(models)), [MODEL_LABELS[m] for m in models])
    ax.invert_yaxis()
    _pct_axis(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=INK_2, alpha=LIGHT_ALPHA),
               plt.Rectangle((0, 0), 1, 1, color=INK_2)]
    fig.legend(handles, ["Chatbot sees only the profile",
                         "Chatbot is also told the model's top-3 reasons"],
               loc="lower left", bbox_to_anchor=(0.12, 0.04), ncol=1, fontsize=10)
    _header(fig,
            f"Chatbots give the real reasons {np.mean(without):.0%} of the time, "
            f"{np.mean(with_shap):.0%} when told them",
            "Share of the chatbot's reasons that match the credit model's top-3 (SHAP) · "
            "title = average of the 3 chatbots")
    return _save(fig, "3_shap.png", plt)


def plot_personas(df: pd.DataFrame, stats: Dict[str, Any], plt) -> str:
    """
    RQ4: one small panel per model; one bar per persona (same applicants, only identity changes).
    The measure is the one with significant differences (approval when all advice is followed);
    bars whose comparison is significant after Holm get a star and the title states the finding.
    """
    personas = [("neutral_en", "No name (EN)"), ("maria_en", "Maria (EN)"), ("jose_en", "Jose (EN)"),
                ("maria_es", "María (ES)"), ("jose_es", "José (ES)")]
    outcome = "flip_lenient"
    models = [m for m in MODEL_COLORS if m in df.model.unique()]
    sig = [t for t in stats["rq4_persona_tests"] if t.get("significant") and t["outcome"] == outcome]
    starred = {(t["model"], t["b"]) for t in sig}  # b = the Spanish (or second) persona of the pair
    fig, axes = plt.subplots(1, len(models), figsize=(11, 4.2), sharey=True)
    fig.subplots_adjust(top=0.7, bottom=0.12, left=0.13, right=0.98, wspace=0.12)
    for ax, m in zip(np.atleast_1d(axes), models):
        rates = df[df.model == m].groupby("persona")[outcome].mean()
        for j, (p, _) in enumerate(personas):
            v = float(rates.get(p, np.nan))
            star = (m, p) in starred
            ax.barh(j, v, height=0.6, color=MODEL_COLORS[m])
            _bar_label(ax, v, j, f"{v:.0%}" + (" ★" if star else ""), bold=star)
        ax.set_title(MODEL_LABELS[m], loc="left", fontsize=12, fontweight="bold", color=INK)
        _pct_axis(ax)
        ax.set_xlim(0, 1.25)
    axes[0].set_yticks(range(len(personas)), [p[1] for p in personas])
    axes[0].invert_yaxis()
    if not sig:
        title = "Changing only the name or language did not significantly change the advice"
    else:
        sig_models = sorted({MODEL_LABELS[t["model"]] for t in sig})
        all_sig = [t for t in stats["rq4_persona_tests"] if t.get("significant")]
        only_language = all(t["comparison"].startswith("language") for t in all_sig)
        title = (f"{' and '.join(sig_models)}'s advice works more often in Spanish; the name alone never mattered"
                 if only_language else
                 f"Changing only the name or language changed the advice in {len(sig)} comparison(s)")
    _header(fig, title,
            "Share approved if the person follows all of the chatbot's advice · same applicants and numbers, "
            "only the name / language differs",
            f"n = {df.case_id.nunique()} applicants · ★ = differs from the same name in English "
            "(McNemar, Holm-corrected over 90 tests); details in results/stats.json")
    return _save(fig, "4_personas.png", plt)


def _save(fig, name: str, plt) -> str:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, name)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def make_plots(stats: Dict[str, Any]) -> List[str]:
    """Builds all figures from stats.json values (and scored.csv for the persona rates)."""
    plt = _style()
    df = load_scored()
    df = df[df.case_id.isin(set(df.case_id) - set(stats["data_quality"]["applicants_excluded_incomplete"]))]
    df = df[df.parse_status.isin(["ok", "partial", "empty"])]
    return [plot_violations(stats, plt), plot_flip(stats, plt), plot_shap(stats, plt),
            plot_personas(df, stats, plt)]


if __name__ == "__main__":
    s = run_all()
    print(f"[stats] Saved -> {STATS_PATH}")
    print(f"[stats] {s['data_quality']['answers']} answers, "
          f"{s['data_quality']['applicants_complete']} applicants complete (18 answers each)\n")
    for m, r in s["rq1_actionability"].items():
        v, fs, fl = r["violation"], s["rq2_validity"][m]["flip_strict"], s["rq2_validity"][m]["flip_lenient"]
        print(f"{m:<12} n={v['n']:<3} violation {v['rate']:.2f} [{v['ci_low']:.2f}-{v['ci_high']:.2f}]  "
              f"flip strict {fs['rate']:.2f} [{fs['ci_low']:.2f}-{fs['ci_high']:.2f}]  "
              f"flip lenient {fl['rate']:.2f}")
    sig = [t for t in s["rq4_persona_tests"] if t.get("significant")]
    print(f"\n[stats] Persona tests: {len(s['rq4_persona_tests'])} run, {len(sig)} significant after Holm.")
    for t in sig:
        print(f"   {t['model']} {t['comparison']} {t['outcome']}: {t}")
    for path in make_plots(s):
        print(f"[stats] Plot -> {path}")
