"""5. Business Insight Agent

Analyzes trends and variances, identifies contributing dimensions, compares
historical performance and generates business explanations.

Every number comes from governed queries built on the semantic model, so an
insight respects the user's role (masking, row filters) and uses the same
metric definitions as the NL-to-SQL Agent. In Bedrock mode the model writes the
narrative from the structured findings; offline, a template does.
"""
from __future__ import annotations

from statistics import mean

from langchain_core.tools import tool

from ..config import LAST_MONTH, llm_backend
from ..llm import run_bedrock_agent
from . import governance_agent
from .base import AgentResult, ToolTracker
from .nl2sql_agent import DIMS, METRICS, QuerySpec, _months_back, build, month_label, resolve

SYSTEM_PROMPT = """You are the Business Insight Agent. Use the tools to analyze trends, variances against budget
and prior periods, contributing dimensions and historical context. Then write a short executive explanation:
headline first, then 3-5 bullets with numbers, then what to check next.
Rules: use only numbers returned by the tools; say "contributed" not "caused"; mention data quality caveats if given."""

RATIOS = {"churn_rate": ("churned", "active_subscribers"), "arpu": ("mrr", "active_subscribers")}
BREAKDOWN_DIMS = ["region", "product_line", "channel", "segment"]
_ROLE = {"role": "analyst"}


def _q(metrics: list[str], dims: list[str], filters: dict, mfrom: int, mto: int) -> list[dict]:
    spec = QuerySpec(metrics, dims, filters or {}, mfrom, mto)
    built = build(spec, limit=500)
    if "error" in built:
        raise ValueError(built["error"])
    return governance_agent.run_governed(_ROLE["role"], built["sql"], agent="insight")["rows"]


def _fmt(metric: str, v) -> str:
    if v is None:
        return "n/a"
    f = METRICS[metric]["format"]
    return (f"-${-v:,.0f}" if v < 0 else f"${v:,.0f}") if f == "currency" else f"{v:.2f}%" if f == "percent" else f"{v:,.0f}"


def _pct(a, b):
    return None if not b else round((a - b) / abs(b) * 100, 1)


def trend(metric: str, filters: dict | None = None, months: int = 22) -> dict:
    rows = _q([metric], ["month"], filters, _months_back(LAST_MONTH, months), LAST_MONTH)
    series = [{"month": r["month"][:7], "value": r[metric]} for r in rows]
    vals = [s["value"] or 0 for s in series]
    last12 = vals[-12:]
    n = len(last12)
    xbar, ybar = (n - 1) / 2, mean(last12)
    slope = sum((i - xbar) * (y - ybar) for i, y in enumerate(last12)) / (sum((i - xbar) ** 2 for i in range(n)) or 1)
    out = {"metric": metric, "label": METRICS[metric]["label"], "filters": filters or {}, "series": series,
           "latest": {"month": series[-1]["month"], "value": vals[-1]},
           "mom_pct": _pct(vals[-1], vals[-2]) if len(vals) > 1 else None,
           "yoy_pct": _pct(vals[-1], vals[-13]) if len(vals) > 12 else None,
           "last3_vs_prior3_pct": _pct(mean(vals[-3:]), mean(vals[-6:-3])) if len(vals) >= 6 else None,
           "slope_pct_per_month": round(slope / ybar * 100, 2) if ybar else None}
    s = out["slope_pct_per_month"] or 0
    out["direction"] = "rising" if s > 0.5 else "falling" if s < -0.5 else "flat"
    return out


def history(metric: str, filters: dict | None = None) -> dict:
    t = trend(metric, filters)
    vals = [s["value"] or 0 for s in t["series"]]
    cur = vals[-1]
    higher = [s for s in t["series"][:-1] if (s["value"] or 0) >= cur]
    return {"metric": metric, "latest": t["latest"], "same_month_last_year": t["series"][-13] if len(vals) > 12 else None,
            "yoy_pct": t["yoy_pct"], "trailing_12m_avg": round(mean(vals[-13:-1]), 2),
            "vs_trailing_avg_pct": _pct(cur, mean(vals[-13:-1])),
            "rank_in_history": sorted(vals, reverse=True).index(cur) + 1, "months_of_history": len(vals),
            "record": "highest on record" if not higher else ("lowest on record" if cur <= min(vals) else
                       f"highest since {higher[-1]['month']}" if cur > mean(vals) else f"lowest since {min((s for s in t['series'][:-1] if (s['value'] or 0) <= cur), key=lambda s: s['month'], default={'month': 'start'})['month']}")}


def variance(metric: str = "mrr", against: str = "budget", dimension: str = "product_line", filters: dict | None = None,
             month_from: int | None = None, month_to: int = LAST_MONTH) -> dict:
    mfrom = month_from or (LAST_MONTH // 100) * 100 + 1
    if against == "budget":
        rows = _q(["mrr", "budget_mrr"], [dimension], filters, mfrom, month_to)
        items = [{"member": r[DIMS[dimension]["label"].lower().replace(" ", "_")], "actual": r["mrr"], "comparison": r["budget_mrr"]} for r in rows]
        comp_label = "budget"
    else:
        span = (month_to // 100 * 12 + month_to % 100) - (mfrom // 100 * 12 + mfrom % 100) + 1
        pfrom, pto = (_months_back(mfrom, 13), _months_back(month_to, 13)) if against == "prior_year" else \
            (_months_back(mfrom, span + 1), _months_back(mfrom, 2))
        col = DIMS[dimension]["label"].lower().replace(" ", "_")
        cur = {r[col]: r[metric] for r in _q([metric], [dimension], filters, mfrom, month_to)}
        prev = {r[col]: r[metric] for r in _q([metric], [dimension], filters, pfrom, pto)}
        items = [{"member": k, "actual": cur.get(k), "comparison": prev.get(k)} for k in sorted(set(cur) | set(prev))]
        comp_label = "same period last year" if against == "prior_year" else "prior period"
    for i in items:
        i["variance"] = round((i["actual"] or 0) - (i["comparison"] or 0), 2)
        i["variance_pct"] = _pct(i["actual"] or 0, i["comparison"] or 0)
    items.sort(key=lambda i: i["variance"])
    tot_a, tot_c = sum(i["actual"] or 0 for i in items), sum(i["comparison"] or 0 for i in items)
    return {"metric": "mrr" if against == "budget" else metric, "against": comp_label, "dimension": dimension,
            "period": f"{month_label(mfrom)} – {month_label(month_to)}", "items": items,
            "total": {"actual": round(tot_a, 2), "comparison": round(tot_c, 2), "variance": round(tot_a - tot_c, 2),
                      "variance_pct": _pct(tot_a, tot_c)}}


def contributors(metric: str, filters: dict | None = None, month: int = LAST_MONTH, window: int = 3,
                 dims: list[str] | None = None, drill: bool = True, compare: str = "prior_period") -> dict:
    """Which dimension members explain the change between the latest `window` months and a baseline:
    the `window` months before (compare="prior_period") or the same months a year earlier (compare="prior_year").

    Each member's contribution is its change (for ratios: excess events vs its own baseline rate).
    A dimension "explains" the change when contributions are out of proportion to member size,
    so a big member that simply moves with the total is not reported as the driver.
    """
    cfrom = _months_back(month, window)
    if compare == "prior_year":
        bfrom, bto = _months_back(month, window + 12), _months_back(month, 13)
    else:
        bfrom, bto = _months_back(month, 2 * window), _months_back(month, window + 1)
    filters = filters or {}
    results = []
    for d in dims or BREAKDOWN_DIMS:
        if d in filters:
            continue
        col = DIMS[d]["label"].lower().replace(" ", "_")
        try:
            if metric in RATIOS:
                num, den = RATIOS[metric]
                cur = {r[col]: r for r in _q([num, den], [d], filters, cfrom, month)}
                base = {r[col]: r for r in _q([num, den], [d], filters, bfrom, bto)}
                scale = 100 if metric == "churn_rate" else 1
                members = []
                for k, c in cur.items():
                    b = base.get(k) or {num: 0, den: 1}
                    base_rate = (b[num] or 0) / (b[den] or 1)
                    members.append({"member": k, "size": c[den] or 0,
                                    "current": round(scale * (c[num] or 0) / (c[den] or 1), 2), "baseline": round(scale * base_rate, 2),
                                    "contribution": round(((c[num] or 0) - (c[den] or 0) * base_rate) / window, 2)})
            else:
                cur = {r[col]: (r[metric] or 0) / window for r in _q([metric], [d], filters, cfrom, month)}
                base = {r[col]: (r[metric] or 0) / window for r in _q([metric], [d], filters, bfrom, bto)}
                members = [{"member": k, "size": base.get(k, 0), "current": round(cur.get(k, 0), 2), "baseline": round(base.get(k, 0), 2),
                            "contribution": round(cur.get(k, 0) - base.get(k, 0), 2)} for k in sorted(set(cur) | set(base))]
        except (governance_agent.AccessDenied, ValueError):
            continue
        total = sum(m["contribution"] for m in members)
        size_total = sum(abs(m["size"]) for m in members) or 1
        abs_total = sum(abs(m["contribution"]) for m in members) or 1
        sign = 1 if total >= 0 else -1
        for m in members:
            m["share_of_change_pct"] = round(m["contribution"] / total * 100, 1) if total and 0 <= m["contribution"] / total <= 1.5 else None
            m["disproportion"] = round(sign * m["contribution"] / abs_total - abs(m["size"]) / size_total, 3)
            m.pop("size")
        members.sort(key=lambda m: -m["disproportion"])
        results.append({"dimension": d, "label": DIMS[d]["label"], "members": members, "total_change": round(total, 2),
                        "explanatory_power": members[0]["disproportion"] if members else 0})
    results.sort(key=lambda r: -r["explanatory_power"])
    drill_out = None
    if drill and results and results[0]["members"] and results[0]["explanatory_power"] > 0.1:
        top = results[0]
        f2 = {**filters, top["dimension"]: [top["members"][0]["member"]]}
        sub = contributors(metric, f2, month, window, [d for d in BREAKDOWN_DIMS if d not in f2], drill=False,
                           compare=compare)["by_dimension"]
        if sub and sub[0]["explanatory_power"] > 0.1:
            drill_out = {"within": f2, "dimension": sub[0]["dimension"], "top_member": sub[0]["members"][0]}
    return {"metric": metric, "current_period": f"{month_label(cfrom)} – {month_label(month)}",
            "baseline": f"{month_label(bfrom)} – {month_label(bto)}", "compare": compare,
            "by_dimension": results, "drill_down": drill_out}


def explain(metric: str, t: dict, h: dict, c: dict, v: dict | None, dq_caveats: list[str] | None = None) -> dict:
    lab = METRICS[metric]["label"]
    filt = "; ".join(f"{DIMS[d]['label']} {', '.join(x)}" for d, x in t["filters"].items())
    headline = (f"{lab}{' (' + filt + ')' if filt else ''} is {_fmt(metric, t['latest']['value'])} in {month_label(int(t['latest']['month'].replace('-', '')))}, "
                f"{t['direction']} over the last 12 months ({t['slope_pct_per_month']:+.2f}% a month).")
    bullets = []
    if t["mom_pct"] is not None:
        bullets.append(f"Month over month {t['mom_pct']:+.1f}%; year over year {t['yoy_pct']:+.1f}%." if t["yoy_pct"] is not None
                       else f"Month over month {t['mom_pct']:+.1f}%.")
    bullets.append(f"Versus the trailing 12-month average: {h['vs_trailing_avg_pct']:+.1f}% ({h['record']}).")
    if c["by_dimension"]:
        top = c["by_dimension"][0]
        m0 = top["members"][0]
        share = f", {m0['share_of_change_pct']:.0f}% of the change" if m0["share_of_change_pct"] is not None else ""
        unit = "monthly average, " if metric not in RATIOS else ""
        if top["explanatory_power"] > 0.1:
            bullets.append(f"Main contributor ({c['current_period']} vs {c['baseline']}, {unit}by {top['label'].lower()}): "
                           f"{m0['member']} {_fmt(metric, m0['baseline'])} → {_fmt(metric, m0['current'])}{share}.")
        else:
            bullets.append(f"The change ({c['current_period']} vs {c['baseline']}) is spread evenly; no single region, "
                           "product line, channel or segment stands out.")
        if c["drill_down"]:
            dd = c["drill_down"]
            bullets.append(f"Within {', '.join(f'{DIMS[k]['label']} {v[0]}' for k, v in dd['within'].items())}, "
                           f"the change is concentrated in {DIMS[dd['dimension']]['label']} {dd['top_member']['member']} "
                           f"({_fmt(metric, dd['top_member']['baseline'])} → {_fmt(metric, dd['top_member']['current'])}).")
    if v:
        worst = v["items"][0]
        bullets.append(f"Against {v['against']} ({v['period']}): total {v['total']['variance_pct']:+.1f}%; "
                       f"largest gap {worst['member']} {worst['variance_pct']:+.1f}% ({_fmt('mrr', worst['variance'])}).")
    for cav in dq_caveats or []:
        bullets.append(f"Data quality: {cav}")
    nxt = "Check whether the top contributor's change is a business event (pricing, competitor, launch) before acting."
    return {"headline": headline, "bullets": bullets, "next_step": nxt}


# ---------------- tools ----------------

@tool
def analyze_trend(metric: str, filters: dict | None = None) -> dict:
    """Monthly trend for a semantic-model metric: series, MoM, YoY, 3 vs prior 3 months, slope and direction."""
    return trend(metric, filters)


@tool
def analyze_variance(metric: str = "mrr", against: str = "budget", dimension: str = "product_line",
                     filters: dict | None = None) -> dict:
    """Variance year to date against 'budget', 'prior_period' or 'prior_year', broken down by a dimension."""
    return variance(metric, against, dimension, filters)


@tool
def find_contributing_dimensions(metric: str, filters: dict | None = None, compare: str = "prior_period") -> dict:
    """Which regions, product lines, channels or segments explain the change in the latest 3 months, compared with the
    3 months before (compare="prior_period") or the same 3 months last year (compare="prior_year"). Drills one level down."""
    return contributors(metric, filters, compare=compare)


@tool
def compare_history(metric: str, filters: dict | None = None) -> dict:
    """Latest month vs same month last year, trailing 12-month average, and rank in history."""
    return history(metric, filters)


TOOLS = [analyze_trend, analyze_variance, find_contributing_dimensions, compare_history]


def run(question: str, role: str = "analyst", dq_caveats: list[str] | None = None) -> AgentResult:
    _ROLE["role"] = role
    if llm_backend() == "bedrock":
        answer, called = run_bedrock_agent(SYSTEM_PROMPT, TOOLS, f"User role: {role}\nQuestion: {question}"
                                           + (f"\nData quality caveats: {dq_caveats}" if dq_caveats else ""))
        return AgentResult("insight", answer, {}, called, "bedrock")
    call = ToolTracker()
    spec = resolve(question)
    metric = next((m for m in spec.metrics if METRICS[m]["fact"] == "fact_subscription_monthly"), "mrr")
    filters = {k: v for k, v in spec.filters.items()}
    try:
        t = call(analyze_trend, metric=metric, filters=filters)
        h = call(compare_history, metric=metric, filters=filters)
        yoy = any(w in question.lower() for w in ["vs last year", "versus last year", "year over year", "yoy", "than last year",
                                                   "compared to last year", "same period last year"])
        c = call(find_contributing_dimensions, metric=metric, filters=filters, compare="prior_year" if yoy else "prior_period")
        v = None
        if metric == "mrr" and "segment" not in filters:
            v = call(analyze_variance, metric="mrr", against="budget",
                     dimension="product_line" if "product_line" not in filters else "region",
                     filters={k: x for k, x in filters.items() if k in ("region", "product_line")})
    except governance_agent.AccessDenied as e:
        return AgentResult("insight", f"Access denied for role '{role}': {e}.", {}, call.called)
    story = explain(metric, t, h, c, v, dq_caveats)
    text = story["headline"] + "\n" + "\n".join(f"- {b}" for b in story["bullets"]) + f"\nNext: {story['next_step']}"
    return AgentResult("insight", text, {"metric": metric, "filters": filters, "trend": t, "history": h,
                                         "contributors": c, "variance": v, "story": story}, call.called)
