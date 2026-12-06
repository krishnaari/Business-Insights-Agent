"""3. Natural Language to SQL Agent

Understands business terminology (through the semantic model), identifies the
right tables and metrics, generates optimized SQL, executes it through governed
access and explains the result.

SQL is composed from governed metric definitions, not free-typed:
  * only the joins the question needs (join path from the Schema Agent),
  * time filters on the fact's integer month_key (index-friendly, no functions on columns),
  * dimension filters pushed down to the fact's foreign keys where possible,
  * metrics from two facts (e.g. actual vs budget) are aggregated separately in CTEs
    and joined on the shared dimensions, so neither fact is fanned out,
  * explicit column lists, GROUP BY, ORDER BY and a LIMIT.
In Bedrock mode the model may also draft its own SQL, but it must pass `validate_sql`
and runs only through `governed_query`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import yaml
from langchain_core.tools import tool

from .. import db
from ..config import CONF_DIR, LAST_MONTH, llm_backend
from ..llm import run_bedrock_agent
from . import governance_agent, schema_agent
from .base import AgentResult, ToolTracker

SYSTEM_PROMPT = """You are the Natural Language to SQL Agent for business users.
Steps: resolve business terms with resolve_business_terms, build SQL with build_sql (preferred) or draft your
own, check it with validate_sql, run it with execute_governed_sql, then explain the result in plain English.
Rules: use only metrics defined in the semantic model; never bypass governed execution; state the time range,
filters and any masking or row filters that applied; show the SQL."""

MODEL = yaml.safe_load((CONF_DIR / "semantic_model.yaml").read_text())
METRICS, DIMS, TIME = MODEL["metrics"], MODEL["dimensions"], MODEL["time_phrases"]
ALIASES = {"dim_month": "m", "dim_region": "r", "dim_product": "p", "dim_channel": "c", "dim_customer": "cu"}
FK = {"dim_month": "month_key", "dim_region": "region_id", "dim_product": "product_id",
      "dim_channel": "channel_id", "dim_customer": "customer_id"}
DIRECT = {("fact_budget", "product_line"): "f.product_line"}     # dimension stored on the fact itself
PUSHDOWN = {"region": ("region_id", "dim_region", "region_name"), "channel": ("channel_id", "dim_channel", "channel_name")}


@dataclass
class QuerySpec:
    metrics: list[str] = field(default_factory=list)
    dimensions: list[str] = field(default_factory=list)
    filters: dict[str, list[str]] = field(default_factory=dict)
    month_from: int = 0
    month_to: int = LAST_MONTH
    top_n: int | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self):
        return self.__dict__.copy()


def _months_back(mk: int, n: int) -> int:
    y, m = divmod(mk, 100)
    total = y * 12 + (m - 1) - (n - 1)
    return (total // 12) * 100 + total % 12 + 1


def _has(text: str, phrase: str) -> bool:
    return re.search(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", text) is not None


def resolve(question: str) -> QuerySpec:
    q = " " + question.lower() + " "
    spec = QuerySpec()
    # metrics: longest synonym first, so "churn rate" wins over "churn"
    syn = sorted(((s, k) for k, m in METRICS.items() for s in m["synonyms"] + [k]), key=lambda x: -len(x[0]))
    taken = q
    for s, k in syn:
        if _has(taken, s) and k not in spec.metrics:
            spec.metrics.append(k)
            taken = taken.replace(s, " " * len(s))
    if not spec.metrics:
        spec.metrics = ["mrr"]
        spec.notes.append("no metric named; defaulted to monthly recurring revenue")
    if any(_has(q, w) for w in ["vs budget", "versus budget", "against budget", "to budget", "vs plan", "against plan"]) \
            and "budget_mrr" not in spec.metrics:
        spec.metrics.append("budget_mrr")
    # filters: dimension values mentioned in the question
    for d, spec_d in DIMS.items():
        for v in spec_d.get("values", []):
            if _has(q, v.lower()):
                spec.filters.setdefault(d, []).append(v)
    # dimensions: "by X", or trend words
    for d, spec_d in sorted(DIMS.items(), key=lambda x: -max(len(s) for s in x[1]["synonyms"])):
        for s in spec_d["synonyms"]:
            if (s.startswith("by ") and _has(q, s)) or _has(q, f"by {s}") or _has(q, f"per {s}") or _has(q, f"each {s}") \
                    or (d in ("month",) and _has(q, s)) or (d in ("quarter", "year") and _has(q, s) and s.endswith("ly")):
                if d not in spec.dimensions and not (d in spec.filters and not _has(q, f"by {s}")):
                    spec.dimensions.append(d)
                break
    if m := re.search(r"\btop\s+\d+\s+([a-z ]+?)\s+(?:by|for|in|with)\b", q):
        for d, spec_d in DIMS.items():
            word = m.group(1).strip()
            if any(word in (s, s + "s", d, d + "s") for s in spec_d["synonyms"]) and d not in spec.dimensions:
                spec.dimensions.append(d)
    if any(_has(q, w) for w in ["trend", "over time", "monthly", "month over month", "history"]) and "month" not in spec.dimensions:
        spec.dimensions.insert(0, "month")
    # time range
    spec.month_from = _months_back(LAST_MONTH, 12)
    for phrase, t in sorted(TIME.items(), key=lambda x: -len(x[0])):
        if _has(q, phrase):
            spec.month_from = (LAST_MONTH // 100) * 100 + 1 if t.get("ytd") else _months_back(LAST_MONTH, t["months"])
            break
    else:
        if m := re.search(r"\b(20\d\d)-?q([1-4])\b|\bq([1-4])\s*(20\d\d)\b", q):
            y, qn = (int(m.group(1)), int(m.group(2))) if m.group(1) else (int(m.group(4)), int(m.group(3)))
            spec.month_from, spec.month_to = y * 100 + 3 * qn - 2, y * 100 + 3 * qn
        elif m := re.search(r"\b(?:in|for|during)\s+(20\d\d)\b", q):
            y = int(m.group(1))
            spec.month_from, spec.month_to = y * 100 + 1, min(y * 100 + 12, LAST_MONTH)
        elif any(_has(q, w) for w in ["last month", "latest month", "this month", "october"]):
            spec.month_from = LAST_MONTH
        elif any(_has(q, w) for w in ["all time", "since 2025", "full history"]):
            spec.month_from = 202501
        else:
            spec.notes.append("no time range named; used the last 12 months")
    # a single-month window ("last month") is a time filter, not a month breakdown
    if spec.month_from == spec.month_to and "month" in spec.dimensions and not any(
            _has(q, w) for w in ["trend", "over time", "monthly", "by month", "per month", "each month"]):
        spec.dimensions.remove("month")
    if m := re.search(r"\btop\s+(\d+)\b", q):
        spec.top_n = int(m.group(1))
    # semi-additive metrics (a subscriber count) are point-in-time: without a month breakdown use the latest month
    if "month" not in spec.dimensions and any(METRICS[k].get("semi_additive") for k in spec.metrics) \
            and spec.month_from != spec.month_to:
        spec.month_from = spec.month_to
        spec.notes.append(f"subscriber counts are point-in-time, so the latest month in range ({month_label(spec.month_to)}) is used")
    return spec


def month_label(mk: int) -> str:
    import calendar
    return f"{calendar.month_abbr[mk % 100]} {mk // 100}"


def period_label(a: int, b: int) -> str:
    return month_label(a) if a == b else f"{month_label(a)} – {month_label(b)}"


def build(spec: QuerySpec, limit: int = 200) -> dict:
    """Compose optimized SQL from the spec. Returns sql, tables used and the reasoning for each choice."""
    facts: dict[str, list[str]] = {}
    for k in spec.metrics:
        facts.setdefault(METRICS[k]["fact"], []).append(k)
    for fact in facts:
        for d in spec.dimensions + list(spec.filters):
            if DIMS[d]["table"] == "dim_customer" and fact != "fact_subscription_monthly" and (fact, d) not in DIRECT:
                return {"error": f"{DIMS[d]['label']} is not available for {fact}"}
            if fact == "fact_budget" and d in ("product", "channel", "segment"):
                return {"error": f"the budget is planned by month, region and product line, not by {DIMS[d]['label'].lower()}"}
    con = db.connect()
    parts, reasons, tables_used = [], [], set()
    dim_cols = [DIMS[d]["label"].lower().replace(" ", "_") for d in spec.dimensions]
    for i, (fact, metrics) in enumerate(facts.items()):
        need = []
        for d in spec.dimensions:
            if (fact, d) not in DIRECT and DIMS[d]["table"] not in need:
                need.append(DIMS[d]["table"])
        where = [f"f.month_key BETWEEN {spec.month_from} AND {spec.month_to}"]
        for d, vals in spec.filters.items():
            if (fact, d) in DIRECT:
                where.append(f"{DIRECT[(fact, d)]} IN ({', '.join(repr(v) for v in vals)})")
            elif d in PUSHDOWN:
                key, tbl, col = PUSHDOWN[d]
                ids = [r[0] for r in con.execute(f"SELECT {key} FROM {tbl} WHERE {col} IN ({','.join('?' * len(vals))})", vals)]
                where.append(f"f.{key} IN ({', '.join(repr(x) for x in ids)})")
                reasons.append(f"{DIMS[d]['label']} filter pushed down to f.{key} (no join needed)")
            else:
                if DIMS[d]["table"] not in need:
                    need.append(DIMS[d]["table"])
                where.append(f"{ALIASES[DIMS[d]['table']]}.{DIMS[d]['column']} IN ({', '.join(repr(v) for v in vals)})")
        jp = schema_agent.join_path([fact] + need) if need else {"joins": []}
        joins = []
        for j in jp["joins"]:
            a = ALIASES[j["table"]]
            joins.append(f"{j['join_type']} {j['table']} {a} ON {a}.{FK[j['table']]} = f.{FK[j['table']]}")
        tables_used |= {fact, *need}
        sel = [f"{DIRECT.get((fact, d)) or ALIASES[DIMS[d]['table']] + '.' + DIMS[d]['column']} AS {c}"
               for d, c in zip(spec.dimensions, dim_cols)]
        sel += [f"{METRICS[k]['expr']} AS {k}" for k in metrics]
        body = f"SELECT {', '.join(sel)}\nFROM {fact} f" + ("\n" + "\n".join(joins) if joins else "") + \
               f"\nWHERE {' AND '.join(where)}" + (f"\nGROUP BY {', '.join(str(n + 1) for n in range(len(dim_cols)))}" if dim_cols else "")
        parts.append((f"q{i}", body, metrics))
        if not need:
            reasons.append(f"{fact}: no dimension joins needed")
        else:
            reasons.append(f"{fact}: joins {', '.join(need)} only")
    reasons.append(f"time filter on f.month_key {spec.month_from}-{spec.month_to} uses the month index")
    order_metric = spec.metrics[0]
    if len(parts) == 1:
        sql = parts[0][1]
    else:
        ctes = ",\n".join(f"{name} AS (\n{body}\n)" for name, body, _ in parts)
        cols = [f"q0.{c}" for c in dim_cols] + [f"{name}.{k}" for name, _, ms in parts for k in ms]
        on = " AND ".join(f"q0.{c} = {name}.{c}" for name, _, _ in parts[1:] for c in dim_cols) or "1 = 1"
        joins = "\n".join(f"FULL OUTER JOIN {name} ON {on}" if False else f"LEFT JOIN {name} ON {on}" for name, _, _ in parts[1:])
        sql = f"WITH {ctes}\nSELECT {', '.join(cols)}\nFROM q0\n{joins}"
        if "budget_mrr" in spec.metrics and "mrr" in spec.metrics:
            src = {k: name for name, _, ms in parts for k in ms}
            a, b = src["mrr"], src["budget_mrr"]
            sql = sql.replace("\nFROM q0", f",\n       ROUND(100.0 * ({a}.mrr - {b}.budget_mrr) / NULLIF({b}.budget_mrr, 0), 2) AS variance_pct\nFROM q0")
        reasons.append("metrics from different facts aggregated in separate CTEs, then joined (no fan-out)")
    if "month" in spec.dimensions and not spec.top_n:
        sql += "\nORDER BY 1"
    elif dim_cols:
        sql += f"\nORDER BY {order_metric} DESC"
    sql += f"\nLIMIT {spec.top_n or limit}"
    return {"sql": sql, "tables": sorted(tables_used), "optimizations": reasons}


def validate(sql: str) -> dict:
    try:
        s = governance_agent._check_sql(sql)
        plan = [r[3] for r in db.connect().execute(f"EXPLAIN QUERY PLAN {s}").fetchall()]
    except Exception as e:
        return {"valid": False, "error": str(e)}
    return {"valid": True, "plan": plan, "uses_index": any("INDEX" in p for p in plan),
            "full_scans": [p for p in plan if p.startswith("SCAN") and "INDEX" not in p]}


def explain(spec: QuerySpec, result: dict) -> str:
    rows, cols = result["rows"], result["columns"]
    if not rows:
        return "The query returned no rows for that selection."
    m = spec.metrics[0]
    fmt = METRICS[m]["format"]

    def f(v):
        if v is None:
            return "n/a"
        return (f"-${-v:,.0f}" if v < 0 else f"${v:,.0f}") if fmt == "currency" else f"{v:.2f}%" if fmt == "percent" else f"{v:,.0f}"
    period = period_label(spec.month_from, spec.month_to)
    filt = "; ".join(f"{DIMS[d]['label']} = {', '.join(v)}" for d, v in spec.filters.items())
    head = f"{METRICS[m]['label']} for {period}" + (f" ({filt})" if filt else "")
    if len(rows) == 1 and not spec.dimensions:
        out = f"{head}: {f(rows[0][m])}."
        if "budget_mrr" in rows[0] and m == "mrr":
            out += f" Budget {f(rows[0]['budget_mrr'])}, variance {rows[0].get('variance_pct')}%."
        return out
    if "month" in spec.dimensions and len(spec.dimensions) == 1:
        first, last = rows[0][m], rows[-1][m]
        chg = (last - first) / first * 100 if first else 0
        peak = max(rows, key=lambda r: r[m] or 0)
        return (f"{head}: {f(first)} in {rows[0]['month'][:7]} to {f(last)} in {rows[-1]['month'][:7]} "
                f"({chg:+.1f}%). Peak {f(peak[m])} in {peak['month'][:7]}.")
    dim = cols[0]
    ranked = sorted(rows, key=lambda r: r[m] or 0, reverse=True)
    total = sum(r[m] or 0 for r in rows) if METRICS[m].get("additive", True) else None
    lines = [f"{head}, by {dim.replace('_', ' ')}:"]
    for r in ranked[:5]:
        share = f" ({(r[m] or 0) / total * 100:.0f}% of {'shown' if spec.top_n else 'total'})" if total else ""
        extra = f", budget {f(r['budget_mrr'])}, variance {r['variance_pct']}%" if "variance_pct" in r else ""
        lines.append(f"- {' / '.join(str(r[c]) for c in cols[:len(spec.dimensions)])}: {f(r[m])}{share}{extra}")
    return "\n".join(lines)


# ---------------- tools ----------------

@tool
def resolve_business_terms(question: str) -> dict:
    """Map business language to governed metrics, dimensions, filters and a time range."""
    spec = resolve(question)
    return {**spec.to_dict(), "metric_definitions": {k: METRICS[k]["expr"] for k in spec.metrics}}


@tool
def build_sql(metrics: list[str], dimensions: list[str] | None = None, filters: dict | None = None,
              month_from: int = 0, month_to: int = LAST_MONTH, top_n: int | None = None) -> dict:
    """Generate optimized SQL from semantic-model metric and dimension names."""
    spec = QuerySpec(metrics, dimensions or [], filters or {}, month_from or _months_back(LAST_MONTH, 12), month_to, top_n)
    return build(spec)


@tool
def validate_sql(sql: str) -> dict:
    """Check a query is a single read-only SELECT and return its execution plan."""
    return validate(sql)


@tool
def execute_governed_sql(role: str, sql: str) -> dict:
    """Execute SQL as the user's role through the Data Governance Agent (masking, row filters, audit)."""
    try:
        return governance_agent.run_governed(role, sql, agent="nl2sql")
    except governance_agent.AccessDenied as e:
        return {"decision": "denied", "reason": str(e)}


TOOLS = [resolve_business_terms, build_sql, validate_sql, execute_governed_sql]


def run(question: str, role: str = "analyst") -> AgentResult:
    if llm_backend() == "bedrock":
        answer, called = run_bedrock_agent(SYSTEM_PROMPT, TOOLS, f"User role: {role}\nQuestion: {question}")
        return AgentResult("nl2sql", answer, {}, called, "bedrock")
    call = ToolTracker()
    terms = call(resolve_business_terms, question=question)
    spec = QuerySpec(terms["metrics"], terms["dimensions"], terms["filters"], terms["month_from"], terms["month_to"],
                     terms["top_n"], terms["notes"])
    built = call(build_sql, metrics=spec.metrics, dimensions=spec.dimensions, filters=spec.filters,
                 month_from=spec.month_from, month_to=spec.month_to, top_n=spec.top_n)
    if "error" in built:
        return AgentResult("nl2sql", f"Cannot answer as asked: {built['error']}.", {"spec": spec.to_dict()}, call.called)
    check = call(validate_sql, sql=built["sql"])
    res = call(execute_governed_sql, role=role, sql=built["sql"])
    data = {"spec": spec.to_dict(), "sql": built["sql"], "tables": built["tables"], "optimizations": built["optimizations"],
            "plan": check.get("plan"), "result": res}
    if res.get("decision") == "denied":
        return AgentResult("nl2sql", f"Access denied for role '{role}': {res['reason']}.", data, call.called)
    text = explain(spec, res)
    gov = []
    if res["masked_columns"]:
        gov.append(f"masked: {', '.join(res['masked_columns'])}")
    if res["row_filters"]:
        gov.append("row filters: " + "; ".join(f"{t} where {p}" for t, p in res["row_filters"].items()))
    notes = spec.notes + gov
    answer = text + ("\n" + "\n".join(f"Note: {n}." for n in notes) if notes else "") + f"\n\nSQL:\n{built['sql']}"
    return AgentResult("nl2sql", answer, data, call.called)
