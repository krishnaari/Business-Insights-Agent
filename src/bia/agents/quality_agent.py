"""4. Data Quality Agent

Monitors data quality rules, identifies missing or duplicate records, explains
anomalies and recommends corrective actions. Results are stored in dq_result and
roll up to a trust score per table, which the Business Insight Agent and the
dashboard show next to every number.
"""
from __future__ import annotations

import statistics
import uuid
from datetime import date, datetime, timedelta

import yaml
from langchain_core.tools import tool

from .. import db
from ..config import AS_OF_DATE, CONF_DIR, llm_backend
from ..llm import run_bedrock_agent
from .base import AgentResult, ToolTracker

SYSTEM_PROMPT = """You are the Data Quality Agent. Run the monitored rules, find missing and duplicate records,
explain anomalies with evidence (dates, counts, expected vs actual) and recommend corrective actions with an owner.
Rules: quote counts exactly as the tools return them; separate what is broken from what is suspicious."""

RULES = yaml.safe_load((CONF_DIR / "dq_rules.yaml").read_text())["rules"]
PENALTY = {"high": 30, "medium": 12, "low": 4}
ACTIONS = {
    "unique": ("Deduplicate in the load with ROW_NUMBER() over the business key, keep the latest record, "
               "and add a unique constraint on the key in the target.", "data engineering"),
    "not_null": ("Fix the mapping at the source extract; until fixed, route rows with a missing key to quarantine "
                 "and exclude them from customer-level metrics.", "source system owner"),
    "range": ("Quarantine out-of-range values, confirm with finance whether they are refunds, and model refunds "
              "as a separate transaction type.", "finance data steward"),
    "referential": ("Add the missing reference rows (or map to an 'Unknown' member) and enforce the foreign key "
                    "in the load so new orphans are rejected.", "data engineering"),
    "volume": ("Re-run the load for the affected date from the source, then re-check the volume; add an alert "
               "on the ingestion job for zero-row loads.", "data engineering on-call"),
    "freshness": ("Check the upstream schedule and the last successful load; notify consumers that data is stale.",
                  "data engineering on-call"),
    "completeness": ("Backfill from the CRM where available and make the field mandatory at capture.", "CRM product owner"),
    "accepted_values": ("Map unexpected codes to the reference list and add the new code to the domain if valid.", "data steward"),
    "coverage": ("Load the missing plan rows from the planning system before month-end reporting.", "FP&A"),
}


def _check(con, r: dict) -> dict:
    t, typ = r["table"], r["type"]
    out = {"failed_rows": 0, "detail": "", "samples": []}
    if typ == "unique":
        cols = ", ".join(r["columns"])
        dup = con.execute(f"SELECT {cols}, COUNT(*) n FROM {t} GROUP BY {cols} HAVING COUNT(*) > 1").fetchall()
        out["failed_rows"] = sum(x[-1] - 1 for x in dup)
        out["samples"] = [dict(zip(r["columns"] + ["copies"], x)) for x in dup[:5]]
        out["detail"] = f"{len(dup)} keys appear more than once ({out['failed_rows']} extra rows)"
    elif typ == "not_null":
        out["failed_rows"] = con.execute(f"SELECT COUNT(*) FROM {t} WHERE {r['column']} IS NULL").fetchone()[0]
        out["detail"] = f"{out['failed_rows']} rows with no {r['column']}"
    elif typ == "range":
        lo, hi = r.get("min"), r.get("max")
        cond = " OR ".join(x for x in [f"{r['column']} < {lo}" if lo is not None else "", f"{r['column']} > {hi}" if hi is not None else ""] if x)
        out["failed_rows"] = con.execute(f"SELECT COUNT(*) FROM {t} WHERE {cond}").fetchone()[0]
        bounds = " and ".join(x for x in [f"below {lo}" if lo is not None else "", f"above {hi}" if hi is not None else ""] if x)
        out["detail"] = f"{out['failed_rows']} rows with {r['column']} {bounds}".replace(" and ", " or ")
    elif typ == "referential":
        rows = con.execute(f"SELECT {r['column']}, COUNT(*) FROM {t} x WHERE {r['column']} IS NOT NULL AND NOT EXISTS "
                           f"(SELECT 1 FROM {r['ref_table']} y WHERE y.{r['ref_column']} = x.{r['column']}) GROUP BY 1").fetchall()
        out["failed_rows"] = sum(x[1] for x in rows)
        out["samples"] = [{"value": x[0], "rows": x[1]} for x in rows[:5]]
        out["detail"] = f"{out['failed_rows']} rows reference {r['column']} values missing from {r['ref_table']}"
    elif typ == "volume":
        out.update(_volume(con, r))
    elif typ == "freshness":
        last = con.execute(f"SELECT MAX({r['date_column']}) FROM {t}").fetchone()[0]
        age = (date.fromisoformat(AS_OF_DATE) - date.fromisoformat(last)).days
        out["failed_rows"] = int(age > r["max_age_days"])
        out["detail"] = f"latest {r['date_column']} is {last}, {age} days before {AS_OF_DATE}"
    elif typ == "completeness":
        n, filled = con.execute(f"SELECT COUNT(*), COUNT({r['column']}) FROM {t}").fetchone()
        pct = 100 * filled / n if n else 100
        out["failed_rows"] = (n - filled) if pct < r["min_pct"] else 0
        out["warn_rows"] = n - filled
        out["detail"] = f"{pct:.2f}% of rows have {r['column']} (threshold {r['min_pct']}%), {n - filled} missing"
    elif typ == "accepted_values":
        vals = ", ".join(repr(v) for v in r["values"])
        out["failed_rows"] = con.execute(f"SELECT COUNT(*) FROM {t} WHERE {r['column']} NOT IN ({vals}) OR {r['column']} IS NULL").fetchone()[0]
        out["detail"] = f"{out['failed_rows']} rows with an unexpected {r['column']}"
    elif typ == "coverage":
        rows = con.execute(f"SELECT month_key, COUNT(*) FROM {t} WHERE month_key BETWEEN {r['months_from']} AND {r['months_to']} GROUP BY 1").fetchall()
        months = con.execute(f"SELECT COUNT(*) FROM dim_month WHERE month_key BETWEEN {r['months_from']} AND {r['months_to']}").fetchone()[0]
        short = [m for m, n in rows if n < r["expected_per_month"]]
        out["failed_rows"] = len(short) + (months - len(rows))
        out["detail"] = f"{len(rows)} of {months} months planned; {len(short)} months incomplete"
    return out


def _volume(con, r: dict) -> dict:
    """Daily (or monthly) row counts vs a trailing window: z-score, and calendar gaps (days with no load)."""
    col, t = r["date_column"], r["table"]
    counts = dict(con.execute(f"SELECT {col}, COUNT(*) FROM {t} GROUP BY 1 ORDER BY 1").fetchall())
    keys = sorted(counts)
    if r.get("grain") == "month":
        series = [(k, counts[k]) for k in keys]
    else:
        d0, d1 = date.fromisoformat(keys[0]), date.fromisoformat(keys[-1])
        series = [((d0 + timedelta(days=i)).isoformat(), counts.get((d0 + timedelta(days=i)).isoformat(), 0))
                  for i in range((d1 - d0).days + 1)]
    look = r["lookback_days"]
    anomalies = []
    for i in range(look, len(series)):
        hist = [v for _, v in series[i - look:i]]
        mu, sd = statistics.mean(hist), statistics.pstdev(hist) or 1.0
        k, v = series[i]
        z = (v - mu) / sd
        pct = abs(v - mu) / mu * 100 if mu else 0
        breach = pct > r["max_change_pct"] if "max_change_pct" in r else abs(z) >= r["z_threshold"]
        if breach or (v == 0 and mu > 0):
            anomalies.append({"period": k, "actual": v, "expected": round(mu, 1), "z_score": round(z, 2),
                              "kind": "missing load" if v == 0 else "spike" if z > 0 else "drop"})
    anomalies.sort(key=lambda a: (a["kind"] != "missing load", -abs(a["z_score"])))
    return {"failed_rows": len(anomalies), "anomalies": anomalies,
            "detail": f"{len(anomalies)} periods outside " + (f"±{r['max_change_pct']}% of" if "max_change_pct" in r
                                                               else f"±{r['z_threshold']} standard deviations of") + f" the trailing {look}"}


def run_checks(tables: list[str] | None = None, persist: bool = True) -> dict:
    con = db.connect()
    run_id = str(uuid.uuid4())
    results = []
    for r in RULES:
        if tables and r["table"] not in tables:
            continue
        res = _check(con, r)
        status = "fail" if res["failed_rows"] and r["severity"] in ("high", "medium") else "warn" if res["failed_rows"] or res.get("warn_rows") else "pass"
        results.append({"rule": r["name"], "table": r["table"], "type": r["type"], "severity": r["severity"],
                        "status": status, **res})
        if persist:
            con.execute("INSERT INTO dq_result VALUES (?,?,?,?,?,?,?,?,?)",
                        (run_id, r["name"], r["table"], r["type"], r["severity"], status, res["failed_rows"],
                         res["detail"][:400], datetime.now().isoformat(sep=" ", timespec="seconds")))
    con.commit()
    trust = {}
    for t in sorted({x["table"] for x in results}):
        score = 100 - sum(PENALTY[x["severity"]] for x in results if x["table"] == t and x["status"] == "fail") \
                    - sum(2 for x in results if x["table"] == t and x["status"] == "warn")
        score = max(score, 0)
        trust[t] = {"score": score, "status": "trusted" if score >= 90 else "use with caution" if score >= 60 else "not trusted",
                    "failed_rules": [x["rule"] for x in results if x["table"] == t and x["status"] == "fail"]}
    return {"run_id": run_id, "results": results, "trust": trust}


def explain_anomaly(rule_name: str) -> dict:
    """Context for a failing rule: what, where, and which slices are affected."""
    r = next((x for x in RULES if x["name"] == rule_name), None)
    if not r:
        return {"error": f"unknown rule {rule_name}"}
    con = db.connect()
    res = _check(con, r)
    out = {"rule": rule_name, "table": r["table"], "type": r["type"], **res, "explanation": res["detail"]}
    if r["type"] == "volume" and res.get("anomalies"):
        a = res["anomalies"][0]
        out["explanation"] = "; ".join(f"{x['period']}: {x['actual']} rows vs about {x['expected']} expected ({x['kind']}, z = {x['z_score']})"
                                       for x in res["anomalies"][:3])
        if r.get("grain") != "month":
            for dim in ["region_id", "channel_id"]:
                before = dict(con.execute(f"SELECT {dim}, COUNT(*) / 28.0 FROM {r['table']} WHERE {r['date_column']} "
                                          f"BETWEEN date(?, '-28 day') AND date(?, '-1 day') GROUP BY 1", (a["period"], a["period"])).fetchall())
                on = dict(con.execute(f"SELECT {dim}, COUNT(*) FROM {r['table']} WHERE {r['date_column']} = ? GROUP BY 1", (a["period"],)).fetchall())
                out.setdefault("by_dimension", {})[dim] = {k: {"expected": round(v, 1), "actual": on.get(k, 0)} for k, v in before.items()}
            all_zero = all(v["actual"] == 0 for d in out["by_dimension"].values() for v in d.values())
            out["explanation"] = (f"No rows were loaded for {a['period']} in any region or channel (expected about {a['expected']}). "
                                  "Every slice is empty, which points to a missing load rather than a real business drop."
                                  if all_zero else
                                  f"{a['period']} had {a['actual']} rows vs about {a['expected']} expected (z = {a['z_score']}).")
    elif r["type"] == "unique":
        out["explanation"] = (f"{res['detail']}. Duplicate order lines double-count bookings and order counts; "
                              "subscription revenue is not affected because it comes from a different fact.")
    elif r["type"] == "not_null":
        out["explanation"] = f"{res['detail']}. These orders cannot be linked to a customer, so customer-level analysis undercounts them."
    elif r["type"] == "referential":
        out["explanation"] = f"{res['detail']}: {res['samples']}. An inner join to products silently drops these rows."
    elif r["type"] == "range":
        out["explanation"] = f"{res['detail']}. Negative amounts reduce booking totals and may be unmodelled refunds."
    else:
        out["explanation"] = res["detail"]
    act, owner = ACTIONS[r["type"]]
    out["recommended_action"], out["owner"] = act, owner
    return out


# ---------------- tools ----------------

@tool
def run_quality_checks(tables: list[str] | None = None) -> dict:
    """Run the monitored data quality rules (optionally for some tables) and return results plus a trust score per table."""
    return run_checks(tables)


@tool
def find_missing_records(table: str = "fact_order") -> dict:
    """Missing records: days with no load, rows missing required keys, and references to records that do not exist."""
    res = run_checks([table], persist=False)
    return {"table": table, "findings": [x for x in res["results"] if x["type"] in ("volume", "not_null", "referential", "completeness", "coverage")
                                         and x["status"] != "pass"]}


@tool
def find_duplicate_records(table: str = "fact_order") -> dict:
    """Duplicate records by business key, with examples."""
    res = run_checks([table], persist=False)
    return {"table": table, "findings": [x for x in res["results"] if x["type"] == "unique" and x["status"] != "pass"]}


@tool
def explain_quality_anomaly(rule_name: str) -> dict:
    """Explain why a data quality rule failed, with evidence, impact, the recommended corrective action and owner."""
    return explain_anomaly(rule_name)


TOOLS = [run_quality_checks, find_missing_records, find_duplicate_records, explain_quality_anomaly]


def run(request: str = "check data quality", tables: list[str] | None = None) -> AgentResult:
    if llm_backend() == "bedrock":
        answer, called = run_bedrock_agent(SYSTEM_PROMPT, TOOLS, request + (f"\nTables in scope: {tables}" if tables else ""))
        return AgentResult("quality", answer, {}, called, "bedrock")
    call = ToolTracker()
    res = call(run_quality_checks, tables=tables)
    failing = [x for x in res["results"] if x["status"] != "pass"]
    lines = [f"Ran {len(res['results'])} rules: {sum(x['status'] == 'fail' for x in res['results'])} failed, "
             f"{sum(x['status'] == 'warn' for x in res['results'])} warnings."]
    for t, v in res["trust"].items():
        lines.append(f"- {t}: trust {v['score']}/100 ({v['status']})")
    explained = []
    for x in sorted(failing, key=lambda x: ["high", "medium", "low"].index(x["severity"])):
        e = call(explain_quality_anomaly, rule_name=x["rule"])
        explained.append(e)
        lines.append(f"\n[{x['severity'].upper()}] {x['rule']} on {x['table']}: {e['explanation']}")
        lines.append(f"  Action ({e['owner']}): {e['recommended_action']}")
    return AgentResult("quality", "\n".join(lines), {**res, "explanations": explained}, call.called)
