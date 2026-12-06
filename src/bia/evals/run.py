"""Evaluation harness: scores each sub-agent against golden cases and enforces a quality gate.

    python -m bia.evals.run            # prints a scorecard, writes reports/eval_report.json, exits 1 below the gate

Checks are deterministic (execution accuracy, policy decisions, planted-defect recall,
planted-story detection), so the same harness grades the offline planner and the
Bedrock-driven agents. In Bedrock mode the NL to SQL and Insight cases still compare
the tool outputs that the model chose to call.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml

from .. import db
from ..agents import governance_agent, insight_agent, nl2sql_agent, quality_agent, schema_agent
from ..config import REPORTS_DIR, ROOT

CASES = ROOT / "evals" / "cases.yaml"


# ---------------- helpers ----------------

def _norm_rows(rows) -> list[tuple]:
    out = []
    for r in rows:
        vals = list(r.values()) if isinstance(r, dict) else list(r)
        out.append(tuple(round(float(v), 2) if isinstance(v, (int, float)) else str(v) for v in vals))
    return sorted(out, key=lambda t: tuple(str(x) for x in t))


def _close(a: tuple, b: tuple, tol_pct: float) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(x, float) and isinstance(y, float):
            if abs(x - y) > max(0.011, abs(y) * tol_pct / 100):
                return False
        elif x != y:
            return False
    return True


def _numeric_cols(rows: list[tuple]) -> list[tuple]:
    return [tuple(v for v in r if isinstance(v, float)) for r in rows]


# ---------------- per-agent graders ----------------

def eval_schema(c: dict) -> tuple[bool, str]:
    if c["check"] == "primary_key":
        pk = schema_agent.describe_table.invoke({"table": c["table"]})["primary_key"]
        return pk == c["expect"], f"pk={pk}"
    if c["check"] == "relationship":
        ft, fc = c["from"].split(".")
        tt, tc = c["to"].split(".")
        rels = schema_agent.relationships()
        hit = [r for r in rels if (r["from_table"], r["from_column"], r["to_table"], r["to_column"]) == (ft, fc, tt, tc)]
        ok = bool(hit) and hit[0]["source"].startswith(c["source"])
        return ok, f"found={hit[0]['source'] if hit else None}"
    if c["check"] == "join_type":
        jp = schema_agent.join_path(c["tables"])
        jt = jp["joins"][0]["join_type"] if jp.get("joins") else None
        return jt == c["expect"], f"join={jt}"
    if c["check"] == "not_unique_key":
        keys = schema_agent.describe_table.invoke({"table": c["table"]})["candidate_keys"]
        k = next((k for k in keys if k["column"] == c["column"]), None)
        return bool(k) and not k["unique"], f"key={k}"
    return False, "unknown check"


def eval_governance(c: dict) -> tuple[bool, str]:
    if c.get("check") == "pii_scan":
        found = {f"{p['table']}.{p['column']}" for p in governance_agent.scan_pii()}
        missing = set(c["expect_columns"]) - found
        return not missing, f"missing={sorted(missing)}"
    if "column" in c:
        got = governance_agent.access(c["role"], c["table"], [c["column"]])["columns"].get(c["column"], "")
        return got.split(" ")[0].startswith(c["expect"]), f"got={got}"
    try:
        res = governance_agent.run_governed(c["role"], c["sql"], agent="eval")
    except (governance_agent.AccessDenied, ValueError) as e:
        return c.get("expect_decision") == "denied", f"denied: {e}"
    if "expect_decision" in c:
        return res["decision"] == c["expect_decision"], f"decision={res['decision']}"
    if "expect_rows" in c:
        return _norm_rows(res["rows"]) == _norm_rows(c["expect_rows"]), f"rows={res['rows'][:5]}"
    if c.get("expect_masked"):
        vals = [list(r.values())[0] for r in res["rows"]]
        ok = res["decision"] == "masked" and all("***" in str(v) or "REDACTED" in str(v) for v in vals)
        return ok, f"decision={res['decision']} sample={vals[:2]}"
    return False, "no expectation"


def eval_nl2sql(c: dict) -> tuple[bool, str]:
    r = nl2sql_agent.run(c["question"], role="data_steward")
    got = r.data.get("result", {}).get("rows")
    if got is None:
        return False, f"no result: {r.answer[:160]}"
    ref = _norm_rows(db.connect().execute(c["reference"]).fetchall())
    mine = _norm_rows(got)
    tol = c.get("tolerance_pct", 0.05)
    # compare full rows when shapes match; otherwise compare the numeric columns only (column order may differ)
    if mine and ref and len(mine[0]) != len(ref[0]):
        mine, ref = sorted(_numeric_cols(mine)), sorted(_numeric_cols(ref))
    if len(mine) != len(ref):
        return False, f"rows {len(mine)} vs reference {len(ref)}"
    bad = [(a, b) for a, b in zip(mine, ref) if not _close(a, b, tol)]
    if bad:
        # numeric columns may be in a different order (e.g. budget before actual)
        bad = [(a, b) for a, b in bad if not _close(tuple(sorted(x for x in a if isinstance(x, float))),
                                                     tuple(sorted(x for x in b if isinstance(x, float))), tol)]
    return not bad, f"mismatch {bad[:2]}" if bad else f"{len(mine)} rows match"


_DQ_CACHE: dict = {}


def eval_quality(c: dict) -> tuple[bool, str]:
    if "res" not in _DQ_CACHE:
        _DQ_CACHE["res"] = quality_agent.run_checks(persist=False)
    res = _DQ_CACHE["res"]
    if c.get("check") == "trust":
        score = res["trust"][c["table"]]["score"]
        ok = score < c["expect_below"] if "expect_below" in c else score >= c["expect_at_least"]
        return ok, f"trust={score}"
    r = next((x for x in res["results"] if x["rule"] == c["rule"]), None)
    if not r:
        return False, "rule not run"
    want = c["expect_status"] if isinstance(c["expect_status"], list) else [c["expect_status"]]
    ok = r["status"] in want
    if "min_failed_rows" in c:
        ok &= r["failed_rows"] >= c["min_failed_rows"]
    if "expect_detail" in c:
        ok &= c["expect_detail"] in json.dumps(r, default=str)
    return ok, f"status={r['status']} failed_rows={r['failed_rows']}"


def eval_insight(c: dict) -> tuple[bool, str]:
    r = insight_agent.run(c["question"], role="analyst")
    d = r.data
    checks = []
    if "expect_top_member" in c:
        top = (d.get("contributors") or {}).get("by_dimension") or [{}]
        t = top[0]
        checks.append(t.get("dimension") == c["expect_top_member"]["dimension"]
                      and t["members"][0]["member"] == c["expect_top_member"]["member"])
    if "expect_drill" in c:
        dd = (d.get("contributors") or {}).get("drill_down") or {}
        checks.append((dd.get("top_member") or {}).get("member") == c["expect_drill"])
    if "expect_variance_total_pct" in c:
        lo, hi = c["expect_variance_total_pct"]
        v = ((d.get("variance") or {}).get("total") or {}).get("variance_pct")
        checks.append(v is not None and lo <= v <= hi)
    if "expect_direction" in c:
        checks.append((d.get("trend") or {}).get("direction") == c["expect_direction"])
    return bool(checks) and all(checks), (d.get("story") or {}).get("headline", r.answer)[:140]


GRADERS = {"schema": eval_schema, "governance": eval_governance, "nl2sql": eval_nl2sql,
           "quality": eval_quality, "insight": eval_insight}


def run(path: Path = CASES) -> dict:
    spec = yaml.safe_load(path.read_text())
    gate = spec.pop("gate")
    results, by_agent = [], defaultdict(list)
    for agent, cases in spec.items():
        for c in cases:
            t0 = time.perf_counter()
            try:
                ok, detail = GRADERS[agent](c)
            except Exception as e:                      # a crash is a failed case, not a failed run
                ok, detail = False, f"error: {type(e).__name__}: {e}"
            row = {"agent": agent, "id": c["id"], "passed": bool(ok), "detail": str(detail)[:300],
                   "ms": round((time.perf_counter() - t0) * 1000)}
            results.append(row)
            by_agent[agent].append(row["passed"])
    scores = {a: round(sum(v) / len(v), 3) for a, v in by_agent.items()}
    overall = round(sum(r["passed"] for r in results) / len(results), 3)
    passed = overall >= gate["overall_min"] and all(s >= gate["per_agent_min"] for s in scores.values())
    return {"overall": overall, "by_agent": scores, "gate": gate, "gate_passed": passed, "cases": results}


def main() -> int:
    rep = run()
    for r in rep["cases"]:
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['agent']:<10} {r['id']:<30} {r['detail'][:90]}")
    print("\nScore by agent: " + ", ".join(f"{a} {s:.0%}" for a, s in rep["by_agent"].items()))
    print(f"Overall {rep['overall']:.0%} (gate {rep['gate']['overall_min']:.0%} overall, "
          f"{rep['gate']['per_agent_min']:.0%} per agent): {'PASSED' if rep['gate_passed'] else 'FAILED'}")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "eval_report.json").write_text(json.dumps(rep, indent=2))
    return 0 if rep["gate_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
