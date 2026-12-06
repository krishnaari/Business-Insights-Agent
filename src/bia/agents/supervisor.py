"""Supervisor: run any one sub-agent, any subset, or all five end to end.

End-to-end order and hand-offs:

  1 Schema Understanding  -> tables and the join path the question needs
  2 Data Governance       -> what the user's role may see in those tables (masking, row filters, denials)
  3 NL to SQL             -> governed SQL, executed, with the result explained
  4 Data Quality          -> rules on exactly those tables, trust score, caveats
  5 Business Insight      -> trends, variances, drivers, history, with the quality caveats attached

Offline (default) the supervisor runs the plan deterministically. With
BIA_LLM_BACKEND=bedrock it is a LangChain agent on AWS Bedrock whose tools are
the five sub-agents (agents-as-tools), so it can choose which ones a request needs.
"""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime

from langchain_core.tools import tool

from .. import db
from ..config import llm_backend
from ..llm import run_bedrock_agent
from . import governance_agent, insight_agent, nl2sql_agent, quality_agent, schema_agent
from .base import AgentResult

ALL = ["schema", "governance", "nl2sql", "quality", "insight"]
SYSTEM_PROMPT = """You are the Business Insights supervisor. You coordinate five specialist agents:
schema_agent, governance_agent, nl2sql_agent, quality_agent and insight_agent.
For an end-to-end request call them in that order and pass each one what the previous found.
For a narrow request call only the agent that fits. Finish with a short answer that states the
numbers, what governance applied and how far the data can be trusted."""


def run(question: str, role: str = "analyst", agents: list[str] | None = None) -> dict:
    agents = [a for a in ALL if a in (agents or ALL)]
    t0 = time.perf_counter()
    out: dict = {"question": question, "role": role, "agents": agents, "results": {}}
    if llm_backend() == "bedrock" and len(agents) > 1:
        answer, called = run_bedrock_agent(SYSTEM_PROMPT, _agent_tools(role), f"User role: {role}\nRequest: {question}\n"
                                           f"Agents to use: {', '.join(agents)}")
        out["summary"], out["tools_called"] = answer, called
        return _log(out, t0, "bedrock")
    spec = nl2sql_agent.resolve(question)
    built = nl2sql_agent.build(spec)
    tables = built.get("tables", [])
    fact_first = sorted(tables, key=lambda t: not t.startswith("fact_"))
    if "schema" in agents:
        req = ("join " + " ".join(fact_first)) if len(fact_first) > 1 else f"describe {fact_first[0]}" if fact_first else question
        out["results"]["schema"] = schema_agent.run(req)
    if "governance" in agents:
        out["results"]["governance"] = governance_agent.run(question, role=role, tables=fact_first or None)
    if "nl2sql" in agents:
        out["results"]["nl2sql"] = nl2sql_agent.run(question, role=role)
    caveats = []
    if "quality" in agents:
        q = quality_agent.run(question, tables=[t for t in fact_first if t.startswith("fact_") or t == "dim_customer"] or None)
        out["results"]["quality"] = q
        for t, v in q.data.get("trust", {}).items():
            if t in tables and v["status"] != "trusted":
                caveats.append(f"{t} is '{v['status']}' (trust {v['score']}/100; failing: {', '.join(v['failed_rules'])}).")
    if "insight" in agents:
        out["results"]["insight"] = insight_agent.run(question, role=role, dq_caveats=caveats)
    out["summary"] = _summary(out)
    return _log(out, t0, "offline")


def _summary(out: dict) -> str:
    r = out["results"]
    parts = []
    if "insight" in r:
        parts.append(r["insight"].data.get("story", {}).get("headline") or r["insight"].answer.splitlines()[0])
    elif "nl2sql" in r:
        parts.append(r["nl2sql"].answer.split("\n\nSQL:")[0])
    if "nl2sql" in r and (res := r["nl2sql"].data.get("result")):
        gov = res.get("decision")
        extra = (f"; masked {', '.join(res.get('masked_columns', []))}" if res.get("masked_columns") else "") + \
                (f"; row filters on {', '.join(res.get('row_filters', {}))}" if res.get("row_filters") else "")
        parts.append(f"Governance: {gov}{extra}.")
    if "quality" in r:
        trust = r["quality"].data.get("trust", {})
        used = r.get("nl2sql").data.get("tables", []) if r.get("nl2sql") else list(trust)
        parts.append("Data trust: " + ", ".join(f"{t} {v['score']}/100 ({v['status']})" for t, v in trust.items() if t in used or not used) + ".")
    return " ".join(parts)


def _log(out: dict, t0: float, backend: str) -> dict:
    out["backend"] = backend
    out["latency_ms"] = int((time.perf_counter() - t0) * 1000)
    con = db.connect()
    con.execute("INSERT INTO agent_run VALUES (?,?,?,?,?,?,?,?)",
                (str(uuid.uuid4()), datetime.now().isoformat(sep=" ", timespec="seconds"), out["role"], out["question"],
                 ",".join(out["agents"]), backend, out["latency_ms"], "ok"))
    con.commit()
    return out


def _agent_tools(role: str) -> list:
    @tool
    def schema_agent_tool(request: str) -> str:
        """Schema Understanding Agent: tables, keys, relationships and recommended joins."""
        return schema_agent.run(request).answer

    @tool
    def governance_agent_tool(request: str) -> str:
        """Data Governance Agent: classifications, PII, and what the user's role may access."""
        return governance_agent.run(request, role=role).answer

    @tool
    def nl2sql_agent_tool(question: str) -> str:
        """Natural Language to SQL Agent: answer a data question with governed SQL and explain the result."""
        return nl2sql_agent.run(question, role=role).answer

    @tool
    def quality_agent_tool(request: str) -> str:
        """Data Quality Agent: run rules, find missing or duplicate records, explain anomalies, recommend fixes."""
        return quality_agent.run(request).answer

    @tool
    def insight_agent_tool(question: str) -> str:
        """Business Insight Agent: trends, variances, contributing dimensions, history and an explanation."""
        return insight_agent.run(question, role=role).answer

    return [schema_agent_tool, governance_agent_tool, nl2sql_agent_tool, quality_agent_tool, insight_agent_tool]


def to_json(out: dict) -> str:
    return json.dumps({**out, "results": {k: (v.to_dict() if isinstance(v, AgentResult) else v) for k, v in out["results"].items()}},
                      indent=2, default=str)
