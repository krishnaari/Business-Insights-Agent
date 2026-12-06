"""Render the insights dashboard: one self-contained HTML file (no CDN, works offline).

The page carries the supervisor's output as JSON and draws every chart with
plain SVG. A Customize panel changes theme, colors, number format, decimals,
currency, chart type, density, light/dark and visible sections; settings are
kept in the browser and can be exported to or imported from a JSON theme file.
Defaults come from conf/dashboard_theme.yaml.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import yaml

from .agents.base import AgentResult
from .agents.nl2sql_agent import METRICS
from .config import CONF_DIR, REPORTS_DIR

TEMPLATE = Path(__file__).parent / "templates" / "dashboard.html"


def payload(out: dict) -> dict:
    r = {k: (v.to_dict() if isinstance(v, AgentResult) else v) for k, v in out["results"].items()}
    ins = r.get("insight", {}).get("data", {})
    nl = r.get("nl2sql", {}).get("data", {})
    q = r.get("quality", {}).get("data", {})
    g = r.get("governance", {}).get("data", {})
    metric = ins.get("metric") or (nl.get("spec", {}).get("metrics") or ["mrr"])[0]
    return {
        "question": out["question"], "role": out["role"], "agents": out["agents"], "summary": out.get("summary", ""),
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "backend": out.get("backend"),
        "metric": {"key": metric, "label": METRICS[metric]["label"], "format": METRICS[metric]["format"]},
        "filters": ins.get("filters") or nl.get("spec", {}).get("filters", {}),
        "trend": ins.get("trend"), "history": ins.get("history"), "contributors": ins.get("contributors"),
        "variance": ins.get("variance"), "story": ins.get("story"),
        "result": nl.get("result"), "sql": nl.get("sql"), "optimizations": nl.get("optimizations"), "plan": nl.get("plan"),
        "quality": {"trust": q.get("trust", {}), "issues": [{k: e.get(k) for k in ("rule", "table", "severity", "explanation",
                                                                                  "recommended_action", "owner")}
                                                           for e in q.get("explanations", [])]} if q else None,
        "governance": {"role": g.get("role"), "access": g.get("access", {})} if g else None,
        "trace": [{"agent": k, "tools": v.get("tools_called", []), "answer": v.get("answer", "")[:1200]} for k, v in r.items()],
        "theme": yaml.safe_load((CONF_DIR / "dashboard_theme.yaml").read_text()),
    }


def render(out: dict, path: Path | None = None) -> Path:
    path = path or REPORTS_DIR / "insights_dashboard.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload(out), default=str).replace("</", "<\\/")
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", data)
    path.write_text(html)
    return path
