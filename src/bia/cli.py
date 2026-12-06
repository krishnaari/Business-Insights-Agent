"""Command line entry point: `bia <command>`.

Every sub-agent can run on its own, or `bia run` chains all five (or any subset)
through the supervisor. `bia dashboard` writes the self-contained insights page.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .agents import governance_agent, insight_agent, nl2sql_agent, quality_agent, schema_agent, supervisor


def _print(result) -> None:
    print(result.answer)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="bia", description="Business Insights Agent: five AWS Bedrock sub-agents for governed analytics.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="build the synthetic cloud-database stand-in and load the governance policy")
    s.add_argument("--seed", type=int, default=11)

    s = sub.add_parser("schema", help="Schema Understanding Agent")
    s.add_argument("request", nargs="?", default="list tables")

    s = sub.add_parser("governance", help="Data Governance Agent")
    s.add_argument("request", nargs="?", default="find pii")
    s.add_argument("--role", default="analyst", choices=governance_agent.roles())
    s.add_argument("--table", action="append", dest="tables")

    s = sub.add_parser("sql", help="NL to SQL Agent")
    s.add_argument("question")
    s.add_argument("--role", default="analyst", choices=governance_agent.roles())

    s = sub.add_parser("quality", help="Data Quality Agent")
    s.add_argument("request", nargs="?", default="check data quality")
    s.add_argument("--table", action="append", dest="tables")

    s = sub.add_parser("insight", help="Business Insight Agent")
    s.add_argument("question")
    s.add_argument("--role", default="analyst", choices=governance_agent.roles())

    for name, hlp in (("run", "run the supervisor: all five agents in order, or the ones named with --agents"),
                      ("dashboard", "run the agents and write reports/insights_dashboard.html")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("question")
        s.add_argument("--role", default="analyst", choices=governance_agent.roles())
        s.add_argument("--agents", default=",".join(supervisor.ALL),
                       help="comma-separated subset of: " + ", ".join(supervisor.ALL))
        s.add_argument("--json", action="store_true", help="print the full structured output")
        if name == "dashboard":
            s.add_argument("--out", default=None, help="output HTML path")

    a = p.parse_args(argv)
    if a.cmd == "init":
        from . import synth
        counts = synth.build(seed=a.seed)
        print(json.dumps(counts, indent=2))
    elif a.cmd == "schema":
        _print(schema_agent.run(a.request))
    elif a.cmd == "governance":
        _print(governance_agent.run(a.request, role=a.role, tables=a.tables))
    elif a.cmd == "sql":
        _print(nl2sql_agent.run(a.question, role=a.role))
    elif a.cmd == "quality":
        _print(quality_agent.run(a.request, tables=a.tables))
    elif a.cmd == "insight":
        _print(insight_agent.run(a.question, role=a.role))
    else:
        agents = [x.strip() for x in a.agents.split(",") if x.strip()]
        unknown = set(agents) - set(supervisor.ALL)
        if unknown:
            p.error(f"unknown agents: {', '.join(sorted(unknown))}")
        if a.cmd == "dashboard":
            # The page is drawn from the agents' structured tool outputs, which the
            # deterministic planner returns directly; Bedrock mode returns prose.
            os.environ["BIA_LLM_BACKEND"] = "offline"
        out = supervisor.run(a.question, role=a.role, agents=agents)
        if a.cmd == "dashboard":
            from . import dashboard
            from pathlib import Path
            path = dashboard.render(out, Path(a.out) if a.out else None)
            print(f"{out['summary']}\nDashboard written to {path}")
        elif a.json:
            print(supervisor.to_json(out))
        else:
            for name, r in out.get("results", {}).items():
                print(f"\n=== {name} agent ===\n{r.answer}")
            print(f"\n=== summary ===\n{out['summary']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
