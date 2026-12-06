import json

from bia import dashboard
from bia.agents import insight_agent, supervisor


def test_finds_west_mobile_churn():
    c = insight_agent.contributors("churn_rate")
    assert c["by_dimension"][0]["dimension"] == "region"
    assert c["by_dimension"][0]["members"][0]["member"] == "West"
    assert c["drill_down"]["top_member"]["member"] == "Mobile"


def test_tv_budget_miss():
    v = insight_agent.variance("mrr", "budget", "region", {"product_line": ["TV"]}, 202601, 202610)
    assert -17 < v["total"]["variance_pct"] < -14


def test_supervisor_runs_any_subset():
    out = supervisor.run("MRR by region last month", agents=["nl2sql"])
    assert list(out["results"]) == ["nl2sql"]


def test_end_to_end_dashboard(tmp_path):
    out = supervisor.run("Why did churn rate go up?", role="analyst")
    assert list(out["results"]) == supervisor.ALL
    path = dashboard.render(out, tmp_path / "d.html")
    html = path.read_text()
    assert "/*__DATA__*/null" not in html and "Customize" in html
    data = json.loads(html.split("const DATA = ", 1)[1].split(";\nconst PRESETS", 1)[0].replace("<\\/", "</"))
    assert data["metric"]["key"] == "churn_rate" and data["story"]["headline"]
