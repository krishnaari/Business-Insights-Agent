from bia.agents import nl2sql_agent as n


def test_resolves_business_terms():
    s = n.resolve("Show churn rate by region over the last 6 months")
    assert s.metrics == ["churn_rate"] and s.dimensions == ["region"]
    assert (s.month_from, s.month_to) == (202605, 202610)


def test_pushes_region_filter_down_to_fact_key():
    sql = n.build(n.resolve("MRR in the West last month"))["sql"]
    assert "f.region_id IN ('R-WEST')" in sql and "JOIN dim_region" not in sql


def test_budget_comparison_uses_separate_ctes():
    sql = n.build(n.resolve("TV MRR vs budget this year"))["sql"]
    assert sql.startswith("WITH q0 AS") and "variance_pct" in sql


def test_runs_through_governance():
    r = n.run("MRR by region last month", role="east_regional_manager")
    assert [row["region"] for row in r.data["result"]["rows"]] == ["East"]
