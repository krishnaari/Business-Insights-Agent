import pytest

from bia.agents import governance_agent as g


def test_analyst_sees_masked_email():
    res = g.run_governed("analyst", "SELECT email FROM dim_customer WHERE email IS NOT NULL LIMIT 3")
    assert res["decision"] == "masked"
    assert all("***@" in r["email"] for r in res["rows"])


def test_row_filter_limits_regional_manager():
    res = g.run_governed("east_regional_manager", "SELECT DISTINCT region_id FROM fact_subscription_monthly")
    assert [r["region_id"] for r in res["rows"]] == ["R-EAST"]


def test_direct_base_table_read_is_blocked():
    with pytest.raises(g.AccessDenied):
        g.run_governed("analyst", "SELECT email FROM main.dim_customer LIMIT 1")


def test_executive_cannot_read_customer_ids():
    with pytest.raises(g.AccessDenied):
        g.run_governed("executive", "SELECT customer_id FROM fact_order LIMIT 1")


def test_only_reads_are_allowed():
    with pytest.raises((g.AccessDenied, ValueError)):
        g.run_governed("data_steward", "UPDATE fact_order SET amount = 0")


def test_every_decision_is_audited():
    from bia import db
    g.run_governed("analyst", "SELECT COUNT(*) AS n FROM dim_region")
    n = db.connect().execute("SELECT COUNT(*) FROM gov_audit_log WHERE role_name = 'analyst'").fetchone()[0]
    assert n >= 1
