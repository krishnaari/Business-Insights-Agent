from bia.agents import quality_agent as q


def test_detects_planted_defects():
    res = {r["rule"]: r for r in q.run_checks(persist=False)["results"]}
    assert res["order_id_unique"]["failed_rows"] == 37
    assert res["order_customer_not_null"]["failed_rows"] == 12
    assert res["order_amount_positive"]["failed_rows"] == 5
    assert "2026-09-14" in str(res["order_daily_volume"])
    assert res["subscription_pk_unique"]["status"] == "pass"


def test_trust_scores():
    trust = q.run_checks(persist=False)["trust"]
    assert trust["fact_order"]["status"] == "not trusted"
    assert trust["fact_subscription_monthly"]["status"] == "trusted"


def test_explains_with_owner_and_action():
    e = q.explain_anomaly("order_id_unique")
    assert e["recommended_action"] and e["owner"]
