from bia.agents import schema_agent


def test_finds_declared_and_inferred_relationships():
    rels = {(r["from_table"], r["from_column"], r["to_table"]): r for r in schema_agent.relationships()}
    assert rels[("fact_subscription_monthly", "customer_id", "dim_customer")]["source"] == "declared"
    assert rels[("fact_order", "channel_id", "dim_channel")]["source"].startswith("inferred")


def test_join_path_uses_left_join_when_keys_are_orphaned():
    jp = schema_agent.join_path(["fact_order", "dim_product"])
    assert jp["joins"][0]["join_type"] == "LEFT JOIN"
    assert "orphan" in jp["joins"][0]["why"]


def test_run_explains_a_table():
    r = schema_agent.run("describe fact_order")
    assert "order_id looks like a business key but is not unique" in r.answer
    assert r.tools_called[:2] == ["list_tables", "describe_table"]
