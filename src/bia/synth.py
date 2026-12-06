"""Synthetic warehouse for a broadband, mobile and TV provider, loaded into the cloud database.

22 months (Jan 2025 to Oct 2026) of subscriptions, orders and budget, plus
governance metadata. Three business stories are planted so the Business
Insight Agent has something real to find, and evals can check it does:

  1. Mobile churn spikes in the West region from Aug 2026 (competitor promotion).
  2. Internet gross adds jump in the East region through the Online channel from Jun 2026 (fiber launch).
  3. TV revenue declines steadily and misses budget every month of 2026.

Data quality defects are planted too: duplicate order ids, orders with no
customer, negative amounts, an order for an unknown product, a missing daily
load (2026-09-14), and customers with no email. Names, emails and phones are
fake and generated.
"""
from __future__ import annotations

import random
from datetime import date, timedelta

import yaml

from . import db
from .config import CONF_DIR, DB_PATH

REGIONS = [("R-EAST", "East"), ("R-WEST", "West"), ("R-NORTH", "North"), ("R-SOUTH", "South")]
CHANNELS = [("CH-RET", "Retail"), ("CH-ONL", "Online"), ("CH-TEL", "Telesales"), ("CH-PAR", "Partner")]
PRODUCTS = [("P-INT1", "Internet 300", "Internet", 55.0), ("P-INT2", "Internet Gig", "Internet", 80.0),
            ("P-MOB1", "Mobile Unlimited", "Mobile", 45.0), ("P-MOB2", "Mobile Family", "Mobile", 120.0),
            ("P-TV1", "TV Select", "TV", 70.0), ("P-TV2", "TV Ultimate", "TV", 110.0),
            ("P-VOI1", "Home Voice", "Voice", 25.0)]
FIRST = ["Avery", "Jordan", "Riley", "Morgan", "Casey", "Quinn", "Parker", "Rowan", "Sage", "Reese", "Emerson", "Hayden"]
LAST = ["Lane", "Brooks", "Reed", "Hayes", "Price", "Ellis", "Foster", "Grant", "Hughes", "Marsh", "Shaw", "Wells"]
STREETS = ["Oak", "Maple", "Cedar", "Pine", "Elm", "Birch", "Willow", "Aspen"]


def months() -> list[int]:
    out, y, m = [], 2025, 1
    while y * 100 + m <= 202610:
        out.append(y * 100 + m)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _mstart(mk: int) -> date:
    return date(mk // 100, mk % 100, 1)


def _churn_p(line: str, region: str, mk: int) -> float:
    p = {"Internet": 0.012, "Mobile": 0.018, "TV": 0.03, "Voice": 0.025}[line]
    if line == "Mobile" and region == "R-WEST" and mk >= 202608:      # story 1
        p *= 3.2
    if line == "TV" and mk >= 202601:                                  # story 3
        p *= 1.4
    return p


def _adds(line: str, region: str, channel: str, mk: int, rnd: random.Random) -> int:
    base = {"Internet": 9, "Mobile": 8, "TV": 3, "Voice": 2}[line]
    if line == "Internet" and region == "R-EAST" and channel == "CH-ONL" and mk >= 202606:   # story 2
        base *= 3.5
    if line == "TV" and mk >= 202601:
        base *= 0.6
    return max(0, int(rnd.gauss(base, base * 0.25)))


def build(path=DB_PATH, seed: int = 11) -> dict[str, int]:
    rnd = random.Random(seed)
    if path.exists():
        path.unlink()
    con = db.connect(path, create=True)
    ms = months()
    con.executemany("INSERT INTO dim_month VALUES (?,?,?,?,?)",
                    [(mk, _mstart(mk).isoformat(), _mstart(mk).strftime("%B"), f"{mk // 100}-Q{(mk % 100 - 1) // 3 + 1}", mk // 100) for mk in ms])
    con.executemany("INSERT INTO dim_region VALUES (?,?)", REGIONS)
    con.executemany("INSERT INTO dim_channel VALUES (?,?)", CHANNELS)
    con.executemany("INSERT INTO dim_product VALUES (?,?,?,?)", PRODUCTS)

    customers, subs, orders = [], [], []
    seq = 0
    active: list[dict] = []
    # opening base of customers acquired before 2025
    opening = {"P-INT1": 1300, "P-INT2": 1300, "P-MOB1": 900, "P-MOB2": 900, "P-TV1": 150, "P-TV2": 150, "P-VOI1": 160}
    for region, _ in REGIONS:
        for p in PRODUCTS:
            for _ in range(int(opening[p[0]] * rnd.uniform(0.9, 1.1))):
                seq += 1
                active.append(_new_customer(seq, region, p, rnd.choice(CHANNELS)[0],
                                            date(rnd.randint(2019, 2024), rnd.randint(1, 12), 1), rnd, customers, opening=True))

    for mk in ms:
        # acquisitions
        for region, _ in REGIONS:
            for ch, _ in CHANNELS:
                for p in PRODUCTS:
                    for _ in range(_adds(p[2], region, ch, mk, rnd) // 2):
                        seq += 1
                        active.append(_new_customer(seq, region, p, ch, _mstart(mk) + timedelta(days=rnd.randint(0, 27)), rnd, customers))
        still = []
        for s in active:
            churn = rnd.random() < _churn_p(s["line"], s["region"], mk) and s["start"] < mk
            disc = round(s["price"] * (0.2 if s["start"] == mk else 0.0), 2)
            subs.append((mk, s["customer_id"], s["product_id"], s["region"], s["channel"], round(s["price"] - disc, 2), disc,
                         int(s["start"] == mk), int(churn)))
            if not churn:
                still.append(s)
        active = still

    # orders: one per acquisition plus add-on orders, daily
    oid = 0
    for (mk, cid, pid, region, ch, mrr, disc, is_new, _) in subs:
        if is_new or rnd.random() < 0.01:
            oid += 1
            nxt = _mstart(mk + 1 if mk % 100 < 12 else mk + 89)
            d = _mstart(mk) + timedelta(days=rnd.randint(0, (nxt - _mstart(mk)).days - 1))
            orders.append([f"O{oid:08d}", d.isoformat(), mk, cid, pid, ch, region, round(mrr + rnd.uniform(0, 60), 2), "complete"])
    orders = [o for o in orders if o[1] != "2026-09-14"]                            # missing daily load
    orders += [list(orders[i]) for i in rnd.sample(range(len(orders)), 37)]          # duplicate order ids
    for i in rnd.sample(range(len(orders)), 12):
        orders[i][3] = None                                                          # order with no customer
    for i in rnd.sample(range(len(orders)), 5):
        orders[i][7] = -abs(orders[i][7])                                            # negative amount
    orders[100][4] = "P-XXX"                                                         # unknown product

    con.executemany("INSERT INTO dim_customer VALUES (?,?,?,?,?,?,?,?,?)", customers)
    con.executemany("INSERT INTO fact_subscription_monthly VALUES (?,?,?,?,?,?,?,?,?)", subs)
    con.commit()
    con.execute("PRAGMA foreign_keys = OFF")          # source systems do not enforce FKs; the DQ agent finds the breaks
    con.executemany("INSERT INTO fact_order (order_id, order_date, month_key, customer_id, product_id, channel_id, region_id, amount, order_status) "
                    "VALUES (?,?,?,?,?,?,?,?,?)", orders)
    con.commit()
    con.execute("PRAGMA foreign_keys = ON")

    # budget: planned from 2025 actuals with growth targets; TV plan assumes flat revenue
    actual = {(r["month_key"], r["region_id"], r["product_line"]): r["mrr"] for r in db.query(con, """
        SELECT f.month_key, f.region_id, p.product_line, SUM(f.mrr) mrr FROM fact_subscription_monthly f
        JOIN dim_product p ON p.product_id = f.product_id GROUP BY 1, 2, 3""")}
    budget = []
    for mk in ms:
        for region, _ in REGIONS:
            for line in ["Internet", "Mobile", "TV", "Voice"]:
                ref = actual.get((min(mk, 202512) if mk < 202601 else 202512, region, line), 0)
                growth = {"Internet": 1.003, "Mobile": 1.0, "TV": 1.0, "Voice": 1.0}[line]
                months_ahead = max(0, (mk // 100 - 2025) * 12 + mk % 100 - 12)
                b = actual.get((mk, region, line), 0) if mk < 202601 else ref * growth ** months_ahead
                budget.append((mk, region, line, round(b, 2)))
    con.executemany("INSERT INTO fact_budget VALUES (?,?,?,?)", budget)
    load_governance(con)
    con.commit()
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ["dim_customer", "fact_subscription_monthly", "fact_order", "fact_budget"]}
    con.close()
    from .agents import governance_agent, schema_agent
    schema_agent.clear_cache()
    governance_agent.clear_cache()
    return counts


def _new_customer(seq, region, product, channel, start, rnd, customers, opening=False) -> dict:
    cid = f"C{seq:07d}"
    fn, ln = rnd.choice(FIRST), rnd.choice(LAST)
    email = None if rnd.random() < 0.015 else f"{fn.lower()}.{ln.lower()}{seq}@example.com"
    customers.append((cid, f"{fn} {ln}", email, f"555-{rnd.randint(100, 999)}-{rnd.randint(1000, 9999)}",
                      f"{rnd.randint(10, 9999)} {rnd.choice(STREETS)} St", date(rnd.randint(1950, 2004), rnd.randint(1, 12), rnd.randint(1, 28)).isoformat(),
                      "SMB" if rnd.random() < 0.12 else "Residential", region, start.isoformat()))
    mk = start.year * 100 + start.month
    return {"customer_id": cid, "product_id": product[0], "line": product[2], "price": product[3],
            "region": region, "channel": channel, "start": 0 if opening else mk}


def load_governance(con) -> None:
    """Load the governance policy file into the database the Governance Agent reads."""
    pol = yaml.safe_load((CONF_DIR / "governance_policy.yaml").read_text())
    for t in ["gov_column_classification", "gov_table_grant", "gov_row_policy", "gov_column_deny"]:
        con.execute(f"DELETE FROM {t}")
    for table, cols in pol["classifications"].items():
        for col, c in cols.items():
            con.execute("INSERT INTO gov_column_classification VALUES (?,?,?,?,?)",
                        (table, col, c["class"], c.get("pii_type"), c.get("masking")))
    for role, spec in pol["roles"].items():
        for table, level in spec.get("tables", {}).items():
            con.execute("INSERT INTO gov_table_grant VALUES (?,?,?)", (role, table, level))
        for table, cols in spec.get("denied_columns", {}).items():
            for c in cols:
                con.execute("INSERT INTO gov_column_deny VALUES (?,?,?)", (role, table, c))
        for table, pred in spec.get("row_filters", {}).items():
            con.execute("INSERT INTO gov_row_policy VALUES (?,?,?)", (role, table, pred))
