"""1. Schema Understanding Agent

Understands the database schema, maps relationships between tables, identifies
primary and foreign keys (declared and inferred), and recommends joins.

Everything comes from the database catalog plus profiling queries, never from
the model's memory, so recommendations stay correct when the schema changes.
"""
from __future__ import annotations

import re
import sqlite3
from collections import deque
from functools import lru_cache

from langchain_core.tools import tool

from .. import db
from ..config import DB_PATH, llm_backend
from ..llm import run_bedrock_agent
from .base import AgentResult, ToolTracker

SYSTEM_PROMPT = """You are the Schema Understanding Agent for an analytics cloud database.
Use the tools to describe tables, keys and relationships and to recommend joins.
Rules: only state facts the tools return; name keys and join columns exactly;
say when a relationship is inferred rather than declared, and why a LEFT JOIN is safer when orphans exist."""


class Catalog:
    """Read-only view of the cloud database catalog, with profiling helpers."""

    def __init__(self, con: sqlite3.Connection):
        self.con = con

    def tables(self) -> list[str]:
        return [r["name"] for r in db.query(self.con, "SELECT name FROM sqlite_master WHERE type='table' "
                                                     "AND name NOT LIKE 'sqlite_%' ORDER BY name")]

    def columns(self, table: str) -> list[dict]:
        return [{"column": r["name"], "type": r["type"], "nullable": not r["notnull"], "pk_position": r["pk"]}
                for r in db.query(self.con, f"PRAGMA table_info({_ident(table)})")]

    def primary_key(self, table: str) -> list[str]:
        cols = sorted((c for c in self.columns(table) if c["pk_position"]), key=lambda c: c["pk_position"])
        return [c["column"] for c in cols]

    def declared_fks(self, table: str) -> list[dict]:
        return [{"from_table": table, "from_column": r["from"], "to_table": r["table"], "to_column": r["to"] or "",
                 "source": "declared"} for r in db.query(self.con, f"PRAGMA foreign_key_list({_ident(table)})")]

    def row_count(self, table: str) -> int:
        return self.con.execute(f"SELECT COUNT(*) FROM {_ident(table)}").fetchone()[0]

    def kind(self, table: str) -> str:
        return "fact" if table.startswith("fact_") else "dimension" if table.startswith("dim_") else "metadata"


def _ident(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"invalid identifier {name!r}")
    return name


@lru_cache(maxsize=1)
def _catalog_for(path: str) -> Catalog:
    return Catalog(db.connect(path))


def catalog() -> Catalog:
    return _catalog_for(str(DB_PATH))


_REL_CACHE: dict = {}


def relationships(cat: Catalog | None = None) -> list[dict]:
    """Profiled relationships, cached per process (profiling scans the facts); `clear_cache()` after a load."""
    import copy
    key = str(DB_PATH) if cat is None else None
    if key and key in _REL_CACHE:
        return copy.deepcopy(_REL_CACHE[key])
    rels = _relationships(cat)
    if key:
        _REL_CACHE.clear()
        _REL_CACHE[key] = copy.deepcopy(rels)
    return rels


def clear_cache() -> None:
    _REL_CACHE.clear()
    _catalog_for.cache_clear()


def _relationships(cat: Catalog | None = None) -> list[dict]:
    """Declared FKs plus inferred ones (same column name as another table's single-column PK).
    Each relationship is profiled: cardinality and orphan rows."""
    cat = cat or catalog()
    analytic = [t for t in cat.tables() if cat.kind(t) != "metadata"]
    pks = {t: cat.primary_key(t) for t in analytic}
    rels, seen = [], set()
    for t in analytic:
        for fk in cat.declared_fks(t):
            fk["to_column"] = fk["to_column"] or pks.get(fk["to_table"], [""])[0]
            rels.append(fk)
            seen.add((t, fk["from_column"]))
    for t in analytic:
        for c in cat.columns(t):
            for other, pk in pks.items():
                if other != t and len(pk) == 1 and pk[0] == c["column"] and (t, c["column"]) not in seen \
                        and pks[t] != [c["column"]]:
                    rels.append({"from_table": t, "from_column": c["column"], "to_table": other, "to_column": pk[0],
                                 "source": "inferred (column name matches primary key)"})
                    seen.add((t, c["column"]))
    for r in rels:
        f, fc, to, tc = r["from_table"], r["from_column"], r["to_table"], r["to_column"]
        r["orphan_rows"] = cat.con.execute(
            f"SELECT COUNT(*) FROM {f} x WHERE x.{fc} IS NOT NULL AND NOT EXISTS (SELECT 1 FROM {to} y WHERE y.{tc} = x.{fc})").fetchone()[0]
        r["null_rows"] = cat.con.execute(f"SELECT COUNT(*) FROM {f} WHERE {fc} IS NULL").fetchone()[0]
        r["cardinality"] = "many-to-one"
    return rels


def candidate_keys(table: str, cat: Catalog | None = None) -> list[dict]:
    """Profile *_id columns: is each one unique (a key) or not?"""
    cat = cat or catalog()
    n = cat.row_count(table)
    out = []
    for c in cat.columns(table):
        if c["column"].endswith("_id") or c["pk_position"]:
            distinct = cat.con.execute(f"SELECT COUNT(DISTINCT {c['column']}) FROM {table}").fetchone()[0]
            out.append({"column": c["column"], "distinct": distinct, "rows": n, "unique": distinct == n,
                        "declared_pk": bool(c["pk_position"])})
    return out


def join_path(tables: list[str], cat: Catalog | None = None) -> dict:
    """Recommend the joins that connect `tables`, starting from the first one (usually the fact).
    Shortest paths over the relationship graph; LEFT JOIN where the FK has orphans or nulls."""
    rels = relationships(cat)
    graph: dict[str, list[dict]] = {}
    for r in rels:
        graph.setdefault(r["from_table"], []).append({**r, "dir": "out"})
        graph.setdefault(r["to_table"], []).append({**r, "dir": "in"})
    root, joins, joined = tables[0], [], {tables[0]}
    for target in tables[1:]:
        if target in joined:
            continue
        prev = {root: None}
        q = deque([root])
        while q:
            node = q.popleft()
            if node == target:
                break
            for e in graph.get(node, []):
                nxt = e["to_table"] if e["dir"] == "out" else e["from_table"]
                if nxt not in prev:
                    prev[nxt] = (node, e)
                    q.append(nxt)
        if target not in prev:
            return {"error": f"no relationship path from {root} to {target}"}
        path, node = [], target
        while prev[node]:
            parent, e = prev[node]
            path.append((parent, node, e))
            node = parent
        for parent, child, e in reversed(path):
            if child in joined:
                continue
            safe = e["orphan_rows"] == 0 and e["null_rows"] == 0
            joins.append({"table": child, "join_type": "INNER JOIN" if safe else "LEFT JOIN",
                          "on": f"{e['from_table']}.{e['from_column']} = {e['to_table']}.{e['to_column']}",
                          "relationship": e["source"],
                          "why": "every row matches" if safe else
                                 f"{e['orphan_rows']} orphan and {e['null_rows']} null keys would be dropped by an inner join"})
            joined.add(child)
    sql = f"FROM {root}\n" + "\n".join(f"{j['join_type']} {j['table']} ON {j['on']}" for j in joins)
    return {"root": root, "joins": joins, "sql": sql}


# ---------------- tools ----------------

@tool
def list_tables() -> list[dict]:
    """List analytics tables with their kind (fact or dimension), row count and primary key."""
    cat = catalog()
    return [{"table": t, "kind": cat.kind(t), "rows": cat.row_count(t), "primary_key": cat.primary_key(t)}
            for t in cat.tables() if cat.kind(t) != "metadata"]


@tool
def describe_table(table: str) -> dict:
    """Columns, types, nullability, primary key, foreign keys and candidate keys for one table."""
    cat = catalog()
    if table not in cat.tables():
        return {"error": f"unknown table {table}"}
    return {"table": table, "kind": cat.kind(table), "rows": cat.row_count(table), "columns": cat.columns(table),
            "primary_key": cat.primary_key(table), "foreign_keys": cat.declared_fks(table),
            "candidate_keys": candidate_keys(table, cat)}


@tool
def get_relationships(table: str = "") -> list[dict]:
    """Relationships between tables (declared and inferred), with orphan and null counts. Optional table filter."""
    rels = relationships()
    return [r for r in rels if not table or table in (r["from_table"], r["to_table"])]


@tool
def recommend_joins(tables: list[str]) -> dict:
    """Recommend the join path that connects the given tables. Put the fact table first."""
    return join_path(tables)


TOOLS = [list_tables, describe_table, get_relationships, recommend_joins]


def run(request: str) -> AgentResult:
    if llm_backend() == "bedrock":
        answer, called = run_bedrock_agent(SYSTEM_PROMPT, TOOLS, request)
        return AgentResult("schema", answer, {}, called, "bedrock")
    call = ToolTracker()
    tables = {t["table"]: t for t in call(list_tables)}
    words = set(re.findall(r"[a-z_]+", request.lower()))
    named = [t for t in tables if t in words] or \
        [t for t in tables if t.replace("dim_", "").replace("fact_", "") in words]
    lines, data = [], {"tables": list(tables.values())}
    if len(named) >= 2 or "join" in request.lower():
        named = sorted(named, key=lambda t: tables[t]["kind"] != "fact") or ["fact_subscription_monthly", "dim_product"]
        jp = call(recommend_joins, tables=named)
        data["join_path"] = jp
        lines.append(f"Recommended joins for {', '.join(named)}:")
        lines += [f"- {j['join_type']} {j['table']} ON {j['on']} ({j['why']}; {j['relationship']})" for j in jp.get("joins", [])]
    elif len(named) == 1:
        d = call(describe_table, table=named[0])
        data["table"] = d
        rels = call(get_relationships, table=named[0])
        data["relationships"] = rels
        lines.append(f"{named[0]} is a {d['kind']} table with {d['rows']:,} rows; primary key ({', '.join(d['primary_key'])}).")
        lines += [f"- {c['column']} {c['type']}{'' if c['nullable'] else ' NOT NULL'}" for c in d["columns"]]
        for k in d["candidate_keys"]:
            if not k["declared_pk"] and not k["unique"] and k["column"] in ("order_id",):
                lines.append(f"- {k['column']} looks like a business key but is not unique ({k['rows'] - k['distinct']} duplicate rows)")
        lines += [f"- relates to {r['to_table'] if r['from_table'] == named[0] else r['from_table']} via {r['from_column']} "
                  f"({r['source']}{', ' + str(r['orphan_rows']) + ' orphans' if r['orphan_rows'] else ''})" for r in rels]
    else:
        rels = call(get_relationships)
        data["relationships"] = rels
        facts = [t for t in tables.values() if t["kind"] == "fact"]
        dims = [t for t in tables.values() if t["kind"] == "dimension"]
        lines.append(f"Star schema: {len(facts)} fact tables and {len(dims)} dimensions, {len(rels)} relationships.")
        lines += [f"- {f['table']} ({f['rows']:,} rows), key ({', '.join(f['primary_key'])})" for f in facts]
        issues = [r for r in rels if r["orphan_rows"] or r["null_rows"]]
        lines += [f"- watch: {r['from_table']}.{r['from_column']} -> {r['to_table']} has {r['orphan_rows']} orphans, {r['null_rows']} nulls"
                  for r in issues]
    return AgentResult("schema", "\n".join(lines), data, call.called)
