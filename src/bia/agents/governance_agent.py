"""2. Data Governance Agent

Explains sensitive data classifications, checks access permissions, identifies
PII columns (from the policy catalog and by scanning values), and enforces
governed access: every query any agent runs goes through `governed_query`.

Enforcement happens in the database session, not in the prompt:
  * column masking and row-level filters are applied by per-role TEMP VIEWs that
    shadow the base tables (in the cloud database: masking and row access policies),
  * a SQLite authorizer allows only reads, and blocks reads of base tables that the
    role may only see through a governed view, or not at all,
  * every decision (allowed, masked, denied) is written to gov_audit_log.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from datetime import datetime

import yaml
from langchain_core.tools import tool

from .. import db
from ..config import CONF_DIR, DB_PATH, MAX_RESULT_ROWS, llm_backend
from ..llm import run_bedrock_agent
from .base import AgentResult, ToolTracker

SYSTEM_PROMPT = """You are the Data Governance Agent. You explain data classifications, check what a role
may access, identify PII and run queries only through governed access.
Rules: never reveal masked values; explain decisions with the policy that caused them;
if access is denied, say which table or column and which role would be needed."""

POLICY = yaml.safe_load((CONF_DIR / "governance_policy.yaml").read_text())
LEVELS = POLICY["levels"]
PII_PATTERNS = {
    "email": re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$", re.I),
    "phone": re.compile(r"^\+?1?[\s.-]?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}$"),
    "date_of_birth": re.compile(r"^(19[2-9]\d|200\d)-\d{2}-\d{2}$"),
    "address": re.compile(r"^\d+\s+\w+.*\b(st|street|ave|avenue|rd|road|dr|lane|ln|blvd)\b", re.I),
}
SAFE_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}


class AccessDenied(Exception):
    pass


# ---------------- masking functions registered in the session ----------------

def _mask_email(v):
    return None if v is None else re.sub(r"^(.).*(@.*)$", r"\1***\2", str(v))


def _mask_phone(v):
    return None if v is None else "***-***-" + str(v)[-4:]


def _hash(v):
    return None if v is None else "h_" + hashlib.sha256(str(v).encode()).hexdigest()[:10]


MASKS = {"mask_email": "mask_email({c})", "mask_phone": "mask_phone({c})", "redact": "'[REDACTED]'",
         "year_only": "substr({c}, 1, 4)", "hash": "hash_id({c})"}
# Join keys (customer_id) are pseudonymous surrogate ids tokenized at ingestion, so they are not masked:
# masking a join key would break joins and index use. Roles that must not see them get a column deny.


_META_CACHE: dict = {}


def _meta(con=None):
    key = str(DB_PATH) if con is None else None
    if key is not None and key in _META_CACHE:
        return _META_CACHE[key]
    con = con or db.connect()
    cls = {(r["table_name"], r["column_name"]): r for r in db.query(con, "SELECT * FROM gov_column_classification")}
    grants = {(r["role_name"], r["table_name"]): r["access_level"] for r in db.query(con, "SELECT * FROM gov_table_grant")}
    rows = {(r["role_name"], r["table_name"]): r["predicate"] for r in db.query(con, "SELECT * FROM gov_row_policy")}
    deny: dict = {}
    for r in db.query(con, "SELECT * FROM gov_column_deny"):
        deny.setdefault((r["role_name"], r["table_name"]), set()).add(r["column_name"])
    if key is not None:
        _META_CACHE.clear()
        _META_CACHE[key] = (cls, grants, rows, deny)
    return cls, grants, rows, deny


def clear_cache() -> None:
    _META_CACHE.clear()


def roles() -> list[str]:
    return list(POLICY["roles"])


def classification(table: str, column: str) -> dict:
    cls, _, _, _ = _meta()
    c = cls.get((table, column))
    level = c["classification"] if c else "INTERNAL"
    return {"table": table, "column": column, "classification": level, "meaning": LEVELS[level],
            "pii_type": c["pii_type"] if c else None, "masking_rule": c["masking_rule"] if c else None,
            "declared": bool(c)}


def access(role: str, table: str, columns: list[str] | None = None) -> dict:
    if role not in POLICY["roles"]:
        return {"role": role, "table": table, "decision": "denied", "reason": f"unknown role {role}"}
    cls, grants, rows, deny = _meta()
    level = grants.get((role, table), "none")
    cols = columns or [r["name"] for r in db.query(db.connect(), f"PRAGMA table_info({table})")]
    per_col = {}
    for c in cols:
        meta = cls.get((table, c))
        if level == "none" or c in deny.get((role, table), set()):
            per_col[c] = "denied"
        elif level == "masked" and meta and meta["masking_rule"]:
            per_col[c] = f"masked ({meta['masking_rule']})"
        else:
            per_col[c] = "allowed"
    decision = "denied" if level == "none" else "masked" if any(v.startswith("masked") for v in per_col.values()) \
        else "partial" if "denied" in per_col.values() else "allowed"
    return {"role": role, "table": table, "access_level": level, "decision": decision, "columns": per_col,
            "row_filter": rows.get((role, table)), "role_description": POLICY["roles"][role]["description"]}


def scan_pii(sample: int = 200, con=None) -> list[dict]:
    """Find PII two ways: declared in the classification catalog, and detected by scanning sample values."""
    con = con or db.connect()
    cls, _, _, _ = _meta(con)
    out = []
    tables = [r["name"] for r in db.query(con, "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'gov_%' "
                                              "AND name NOT LIKE 'dq_%' AND name NOT LIKE 'agent_%' AND name NOT LIKE 'sqlite_%'")]
    for t in tables:
        for col in db.query(con, f"PRAGMA table_info({t})"):
            c = col["name"]
            declared = cls.get((t, c))
            detected = None
            if "CHAR" in col["type"].upper() or "DATE" in col["type"].upper() or "TEXT" in col["type"].upper():
                vals = [r[0] for r in con.execute(f"SELECT {c} FROM {t} WHERE {c} IS NOT NULL LIMIT {sample}")]
                for kind, pat in PII_PATTERNS.items():
                    if vals and sum(bool(pat.match(str(v))) for v in vals) / len(vals) >= 0.8:
                        detected = kind
                        break
                if not detected and c in ("full_name", "first_name", "last_name", "name"):
                    detected = "name"
            if (declared and declared["pii_type"]) or detected:
                out.append({"table": t, "column": c, "declared_pii_type": declared["pii_type"] if declared else None,
                            "detected_pii_type": detected,
                            "classification": declared["classification"] if declared else "UNCLASSIFIED",
                            "masking_rule": declared["masking_rule"] if declared else None,
                            "status": "governed" if declared else "UNGOVERNED: add to the classification catalog"})
    return out


def governed_connection(role: str) -> tuple[sqlite3.Connection, dict]:
    """A read-only session where the role's masking and row filters are enforced."""
    if role not in POLICY["roles"]:
        raise AccessDenied(f"unknown role {role}")
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    con.create_function("mask_email", 1, _mask_email, deterministic=True)
    con.create_function("mask_phone", 1, _mask_phone, deterministic=True)
    con.create_function("hash_id", 1, _hash, deterministic=True)
    cls, grants, rows, deny = _meta(con)
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    state = {"views": set(), "denied": set(), "reads": set(), "full": set()}
    for t in tables:
        level = grants.get((role, t), "none")
        pred = rows.get((role, t))
        if level == "none":
            state["denied"].add(t)
            continue
        denied_cols = deny.get((role, t), set())
        if level == "full" and not pred and not denied_cols:
            state["full"].add(t)
            continue
        cols = []
        for col in con.execute(f"PRAGMA table_info({t})"):
            c, meta = col[1], cls.get((t, col[1]))
            if c in denied_cols:
                continue
            if level == "masked" and meta and meta["masking_rule"]:
                cols.append(f"{MASKS[meta['masking_rule']].format(c=c)} AS {c}")
            else:
                cols.append(c)
        con.execute(f"CREATE TEMP VIEW {t} AS SELECT {', '.join(cols)} FROM main.{t}" + (f" WHERE {pred}" if pred else ""))
        state["views"].add(t)

    def authorizer(action, arg1, arg2, dbname, source):
        if action not in SAFE_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and dbname == "main":
            if arg1 in state["denied"]:
                return sqlite3.SQLITE_DENY
            if arg1 in state["views"] and source != arg1:      # base table may only be read through its governed view
                return sqlite3.SQLITE_DENY
            state["reads"].add((arg1, arg2))
        return sqlite3.SQLITE_OK

    con.set_authorizer(authorizer)
    return con, state


def _audit(role: str, agent: str, sql: str, decision: str, detail: str) -> None:
    con = db.connect()
    con.execute("INSERT INTO gov_audit_log VALUES (?,?,?,?,?,?,?)",
                (str(uuid.uuid4()), datetime.now().isoformat(sep=" ", timespec="seconds"), role, agent, sql, decision, detail[:400]))
    con.commit()
    con.close()


def _check_sql(sql: str) -> str:
    s = sql.strip().rstrip(";")
    if ";" in s:
        raise AccessDenied("only one statement per request")
    if not re.match(r"^\s*(SELECT|WITH)\b", s, re.I):
        raise AccessDenied("only SELECT queries are allowed")
    return s


def run_governed(role: str, sql: str, agent: str = "user", max_rows: int = MAX_RESULT_ROWS) -> dict:
    """Execute SQL as `role`. Returns rows plus the governance decision; raises AccessDenied when blocked."""
    try:
        s = _check_sql(sql)
        con, state = governed_connection(role)
        deny = _meta()[3]
        try:
            cur = con.execute(s)
        except sqlite3.DatabaseError as e:
            if m := re.search(r"no such column: (\w+\.)?(\w+)", str(e)):
                col = m.group(2)
                if any(col in cols for (r_, _t), cols in deny.items() if r_ == role):
                    raise AccessDenied(f"column {col} is not available to role {role}") from e
            if "not authorized" in str(e) or "prohibited" in str(e):
                tables = sorted(t for t in state["denied"] if re.search(rf"\b{t}\b", s)) \
                    or sorted(t for t in state["views"] if re.search(rf"\bmain\.{t}\b", s))
                raise AccessDenied(f"role {role} is not authorized to read {', '.join(tables) or 'that data'} directly") from e
            raise
        cols = [d[0] for d in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchmany(max_rows + 1)]
        truncated = len(rows) > max_rows
        read_tables = {r[0] for r in state["reads"]}
        masked = sorted(f"{t}.{c}" for t in read_tables & state["views"] for c in cols
                        if access(role, t, [c])["columns"].get(c, "").startswith("masked"))
        filtered = sorted(t for t in state["views"] if any(t == r[0] for r in state["reads"]) and access(role, t)["row_filter"])
        decision = "masked" if masked else "allowed"
        detail = json.dumps({"masked_columns": masked, "row_filters": filtered})
        _audit(role, agent, s, decision, detail)
        return {"decision": decision, "columns": cols, "rows": rows[:max_rows], "truncated": truncated,
                "masked_columns": masked, "row_filtered_tables": filtered,
                "row_filters": {t: access(role, t)["row_filter"] for t in filtered}}
    except AccessDenied as e:
        _audit(role, agent, sql, "denied", str(e))
        raise


# ---------------- tools ----------------

@tool
def explain_classification(table: str, column: str = "") -> dict:
    """Explain the sensitivity classification of a column (or every classified column of a table)."""
    if column:
        return classification(table, column)
    cols = [r["name"] for r in db.query(db.connect(), f"PRAGMA table_info({table})")] if re.fullmatch(r"\w+", table) else []
    return {"table": table, "columns": [classification(table, c) for c in cols], "levels": LEVELS}


@tool
def check_access(role: str, table: str, columns: list[str] | None = None) -> dict:
    """What a role may see in a table: allowed, masked or denied per column, plus any row filter."""
    return access(role, table, columns)


@tool
def find_pii_columns() -> list[dict]:
    """Find PII columns: declared in the classification catalog and detected by scanning sample values."""
    return scan_pii()


@tool
def governed_query(role: str, sql: str) -> dict:
    """Run a read-only SQL query as a role, with masking, row filters and audit applied."""
    try:
        return run_governed(role, sql, agent="governance")
    except AccessDenied as e:
        return {"decision": "denied", "reason": str(e)}


TOOLS = [explain_classification, check_access, find_pii_columns, governed_query]


def run(request: str, role: str = "analyst", tables: list[str] | None = None) -> AgentResult:
    if llm_backend() == "bedrock":
        answer, called = run_bedrock_agent(SYSTEM_PROMPT, TOOLS, f"Role: {role}\n{request}")
        return AgentResult("governance", answer, {}, called, "bedrock")
    call = ToolTracker()
    q = request.lower()
    lines, data = [], {"role": role}
    if "pii" in q or "personal" in q or "sensitive" in q:
        pii = call(find_pii_columns)
        data["pii"] = pii
        lines.append(f"{len(pii)} PII or identifier columns found:")
        lines += [f"- {p['table']}.{p['column']}: {p['classification']}, {p['declared_pii_type'] or p['detected_pii_type']}, "
                  f"masking {p['masking_rule'] or 'none'} ({p['status']})" for p in pii]
    target = tables or [t for t in ["dim_customer", "fact_subscription_monthly", "fact_order", "fact_budget"] if t in q] \
        or ["dim_customer", "fact_subscription_monthly", "fact_order", "fact_budget"]
    if "classif" in q or "explain" in q:
        for t in target[:2]:
            ex = call(explain_classification, table=t)
            data.setdefault("classifications", {})[t] = ex
            lines.append(f"{t}:")
            lines += [f"- {c['column']}: {c['classification']}. {c['meaning']}" for c in ex["columns"] if c["classification"] != "INTERNAL"]
    data["access"] = {}
    lines.append(f"Access for role '{role}' ({POLICY['roles'].get(role, {}).get('description', 'unknown role')}):")
    for t in target:
        a = call(check_access, role=role, table=t)
        data["access"][t] = a
        masked = [c for c, v in a.get("columns", {}).items() if v.startswith("masked")]
        lines.append(f"- {t}: {a['decision']}" + (f"; masked: {', '.join(masked)}" if masked else "")
                     + (f"; rows limited to {a['row_filter']}" if a.get("row_filter") else ""))
    return AgentResult("governance", "\n".join(lines), data, call.called)
