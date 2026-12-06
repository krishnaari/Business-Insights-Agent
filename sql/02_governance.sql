-- =====================================================================
-- Governance and agent operations metadata, kept in the same cloud database.
-- Loaded from conf/governance_policy.yaml; read by the Data Governance Agent.
-- =====================================================================

-- One row per column with a classification. Unlisted columns default to INTERNAL.
CREATE TABLE IF NOT EXISTS gov_column_classification (
    table_name      VARCHAR(64) NOT NULL,
    column_name     VARCHAR(64) NOT NULL,
    classification  VARCHAR(16) NOT NULL CHECK (classification IN ('PUBLIC', 'INTERNAL', 'CONFIDENTIAL', 'RESTRICTED')),
    pii_type        VARCHAR(24),                     -- name, email, phone, address, date_of_birth, identifier
    masking_rule    VARCHAR(24),                     -- mask_email, mask_phone, redact, year_only, hash
    PRIMARY KEY (table_name, column_name)
);

-- One row per role and table: what level of access the role has.
CREATE TABLE IF NOT EXISTS gov_table_grant (
    role_name     VARCHAR(32) NOT NULL,
    table_name    VARCHAR(64) NOT NULL,
    access_level  VARCHAR(8)  NOT NULL CHECK (access_level IN ('full', 'masked', 'none')),
    PRIMARY KEY (role_name, table_name)
);

-- Column-level deny: the column does not exist for the role.
CREATE TABLE IF NOT EXISTS gov_column_deny (
    role_name    VARCHAR(32) NOT NULL,
    table_name   VARCHAR(64) NOT NULL,
    column_name  VARCHAR(64) NOT NULL,
    PRIMARY KEY (role_name, table_name, column_name)
);

-- Row-level security: a role only sees rows that satisfy the predicate.
CREATE TABLE IF NOT EXISTS gov_row_policy (
    role_name   VARCHAR(32)  NOT NULL,
    table_name  VARCHAR(64)  NOT NULL,
    predicate   VARCHAR(256) NOT NULL,
    PRIMARY KEY (role_name, table_name)
);

-- Every governed query: who, what, decision. Append only.
CREATE TABLE IF NOT EXISTS gov_audit_log (
    audit_id       VARCHAR(36)  PRIMARY KEY,
    logged_at      TIMESTAMP    NOT NULL,
    role_name      VARCHAR(32)  NOT NULL,
    agent          VARCHAR(32)  NOT NULL,
    sql_text       TEXT         NOT NULL,
    decision       VARCHAR(8)   NOT NULL CHECK (decision IN ('allowed', 'masked', 'denied')),
    detail         VARCHAR(400)
);

-- One row per data quality rule per run.
CREATE TABLE IF NOT EXISTS dq_result (
    run_id        VARCHAR(36)  NOT NULL,
    rule_name     VARCHAR(64)  NOT NULL,
    table_name    VARCHAR(64)  NOT NULL,
    rule_type     VARCHAR(24)  NOT NULL,
    severity      VARCHAR(8)   NOT NULL,
    status        VARCHAR(8)   NOT NULL CHECK (status IN ('pass', 'warn', 'fail')),
    failed_rows   INTEGER      NOT NULL,
    detail        VARCHAR(400),
    checked_at    TIMESTAMP    NOT NULL,
    PRIMARY KEY (run_id, rule_name)
);

-- Every agent request: which agents ran, how long, outcome.
CREATE TABLE IF NOT EXISTS agent_run (
    run_id       VARCHAR(36)  PRIMARY KEY,
    started_at   TIMESTAMP    NOT NULL,
    role_name    VARCHAR(32)  NOT NULL,
    question     TEXT         NOT NULL,
    agents       VARCHAR(128) NOT NULL,
    backend      VARCHAR(8)   NOT NULL,
    latency_ms   INTEGER      NOT NULL,
    outcome      VARCHAR(16)  NOT NULL
);
