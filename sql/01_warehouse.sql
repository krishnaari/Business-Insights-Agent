-- =====================================================================
-- Business Insights Agent: analytics model in the cloud database.
-- Star schema for a broadband / mobile / TV provider. Portable ANSI SQL:
-- runs on PostgreSQL-compatible cloud databases and on SQLite (local, CI).
-- Primary and foreign keys are declared so the Schema Understanding Agent
-- can read relationships from the catalog instead of guessing.
-- =====================================================================

-- One row per calendar month.
CREATE TABLE IF NOT EXISTS dim_month (
    month_key     INTEGER     PRIMARY KEY,          -- YYYYMM
    month_start   DATE        NOT NULL,
    month_name    VARCHAR(9)  NOT NULL,
    quarter       VARCHAR(7)  NOT NULL,             -- 2026-Q3
    year          INTEGER     NOT NULL
);

-- One row per sales / service region.
CREATE TABLE IF NOT EXISTS dim_region (
    region_id     VARCHAR(8)  PRIMARY KEY,
    region_name   VARCHAR(32) NOT NULL
);

-- One row per sellable product.
CREATE TABLE IF NOT EXISTS dim_product (
    product_id    VARCHAR(8)   PRIMARY KEY,
    product_name  VARCHAR(48)  NOT NULL,
    product_line  VARCHAR(16)  NOT NULL CHECK (product_line IN ('Internet', 'Mobile', 'TV', 'Voice')),
    list_price    DECIMAL(8,2) NOT NULL
);

-- One row per sales channel.
CREATE TABLE IF NOT EXISTS dim_channel (
    channel_id    VARCHAR(8)  PRIMARY KEY,
    channel_name  VARCHAR(24) NOT NULL
);

-- One row per customer. Contains PII: governed by the Data Governance Agent.
CREATE TABLE IF NOT EXISTS dim_customer (
    customer_id     VARCHAR(10)  PRIMARY KEY,
    full_name       VARCHAR(64)  NOT NULL,
    email           VARCHAR(96),
    phone           VARCHAR(20),
    street_address  VARCHAR(96),
    date_of_birth   DATE,
    segment         VARCHAR(12)  NOT NULL CHECK (segment IN ('Residential', 'SMB')),
    region_id       VARCHAR(8)   NOT NULL REFERENCES dim_region(region_id),
    signup_date     DATE         NOT NULL
);

-- One row per customer, product and month the subscription was active.
CREATE TABLE IF NOT EXISTS fact_subscription_monthly (
    month_key     INTEGER      NOT NULL REFERENCES dim_month(month_key),
    customer_id   VARCHAR(10)  NOT NULL REFERENCES dim_customer(customer_id),
    product_id    VARCHAR(8)   NOT NULL REFERENCES dim_product(product_id),
    region_id     VARCHAR(8)   NOT NULL REFERENCES dim_region(region_id),
    channel_id    VARCHAR(8)   NOT NULL REFERENCES dim_channel(channel_id),
    mrr           DECIMAL(9,2) NOT NULL,            -- monthly recurring revenue after discount
    discount_amt  DECIMAL(9,2) NOT NULL DEFAULT 0,
    is_new        SMALLINT     NOT NULL CHECK (is_new IN (0, 1)),
    is_churned    SMALLINT     NOT NULL CHECK (is_churned IN (0, 1)),
    PRIMARY KEY (month_key, customer_id, product_id)
);
CREATE INDEX IF NOT EXISTS ix_sub_month_region ON fact_subscription_monthly (month_key, region_id);
CREATE INDEX IF NOT EXISTS ix_sub_product ON fact_subscription_monthly (product_id, month_key);

-- One row per order line. Loaded daily; known data quality issues are monitored.
CREATE TABLE IF NOT EXISTS fact_order (
    order_line_id INTEGER      PRIMARY KEY,          -- surrogate load key
    order_id      VARCHAR(12)  NOT NULL,             -- business key, should be unique
    order_date    DATE         NOT NULL,
    month_key     INTEGER      NOT NULL REFERENCES dim_month(month_key),
    customer_id   VARCHAR(10)  REFERENCES dim_customer(customer_id),
    product_id    VARCHAR(8)   REFERENCES dim_product(product_id),
    channel_id    VARCHAR(8)   NOT NULL,             -- no declared FK in the source: inferred by the Schema Agent
    region_id     VARCHAR(8)   NOT NULL,             -- no declared FK in the source: inferred by the Schema Agent
    amount        DECIMAL(9,2) NOT NULL,
    order_status  VARCHAR(12)  NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_order_date ON fact_order (order_date);

-- One row per month, region and product line: the financial plan.
CREATE TABLE IF NOT EXISTS fact_budget (
    month_key     INTEGER       NOT NULL REFERENCES dim_month(month_key),
    region_id     VARCHAR(8)    NOT NULL REFERENCES dim_region(region_id),
    product_line  VARCHAR(16)   NOT NULL,
    budget_mrr    DECIMAL(12,2) NOT NULL,
    PRIMARY KEY (month_key, region_id, product_line)
);
