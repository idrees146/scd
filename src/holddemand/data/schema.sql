-- Part 1: subset of Koha core tables (column names follow kohastructure.sql, commit 40f6a6a).
-- Types are simplified for SQLite. Only columns used by the workflow are kept.
CREATE TABLE IF NOT EXISTS biblio (
  biblionumber INTEGER PRIMARY KEY,
  title TEXT NOT NULL,
  author TEXT,
  datecreated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS borrowers (
  borrowernumber INTEGER PRIMARY KEY,
  cardnumber TEXT UNIQUE,
  surname TEXT, firstname TEXT, email TEXT
);
CREATE TABLE IF NOT EXISTS user_permissions (
  borrowernumber INTEGER NOT NULL REFERENCES borrowers(borrowernumber),
  code TEXT NOT NULL,
  PRIMARY KEY (borrowernumber, code)
);
CREATE TABLE IF NOT EXISTS items (
  itemnumber INTEGER PRIMARY KEY,
  biblionumber INTEGER NOT NULL REFERENCES biblio(biblionumber),
  homebranch TEXT NOT NULL DEFAULT 'MAIN',
  itype TEXT,
  notforloan INTEGER NOT NULL DEFAULT 0,
  damaged INTEGER NOT NULL DEFAULT 0,
  itemlost INTEGER NOT NULL DEFAULT 0,
  withdrawn INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS reserves (
  reserve_id INTEGER PRIMARY KEY,
  borrowernumber INTEGER NOT NULL REFERENCES borrowers(borrowernumber),
  reservedate TEXT NOT NULL,
  biblionumber INTEGER NOT NULL REFERENCES biblio(biblionumber),
  branchcode TEXT NOT NULL DEFAULT 'MAIN',
  priority INTEGER NOT NULL DEFAULT 0,
  found TEXT,
  itemnumber INTEGER,
  suspend INTEGER NOT NULL DEFAULT 0,
  expirationdate TEXT,
  cancellationdate TEXT
);
CREATE TABLE IF NOT EXISTS old_reserves (
  reserve_id INTEGER PRIMARY KEY,
  borrowernumber INTEGER,
  reservedate TEXT NOT NULL,
  biblionumber INTEGER,
  branchcode TEXT,
  priority INTEGER,
  found TEXT,
  itemnumber INTEGER,
  suspend INTEGER NOT NULL DEFAULT 0,
  expirationdate TEXT,
  cancellationdate TEXT,
  timestamp TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS old_issues (
  issue_id INTEGER PRIMARY KEY,
  borrowernumber INTEGER,
  itemnumber INTEGER REFERENCES items(itemnumber),
  issuedate TEXT NOT NULL,
  returndate TEXT
);
CREATE TABLE IF NOT EXISTS aqorders (
  ordernumber INTEGER PRIMARY KEY,
  biblionumber INTEGER REFERENCES biblio(biblionumber),
  basketno INTEGER,
  quantity INTEGER NOT NULL,
  quantityreceived INTEGER NOT NULL DEFAULT 0,
  datecancellationprinted TEXT
);
CREATE TABLE IF NOT EXISTS systempreferences (
  variable TEXT PRIMARY KEY,
  value TEXT
);
CREATE TABLE IF NOT EXISTS plugin_data (
  plugin_class TEXT NOT NULL,
  plugin_key TEXT NOT NULL,
  plugin_value TEXT,
  PRIMARY KEY (plugin_class, plugin_key)
);

-- Part 2: plugin tables designed in Assignment 2, Table 4. No patron column anywhere (AI-03).
CREATE TABLE IF NOT EXISTS hd_model_version (
  model_version_id INTEGER PRIMARY KEY,
  provider TEXT NOT NULL,
  model_name TEXT NOT NULL,
  trained_at TEXT NOT NULL,
  training_weeks INTEGER,
  features TEXT,
  backtest_mae REAL,
  baseline_mae REAL,
  active INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS hd_run_log (
  run_id INTEGER PRIMARY KEY,
  model_version_id INTEGER REFERENCES hd_model_version(model_version_id),
  started_at TEXT NOT NULL,
  finished_at TEXT,
  provider_used TEXT,
  status TEXT NOT NULL,
  titles_processed INTEGER,
  error_code TEXT,
  latency_ms REAL,
  mae_model REAL,
  mae_baseline REAL
);
CREATE TABLE IF NOT EXISTS hd_snapshot (
  snapshot_id INTEGER PRIMARY KEY,
  run_id INTEGER NOT NULL REFERENCES hd_run_log(run_id),
  biblionumber INTEGER NOT NULL,
  iso_week TEXT NOT NULL,
  new_holds INTEGER NOT NULL,
  checkouts INTEGER NOT NULL,
  active_holds INTEGER NOT NULL,
  holdable_items INTEGER NOT NULL,
  pending_orders INTEGER NOT NULL,
  itype TEXT
);
CREATE TABLE IF NOT EXISTS hd_forecast (
  forecast_id INTEGER PRIMARY KEY,
  run_id INTEGER NOT NULL REFERENCES hd_run_log(run_id),
  biblionumber INTEGER NOT NULL,
  week_ahead INTEGER NOT NULL,
  median REAL NOT NULL,
  low_80 REAL NOT NULL,
  high_80 REAL NOT NULL,
  baseline_sba REAL NOT NULL,
  provider TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS hd_recommendation (
  recommendation_id INTEGER PRIMARY KEY,
  run_id INTEGER NOT NULL REFERENCES hd_run_log(run_id),
  biblionumber INTEGER NOT NULL,
  expected_queue INTEGER NOT NULL,
  queue_low INTEGER NOT NULL,
  queue_high INTEGER NOT NULL,
  target_ratio REAL NOT NULL,
  copies_recommended INTEGER NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('ok','needs_review','blocked','stale')),
  reason TEXT,
  origin TEXT NOT NULL CHECK (origin IN ('ai','baseline'))
);
CREATE TABLE IF NOT EXISTS hd_review (
  review_id INTEGER PRIMARY KEY,
  recommendation_id INTEGER NOT NULL REFERENCES hd_recommendation(recommendation_id),
  reviewer INTEGER NOT NULL,
  action TEXT NOT NULL CHECK (action IN ('accepted','changed','rejected')),
  quantity INTEGER,
  reason TEXT,
  basketno INTEGER,
  reviewed_at TEXT NOT NULL
);
