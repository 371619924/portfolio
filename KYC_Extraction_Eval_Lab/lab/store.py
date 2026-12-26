"""Eval runs and the human review queue, in SQLite."""
from __future__ import annotations

import json
import sqlite3
import threading

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, name TEXT NOT NULL, at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS results(run_id INTEGER NOT NULL REFERENCES runs(id), dataset TEXT NOT NULL, case_id INTEGER NOT NULL,
  correct INTEGER NOT NULL, flagged INTEGER NOT NULL, failures TEXT NOT NULL, PRIMARY KEY(run_id, dataset, case_id)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY, text TEXT NOT NULL, proposed TEXT NOT NULL, reasons TEXT NOT NULL,
  final TEXT, reviewer TEXT);
"""
COMPARE = """
SELECT a.dataset, COUNT(*) AS cases, SUM(a.correct) AS before, SUM(b.correct) AS after,
       SUM(a.correct = 0 AND b.correct = 1) AS fixed, SUM(a.correct = 1 AND b.correct = 0) AS broken
FROM results a JOIN results b USING(dataset, case_id) WHERE a.run_id = ? AND b.run_id = ? GROUP BY a.dataset ORDER BY a.dataset"""


class Store:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    def rows(self, sql: str, args=()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args)]

    def add_run(self, name: str, rows: list[tuple]) -> int:
        with self.lock:
            self.db.execute("BEGIN")
            run = self.db.execute("INSERT INTO runs(name) VALUES(?)", (name,)).lastrowid
            self.db.executemany("INSERT INTO results VALUES(?,?,?,?,?,?)", [(run, d, i, c, f, json.dumps(x)) for d, i, c, f, x in rows])
            self.db.execute("COMMIT")
        return run

    def compare(self, before: int, after: int) -> list[dict]:
        return self.rows(COMPARE, (before, after))

    def gate(self, before: int, after: int, allowed_drop: float = 0.01) -> list[str]:
        """Reasons not to ship. An average can rise while one kind of document gets worse."""
        return [f"{r['dataset']} fell from {r['before'] / r['cases']:.1%} to {r['after'] / r['cases']:.1%}"
                for r in self.compare(before, after) if (r["before"] - r["after"]) / r["cases"] > allowed_drop]

    def ask(self, text: str, fields: dict | None, reasons: list[str]) -> int:
        with self.lock:
            return self.db.execute("INSERT INTO reviews(text,proposed,reasons) VALUES(?,?,?)", (text, json.dumps(fields), json.dumps(reasons))).lastrowid

    def answer(self, review_id: int, fields: dict, reviewer: str) -> bool:
        with self.lock:
            return self.db.execute("UPDATE reviews SET final=?, reviewer=? WHERE id=? AND final IS NULL", (json.dumps(fields), reviewer, review_id)).rowcount == 1
