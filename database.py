"""SQLite 持久化层。只用标准库，无需额外数据库服务。"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Dict, List, Optional

from config import DB_PATH


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS hypotheses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                audience TEXT NOT NULL,
                pain_point TEXT NOT NULL,
                selling_point TEXT NOT NULL,
                expected_result TEXT NOT NULL,
                owner TEXT DEFAULT '',
                tags TEXT DEFAULT '[]',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hypothesis_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                planned_n_control INTEGER NOT NULL,
                planned_n_treatment INTEGER NOT NULL,
                primary_metric TEXT DEFAULT '转化率',
                guardrail_metric TEXT DEFAULT '',
                guardrail_degraded INTEGER DEFAULT 0,
                business_threshold REAL DEFAULT 0.003,
                campaign_owner TEXT DEFAULT '',
                control_owner TEXT DEFAULT '',
                start_date TEXT DEFAULT '',
                period_days INTEGER DEFAULT 7,
                status TEXT DEFAULT 'RUNNING',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS experiment_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL,
                n_control INTEGER NOT NULL,
                conv_control INTEGER NOT NULL,
                n_treatment INTEGER NOT NULL,
                conv_treatment INTEGER NOT NULL,
                p_value REAL,
                absolute_lift REAL,
                verdict TEXT,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS failure_archive (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                termination_reason TEXT NOT NULL,
                result_summary TEXT DEFAULT '',
                lessons TEXT NOT NULL,
                reusable_tags TEXT DEFAULT '[]',
                sample_size INTEGER DEFAULT 0,
                period TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
            """
        )
        conn.commit()


def _row_to_dict(row: sqlite3.Row) -> Dict:
    d = dict(row)
    for key in ("tags", "reusable_tags"):
        if key in d:
            try:
                d[key] = json.loads(d[key] or "[]")
            except (ValueError, TypeError):
                d[key] = []
    if "guardrail_degraded" in d:
        d["guardrail_degraded"] = bool(d["guardrail_degraded"])
    return d


# ---------- 假设 ----------
def create_hypothesis(data: Dict) -> int:
    with _conn() as conn:
        cur = conn.execute(
            """INSERT INTO hypotheses
               (title, audience, pain_point, selling_point, expected_result, owner, tags, created_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                data["title"], data["audience"], data["pain_point"],
                data["selling_point"], data["expected_result"], data.get("owner", ""),
                json.dumps(data.get("tags", []), ensure_ascii=False), _now(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_hypotheses() -> List[Dict]:
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM hypotheses ORDER BY id DESC").fetchall()
    return [_row_to_dict(r) for r in rows]


# ---------- 实验 ----------
def create_experiment(data: Dict) -> int:
    with _conn() as conn:
        cur = conn.execute(
            """INSERT INTO experiments
               (hypothesis_id, name, planned_n_control, planned_n_treatment, primary_metric,
                guardrail_metric, guardrail_degraded, business_threshold, campaign_owner,
                control_owner, start_date, period_days, status, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                data["hypothesis_id"], data["name"], data["planned_n_control"],
                data["planned_n_treatment"], data.get("primary_metric", "转化率"),
                data.get("guardrail_metric", ""), int(data.get("guardrail_degraded", False)),
                data.get("business_threshold", 0.003), data.get("campaign_owner", ""),
                data.get("control_owner", ""), data.get("start_date", ""),
                data.get("period_days", 7), "RUNNING", _now(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_experiments() -> List[Dict]:
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM experiments ORDER BY id DESC").fetchall()
    return [_row_to_dict(r) for r in rows]


def get_experiment(experiment_id: int) -> Optional[Dict]:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM experiments WHERE id=?", (experiment_id,)).fetchone()
    return _row_to_dict(row) if row else None


def update_experiment_status(experiment_id: int, status: str) -> None:
    with _conn() as conn:
        conn.execute("UPDATE experiments SET status=? WHERE id=?", (status, experiment_id))
        conn.commit()


# ---------- 分析结果 ----------
def save_result(experiment_id: int, result: Dict, verdict: str) -> int:
    with _conn() as conn:
        cur = conn.execute(
            """INSERT INTO experiment_results
               (experiment_id, n_control, conv_control, n_treatment, conv_treatment,
                p_value, absolute_lift, verdict, payload, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                experiment_id, result["n_control"], result["conv_control"],
                result["n_treatment"], result["conv_treatment"], result["p_value"],
                result["absolute_lift"], verdict,
                json.dumps(result, ensure_ascii=False), _now(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_results(experiment_id: Optional[int] = None) -> List[Dict]:
    with _conn() as conn:
        if experiment_id is None:
            rows = conn.execute("SELECT * FROM experiment_results ORDER BY id DESC").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM experiment_results WHERE experiment_id=? ORDER BY id DESC",
                (experiment_id,),
            ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ---------- 失败档案 ----------
def create_archive(data: Dict, title: str, sample_size: int, period: str) -> int:
    with _conn() as conn:
        cur = conn.execute(
            """INSERT INTO failure_archive
               (experiment_id, title, termination_reason, result_summary, lessons,
                reusable_tags, sample_size, period, created_at)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                data["experiment_id"], title, data["termination_reason"],
                data.get("result_summary", ""), data["lessons"],
                json.dumps(data.get("reusable_tags", []), ensure_ascii=False),
                sample_size, period, _now(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_archive(q: str = "") -> List[Dict]:
    with _conn() as conn:
        if not q:
            rows = conn.execute("SELECT * FROM failure_archive ORDER BY id DESC").fetchall()
        else:
            kw = f"%{q}%"
            rows = conn.execute(
                """SELECT * FROM failure_archive
                   WHERE title LIKE ? OR termination_reason LIKE ? OR lessons LIKE ?
                      OR reusable_tags LIKE ? OR result_summary LIKE ?
                   ORDER BY id DESC""",
                (kw, kw, kw, kw, kw),
            ).fetchall()
    return [_row_to_dict(r) for r in rows]


def count_hypotheses() -> int:
    with _conn() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM hypotheses").fetchone()[0])
