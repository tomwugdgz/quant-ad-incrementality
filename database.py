"""SQLite 持久化层。只用标准库，无需额外数据库服务。"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Dict, List, Optional

from config import DB_PATH
import optimal_stopping_engine as stopping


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
            CREATE TABLE IF NOT EXISTS demands (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                crowd TEXT NOT NULL,
                situation TEXT NOT NULL,
                motivations TEXT DEFAULT '[]',
                tradeoff TEXT DEFAULT '',
                status TEXT DEFAULT 'OBSERVED',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS demand_evidence (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                demand_id INTEGER NOT NULL,
                tier TEXT NOT NULL,
                description TEXT DEFAULT '',
                volume INTEGER DEFAULT 0,
                source_type TEXT DEFAULT 'organic',
                polarity TEXT DEFAULT 'positive',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS demand_solutions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                demand_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                kind TEXT DEFAULT 'product',
                note TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS survey_responses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                demand_id INTEGER,
                batch_tag TEXT DEFAULT '',
                crowd TEXT DEFAULT '',
                situation TEXT DEFAULT '',
                pain_quote TEXT DEFAULT '',
                motivation TEXT DEFAULT '',
                wtp REAL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS related_products (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                demand_id INTEGER,
                name TEXT NOT NULL,
                relation TEXT DEFAULT 'direct',
                target_crowd TEXT DEFAULT '',
                scenario TEXT DEFAULT '',
                price REAL,
                selling_point TEXT DEFAULT '',
                weakness TEXT DEFAULT '',
                covered_motivations TEXT DEFAULT '[]',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS satisfaction_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                demand_id INTEGER,
                product_name TEXT DEFAULT '',
                source TEXT DEFAULT '',
                n_reviews INTEGER DEFAULT 0,
                mean_score REAL,
                top2box REAL,
                confidence REAL,
                fused_action TEXT,
                conflict INTEGER DEFAULT 0,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS stopping_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                n INTEGER NOT NULL,
                k INTEGER NOT NULL,
                metric_name TEXT DEFAULT '转化率',
                status TEXT DEFAULT 'RUNNING',
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS stopping_candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                seq INTEGER NOT NULL,
                value REAL NOT NULL,
                label TEXT DEFAULT '',
                phase TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(session_id, seq)
            );
            CREATE TABLE IF NOT EXISTS stopping_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                candidate_seq INTEGER NOT NULL,
                value REAL NOT NULL,
                baseline REAL NOT NULL,
                action TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        # 老库迁移：hypotheses 增加 demand_id 列（幂等）
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(hypotheses)").fetchall()]
        if "demand_id" not in cols:
            conn.execute("ALTER TABLE hypotheses ADD COLUMN demand_id INTEGER")
        conn.commit()


def _row_to_dict(row: sqlite3.Row) -> Dict:
    d = dict(row)
    for key in ("tags", "reusable_tags", "motivations", "covered_motivations"):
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
    cols = ["title", "audience", "pain_point", "selling_point", "expected_result",
            "owner", "tags", "created_at"]
    vals = [
        data["title"], data["audience"], data["pain_point"],
        data["selling_point"], data["expected_result"], data.get("owner", ""),
        json.dumps(data.get("tags", []), ensure_ascii=False), _now(),
    ]
    demand_id = data.get("demand_id")
    if demand_id:
        cols.append("demand_id")
        vals.append(int(demand_id))
    with _conn() as conn:
        cur = conn.execute(
            f"INSERT INTO hypotheses ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
            tuple(vals),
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


# ---------- 需求本体：需求 → 证据 / 解法 / 假设 / 实验回写 ----------
def create_demand(data: Dict) -> int:
    with _conn() as conn:
        cur = conn.execute(
            """INSERT INTO demands (title, crowd, situation, motivations, tradeoff, status, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (
                data["title"], data["crowd"], data["situation"],
                json.dumps(data.get("motivations", []), ensure_ascii=False),
                data.get("tradeoff", ""), "OBSERVED", _now(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def add_demand_evidence(demand_id: int, data: Dict) -> int:
    with _conn() as conn:
        cur = conn.execute(
            """INSERT INTO demand_evidence
               (demand_id, tier, description, volume, source_type, polarity, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (
                demand_id, data["tier"], data.get("description", ""),
                int(data.get("volume", 0)), data.get("source_type", "organic"),
                data.get("polarity", "positive"), _now(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def add_demand_solution(demand_id: int, data: Dict) -> int:
    with _conn() as conn:
        cur = conn.execute(
            """INSERT INTO demand_solutions (demand_id, name, kind, note, created_at)
               VALUES (?,?,?,?,?)""",
            (demand_id, data["name"], data.get("kind", "product"),
             data.get("note", ""), _now()),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_demand(demand_id: int) -> Optional[Dict]:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM demands WHERE id=?", (demand_id,)).fetchone()
    return _row_to_dict(row) if row else None


def _demand_context(conn: sqlite3.Connection, demand_id: int) -> Dict:
    """取需求的证据、解法、关联假设与实验上下文。"""
    evidence = [
        _row_to_dict(r) for r in conn.execute(
            "SELECT * FROM demand_evidence WHERE demand_id=? ORDER BY id",
            (demand_id,),
        ).fetchall()
    ]
    solutions = [
        _row_to_dict(r) for r in conn.execute(
            "SELECT * FROM demand_solutions WHERE demand_id=? ORDER BY id",
            (demand_id,),
        ).fetchall()
    ]
    hypotheses = [
        _row_to_dict(r) for r in conn.execute(
            "SELECT * FROM hypotheses WHERE demand_id=? ORDER BY id", (demand_id,)
        ).fetchall()
    ]
    running = 0
    if hypotheses:
        ids = tuple(h["id"] for h in hypotheses)
        placeholders = ",".join("?" * len(ids))
        running = int(conn.execute(
            f"SELECT COUNT(*) FROM experiments WHERE hypothesis_id IN ({placeholders}) "
            f"AND status='RUNNING'", ids,
        ).fetchone()[0])
    return {"evidence": evidence, "solutions": solutions,
            "hypotheses": hypotheses, "running_experiments": running}


def refresh_demand_status(demand_id: int) -> Dict:
    """重算需求的可信度、完整性与状态，写回 demands.status。"""
    import demand_ontology as ont

    with _conn() as conn:
        row = conn.execute("SELECT * FROM demands WHERE id=?", (demand_id,)).fetchone()
        if not row:
            raise ValueError("需求不存在")
        demand = _row_to_dict(row)
        ctx = _demand_context(conn, demand_id)
    cred = ont.score_demand(ctx["evidence"])
    comp = ont.demand_completeness(demand, ctx["solutions"])
    status = ont.derive_status(
        ctx["evidence"], len(ctx["hypotheses"]), ctx["running_experiments"],
    )
    with _conn() as conn:
        conn.execute("UPDATE demands SET status=? WHERE id=?", (status, demand_id))
        conn.commit()
    return {
        "demand": demand,
        "credibility": cred["credibility"],
        "warnings": cred["warnings"],
        "completeness": comp["score"],
        "missing": comp["missing"],
        "status": status,
        "hypotheses": ctx["hypotheses"],
        "running_experiments": ctx["running_experiments"],
        "solutions": ctx["solutions"],
        "evidence": ctx["evidence"],
    }


def list_demands() -> List[Dict]:
    out = []
    with _conn() as conn:
        rows = conn.execute("SELECT id FROM demands ORDER BY id DESC").fetchall()
        ids = [r["id"] for r in rows]
    for did in ids:
        out.append(refresh_demand_status(did))
    return out


def get_demand_graph(demand_id: int) -> Optional[Dict]:
    """本体图：需求 → 解法/替代品 → 假设 → 实验 → 结果。"""
    with _conn() as conn:
        row = conn.execute("SELECT * FROM demands WHERE id=?", (demand_id,)).fetchone()
        if not row:
            return None
        demand = _row_to_dict(row)
        ctx = _demand_context(conn, demand_id)
        exps: List[Dict] = []
        results: List[Dict] = []
        if ctx["hypotheses"]:
            ids = tuple(h["id"] for h in ctx["hypotheses"])
            ph = ",".join("?" * len(ids))
            exps = [_row_to_dict(r) for r in conn.execute(
                f"SELECT * FROM experiments WHERE hypothesis_id IN ({ph}) ORDER BY id",
                ids,
            ).fetchall()]
            exp_ids = tuple(e["id"] for e in exps)
            if exp_ids:
                ph2 = ",".join("?" * len(exp_ids))
                results = [_row_to_dict(r) for r in conn.execute(
                    f"SELECT * FROM experiment_results WHERE experiment_id IN ({ph2}) "
                    f"ORDER BY id", exp_ids,
                ).fetchall()]
    return {
        "demand": demand,
        "evidence": ctx["evidence"],
        "solutions": ctx["solutions"],
        "hypotheses": ctx["hypotheses"],
        "experiments": exps,
        "results": results,
    }


def write_back_verdict(hypothesis_id: int, verdict: str, absolute_lift: float) -> Optional[int]:
    """实验结论回写需求本体：SCALE/ITERATE=正向证据，STOP=负向证据。"""
    with _conn() as conn:
        row = conn.execute(
            "SELECT demand_id FROM hypotheses WHERE id=?", (hypothesis_id,)
        ).fetchone()
        demand_id = row["demand_id"] if row else None
    if not demand_id:
        return None
    polarity = "positive" if verdict in ("SCALE", "ITERATE") else "negative"
    add_demand_evidence(demand_id, {
        "tier": "experiment",
        "description": f"假设#{hypothesis_id} 实验 verdict={verdict} 增量={absolute_lift:+.4f}",
        "volume": 1,
        "source_type": "organic",
        "polarity": polarity,
    })
    refresh_demand_status(demand_id)
    return demand_id


def count_demands() -> int:
    with _conn() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM demands").fetchone()[0])


# ---------- 双端挖掘：客户调研（需求端） + 相关产品（产品端） ----------
def save_survey_batch(demand_id: Optional[int], batch_tag: str, responses: List[Dict]) -> int:
    with _conn() as conn:
        cur = conn.executemany(
            """INSERT INTO survey_responses
               (demand_id, batch_tag, crowd, situation, pain_quote, motivation, wtp, created_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            [
                (demand_id, batch_tag, r.get("crowd", ""), r.get("situation", ""),
                 r.get("pain_quote", ""), r.get("motivation", ""),
                 r.get("wtp"), _now())
                for r in responses
            ],
        )
        conn.commit()
    # 调研作为"评论/用户原声"层证据进入需求本体
    if demand_id and responses:
        add_demand_evidence(demand_id, {
            "tier": "comment",
            "description": f"客户调研批次「{batch_tag}」{len(responses)} 条",
            "volume": len(responses),
            "source_type": "organic",
        })
        refresh_demand_status(demand_id)
    return len(responses)


def list_survey_responses(demand_id: Optional[int] = None) -> List[Dict]:
    with _conn() as conn:
        if demand_id is None:
            rows = conn.execute("SELECT * FROM survey_responses ORDER BY id DESC").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM survey_responses WHERE demand_id=? ORDER BY id DESC",
                (demand_id,),
            ).fetchall()
    out = []
    for r in rows:
        d = _row_to_dict(r)
        if "wtp" in d:
            d["wtp"] = None if d["wtp"] is None else float(d["wtp"])
        out.append(d)
    return out


def create_related_product(data: Dict) -> int:
    with _conn() as conn:
        cur = conn.execute(
            """INSERT INTO related_products
               (demand_id, name, relation, target_crowd, scenario, price,
                selling_point, weakness, covered_motivations, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                data.get("demand_id"), data["name"], data.get("relation", "direct"),
                data.get("target_crowd", ""), data.get("scenario", ""),
                data.get("price"), data.get("selling_point", ""),
                data.get("weakness", ""),
                json.dumps(data.get("covered_motivations", []), ensure_ascii=False),
                _now(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_related_products(demand_id: Optional[int] = None) -> List[Dict]:
    with _conn() as conn:
        if demand_id is None:
            rows = conn.execute("SELECT * FROM related_products ORDER BY id DESC").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM related_products WHERE demand_id=? ORDER BY id DESC",
                (demand_id,),
            ).fetchall()
    return [_row_to_dict(r) for r in rows]


def count_survey_responses() -> int:
    with _conn() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM survey_responses").fetchone()[0])


def link_hypothesis_demand(hypothesis_id: int, demand_id: int) -> None:
    with _conn() as conn:
        conn.execute("UPDATE hypotheses SET demand_id=? WHERE id=?",
                     (demand_id, hypothesis_id))
        conn.commit()


# ---------- SSR 满意度混合预测 ----------
def save_prediction(data: Dict) -> int:
    """预测结果单独存档；合成评价永不回写需求可信度，避免污染真实证据。"""
    ssr = data.get("ssr") or {}
    fused = data.get("fused") or {}
    with _conn() as conn:
        cur = conn.execute(
            """INSERT INTO satisfaction_predictions
               (demand_id, product_name, source, n_reviews, mean_score, top2box,
                confidence, fused_action, conflict, payload, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                data.get("demand_id"), data.get("product_name", ""), data.get("source", ""),
                int(ssr.get("n", 0)), ssr.get("mean_score"), ssr.get("top2box"),
                fused.get("confidence"), fused.get("action"),
                1 if fused.get("conflict") else 0,
                json.dumps(data, ensure_ascii=False), data.get("created_at", _now()),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_predictions(demand_id: Optional[int] = None) -> List[Dict]:
    with _conn() as conn:
        if demand_id is None:
            rows = conn.execute(
                "SELECT * FROM satisfaction_predictions ORDER BY id DESC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM satisfaction_predictions WHERE demand_id=? ORDER BY id DESC",
                (demand_id,),
            ).fetchall()
    out = []
    for row in rows:
        d = dict(row)
        d["conflict"] = bool(d["conflict"])
        try:
            d["result"] = json.loads(d.pop("payload") or "{}")
        except (ValueError, TypeError):
            d["result"] = {}
        out.append(d)
    return out


# ---------- 37% 最优停止决策 ----------
def create_stopping_session(data: Dict, k: int) -> int:
    """创建一个候选库会话，k 由 1/e 理论按候选总数 n 算出。"""
    with _conn() as conn:
        cur = conn.execute(
            """INSERT INTO stopping_sessions
               (name, n, k, metric_name, status, created_at)
               VALUES (?,?,?,?,?,?)""",
            (
                data["name"], data["n"], k,
                data.get("metric_name", "转化率"), "RUNNING",
                data.get("created_at", _now()),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_stopping_sessions() -> List[Dict]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM stopping_sessions ORDER BY id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_stopping_session(session_id: int) -> Optional[Dict]:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM stopping_sessions WHERE id=?", (session_id,)
        ).fetchone()
    return dict(row) if row else None


def add_stopping_candidate(session_id: int, value: float, label: str = "") -> Dict:
    """录入一个候选并给出决策动作。

    观察期（seq <= k）：只记录，建立基准，返回 OBSERVE_ONLY。
    决策期（seq > k）：候选值严格高于观察期基准即 DECIDE_NOW，否则 SKIP。
    规则只允许一次决策：已有 DECIDE_NOW 后，后续一律 SKIP_AFTER_DECISION。
    """
    with _conn() as conn:
        sess = conn.execute(
            "SELECT * FROM stopping_sessions WHERE id=?", (session_id,)
        ).fetchone()
        if not sess:
            raise ValueError("会话不存在")
        n, k = sess["n"], sess["k"]
        decided = conn.execute(
            """SELECT 1 FROM stopping_decisions
               WHERE session_id=? AND action='DECIDE_NOW' LIMIT 1""",
            (session_id,),
        ).fetchone() is not None
        seq = conn.execute(
            "SELECT COALESCE(MAX(seq),0)+1 FROM stopping_candidates WHERE session_id=?",
            (session_id,),
        ).fetchone()[0]
        phase = "observe" if seq <= k else "decide"
        name = label or f"候选{seq}"
        conn.execute(
            """INSERT INTO stopping_candidates
               (session_id, seq, value, label, phase, created_at)
               VALUES (?,?,?,?,?,?)""",
            (session_id, seq, value, name, phase, _now()),
        )
        baseline_row = conn.execute(
            """SELECT MAX(value) FROM stopping_candidates
               WHERE session_id=? AND phase='observe'""",
            (session_id,),
        ).fetchone()[0]
        baseline = float(baseline_row) if baseline_row is not None else None
        action_info = stopping.decide_action(value, baseline, phase, decided)
        if action_info["action"] == "DECIDE_NOW":
            conn.execute(
                """INSERT INTO stopping_decisions
                   (session_id, candidate_seq, value, baseline, action, created_at)
                   VALUES (?,?,?,?,?,?)""",
                (session_id, seq, value, baseline, "DECIDE_NOW", _now()),
            )
        conn.commit()
    return {
        "session_id": session_id, "seq": seq, "n": n, "k": k,
        "value": value, "label": name, "phase": phase,
        "baseline": round(baseline, 6) if baseline is not None else None,
        "already_decided": decided,
        **action_info,
    }


def get_stopping_status(session_id: int) -> Optional[Dict]:
    """会话全景：基准、阶段、候选清单、决策记录。"""
    with _conn() as conn:
        sess = conn.execute(
            "SELECT * FROM stopping_sessions WHERE id=?", (session_id,)
        ).fetchone()
        if not sess:
            return None
        candidates = conn.execute(
            "SELECT * FROM stopping_candidates WHERE session_id=? ORDER BY seq",
            (session_id,),
        ).fetchall()
        decisions = conn.execute(
            "SELECT * FROM stopping_decisions WHERE session_id=? ORDER BY id",
            (session_id,),
        ).fetchall()
    observe_values = [c["value"] for c in candidates if c["phase"] == "observe"]
    baseline = max(observe_values) if observe_values else None
    return {
        "session_id": session_id,
        "name": sess["name"],
        "n": sess["n"], "k": sess["k"],
        "metric_name": sess["metric_name"],
        "status": sess["status"],
        "observe_ratio": round(sess["k"] / sess["n"], 4),
        "recorded": len(candidates),
        "observe_recorded": len(observe_values),
        "baseline": round(baseline, 6) if baseline is not None else None,
        "phase": "observe" if len(candidates) <= sess["k"] else "decide",
        "candidates": [dict(c) for c in candidates],
        "decisions": [dict(d) for d in decisions],
    }


def update_stopping_session_status(session_id: int, status: str) -> None:
    with _conn() as conn:
        conn.execute(
            "UPDATE stopping_sessions SET status=? WHERE id=?", (status, session_id)
        )
        conn.commit()
