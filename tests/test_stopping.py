"""37% 最优停止决策模块测试：数学口径、策略、数据库流程与 API。"""
import pytest
from fastapi.testclient import TestClient

import database as db
import optimal_stopping_engine as eng
from app import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    """隔离数据库：每个测试用临时 SQLite，且 TestClient 不触发 startup。"""
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "stopping.sqlite3"))
    db.init_db()
    return TestClient(app)


# ---------- 数学核心 ----------
def test_one_over_e_constant():
    assert abs(eng.ONE_OVER_E - 0.367879441171) < 1e-12


def test_optimal_k_and_success_probability():
    for n in (20, 100, 1000):
        k = eng.optimal_k_exact(n)
        p = eng.success_probability(n, k)
        assert 1 <= k < n
        # 有限 n 的最优成功率从上方收敛到 1/e，恒 >= 1/e
        assert eng.ONE_OVER_E <= p < 1.0, (n, k, p)
    assert eng.optimal_k_exact(20) in (6, 7)
    p1000 = eng.success_probability(1000, eng.optimal_k_exact(1000))
    assert abs(p1000 - eng.ONE_OVER_E) < 0.001


def test_plan_contains_honest_caveats():
    p = eng.plan(20)
    assert p["k_observe"] == eng.optimal_k_exact(20)
    # 有限 n 的精确比例可偏离 1/e（n=20 时 k=7 → 0.35），大 n 才收敛
    assert 0.30 < p["observe_ratio"] < 0.40
    assert abs(eng.plan(1000)["observe_ratio"] - eng.ONE_OVER_E) < 0.002
    assert any("拿不到全局最优" in c for c in p["caveats"])
    assert any("不等于该候选有真实增量" in c for c in p["caveats"])
    assert any("不是普适最优" in c for c in p["caveats"])


def test_select_by_rule():
    # 序列 [1,3,2,5,4]，k=2，基准=3，遇 5 立即选 → 全局最优
    r = eng.select_by_rule([1, 3, 2, 5, 4], k=2)
    assert r["triggered"] and r["chosen_value"] == 5 and r["is_global_best"]
    # 序列递减，无候选超过基准 → 选最后一个
    r2 = eng.select_by_rule([5, 4, 3, 2, 1], k=2)
    assert not r2["triggered"] and r2["chosen_value"] == 1
    assert not r2["is_global_best"]


def test_simulate_converges_to_theory():
    sim = eng.simulate(20, 5000, seed=42)
    assert abs(sim["empirical_success_rate"] - sim["theoretical_success_rate"]) < 0.03
    assert sim["seed"] == 42


def test_decide_action_rules():
    assert eng.decide_action(9, 0.5, "observe", False)["action"] == "OBSERVE_ONLY"
    assert eng.decide_action(0.4, 0.5, "decide", False)["action"] == "SKIP"
    assert eng.decide_action(0.6, 0.5, "decide", False)["action"] == "DECIDE_NOW"
    assert eng.decide_action(9, 0.5, "decide", True)["action"] == "SKIP_AFTER_DECISION"
    with pytest.raises(ValueError):
        eng.decide_action(1, None, "decide", False)


# ---------- 数据库流程 ----------
def test_database_observe_then_decide(client):
    k = eng.optimal_k_exact(6)
    sid = db.create_stopping_session({"name": "创意候选", "n": 6}, k)
    actions = []
    for v in (0.5, 0.8, 0.6, 0.7, 0.9):
        actions.append(db.add_stopping_candidate(sid, v)["action"])
    assert actions == ["OBSERVE_ONLY", "OBSERVE_ONLY", "SKIP", "SKIP", "DECIDE_NOW"]
    st = db.get_stopping_status(sid)
    assert st["phase"] == "decide"
    assert st["baseline"] == 0.8
    assert len(st["decisions"]) == 1
    assert st["decisions"][0]["value"] == 0.9
    # 只允许一次决策
    assert db.add_stopping_candidate(sid, 99.0)["action"] == "SKIP_AFTER_DECISION"


def test_database_isolation_between_sessions(client):
    k = eng.optimal_k_exact(4)
    s1 = db.create_stopping_session({"name": "A", "n": 4}, k)
    s2 = db.create_stopping_session({"name": "B", "n": 4}, k)
    db.add_stopping_candidate(s1, 1.0)
    st = db.get_stopping_status(s2)
    assert st["recorded"] == 0 and st["baseline"] is None


# ---------- API ----------
def test_api_plan_and_validation(client):
    p = client.get("/api/stopping/plan?n=20").json()
    assert p["success_probability_zh"].endswith("%")
    assert client.get("/api/stopping/plan?n=1").status_code == 422
    assert client.get("/api/stopping/sessions/999").status_code == 404
    assert client.post("/api/stopping/evaluate", json={"values": [1]}).status_code == 422


def test_api_full_decision_flow(client):
    r = client.post("/api/stopping/sessions", json={"name": "创意候选", "n": 6,
                                                    "metric_name": "预估ROI"})
    assert r.status_code == 200
    sid = r.json()["id"]
    assert r.json()["k"] == eng.optimal_k_exact(6)
    assert "caveats" in r.json()["plan"]

    actions = []
    for v in (0.5, 0.8, 0.6, 0.7, 0.9):
        d = client.post(f"/api/stopping/sessions/{sid}/candidates",
                        json={"value": v, "label": f"候选{v}"}).json()
        actions.append(d["action"])
    assert actions == ["OBSERVE_ONLY", "OBSERVE_ONLY", "SKIP", "SKIP", "DECIDE_NOW"]

    st = client.get(f"/api/stopping/sessions/{sid}").json()
    assert st["baseline"] == 0.8
    assert st["recorded"] == 5
    assert st["decisions"][0]["action"] == "DECIDE_NOW"

    later = client.post(f"/api/stopping/sessions/{sid}/candidates",
                        json={"value": 100.0}).json()
    assert later["action"] == "SKIP_AFTER_DECISION"
    assert len(client.get("/api/stopping/sessions").json()) == 1


def test_api_simulate_and_evaluate(client):
    sim = client.post("/api/stopping/simulate",
                      json={"n": 20, "trials": 5000, "seed": 42}).json()
    assert abs(sim["empirical_success_rate"] - sim["theoretical_success_rate"]) < 0.03
    ev = client.post("/api/stopping/evaluate",
                     json={"values": [1, 3, 2, 5, 4], "k": 2}).json()
    assert ev["chosen_value"] == 5 and ev["is_global_best"]
    assert "caveat" in ev
