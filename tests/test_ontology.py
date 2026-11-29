"""需求本体论引擎测试：证据分级、幻觉折扣、完整性、状态机、回写闭环。"""
from __future__ import annotations

import pytest

import database as db
import demand_ontology as ont


# ---------- 证据分级 ----------
def test_tier_ordering_money_speaks_louder():
    """复购 > 预售 > 搜索 > 评论 > 点赞：钱票比赞票重。"""
    volumes = 100
    scores = {}
    for tier in ("like", "comment", "search", "preorder", "repurchase"):
        scores[tier] = ont.score_evidence(tier, volumes)["contribution"]
    assert scores["repurchase"] > scores["preorder"] > scores["search"]
    assert scores["search"] > scores["comment"] > scores["like"]


def test_same_tier_volume_saturates():
    """1 万条点赞的价值远小于 100 条点赞的 100 倍（体积饱和）。"""
    small = ont.score_evidence("like", 100)["contribution"]
    big = ont.score_evidence("like", 10000)["contribution"]
    assert big < small * 100
    assert big / small < 20


def test_source_reliability_discount_hallucination():
    """同一信号：自然产生 > 算法放大 > 付费制造。"""
    organic = ont.score_evidence("comment", 1000, "organic")["contribution"]
    algo = ont.score_evidence("comment", 1000, "algorithmic")["contribution"]
    paid = ont.score_evidence("comment", 1000, "paid")["contribution"]
    assert organic > algo > paid > 0


def test_negative_evidence_contributes_zero():
    s = ont.score_evidence("experiment", 1, "organic", "negative")
    assert s["contribution"] == 0.0


def test_score_demand_rejects_bad_tier():
    with pytest.raises(ValueError):
        ont.score_evidence("转发", 100)


# ---------- 诊断警告 ----------
def test_weak_only_evidence_triggers_warning():
    result = ont.score_demand([
        {"tier": "like", "volume": 50000, "source_type": "organic"},
        {"tier": "search", "volume": 5000, "source_type": "organic"},
    ])
    assert result["warnings"], "纯弱信号必须给出'存在信号≠存在商业机会'警告"


def test_paid_only_evidence_warns_hallucination():
    """正向证据全来自算法/付费热度 → 提示可能是幻觉。"""
    result = ont.score_demand([
        {"tier": "like", "volume": 100000, "source_type": "paid"},
        {"tier": "comment", "volume": 5000, "source_type": "algorithmic"},
    ])
    assert any("幻觉" in w for w in result["warnings"])


def test_preorder_evidence_no_weak_warning():
    result = ont.score_demand([{"tier": "preorder", "volume": 300, "source_type": "organic"}])
    assert result["warnings"] == []


# ---------- 完整性：五要素 ----------
def test_completeness_requires_substitute():
    demand = {
        "title": "雨天通勤", "crowd": "电瓶车上班族", "situation": "雨天早高峰",
        "motivations": ["functional"], "tradeoff": "愿付溢价",
    }
    only_product = [{"name": "加长雨衣", "kind": "product"}]
    with_sub = only_product + [{"name": "打车", "kind": "substitute"}]

    r1 = ont.demand_completeness(demand, only_product)
    r2 = ont.demand_completeness(demand, with_sub)
    assert r1["score"] == 0.8 and "解法空间（含替代品）" in r1["missing"]
    assert r2["score"] == 1.0 and r2["missing"] == []


def test_completeness_empty_demand():
    r = ont.demand_completeness({"motivations": []}, [])
    assert r["score"] == 0.0 and len(r["missing"]) == 5


# ---------- 状态机 ----------
def test_status_transitions():
    assert ont.derive_status([], 0, 0) == "OBSERVED"
    assert ont.derive_status([], 2, 0) == "HYPOTHESIZED"
    assert ont.derive_status([], 0, 1) == "TESTING"
    pos = [{"tier": "experiment", "polarity": "positive"}]
    neg = [{"tier": "experiment", "polarity": "negative"}]
    assert ont.derive_status(pos, 1, 1) == "VALIDATED"   # 正向优先于测试中
    assert ont.derive_status(neg, 1, 0) == "FALSIFIED"


# ---------- 需求 → 假设草稿 ----------
def test_draft_hypothesis_fields():
    demand = {
        "title": "雨天电瓶车通勤", "crowd": "电瓶车上班族",
        "situation": "下雨的工作日早高峰", "motivations": ["functional", "emotional"],
        "tradeoff": "愿付溢价但不接受携带不便",
    }
    solutions = [{"name": "加长雨衣", "kind": "product"},
                 {"name": "打车", "kind": "substitute"}]
    draft = ont.draft_hypothesis(demand, solutions)
    assert draft["audience"] == "电瓶车上班族"
    assert "加长雨衣" in draft["selling_point"]
    assert "功能" in draft["pain_point"]
    assert "打车" in draft["expected_result"]


# ---------- 数据库闭环：需求 → 证据 → 假设 → 实验回写 ----------
@pytest.fixture()
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "ontology_test.sqlite3")
    db.init_db()
    yield
    # tmp_path 自动清理


def test_db_demand_chain_and_writeback(fresh_db):
    did = db.create_demand({
        "title": "测试需求", "crowd": "人群A", "situation": "情境B",
        "motivations": ["functional"], "tradeoff": "取舍C",
    })
    db.add_demand_solution(did, {"name": "答案商品", "kind": "product"})
    db.add_demand_solution(did, {"name": "替代品", "kind": "substitute"})
    db.add_demand_evidence(did, {"tier": "comment", "volume": 500, "source_type": "organic"})

    snap = db.refresh_demand_status(did)
    assert snap["status"] == "OBSERVED"
    assert 0 < snap["credibility"] < 1
    assert snap["completeness"] == 1.0

    # 派生假设并挂到需求
    graph = db.get_demand_graph(did)
    draft = ont.draft_hypothesis(graph["demand"], graph["solutions"])
    draft.update({"owner": "测试", "demand_id": did, "tags": []})
    hid = db.create_hypothesis(draft)

    snap = db.refresh_demand_status(did)
    assert snap["status"] == "HYPOTHESIZED"

    # 实验正向 → 需求 VALIDATED
    assert db.write_back_verdict(hid, "SCALE", 0.003) == did
    assert db.refresh_demand_status(did)["status"] == "VALIDATED"

    # 反例：负向实验 → FALSIFIED
    hid2 = db.create_hypothesis({**draft, "title": "第二条假设", "demand_id": did})
    db.write_back_verdict(hid2, "STOP", 0.0)
    # 有正向也有负向：正向仍在，需求保持 VALIDATED
    assert db.refresh_demand_status(did)["status"] == "VALIDATED"


def test_db_writeback_without_demand_returns_none(fresh_db):
    hid = db.create_hypothesis({
        "title": "无需求假设", "audience": "a", "pain_point": "b",
        "selling_point": "c", "expected_result": "d", "owner": "e", "tags": [],
    })
    assert db.write_back_verdict(hid, "SCALE", 0.003) is None


def test_state_text_contains_key_fields():
    txt = ont.demand_state_text(
        {"title": "T", "crowd": "C", "situation": "S", "motivations": ["identity"],
         "tradeoff": "X"}, 0.5, 0.8,
    )
    assert "T" in txt and "身份" in txt and "80%" in txt
