"""双端挖掘引擎测试：调研聚合、样本充足度、产品覆盖、机会评分与建议。"""
from __future__ import annotations

import pytest

import database as db
import dual_mining as dm


# ---------- 用户需求端：调研聚合 ----------
def test_aggregate_survey_basic():
    responses = [
        {"crowd": "A", "situation": "S1", "pain_quote": "雨衣罩不住电脑包",
         "motivation": "functional", "wtp": 100},
        {"crowd": "A", "situation": "S1", "pain_quote": "衣服湿透狼狈",
         "motivation": "emotional", "wtp": 80},
        {"crowd": "B", "situation": "S2", "pain_quote": "", "motivation": None, "wtp": None},
    ]
    s = dm.aggregate_survey(responses)
    assert s["n"] == 3
    assert s["pain_mentions"] == 2
    assert abs(s["pain_mention_rate"] - 2 / 3) < 1e-3
    assert s["wtp_median"] == 90.0
    assert s["motivation_distribution"] == {"功能": 1, "情绪": 1}
    assert s["evidence_suggestion"]["tier"] == "comment"


def test_small_sample_warns():
    s = dm.aggregate_survey([{"crowd": "A", "pain_quote": "x", "motivation": "functional"}])
    assert s["n"] == 1
    assert any("线索" in w for w in s["warnings"])
    assert "不足以支撑任何结论" in s["adequacy_note"]


def test_low_pain_rate_warns():
    responses = [{"crowd": "A", "pain_quote": "", "motivation": None} for _ in range(100)]
    responses[0]["pain_quote"] = "有一个痛点"
    s = dm.aggregate_survey(responses)
    assert s["adequacy_level"] == 100
    assert any("低频" in w for w in s["warnings"])


def test_wtp_median_even_count():
    s = dm.aggregate_survey([
        {"crowd": "A", "pain_quote": "p", "motivation": "functional", "wtp": 10},
        {"crowd": "A", "pain_quote": "p", "motivation": "functional", "wtp": 20},
    ])
    assert s["wtp_median"] == 15.0


# ---------- 产品端：覆盖度 ----------
def test_product_coverage_gap():
    products = [
        {"name": "加长雨衣", "relation": "direct", "price": 89,
         "covered_motivations": ["functional"]},
        {"name": "防水电脑包", "relation": "substitute", "price": 299,
         "covered_motivations": ["functional", "emotional"]},
    ]
    cov = dm.product_coverage(products, ["functional", "emotional", "identity"])
    assert cov["n_products"] == 2
    assert cov["coverage_ratio"] == pytest.approx(2 / 3, abs=1e-3)
    assert cov["supply_gap"] == pytest.approx(1 / 3, abs=1e-3)
    assert cov["uncovered"] == ["身份"]
    assert cov["price_min"] == 89 and cov["price_max"] == 299


def test_product_coverage_empty_inventory():
    cov = dm.product_coverage([], ["functional"])
    assert cov["n_products"] == 0
    assert cov["coverage_ratio"] == 0.0
    assert cov["supply_gap"] == 1.0


# ---------- 交叉：机会评分与建议 ----------
SNAP_HIGH = {
    "demand": {"id": 1, "title": "T", "motivations": ["functional", "emotional"]},
    "credibility": 1.0, "completeness": 1.0, "status": "HYPOTHESIZED",
}
SNAP_WEAK = {
    "demand": {"id": 2, "title": "W", "motivations": ["functional"]},
    "credibility": 0.2, "completeness": 0.6, "status": "OBSERVED",
}
SURVEY_OK = {"n": 300, "pain_mention_rate": 0.7, "wtp_median": 99,
             "motivation_distribution": {}, "adequacy_note": "可支撑痛点排序",
             "warnings": []}


def test_opportunity_prioritize_production():
    products = [
        {"name": "老品", "relation": "direct", "price": 50, "covered_motivations": []},
    ]
    opp = dm.mine_opportunity(SNAP_HIGH, products, SURVEY_OK)
    assert opp["opportunity_score"] == 1.0
    assert opp["production_action"] == "优先生产"
    assert "增量实验" in opp["operation_advice"]


def test_opportunity_differentiate_when_no_gap():
    products = [
        {"name": "竞品A", "relation": "direct", "price": 89,
         "covered_motivations": ["functional", "emotional"]},
    ]
    opp = dm.mine_opportunity(SNAP_HIGH, products, SURVEY_OK)
    assert opp["supply_gap"] == 0.0
    assert opp["opportunity_score"] == 0.0
    assert opp["production_action"] == "差异化切入"


def test_opportunity_collect_evidence_first():
    opp = dm.mine_opportunity(SNAP_WEAK, [], SURVEY_OK)   # 产品端无盘点记录
    assert opp["production_action"] == "先补证据再生产"
    assert any("供给空白判断不可信" in r for r in opp["reasons"])


def test_opportunity_pricing_gap_reason():
    products = [
        {"name": "竞品A", "relation": "direct", "price": 50,
         "covered_motivations": ["functional", "emotional"]},
    ]
    survey = {**SURVEY_OK, "wtp_median": 99}
    opp = dm.mine_opportunity(SNAP_HIGH, products, survey)
    assert any("定价空间" in r for r in opp["reasons"])


def test_opportunity_incomplete_demand_penalized():
    products = [{"name": "X", "relation": "direct", "covered_motivations": []}]
    snap = {**SNAP_HIGH, "completeness": 0.4}
    opp = dm.mine_opportunity(snap, products, SURVEY_OK)
    assert opp["opportunity_score"] < 1.0


# ---------- 数据库闭环 ----------
@pytest.fixture()
def fresh_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "mining_test.sqlite3")
    db.init_db()
    yield


def test_db_survey_and_product_roundtrip(fresh_db):
    did = db.create_demand({
        "title": "测试", "crowd": "C", "situation": "S",
        "motivations": ["functional"], "tradeoff": "T",
    })
    n = db.save_survey_batch(did, "批次1", [
        {"crowd": "C", "situation": "S", "pain_quote": "p",
         "motivation": "functional", "wtp": 99},
        {"crowd": "C", "situation": "S", "pain_quote": "q",
         "motivation": "emotional", "wtp": 80},
    ])
    assert n == 2
    # 调研自动写入需求证据（评论层）
    snap = db.refresh_demand_status(did)
    tiers = [e["tier"] for e in snap["evidence"]]
    assert "comment" in tiers
    assert snap["status"] == "OBSERVED"

    pid = db.create_related_product({
        "demand_id": did, "name": "竞品", "relation": "direct", "price": 60,
        "covered_motivations": ["functional"],
    })
    assert pid == 1
    prods = db.list_related_products(did)
    assert prods[0]["covered_motivations"] == ["functional"]
