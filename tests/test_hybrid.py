"""混合预测层测试：融合规则、降级路径、不伪造纪律。"""
import pytest

import hybrid_predictor as h
from laya_client import LayaUnavailable

DEMAND = {
    "title": "雨天通勤电脑不淋坏", "crowd": "电瓶车通勤白领",
    "situation": "下雨工作日", "status": "HYPOTHESIZED", "credibility": 0.8,
}
PRODUCT = {"name": "加长版雨衣", "selling_point": "加长", "weakness": "笨重"}


def ssr_stub(mean, top2, concentration=0.5, n=30):
    return {
        "n": n, "mean_score": mean, "top2box": top2, "bottom2box": 1 - top2,
        "concentration": concentration, "embedding_mode": "deterministic_hash",
        "semantic_fidelity": "lexical_only", "degraded_rows": 0,
    }


def laya_stub(choice=None, pre_p=0.5, pre_ac=0.8, risk="低", available=True):
    return {
        "available": available,
        "signal": {
            "launch_decision": choice, "launch_answer_confidence": pre_ac,
            "worth_preorder_probability": pre_p,
            "worth_preorder_answer_confidence": pre_ac, "risk_score": risk,
        },
        "latency_ms": 12.0, "note": "",
    }


class FakeClient:
    def __init__(self, choice="scale", pre_p=0.9, pre_ac=0.9, risk="低", fail=False):
        self.choice, self.pre_p, self.pre_ac = choice, pre_p, pre_ac
        self.risk, self.fail = risk, fail

    def predict(self, state, questions):
        if self.fail:
            raise LayaUnavailable("测试：服务不可达")
        return {
            "answers": {
                "launch_decision": {"type": "choice", "choice": self.choice,
                                    "answer_confidence": self.pre_ac, "probabilities": {}},
                "satisfaction_risk": {"type": "score", "score": self.risk, "legend": {}},
                "worth_preorder": {"type": "noul", "noul": self.pre_p,
                                   "answer_confidence": self.pre_ac},
            },
            "usage": {}, "routing": {}, "model": "fake", "latency_ms": 12.0,
        }


def test_ssr_action_thresholds():
    assert h._ssr_action(ssr_stub(4.3, 0.75)) == "SCALE_SAMPLE"
    assert h._ssr_action(ssr_stub(3.6, 0.55)) == "ITERATE"
    assert h._ssr_action(ssr_stub(2.5, 0.3)) == "STOP"


def test_stop_is_never_upgraded_by_laya():
    f = h.fuse_prediction(ssr_stub(2.5, 0.3), laya_stub("scale", 0.99, 0.99), True)
    assert f["action"] == "STOP"
    assert f["ssr_action"] == "STOP" and f["laya_action"] == "SCALE_SAMPLE"
    assert f["conflict"] is True


def test_high_risk_downgrades_action():
    normal = h.fuse_prediction(ssr_stub(4.3, 0.75), laya_stub("scale", 0.9, 0.9), True)
    risky = h.fuse_prediction(ssr_stub(4.3, 0.75), laya_stub("scale", 0.9, 0.9, "高"), True)
    assert normal["action"] == "SCALE_SAMPLE"
    assert risky["action"] == "ITERATE"


def test_synthetic_reviews_get_confidence_discount():
    real = h.fuse_prediction(ssr_stub(4.3, 0.75, 0.8), laya_stub(None, 0.9, 0.9), True)
    synth = h.fuse_prediction(ssr_stub(4.3, 0.75, 0.8), laya_stub(None, 0.9, 0.9), False)
    assert synth["confidence"] < real["confidence"]


def test_no_reviews_returns_no_data_without_llm_or_laya():
    r = h.hybrid_predict(DEMAND, PRODUCT, reviews=[], use_llm=False, use_laya=False)
    assert r["fused"]["action"] == "NO_DATA"
    assert r["ssr"] is None
    assert r["source"] == "none"
    assert any("没有评价输入" in w for w in r["warnings"])


def test_llm_without_key_never_fabricates_reviews():
    r = h.generate_synthetic_reviews(DEMAND, PRODUCT, n=5, api_key="")
    assert r["available"] is False and r["reviews"] == []
    assert "不伪造" in r["note"]


def test_laya_unavailable_degrades_to_pure_ssr():
    r = h.hybrid_predict(
        DEMAND, PRODUCT, reviews=["特别好", "非常满意", "差得远", "还行"],
        use_llm=False, laya_client_obj=FakeClient(fail=True),
    )
    assert r["ssr"] is not None
    assert r["laya"]["available"] is False
    assert r["fused"]["action"] != "NO_DATA"
    assert any("Laya 不可用" in w for w in r["warnings"])


def test_laya_conflict_records_and_keeps_conservative_action():
    r = h.hybrid_predict(
        DEMAND, PRODUCT, reviews=["特别好", "非常满意", "差得远", "实在太糟糕"],
        use_llm=False, laya_client_obj=FakeClient(choice="scale", pre_p=0.95, pre_ac=0.95),
    )
    assert r["fused"]["ssr_action"] == "STOP"
    assert r["fused"]["laya_action"] == "SCALE_SAMPLE"
    assert r["fused"]["action"] == "STOP"
    assert r["fused"]["conflict"] is True
    assert any("冲突" in w for w in r["warnings"])


def test_user_reviews_take_priority_over_llm(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("提供了真实评价时不得调用 LLM")
    monkeypatch.setattr(h, "generate_synthetic_reviews", boom)
    r = h.hybrid_predict(DEMAND, PRODUCT, reviews=["好"], use_llm=True, use_laya=False)
    assert r["source"] == "user_provided"
    assert r["reviews"] == ["好"]


def test_real_reviews_are_not_discounted_but_small_sample_warned():
    r = h.hybrid_predict(DEMAND, PRODUCT, reviews=["特别好", "还行"], use_laya=False)
    assert r["fused"]["confidence"] > 0
    assert any("只能当线索" in w for w in r["warnings"])
