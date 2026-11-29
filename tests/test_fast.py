"""快思维层测试：用假客户端模拟 Laya 响应，不依赖真实服务。"""
from __future__ import annotations

import pytest

import fast_decision as fd
from laya_client import LayaUnavailable
from statistics_engine import two_proportion_z_test

HARD = {
    "verdict": "SCALE",
    "verdict_zh": "扩大投放与产能",
    "reason": "测试原因",
    "actions": ["扩大"],
    "confidence": "高",
    "guardrail_passed": True,
    "control_independent": True,
}
ST = two_proportion_z_test(16500, 132, 16500, 182).to_dict()
EXP = {"name": "EXP-001 赠品 vs 直降", "primary_metric": "转化率"}


class FakeClient:
    def __init__(self, answers=None, fail=False):
        self.answers = answers or {}
        self.fail = fail
        self.last_state = None
        self.last_questions = None

    def predict(self, state, questions):
        if self.fail:
            raise LayaUnavailable("测试用：服务不可达")
        self.last_state = state
        self.last_questions = questions
        return {
            "answers": self.answers,
            "usage": {"input_tokens": 74, "output_tokens": 0},
            "routing": {"model": "multilingual", "reason": "non-English text"},
            "model": "laya-rl-agent",
            "latency_ms": 12.3,
        }


def test_build_questions_shape():
    questions, state = fd.build_questions(ST, HARD, EXP)
    assert set(questions) == {"capacity_action", "confidence_level", "worth_preorder"}
    assert questions["capacity_action"]["type"] == "choice"
    assert questions["confidence_level"]["type"] == "score"
    assert questions["worth_preorder"]["type"] == "noul"
    assert "hard_rule_verdict" in state


def test_quick_decide_falls_back_without_laya(monkeypatch):
    monkeypatch.setattr(fd, "get_client", lambda: FakeClient(fail=True))
    d = fd.quick_decide(ST, HARD, EXP)
    assert d["laya_available"] is False
    assert d["final_verdict"] == "SCALE"
    assert "降级" in d["note"]


def test_quick_decide_agrees(monkeypatch):
    answers = {
        "capacity_action": {"type": "choice", "choice": "scale",
                            "probabilities": {"scale": 0.91, "stop": 0.05},
                            "confidence": 0.4, "answer_confidence": 0.91},
        "confidence_level": {"type": "score", "score": 2.1, "legend": {"2": "中"}},
        "worth_preorder": {"type": "noul", "noul": 0.83},
    }
    monkeypatch.setattr(fd, "get_client", lambda: FakeClient(answers))
    d = fd.quick_decide(ST, HARD, EXP)
    assert d["laya_available"] is True
    assert d["overridden"] is False
    assert d["laya_signal"]["capacity_answer_confidence"] == 0.91
    assert d["laya_signal"]["worth_preorder_probability"] == 0.83
    assert d["latency_ms"] == 12.3


def test_quick_decide_hard_rule_wins_on_conflict(monkeypatch):
    answers = {
        "capacity_action": {"type": "choice", "choice": "stop",
                            "probabilities": {"stop": 0.8, "scale": 0.1},
                            "answer_confidence": 0.8},
        "worth_preorder": {"type": "noul", "noul": 0.1},
    }
    monkeypatch.setattr(fd, "get_client", lambda: FakeClient(answers))
    d = fd.quick_decide(ST, HARD, EXP)
    assert d["overridden"] is True
    assert d["final_verdict"] == "SCALE"   # 硬规则不被 Laya 覆盖
    assert "以硬规则为准" in d["note"]


def test_simulate_is_reproducible_and_degrades(monkeypatch):
    monkeypatch.setattr(fd, "get_client", lambda: FakeClient(fail=True))
    kwargs = dict(baseline_rate=0.008, true_lift=0.003, n_control=16412,
                  n_treatment=16412, trials=60, business_threshold=0.003)
    a = fd.simulate(**kwargs)
    b = fd.simulate(**kwargs)
    assert a["verdict_distribution"] == b["verdict_distribution"]
    assert a["mean_lift_pp"] == b["mean_lift_pp"]
    assert a["laya"]["laya_available"] is False
    assert sum(a["verdict_distribution"].values()) == 60


def test_simulate_rejects_bad_params():
    with pytest.raises(ValueError):
        fd.simulate(baseline_rate=0.008, true_lift=0.003, n_control=0,
                    n_treatment=16412, trials=10)
    with pytest.raises(ValueError):
        fd.simulate(baseline_rate=0.008, true_lift=0.003, n_control=16412,
                    n_treatment=16412, trials=1000)
