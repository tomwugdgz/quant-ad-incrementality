"""统计引擎与决策引擎的回归测试。运行：python -m pytest tests -q"""
from __future__ import annotations

import numpy as np
import pytest

from decision_engine import decide, is_control_independent
from statistics_engine import (
    achieved_power,
    calculate_sample_size,
    cuped_adjust,
    minimum_detectable_effect,
    two_proportion_z_test,
)


def test_sample_size_magnitude():
    r = calculate_sample_size(0.008, 0.003, "absolute")
    assert 15000 < r.n_control < 18000
    assert r.n_total == r.n_control + r.n_treatment
    assert r.target_rate == pytest.approx(0.011)


def test_sample_size_absolute_equals_relative():
    a = calculate_sample_size(0.10, 0.01, "absolute")
    b = calculate_sample_size(0.10, 0.10, "relative")
    assert a.n_control == b.n_control


def test_smaller_effect_needs_more_samples():
    a = calculate_sample_size(0.08, 0.02)
    b = calculate_sample_size(0.08, 0.01)
    assert b.n_control > a.n_control


def test_z_test_significant():
    r = two_proportion_z_test(1000, 100, 1000, 130)
    assert r.significant and r.p_value < 0.05
    assert r.absolute_lift == pytest.approx(0.03)
    assert r.ci_low < r.absolute_lift < r.ci_high


def test_z_test_not_significant():
    r = two_proportion_z_test(1000, 100, 1000, 105)
    assert not r.significant


def test_invalid_inputs():
    with pytest.raises(ValueError):
        two_proportion_z_test(100, 200, 100, 10)
    with pytest.raises(ValueError):
        calculate_sample_size(1.2, 0.01)


def test_mde_roundtrip():
    n = calculate_sample_size(0.008, 0.003).n_control
    mde = minimum_detectable_effect(0.008, n)
    assert mde == pytest.approx(0.003, rel=0.02)
    assert achieved_power(0.008, 0.008 + mde, n, n) >= 0.80


def test_cuped_reduces_variance():
    rng = np.random.default_rng(0)
    x = rng.normal(size=1000)
    y = 2 * x + rng.normal(scale=0.5, size=1000)
    d = cuped_adjust(y, x)
    assert d["variance_reduction"] > 0.9
    assert d["theta"] == pytest.approx(2.0, rel=0.05)


def test_control_independence_rule():
    assert is_control_independent("投放组-张", "实验平台-李")
    assert not is_control_independent("投放组-张", "投放组-张")
    assert not is_control_independent("", "实验平台-李")


def _st(**kw):
    base = two_proportion_z_test(16500, 132, 16500, 182).to_dict()
    base.update(kw)
    return base


def test_decision_scale():
    d = decide(_st(), planned_n_control=16412, planned_n_treatment=16412,
               business_threshold=0.003, campaign_owner="A", control_owner="B")
    assert d.verdict == "SCALE"


def test_decision_stop():
    d = decide(_st(absolute_lift=0.0005, p_value=0.4, significant=False,
                   ci_low=-0.001, ci_high=0.002),
               planned_n_control=16412, planned_n_treatment=16412,
               campaign_owner="A", control_owner="B")
    assert d.verdict == "STOP"


def test_decision_iterate():
    d = decide(_st(absolute_lift=0.0009, p_value=0.03, significant=True,
                   ci_low=0.0001, ci_high=0.0017),
               planned_n_control=16412, planned_n_treatment=16412,
               business_threshold=0.001, campaign_owner="A", control_owner="B")
    assert d.verdict == "ITERATE"


def test_decision_blocked_control_leak():
    d = decide(_st(), planned_n_control=16412, planned_n_treatment=16412,
               campaign_owner="A", control_owner="A")
    assert d.verdict == "BLOCKED_CONTROL_LEAK"


def test_decision_guardrail_block():
    d = decide(_st(), planned_n_control=16412, planned_n_treatment=16412,
               guardrail_degraded=True, guardrail_metric="退款率",
               campaign_owner="A", control_owner="B")
    assert d.verdict == "GUARDRAIL_BLOCK"


def test_decision_keep_running():
    d = decide(_st(), planned_n_control=100000, planned_n_treatment=100000,
               campaign_owner="A", control_owner="B")
    assert d.verdict == "KEEP_RUNNING"
