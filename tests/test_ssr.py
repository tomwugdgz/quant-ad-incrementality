"""SSR 引擎回归测试：公式性质、退化保护、可复现性。"""
import numpy as np
import pytest

import ssr_engine as s


def test_gamma_range_and_identical_vectors():
    a = np.array([[1.0, 2.0, 3.0]])
    b = np.array([[1.0, 2.0, 3.0]])
    assert s.gamma_similarity(a, b.T)[0, 0] == pytest.approx(1.0)
    sim = s.gamma_similarity(np.array([[3.0, 1.0]]), np.array([[1.0, 0.0], [0.0, 1.0]]).T)
    assert np.all(sim >= 0) and np.all(sim <= 1)


def test_pmf_rows_sum_to_one():
    r = s.rate_responses(["非常满意", "差得远", "说不好", "还行"], "formal")
    assert len(r["survey_pmf"]) == 5
    assert sum(r["survey_pmf"]) == pytest.approx(1.0, abs=1e-5)
    for row in r["individual_pmfs"]:
        assert sum(row) == pytest.approx(1.0, abs=1e-5)


def test_epsilon_adds_smoothing_to_minimum():
    sim = np.array([[0.5, 0.6, 0.7, 0.8, 0.9]])
    p0 = s.similarities_to_pmf(sim, 0.0)[0]
    pe = s.similarities_to_pmf(sim, 0.1)[0]
    assert p0[0] == pytest.approx(0.0)
    # denominator = Σγ - n·minγ + ε = 3.5 - 2.5 + 0.1 = 1.1
    assert pe[0] == pytest.approx(0.1 / 1.1)
    assert pe.sum() == pytest.approx(1.0)


def test_temperature_zero_is_one_hot_and_high_is_uniform():
    p = np.array([[0.1, 0.2, 0.5, 0.15, 0.05]])
    one_hot = s.scale_pmf(p, 0.0)[0]
    assert one_hot.argmax() == 2 and one_hot.sum() == pytest.approx(1.0)
    flat = s.scale_pmf(p, 5.0)[0]
    assert np.std(flat) < np.std(p[0])
    assert flat.sum() == pytest.approx(1.0)


def test_mean_reference_is_average_of_two_sets():
    texts = ["特别好", "非常不满意", "一般"]
    mean = s.rate_responses(texts, "mean")["survey_pmf"]
    formal = s.rate_responses(texts, "formal")["survey_pmf"]
    colloquial = s.rate_responses(texts, "colloquial")["survey_pmf"]
    for a, b, c in zip(mean, formal, colloquial):
        assert a == pytest.approx((b + c) / 2, abs=1e-5)


def test_lexical_zero_overlap_falls_back_to_uniform_and_is_disclosed():
    # 空字符串 → 零向量 → 所有 gamma 相同 → 分母为 0
    r = s.rate_responses(["", ""])
    assert r["degraded_rows"] == 2
    assert r["survey_pmf"] == pytest.approx([0.2] * 5, abs=1e-6)
    assert r["semantic_fidelity"] == "lexical_only"


def test_hash_embedding_is_deterministic():
    a, _ = s.encode_texts(["雨天通勤电脑不淋坏"])
    b, _ = s.encode_texts(["雨天通勤电脑不淋坏"])
    assert np.allclose(a, b)


def test_summary_reflects_polarity():
    pos = s.rate_satisfaction(["非常满意", "特别好", "很喜欢这个产品"])
    neg = s.rate_satisfaction(["非常不满意", "差得远", "实在太糟糕了"])
    assert pos["mean_score"] > neg["mean_score"]
    assert pos["top2box"] > neg["top2box"]
    assert neg["bottom2box"] > pos["bottom2box"]


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        s.rate_responses([])
    with pytest.raises(ValueError):
        s.rate_responses(["好"], "unknown_set")
    with pytest.raises(ValueError):
        s.rate_responses(["好"], temperature=-1)
