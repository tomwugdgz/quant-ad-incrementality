"""统计引擎：样本量、两比例 z 检验、置信区间、MDE 反算、CUPED 方差缩减。

方法依据（可在回复中给出外部验证来源）：
- Fleiss JL. Statistical Methods for Rates and Proportions, 3rd ed. —— 两比例样本量公式
- 两比例 z 检验使用 pooled standard error；置信区间使用 unpooled Wald interval
- CUPED: Deng et al., "Improving the Sensitivity of Online Controlled Experiments", KDD 2013
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Literal

import numpy as np
from scipy import stats


def _ppf(p: float) -> float:
    return float(stats.norm.ppf(p))


def _sf(x: float) -> float:
    return float(stats.norm.sf(x))


def _cdf(x: float) -> float:
    return float(stats.norm.cdf(x))


@dataclass(frozen=True)
class SampleSizeResult:
    baseline_rate: float
    target_rate: float
    mde_absolute: float
    mde_relative: float
    alpha: float
    power: float
    allocation: float
    n_control: int
    n_treatment: int
    n_total: int

    def to_dict(self) -> Dict:
        return asdict(self)


def calculate_sample_size(
    baseline_rate: float,
    mde: float,
    mde_type: Literal["absolute", "relative"] = "absolute",
    alpha: float = 0.05,
    power: float = 0.80,
    allocation: float = 1.0,
) -> SampleSizeResult:
    """计算每组所需样本量。allocation = n_treatment / n_control。

    例：baseline=0.008, mde=0.003(absolute) → 检验 0.8% vs 1.1%。
    """
    if not 0 < baseline_rate < 1:
        raise ValueError("baseline_rate 必须落在 (0, 1)")
    if mde <= 0:
        raise ValueError("mde 必须大于 0")
    if not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("alpha 和 power 必须落在 (0, 1)")
    if allocation <= 0:
        raise ValueError("allocation 必须大于 0")

    p1 = baseline_rate
    p2 = baseline_rate + mde if mde_type == "absolute" else baseline_rate * (1 + mde)
    if not 0 < p2 < 1:
        raise ValueError(f"目标转化率 {p2:.6f} 越界，请减小 MDE")

    z_alpha = _ppf(1 - alpha / 2)
    z_beta = _ppf(power)
    r = allocation
    p_bar = (p1 + r * p2) / (1 + r)
    delta = abs(p2 - p1)

    term1 = z_alpha * math.sqrt((1 + 1 / r) * p_bar * (1 - p_bar))
    term2 = z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / r)
    n_control = math.ceil((term1 + term2) ** 2 / (delta ** 2))
    n_treatment = math.ceil(n_control * r)

    return SampleSizeResult(
        baseline_rate=p1,
        target_rate=p2,
        mde_absolute=delta,
        mde_relative=delta / p1,
        alpha=alpha,
        power=power,
        allocation=r,
        n_control=n_control,
        n_treatment=n_treatment,
        n_total=n_control + n_treatment,
    )


def achieved_power(
    p_control: float,
    p_treatment: float,
    n_control: int,
    n_treatment: int,
    alpha: float = 0.05,
) -> float:
    """给定真实效应与样本量，计算双侧检验的实际统计功效。"""
    delta = p_treatment - p_control
    if n_control < 1 or n_treatment < 1:
        return 0.0
    p_bar = (p_control * n_control + p_treatment * n_treatment) / (n_control + n_treatment)
    se_null = math.sqrt(p_bar * (1 - p_bar) * (1 / n_control + 1 / n_treatment))
    se_alt = math.sqrt(
        p_control * (1 - p_control) / n_control
        + p_treatment * (1 - p_treatment) / n_treatment
    )
    if se_alt <= 0:
        return 0.0
    z_crit = _ppf(1 - alpha / 2)
    return float(
        _sf((z_crit * se_null - delta) / se_alt)
        + _cdf((-z_crit * se_null - delta) / se_alt)
    )


def minimum_detectable_effect(
    baseline_rate: float,
    n_per_group: int,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float:
    """给定样本量反算 MDE（绝对比例）。用二分求满足目标功效的最小效应。"""
    if not 0 < baseline_rate < 1 or n_per_group < 2:
        raise ValueError("参数不合法")
    lo, hi = 1e-9, min(1.0 - baseline_rate - 1e-9, 1.0)
    for _ in range(200):
        mid = (lo + hi) / 2
        if achieved_power(baseline_rate, baseline_rate + mid, n_per_group, n_per_group, alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi


@dataclass(frozen=True)
class TestResult:
    p_control: float
    p_treatment: float
    absolute_lift: float
    relative_lift: float
    z_statistic: float
    p_value: float
    ci_low: float
    ci_high: float
    alpha: float
    significant: bool
    n_control: int
    n_treatment: int
    conv_control: int
    conv_treatment: int
    achieved_power: float

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["significant"] = bool(self.significant)
        return d


def two_proportion_z_test(
    n_control: int,
    conv_control: int,
    n_treatment: int,
    conv_treatment: int,
    alpha: float = 0.05,
) -> TestResult:
    """增量 = 实验组转化率 - 对照组转化率。

    显著性用 pooled SE 做 z 检验；置信区间用 unpooled SE，两者不可混用。
    """
    if n_control < 1 or n_treatment < 1:
        raise ValueError("样本量必须大于 0")
    if not 0 <= conv_control <= n_control or not 0 <= conv_treatment <= n_treatment:
        raise ValueError("转化数必须落在 [0, 样本量] 区间")
    if not 0 < alpha < 1:
        raise ValueError("alpha 必须落在 (0, 1)")

    p1 = conv_control / n_control
    p2 = conv_treatment / n_treatment
    diff = p2 - p1

    p_pool = (conv_control + conv_treatment) / (n_control + n_treatment)
    se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / n_control + 1 / n_treatment))
    if se_pool <= 0:
        raise ValueError("合并方差为 0，无法检验（两组转化数全为 0 或全量转化）")
    z = diff / se_pool
    p_value = float(2 * _sf(abs(z)))

    se_unpool = math.sqrt(p1 * (1 - p1) / n_control + p2 * (1 - p2) / n_treatment)
    z_crit = _ppf(1 - alpha / 2)
    ci_low, ci_high = diff - z_crit * se_unpool, diff + z_crit * se_unpool

    return TestResult(
        p_control=p1,
        p_treatment=p2,
        absolute_lift=diff,
        relative_lift=diff / p1 if p1 > 0 else float("nan"),
        z_statistic=z,
        p_value=p_value,
        ci_low=ci_low,
        ci_high=ci_high,
        alpha=alpha,
        significant=p_value < alpha,
        n_control=n_control,
        n_treatment=n_treatment,
        conv_control=conv_control,
        conv_treatment=conv_treatment,
        achieved_power=achieved_power(p1, p2, n_control, n_treatment, alpha),
    )


def cuped_adjust(y, x, theta: float | None = None) -> Dict:
    """CUPED 方差缩减：实验前协变量 x 修正实验后指标 y。

    需要逐用户级数据；聚合数据不要用这个函数（会高估缩减效果）。
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if y.shape != x.shape or y.size < 2:
        raise ValueError("y 与 x 必须等长且长度 >= 2")
    var_x = float(x.var(ddof=1))
    if theta is None:
        theta = float(np.cov(y, x, ddof=1)[0, 1] / var_x) if var_x > 0 else 0.0
    y_adj = y - theta * (x - x.mean())
    var_orig = float(y.var(ddof=1))
    var_adj = float(y_adj.var(ddof=1))
    reduction = 1 - var_adj / var_orig if var_orig > 0 else 0.0
    return {
        "theta": theta,
        "original_mean": float(y.mean()),
        "adjusted_mean": float(y_adj.mean()),
        "variance_reduction": max(0.0, min(reduction, 1.0)),
    }
