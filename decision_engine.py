"""决策引擎：把统计结果翻译成产能决策，并强制执行两个纪律。

纪律一：对照组必须由独立于投放团队的人管理，否则优化算法会只找容易成交的人。
纪律二：失败要归档，止损经验可复用；本模块不负责归档，由 API 层落库。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List

from config import DEFAULT_ALPHA, DEFAULT_BUSINESS_THRESHOLD


@dataclass(frozen=True)
class Decision:
    verdict: str
    verdict_zh: str
    reason: str
    actions: List[str]
    confidence: str
    guardrail_passed: bool
    control_independent: bool

    def to_dict(self) -> dict:
        return asdict(self)


def is_control_independent(campaign_owner: str, control_owner: str) -> bool:
    """对照组负责人与投放负责人不能是同一人，也不能为空。"""
    a = (campaign_owner or "").strip().lower()
    b = (control_owner or "").strip().lower()
    return bool(a and b and a != b)


def decide(
    test_result: dict,
    *,
    planned_n_control: int,
    planned_n_treatment: int,
    business_threshold: float = DEFAULT_BUSINESS_THRESHOLD,
    guardrail_degraded: bool = False,
    guardrail_metric: str = "",
    campaign_owner: str = "",
    control_owner: str = "",
    alpha: float = DEFAULT_ALPHA,
) -> Decision:
    """按结果分配产能。顺序：纪律校验 → 护栏 → 样本量 → 显著性 → 业务价值。"""
    independent = is_control_independent(campaign_owner, control_owner)
    diff = test_result["absolute_lift"]
    p_value = test_result["p_value"]
    ci_low = test_result["ci_low"]
    ci_high = test_result["ci_high"]
    significant = test_result["significant"]
    n_c = test_result["n_control"]
    n_t = test_result["n_treatment"]

    if p_value < 0.01:
        confidence = "高"
    elif p_value < 0.05:
        confidence = "中"
    else:
        confidence = "低"

    # 纪律一：对照组不独立，所有结论不可信，禁止扩量
    if not independent:
        return Decision(
            verdict="BLOCKED_CONTROL_LEAK",
            verdict_zh="阻断：对照组不独立",
            reason="对照组负责人与投放负责人相同或缺失。优化算法会向易成交人群倾斜，增量不可信。",
            actions=[
                "指定独立于投放团队的对照负责人",
                "重新随机分流并保留持续对照组",
                "本次结果仅作参考，不得用于扩产决策",
            ],
            confidence="低",
            guardrail_passed=not guardrail_degraded,
            control_independent=False,
        )

    # 护栏指标优先：主指标赢但护栏坏了，不扩量
    if guardrail_degraded:
        return Decision(
            verdict="GUARDRAIL_BLOCK",
            verdict_zh="阻断：护栏指标恶化",
            reason=f"护栏指标 {guardrail_metric or '未命名'} 恶化，即使主指标提升也不得扩大。",
            actions=[
                "定位护栏恶化原因（退款率、投诉率、取消率等）",
                "修改创意或定向后重测",
                "维持现有产能，不追加预算",
            ],
            confidence=confidence,
            guardrail_passed=False,
            control_independent=True,
        )

    # 样本量未达标：继续跑，不提前下结论（避免 peeking 造成假阳性）
    if n_c < planned_n_control or n_t < planned_n_treatment:
        return Decision(
            verdict="KEEP_RUNNING",
            verdict_zh="继续测试：样本不足",
            reason=(
                f"对照组 {n_c}/{planned_n_control}，实验组 {n_t}/{planned_n_treatment}。"
                "未达到计划样本量前不判胜负。"
            ),
            actions=[
                "按计划样本量继续收集数据",
                "不要中途反复查看并提前停止（peeking 会抬高假阳性）",
                "达到计划量后再做一次分析",
            ],
            confidence="低",
            guardrail_passed=True,
            control_independent=True,
        )

    # 显著且为正：比较业务阈值
    if significant and diff > 0:
        if diff >= business_threshold:
            return Decision(
                verdict="SCALE",
                verdict_zh="扩大投放与产能",
                reason=(
                    f"增量 {diff * 100:.2f} 个百分点，p={p_value:.4f}，"
                    f"95% CI=[{ci_low * 100:.2f}, {ci_high * 100:.2f}] pp，"
                    f"超过业务阈值 {business_threshold * 100:.2f} pp。"
                ),
                actions=[
                    "分阶段扩大预算，每阶段保留持续对照组",
                    "同步放大产能，但先锁定供应链关键参数",
                    "监控护栏指标，异常立即回退",
                ],
                confidence=confidence,
                guardrail_passed=True,
                control_independent=True,
            )
        return Decision(
            verdict="ITERATE",
            verdict_zh="迭代：统计显著但业务价值不足",
            reason=(
                f"增量 {diff * 100:.2f} pp 虽显著，但低于业务阈值 "
                f"{business_threshold * 100:.2f} pp，覆盖不了增量成本。"
            ),
            actions=[
                "核算增量毛利是否覆盖获客成本",
                "只改一个变量（人群/出价/赠品）再测",
                "不扩大产能",
            ],
            confidence=confidence,
            guardrail_passed=True,
            control_independent=True,
        )

    # 不显著：停、改或换方向
    return Decision(
        verdict="STOP",
        verdict_zh="停止：增量不显著",
        reason=(
            f"增量 {diff * 100:.2f} pp，p={p_value:.4f}，"
            f"95% CI=[{ci_low * 100:.2f}, {ci_high * 100:.2f}] pp 包含 0。"
            "样本量已达标，无法证明广告带来新增销售。"
        ),
        actions=[
            "停止当前创意/人群，归档到失败档案",
            "换成新假设，每次只改一个变量",
            "复盘样本量假设是否高估了效应",
        ],
        confidence=confidence,
        guardrail_passed=True,
        control_independent=True,
    )
