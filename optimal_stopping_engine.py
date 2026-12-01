"""37% 最优停止决策引擎（Secretary Problem / Optimal Stopping）。

在本系统中的角色（与 A/B 增量实验分工）：
- A/B 五道门禁：回答"这个改动是否带来真实增量、要不要扩量"，是因果验证。
- 本引擎：回答"手上一批候选里该选哪一个去投产"，是顺序决策。它让广告主
  不必对每个候选都做完整 A/B 测试——观察前 37% 建基准，之后遇第一个超过
  基准的候选立即拍板。

数学基础（准确口径，不夸大）：
- n 个候选按随机顺序到达，只能选一次、不可回头，目标是选中全局最优。
- 最优策略：观察前 k 个只记录不选择，用其最大值作基准；从第 k+1 个起，
  遇到第一个严格高于基准的候选立即选择；始终没有则选最后一个。
- 最优 k = argmax P(k)，P(k) = (k/n)·sum_{j=k}^{n-1} 1/j；n 增大时 k/n -> 1/e
  且 P -> 1/e ≈ 36.8%。

诚实边界（随结果一起返回，不得省略）：
- 1/e 是上述经典约束下的最优，不是普适最优；约 63.2% 概率拿不到全局最优，
  这是理论上限，不是实现缺陷。
- 前提：候选随机顺序、不可回头、单次选择、单一可比指标。若候选非随机、
  可回头复选、多目标或选择有成本，1/e 不再是正确策略。
- 本引擎输出 DECIDE_NOW 只是"从候选里选一个"，不等于"该候选有真实增量"；
  是否需要 A/B 验证由业务风险决定。
"""
from __future__ import annotations

import math
import random
from typing import Dict, Optional, Sequence

ONE_OVER_E = 1.0 / math.e  # 0.36787944117144233


def success_probability(n: int, k: int) -> float:
    """P(k) = (k/n)·sum_{j=k}^{n-1} 1/j，选中全局最优的概率。"""
    if not 1 <= k < n:
        raise ValueError("k 必须落在 [1, n-1]")
    return (k / n) * sum(1.0 / j for j in range(k, n))


def optimal_k_exact(n: int) -> int:
    """精确最优观察数：对 P(k) 取 argmax（等价于调和和判据的临界点）。"""
    if n < 2:
        raise ValueError("候选数 n 必须 >= 2")
    tail = [0.0] * (n + 1)
    for j in range(n - 1, 0, -1):
        tail[j] = tail[j + 1] + 1.0 / j
    return max(range(1, n), key=lambda k: (k / n) * tail[k])


def plan(n: int) -> Dict:
    """给出 n 个候选下的理论方案与诚实边界。"""
    if n < 2:
        raise ValueError("候选数 n 必须 >= 2")
    k = optimal_k_exact(n)
    p = success_probability(n, k)
    k_approx = max(1, min(n - 1, math.floor(n * ONE_OVER_E)))
    return {
        "n": n,
        "k_observe": k,
        "observe_ratio": round(k / n, 4),
        "one_over_e": round(ONE_OVER_E, 6),
        "k_approx_floor_ne": k_approx,
        "success_probability": round(p, 6),
        "success_probability_zh": f"{p * 100:.2f}%",
        "rule": "观察前 k 个建基准；之后遇到第一个严格高于基准的候选立即决策；若无则选最后一个",
        "caveats": [
            "1/e 是经典约束（随机顺序、单次选择、不可回头、单一可比指标）下的最优，不是普适最优",
            f"成功概率约 {p * 100:.1f}% 意味着约 {(1 - p) * 100:.1f}% 概率拿不到全局最优——这是理论上限，不是实现缺陷",
            "指标必须可比较；候选顺序应近似随机；若可回头复选或选择有成本，需改用其他策略",
            "DECIDE_NOW 表示'从候选里选一个'，不等于该候选有真实增量；高风险决策仍需 A/B 验证",
        ],
    }


def select_by_rule(values: Sequence[float], k: Optional[int] = None) -> Dict:
    """给定候选序列执行 1/e 策略，返回选中项与是否全局最优（纯函数，供回测）。"""
    n = len(values)
    if n < 2:
        raise ValueError("候选序列长度必须 >= 2")
    if k is None:
        k = optimal_k_exact(n)
    if not 1 <= k < n:
        raise ValueError("k 必须落在 [1, n-1]")
    observe = list(values[:k])
    baseline = max(observe)
    chosen_idx, chosen_value, triggered = None, None, False
    for i in range(k, n):
        if values[i] > baseline:
            chosen_idx, chosen_value, triggered = i, values[i], True
            break
    if not triggered:
        chosen_idx, chosen_value = n - 1, values[-1]
    best = max(values)
    return {
        "k": k, "baseline": baseline,
        "chosen_index": chosen_idx, "chosen_value": chosen_value,
        "triggered": triggered,
        "global_best": best,
        "is_global_best": abs(chosen_value - best) < 1e-12,
        "observe_values": observe,
    }


def simulate(n: int, trials: int = 10000, seed: int = 42,
             k: Optional[int] = None) -> Dict:
    """Monte Carlo 验证：随机排列 n 个候选，统计选中全局最优的比例。"""
    if n < 2 or trials < 1:
        raise ValueError("n 必须 >= 2 且 trials >= 1")
    if k is None:
        k = optimal_k_exact(n)
    if not 1 <= k < n:
        raise ValueError("k 必须落在 [1, n-1]")
    rng = random.Random(seed)
    successes = 0
    for _ in range(trials):
        ranks = list(range(1, n + 1))  # 1 最差，n 最好
        rng.shuffle(ranks)
        if select_by_rule(ranks, k)["is_global_best"]:
            successes += 1
    empirical = successes / trials
    theoretical = success_probability(n, k)
    return {
        "n": n, "k": k, "trials": trials, "seed": seed,
        "empirical_success_rate": round(empirical, 6),
        "theoretical_success_rate": round(theoretical, 6),
        "abs_diff": round(abs(empirical - theoretical), 6),
        "caveat": "经验成功率随 trials 收敛到理论值；固定 seed 保证可复现",
    }


def decide_action(value: float, baseline: Optional[float], phase: str,
                  already_decided: bool) -> Dict:
    """核心决策规则：观察期只记录；决策期超基准即 DECIDE_NOW，否则 SKIP。

    规则只允许一次决策：已有 DECIDE_NOW 后，后续候选一律 SKIP_AFTER_DECISION。
    """
    if phase == "observe":
        return {
            "action": "OBSERVE_ONLY",
            "reason": "观察期只建立基准，不做选择",
        }
    if baseline is None:
        raise ValueError("观察期无数据，无法建立基准")
    if already_decided:
        return {
            "action": "SKIP_AFTER_DECISION",
            "reason": "规则只允许一次决策；已有 DECIDE_NOW，本次仅作观察",
        }
    if value > baseline:
        return {
            "action": "DECIDE_NOW",
            "reason": f"候选值 {value} > 观察期基准 {baseline}，按 1/e 规则立即决策",
        }
    return {
        "action": "SKIP",
        "reason": f"候选值 {value} <= 基准 {baseline}，跳过继续观察",
    }
