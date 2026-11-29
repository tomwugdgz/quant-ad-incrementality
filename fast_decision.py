"""快思维层：Laya（System 1）做毫秒级概率判断，统计引擎保留硬门禁。

设计纪律（对应「快思维在快消费者是核心」）：
1. 快：Laya 一次前向返回全部问题答案，超时默认 2 秒，失败立即降级。
2. 不越权：对照组独立、护栏、样本量、统计显著性、业务阈值这五道硬规则
   由 decision_engine 决定；Laya 只能给概率信号，冲突时以硬规则为准并标记 overridden。
3. 不幻觉：Laya 不可用时明确写 laya_available=false，绝不伪造它的输出。
"""
from __future__ import annotations

import json
from typing import Dict, Tuple

import numpy as np

from config import DEFAULT_ALPHA
from decision_engine import decide
from laya_client import LayaUnavailable, get_client
from statistics_engine import two_proportion_z_test

CAPACITY_CRITERIA = {
    "scale": "扩大投放与产能",
    "iterate": "只改一个变量再测",
    "stop": "停止并归档",
    "hold": "继续收集样本",
}
CONFIDENCE_CRITERIA = ["低", "中", "高"]
RISK_CRITERIA = ["低", "中", "高"]

# Laya 的 choice 返回 criteria 的键（小写），硬规则用大写枚举；统一映射到硬规则取值
VERDICT_ALIAS = {
    "scale": "SCALE",
    "iterate": "ITERATE",
    "stop": "STOP",
    "hold": "KEEP_RUNNING",
}


def normalize_verdict(value) -> str | None:
    if not value:
        return None
    key = str(value).strip().lower()
    if key in VERDICT_ALIAS:
        return VERDICT_ALIAS[key]
    return str(value).strip().upper()


def build_questions(st: Dict, hard: Dict, exp: Dict) -> Tuple[Dict, str]:
    """把统计结果压成短 state；选项文字要短，避免 Laya 的 192 token 选项窗口。"""
    state = {
        "experiment": exp.get("name", ""),
        "metric": exp.get("primary_metric", "转化率"),
        "control_rate": round(st["p_control"], 6),
        "treatment_rate": round(st["p_treatment"], 6),
        "lift_pp": round(st["absolute_lift"] * 100, 3),
        "p_value": round(st["p_value"], 5),
        "ci95_pp": [round(st["ci_low"] * 100, 3), round(st["ci_high"] * 100, 3)],
        "power": round(st["achieved_power"], 3),
        "hard_rule_verdict": hard["verdict"],
        "control_independent": hard["control_independent"],
        "guardrail_passed": hard["guardrail_passed"],
    }
    questions = {
        "capacity_action": {
            "type": "choice",
            "instructions": "下一步产能动作？",
            "criteria": CAPACITY_CRITERIA,
        },
        "confidence_level": {
            "type": "score",
            "instructions": "这份增量证据可信度？",
            "criteria": CONFIDENCE_CRITERIA,
        },
        "worth_preorder": {
            "type": "noul",
            "instructions": "是否值得进入实物样品与付费预售？",
        },
    }
    return questions, json.dumps(state, ensure_ascii=False)


def _extract_signal(res: Dict) -> Dict:
    """只取契约字段；answer_confidence 用于自动判断，confidence 仅展示。"""
    answers = res["answers"]
    choice = answers.get("capacity_action", {})
    score = answers.get("confidence_level", {})
    noul = answers.get("worth_preorder", {})
    return {
        "capacity_action": choice.get("choice"),
        "capacity_probabilities": choice.get("probabilities", {}),
        "capacity_answer_confidence": choice.get("answer_confidence"),
        "capacity_confidence_display_only": choice.get("confidence"),
        "confidence_score": score.get("score"),
        "confidence_legend": score.get("legend", {}),
        "worth_preorder_probability": noul.get("noul"),
        "usage": res["usage"],
        "routing": res["routing"],
        "model": res["model"],
    }


def quick_decide(st: Dict, hard: Dict, exp: Dict) -> Dict:
    """实验结果的快判：硬规则定最终动作，Laya 给概率信号与冲突提示。"""
    result = {
        "final_verdict": hard["verdict"],
        "final_verdict_zh": hard["verdict_zh"],
        "hard_rule": hard,
        "laya_available": False,
        "laya_signal": None,
        "latency_ms": None,
        "overridden": False,
        "note": "",
    }
    questions, state_text = build_questions(st, hard, exp)
    try:
        res = get_client().predict(state_text, questions)
    except LayaUnavailable as exc:
        result["note"] = f"Laya 不可用，已降级为硬规则：{exc}"
        return result

    signal = _extract_signal(res)
    result.update({
        "laya_available": True,
        "laya_signal": signal,
        "latency_ms": res["latency_ms"],
    })
    suggestion = normalize_verdict(signal["capacity_action"])
    if suggestion and suggestion != hard["verdict"]:
        result["overridden"] = True
        result["note"] = (
            "Laya 快判与硬规则不一致，以硬规则为准（纪律优先于速度）。"
            f" Laya 建议={suggestion}({signal['capacity_answer_confidence']})，"
            f"硬规则={hard['verdict']}。"
        )
    else:
        result["note"] = "Laya 快判与硬规则一致。"
    return result


def simulate(
    baseline_rate: float,
    true_lift: float,
    n_control: int,
    n_treatment: int,
    trials: int = 200,
    alpha: float = DEFAULT_ALPHA,
    business_threshold: float = 0.003,
    campaign_owner: str = "投放组-张",
    control_owner: str = "实验平台-李",
    guardrail_degraded: bool = False,
) -> Dict:
    """Monte Carlo 数据模拟：重复抽样二项分布，用同一套硬规则统计决策分布。

    seed 固定为 42，保证同一组参数结果可复现（不是随机编造）。
    """
    if not 0 < baseline_rate < 1:
        raise ValueError("baseline_rate 必须落在 (0,1)")
    if not -baseline_rate < true_lift < 1 - baseline_rate:
        raise ValueError("true_lift 使转化率越界")
    if n_control < 1 or n_treatment < 1:
        raise ValueError("样本量必须大于 0")
    if not 1 <= trials <= 500:
        raise ValueError("trials 必须在 1..500")

    rng = np.random.default_rng(42)
    verdicts: Dict[str, int] = {}
    lifts, pvalues = [], []
    significant_count = 0

    for _ in range(trials):
        cc = int(rng.binomial(n_control, baseline_rate))
        ct = int(rng.binomial(n_treatment, baseline_rate + true_lift))
        st = two_proportion_z_test(n_control, cc, n_treatment, ct, alpha).to_dict()
        hard = decide(
            st,
            planned_n_control=n_control,
            planned_n_treatment=n_treatment,
            business_threshold=business_threshold,
            guardrail_degraded=guardrail_degraded,
            campaign_owner=campaign_owner,
            control_owner=control_owner,
            alpha=alpha,
        )
        verdicts[hard.verdict] = verdicts.get(hard.verdict, 0) + 1
        lifts.append(st["absolute_lift"])
        pvalues.append(st["p_value"])
        if st["significant"]:
            significant_count += 1

    summary = {
        "trials": trials,
        "baseline_rate": baseline_rate,
        "true_lift": true_lift,
        "n_control": n_control,
        "n_treatment": n_treatment,
        "verdict_distribution": verdicts,
        "mean_lift_pp": round(float(np.mean(lifts)) * 100, 4),
        "std_lift_pp": round(float(np.std(lifts)) * 100, 4),
        "significant_rate": round(significant_count / trials, 4),
        "mean_p_value": round(float(np.mean(pvalues)), 5),
        "seed": 42,
    }

    # 把模拟汇总交给 Laya 做「是否进入样品/预售」的快判
    questions = {
        "worth_preorder": {
            "type": "noul",
            "instructions": "是否值得进入实物样品与付费预售？",
        },
        "risk_level": {
            "type": "score",
            "instructions": "这批模拟的误判风险？",
            "criteria": RISK_CRITERIA,
        },
    }
    state_text = json.dumps({
        "trials": trials,
        "true_lift_pp": round(true_lift * 100, 3),
        "mean_lift_pp": summary["mean_lift_pp"],
        "std_lift_pp": summary["std_lift_pp"],
        "significant_rate": summary["significant_rate"],
        "verdict_distribution": verdicts,
        "business_threshold_pp": round(business_threshold * 100, 3),
    }, ensure_ascii=False)

    laya_result = {
        "laya_available": False,
        "signal": None,
        "latency_ms": None,
        "note": "",
    }
    try:
        res = get_client().predict(state_text, questions)
        pre = res["answers"].get("worth_preorder", {})
        risk = res["answers"].get("risk_level", {})
        laya_result.update({
            "laya_available": True,
            "signal": {
                "worth_preorder_probability": pre.get("noul"),
                "worth_preorder_answer_confidence": pre.get("answer_confidence"),
                "risk_score": risk.get("score"),
                "risk_legend": risk.get("legend", {}),
                "usage": res["usage"],
                "routing": res["routing"],
                "model": res["model"],
            },
            "latency_ms": res["latency_ms"],
            "note": "判断依据为 answer_confidence（非 confidence），来自 Laya 校准概率。",
        })
    except LayaUnavailable as exc:
        laya_result["note"] = f"Laya 不可用，模拟统计仍有效：{exc}"

    return {**summary, "laya": laya_result}
