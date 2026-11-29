"""AI 分析层：默认用内置规则引擎（零依赖、零幻觉）；配置 AI_API_KEY 后调用 OpenAI 兼容接口。

密钥只从环境变量读取，见 config.py。任何外部调用失败都会自动回退到规则引擎，
保证系统离线也能完整运行。
"""
from __future__ import annotations

import json
import re
from typing import Dict, Optional

import requests

from config import AI_API_KEY, AI_BASE_URL, AI_MODEL, AI_TIMEOUT_SECONDS


def _rule_based(context: Dict) -> Dict:
    """从已算好的统计量与决策生成解读，不新增任何数字。"""
    st = context["statistics"]
    dec = context["decision"]
    hyp = context.get("hypothesis") or {}

    p1, p2 = st["p_control"], st["p_treatment"]
    diff, p = st["absolute_lift"], st["p_value"]
    verdict_zh = dec["verdict_zh"]

    summary = (
        f"{verdict_zh}。对照组转化率 {p1 * 100:.2f}%，实验组 {p2 * 100:.2f}%，"
        f"广告净增量 {diff * 100:+.2f} 个百分点。"
    )
    if hyp.get("audience"):
        summary += f" 本次验证的人群假设：{hyp['audience']}。"

    evidence = [
        f"样本量：对照组 {st['n_control']}，实验组 {st['n_treatment']}",
        f"两比例 z 检验：z={st['z_statistic']:.3f}，p={p:.4f}"
        f"（{'达到' if st['significant'] else '未达到'} α={st['alpha']}）",
        f"绝对增量 95% 置信区间：[{st['ci_low'] * 100:+.2f}, {st['ci_high'] * 100:+.2f}] 个百分点",
        f"相对提升 {st['relative_lift'] * 100:+.1f}%，实际统计功效 {st['achieved_power'] * 100:.1f}%",
    ]

    risks = []
    if not dec["control_independent"]:
        risks.append("对照组不独立：存在选择偏差，增量可能被高估。")
    if not dec["guardrail_passed"]:
        risks.append("护栏指标恶化：主指标提升可能伴随退款/投诉上升。")
    if st["achieved_power"] < 0.8:
        risks.append(f"实际功效仅 {st['achieved_power'] * 100:.1f}%，低于 80%，存在漏检风险。")
    if st["ci_high"] > 0 and not st["significant"]:
        risks.append("置信区间上界为正：不能排除真实存在小效应，需结合业务成本判断。")
    if not risks:
        risks.append("本次未发现纪律或统计层面的阻断风险；扩量时仍需保留持续对照组。")

    return {
        "mode": "rule",
        "summary": summary,
        "evidence": evidence,
        "risks": risks,
        "next_steps": dec["actions"],
        "note": "规则引擎输出，所有数值来自统计引擎，未引入外部数据。",
    }


def _llm(context: Dict) -> Optional[Dict]:
    """可选：调用 OpenAI 兼容接口。失败返回 None，由调用方回退。"""
    if not AI_API_KEY:
        return None
    system = (
        "你是广告增量实验分析师。只输出 JSON，字段：summary(str), evidence(list[str]), "
        "risks(list[str]), next_steps(list[str])。使用简体中文。"
        "严禁编造输入中不存在的数据或结论；证据必须引用给定数值。"
    )
    payload = {
        "model": AI_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ],
        "temperature": 0.2,
    }
    try:
        resp = requests.post(
            f"{AI_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {AI_API_KEY}", "Content-Type": "application/json"},
            json=payload,
            timeout=AI_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
        data = json.loads(content)
        required = ("summary", "evidence", "risks", "next_steps")
        if not all(k in data for k in required):
            return None
        return {
            "mode": "llm",
            "summary": str(data["summary"]),
            "evidence": [str(x) for x in data["evidence"]],
            "risks": [str(x) for x in data["risks"]],
            "next_steps": [str(x) for x in data["next_steps"]],
            "note": f"由 {AI_MODEL} 生成，数值需与统计引擎核对。",
        }
    except Exception:
        return None


def analyze(context: Dict) -> Dict:
    return _llm(context) or _rule_based(context)
