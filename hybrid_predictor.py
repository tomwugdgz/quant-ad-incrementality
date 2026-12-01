"""混合预测层：大语言模型生成消费者评价 → SSR 量化满意度 → Laya 快判 → 保守融合。

三层各司其职，不互相伪造：
1. LLM（System 2，慢）：只生成中文消费者评价文本，禁止输出数字评分与结论。
2. SSR：把文本映射成 5 点李克特概率分布，产出满意度均值 / Top-2-box / 集中度。
3. Laya（System 1，快）：基于 SSR 摘要做校准概率快判（样品/预售/停止/待定）。

融合纪律：
- 合成评价不是真实证据，confidence 打折，且永不回写需求可信度。
- Laya 不可用时如实标注，不伪造它的判断。
- 冲突时取更保守的动作，并记录 conflict=true。
- STOP 不被 Laya 升级；这是「量产放最后」的硬底线。
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Dict, List, Optional, Sequence

import requests

from config import AI_API_KEY, AI_BASE_URL, AI_MODEL, AI_TIMEOUT_SECONDS
from laya_client import LayaUnavailable, get_client
from ssr_engine import rate_satisfaction


LAYA_CHOICE_CRITERIA = {
    "scale": "扩大样品与预售",
    "iterate": "改一个变量再测",
    "stop": "停止",
    "hold": "继续收集评价",
}
LAYA_RISK_CRITERIA = ["低", "中", "高"]
ACTION_ZH = {
    "SCALE_SAMPLE": "扩大样品与付费预售",
    "ITERATE": "只改一个变量再测",
    "STOP": "停止或重做需求定义",
    "NO_DATA": "无评价数据，不予预测",
}
# 保守顺序：STOP 最保守。融合只允许下调或平级，升级须同时满足严格条件。
_ACTION_RANK = {"STOP": 0, "ITERATE": 1, "SCALE_SAMPLE": 2}
_RANK_ACTION = {v: k for k, v in _ACTION_RANK.items()}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------- 第一层：LLM 生成合成消费者评价 ----------
def generate_synthetic_reviews(
    demand: Dict,
    product: Dict,
    n: int = 30,
    persona: str = "",
    api_key: str = AI_API_KEY,
    base_url: str = AI_BASE_URL,
    model: str = AI_MODEL,
    timeout: float = AI_TIMEOUT_SECONDS,
) -> Dict:
    """调用 OpenAI 兼容接口生成评价文本。无密钥/失败时返回空列表并说明，绝不伪造。"""
    result = {
        "available": False,
        "model": model,
        "reviews": [],
        "requested": n,
        "generated": 0,
        "note": "",
    }
    if not api_key:
        result["note"] = "未配置 AI_API_KEY；未生成任何评价，系统不伪造 LLM 输出。"
        return result
    if not 1 <= n <= 100:
        raise ValueError("n 必须在 1..100")

    system = (
        "你是模拟消费者。只输出 JSON 数组，元素是中文短句评价（5-40 字）。"
        "只写这个人真实会说的话，不要给数字评分、不要解释、不要输出对象。"
        "评价必须围绕给定的需求情境与产品，且不同评价之间要有差异。"
    )
    user = json.dumps({
        "需求": demand.get("title", ""),
        "人群": persona or demand.get("crowd", ""),
        "情境": demand.get("situation", ""),
        "痛点": demand.get("tradeoff", ""),
        "候选产品": product.get("name", ""),
        "产品卖点": product.get("selling_point", ""),
        "产品短板": product.get("weakness", ""),
        "需要评价条数": n,
    }, ensure_ascii=False)
    try:
        resp = requests.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.8,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
        start, end = content.find("["), content.rfind("]")
        if start < 0 or end <= start:
            result["note"] = "LLM 返回中未找到 JSON 数组，已丢弃，没有伪造评价。"
            return result
        parsed = json.loads(content[start:end + 1])
        if not isinstance(parsed, list):
            result["note"] = "LLM 返回不是数组，已丢弃。"
            return result
        reviews = [str(x).strip() for x in parsed if isinstance(x, str) and x.strip()][:n]
        result.update({
            "available": bool(reviews),
            "reviews": reviews,
            "generated": len(reviews),
            "note": "合成评价来自 LLM，不是真实消费者数据；不可作为真实需求证据。" if reviews else "LLM 未产出有效评价文本。",
        })
    except Exception as exc:
        result["note"] = f"LLM 调用失败（{type(exc).__name__}），未生成评价，不做伪造。"
    return result


# ---------- 第三层：Laya 快判 ----------
def _laya_questions() -> Dict:
    return {
        "launch_decision": {
            "type": "choice",
            "instructions": "下一步样品动作？",
            "criteria": LAYA_CHOICE_CRITERIA,
        },
        "satisfaction_risk": {
            "type": "score",
            "instructions": "满意度风险？",
            "criteria": LAYA_RISK_CRITERIA,
        },
        "worth_preorder": {
            "type": "noul",
            "instructions": "值得付费预售？",
        },
    }


def laya_quick_judge(ssr: Dict, demand: Optional[Dict], client=None) -> Dict:
    """把 SSR 摘要压成短 state 交给 Laya；不可用则如实降级。"""
    out = {
        "available": False,
        "signal": None,
        "latency_ms": None,
        "note": "",
    }
    state = {
        "mean_score": ssr["mean_score"],
        "top2box": ssr["top2box"],
        "bottom2box": ssr["bottom2box"],
        "concentration": ssr["concentration"],
        "n_reviews": ssr["n"],
        "embedding": ssr["embedding_mode"],
        "demand_status": (demand or {}).get("status", ""),
        "demand_credibility": (demand or {}).get("credibility"),
    }
    try:
        res = (client or get_client()).predict(json.dumps(state, ensure_ascii=False), _laya_questions())
    except LayaUnavailable as exc:
        out["note"] = f"Laya 不可用，快判信号缺失：{exc}"
        return out
    except Exception as exc:
        out["note"] = f"Laya 客户端异常（{type(exc).__name__}），快判信号缺失。"
        return out

    answers = res.get("answers", {})
    choice = answers.get("launch_decision", {})
    risk = answers.get("satisfaction_risk", {})
    pre = answers.get("worth_preorder", {})
    out.update({
        "available": True,
        "signal": {
            "launch_decision": choice.get("choice"),
            "launch_probabilities": choice.get("probabilities", {}),
            "launch_answer_confidence": choice.get("answer_confidence"),
            "launch_confidence_display_only": choice.get("confidence"),
            "risk_score": risk.get("score"),
            "risk_legend": risk.get("legend", {}),
            "worth_preorder_probability": pre.get("noul"),
            "worth_preorder_answer_confidence": pre.get("answer_confidence"),
            "usage": res.get("usage", {}),
            "routing": res.get("routing", {}),
            "model": res.get("model", ""),
        },
        "latency_ms": res.get("latency_ms"),
        "note": "自动执行只读 answer_confidence；confidence 仅展示。",
    })
    return out


# ---------- 融合规则（纯逻辑，可单测） ----------
def _ssr_action(ssr: Dict) -> str:
    if ssr["mean_score"] >= 4.0 and ssr["top2box"] >= 0.65:
        return "SCALE_SAMPLE"
    if ssr["mean_score"] >= 3.3 and ssr["top2box"] >= 0.45:
        return "ITERATE"
    return "STOP"


def _laya_action(signal: Optional[Dict]) -> Optional[str]:
    if not signal:
        return None
    raw = str(signal.get("launch_decision") or "").strip().lower()
    return {
        "scale": "SCALE_SAMPLE",
        "iterate": "ITERATE",
        "stop": "STOP",
        "hold": "ITERATE",
    }.get(raw)


def _is_high_risk(signal: Optional[Dict]) -> bool:
    if not signal:
        return False
    raw = signal.get("risk_score")
    if isinstance(raw, (int, float)):
        return float(raw) >= 3
    return str(raw).strip() in ("高", "high", "3")


def fuse_prediction(ssr: Dict, laya: Dict, has_real_reviews: bool) -> Dict:
    """SSR 定基准、Laya 提供校准信号；冲突取保守，STOP 不被升级。"""
    ssr_action = _ssr_action(ssr)
    laya_action = _laya_action(laya.get("signal"))
    signal = laya.get("signal") or {}
    action = ssr_action

    if laya.get("available"):
        pre_p = signal.get("worth_preorder_probability")
        pre_ac = signal.get("worth_preorder_answer_confidence")
        if _is_high_risk(signal):
            action = _RANK_ACTION[max(0, _ACTION_RANK[action] - 1)]
        elif (
            action != "STOP"
            and isinstance(pre_p, (int, float)) and pre_p >= 0.65
            and isinstance(pre_ac, (int, float)) and pre_ac >= 0.6
        ):
            action = _RANK_ACTION[min(2, _ACTION_RANK[action] + 1)]

    conflict = bool(laya_action and laya_action != action)
    ac = signal.get("worth_preorder_answer_confidence")
    if not isinstance(ac, (int, float)):
        ac = signal.get("launch_answer_confidence")
    ac = float(ac) if isinstance(ac, (int, float)) else 1.0
    confidence = min(float(ssr["concentration"]), ac)
    if not has_real_reviews:
        confidence *= 0.7  # 合成评价的系统性折扣
    confidence = round(max(0.0, min(1.0, confidence)), 4)

    return {
        "action": action,
        "action_zh": ACTION_ZH[action],
        "ssr_action": ssr_action,
        "laya_action": laya_action,
        "conflict": conflict,
        "confidence": confidence,
        "confidence_note": "证据一致性指标（SSR 集中度与 Laya answer_confidence 取小），不是真实概率；合成评价额外打 0.7 折。",
    }


# ---------- 主编排 ----------
def hybrid_predict(
    demand: Dict,
    product: Dict,
    reviews: Optional[Sequence[str]] = None,
    n_synthetic: int = 30,
    persona: str = "",
    temperature: float = 1.0,
    epsilon: float = 0.0,
    use_llm: bool = True,
    use_laya: bool = True,
    laya_client_obj=None,
) -> Dict:
    """端到端：评价来源 → SSR → Laya → 融合。所有降级路径都显式标注。"""
    warnings: List[str] = []
    real_reviews = [str(x).strip() for x in (reviews or []) if str(x).strip()]
    if real_reviews:
        source = "user_provided"
        llm = {"available": False, "generated": 0, "reviews": [], "note": "使用用户提供的评价，未调用 LLM。"}
    elif use_llm:
        llm = generate_synthetic_reviews(demand, product, n=n_synthetic, persona=persona)
        source = "llm_synthetic"
        if llm["available"]:
            warnings.append("评价由 LLM 合成，不是真实消费者数据；不得据此直接扩产能。")
        else:
            warnings.append(llm["note"])
    else:
        source = "none"
        llm = {"available": False, "generated": 0, "reviews": [], "note": "本次禁用 LLM 且未提供评价。"}
        warnings.append("没有评价输入，未做满意度预测。")

    response_texts = real_reviews or llm["reviews"]
    if not response_texts:
        return {
            "source": source,
            "llm": llm,
            "ssr": None,
            "laya": {"available": False, "signal": None, "note": "无评价，未调用 Laya。"},
            "fused": {
                "action": "NO_DATA", "action_zh": ACTION_ZH["NO_DATA"],
                "ssr_action": None, "laya_action": None, "conflict": False,
                "confidence": 0.0, "confidence_note": "无数据。",
            },
            "warnings": warnings,
            "created_at": _now(),
        }

    ssr_full = rate_satisfaction(response_texts, temperature=temperature, epsilon=epsilon)
    ssr = {k: v for k, v in ssr_full.items() if k != "pmf"}
    if ssr["embedding_mode"] == "deterministic_hash":
        warnings.append("未安装 sentence-transformers，使用确定性字符哈希近似；词汇零重叠时退化为均匀分布，语义保真度低。")
    if ssr.get("degraded_rows", 0) > 0:
        warnings.append(f"{ssr['degraded_rows']} 条评价在参考集上无法区分，已按最大熵回退为均匀分布。")
    if ssr["n"] < 20:
        warnings.append(f"评价仅 {ssr['n']} 条，满意度分布不稳定，只能当线索。")

    if use_laya:
        laya = laya_quick_judge(ssr, demand, client=laya_client_obj)
        if not laya["available"]:
            warnings.append("Laya 不可用，本次为纯 SSR 预测，快判信号缺失。")
    else:
        laya = {"available": False, "signal": None, "latency_ms": None, "note": "本次禁用 Laya。"}

    fused = fuse_prediction(ssr, laya, has_real_reviews=bool(real_reviews))
    if fused["conflict"]:
        warnings.append("SSR 基准动作与 Laya 快判冲突，已按更保守动作执行。")
    if fused["action"] == "STOP":
        warnings.append("预测结论为停止：量产冻结，先回到需求定义或换解法。")

    return {
        "source": source,
        "llm": llm,
        "reviews": response_texts,
        "ssr": ssr,
        "laya": laya,
        "fused": fused,
        "warnings": warnings,
        "created_at": _now(),
    }
