"""双端挖掘引擎：用户需求端（客户调研）× 产品端（相关产品）→ 生产与运营机会。

回答两个问题：
- 用户需求端：调研数据证明了什么？痛点提及率、动机分布、支付意愿、
  样本是否够看——调研证明需求存在性，不直接证明购买。
- 产品端：现有产品覆盖了需求的哪些维度？价格带是否落在支付意愿区间？
  供给空白在哪里？
交叉产出：机会分 = 需求强度 × 供给空白，附生产与运营建议。
"""
from __future__ import annotations

from typing import Dict, List, Optional

from demand_ontology import MOTIVATION_DIMS

# 调研样本充足度分级（探索性调研口径，非推断统计）
ADEQUACY_LEVELS = [
    (30, "不足以支撑任何结论，仅作线索参考"),
    (100, "可发现方向性信号，不可用于排序决策"),
    (300, "可支撑痛点排序与动机结构判断"),
    (1000, "可支撑人群细分与定价区间判断"),
]


def _wtp_median(values: List[float]) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2


def aggregate_survey(responses: List[Dict]) -> Dict:
    """聚合客户调研数据。

    每条 response: {crowd, situation, pain_quote, motivation, wtp}
    motivation 是动机四维英文键；wtp 是可接受价格（元）。
    """
    n = len(responses)
    pain_hits = [r for r in responses if (r.get("pain_quote") or "").strip()]
    wtp_values = [float(r["wtp"]) for r in responses if r.get("wtp") is not None]
    motivation_counts: Dict[str, int] = {}
    crowds: Dict[str, int] = {}
    situations: Dict[str, int] = {}
    for r in responses:
        m = r.get("motivation")
        if m:
            motivation_counts[m] = motivation_counts.get(m, 0) + 1
        c = (r.get("crowd") or "").strip()
        if c:
            crowds[c] = crowds.get(c, 0) + 1
        s = (r.get("situation") or "").strip()
        if s:
            situations[s] = situations.get(s, 0) + 1

    adequacy_level = None
    adequacy_note = ADEQUACY_LEVELS[0][1]
    for threshold, note in ADEQUACY_LEVELS:
        if n >= threshold:
            adequacy_level = threshold
            adequacy_note = note

    pain_rate = (len(pain_hits) / n) if n else 0.0
    warnings = []
    if n < 30:
        warnings.append("样本量不足以说明需求存在性，只能当作线索，不能当作证据")
    if pain_rate < 0.2 and n >= 30:
        warnings.append("痛点提及率低于 20%：需求可能真实但低频，慎做大投入")

    return {
        "n": n,
        "pain_mention_rate": round(pain_rate, 4),
        "pain_mentions": len(pain_hits),
        "motivation_distribution": {
            MOTIVATION_DIMS.get(k, k): v for k, v in motivation_counts.items()
        },
        "wtp_median": _wtp_median(wtp_values),
        "wtp_min": min(wtp_values) if wtp_values else None,
        "wtp_max": max(wtp_values) if wtp_values else None,
        "top_crowds": sorted(crowds.items(), key=lambda x: -x[1])[:3],
        "top_situations": sorted(situations.items(), key=lambda x: -x[1])[:3],
        "adequacy_level": adequacy_level,
        "adequacy_note": adequacy_note,
        "warnings": warnings,
        # 调研证据按"评论/用户原声"层、自然信源计入需求证据
        "evidence_suggestion": {"tier": "comment", "volume": n, "source_type": "organic"},
    }


def product_coverage(products: List[Dict], demand_motivations: List[str]) -> Dict:
    """产品端：现有产品对需求动机维度的覆盖度。

    每个产品声明 covered_motivations（该产品卖点覆盖的动机维度）。
    """
    dims_needed = list(dict.fromkeys(demand_motivations or []))
    covered: Dict[str, List[str]] = {}
    prices = [float(p["price"]) for p in products if p.get("price") is not None]
    direct = [p for p in products if p.get("relation", "direct") == "direct"]
    for p in products:
        for m in p.get("covered_motivations") or []:
            if m in dims_needed:
                covered.setdefault(m, []).append(p.get("name", "?"))
    uncovered = [m for m in dims_needed if m not in covered]
    coverage_ratio = (len(dims_needed) - len(uncovered)) / len(dims_needed) if dims_needed else 0.0
    return {
        "n_products": len(products),
        "n_direct": len(direct),
        "needed_motivations": [MOTIVATION_DIMS.get(m, m) for m in dims_needed],
        "covered": {MOTIVATION_DIMS.get(k, k): v for k, v in covered.items()},
        "uncovered": [MOTIVATION_DIMS.get(m, m) for m in uncovered],
        "coverage_ratio": round(coverage_ratio, 4),
        "supply_gap": round(1.0 - coverage_ratio, 4),
        "price_min": min(prices) if prices else None,
        "price_max": max(prices) if prices else None,
    }


def mine_opportunity(demand_snapshot: Dict, products: List[Dict],
                     survey_summary: Dict) -> Dict:
    """交叉双端：机会分 = 需求强度 × 供给空白，附生产与运营建议。"""
    demand = demand_snapshot.get("demand", {})
    strength = float(demand_snapshot.get("credibility", 0.0))
    completeness = float(demand_snapshot.get("completeness", 0.0))
    motivations = demand.get("motivations") or []
    cov = product_coverage(products, motivations)
    gap = cov["supply_gap"]

    # 需求完整性是挖掘的前提：定义残缺时惩罚机会分
    score = strength * gap * (0.5 + 0.5 * completeness)

    reasons = []
    if strength >= 0.5:
        reasons.append(f"需求强度 {strength:.0%}：已有付费或实验层证据")
    elif strength > 0:
        reasons.append(f"需求强度 {strength:.0%}：仅弱信号证据，先小成本补证据")
    else:
        reasons.append("尚无需求证据：从调研与观察开始")
    if cov["n_products"] == 0:
        reasons.append("产品端无盘点记录：先录入相关产品，供给空白判断不可信")
    elif gap >= 0.5:
        reasons.append(f"供给空白 {gap:.0%}：动机维度 {', '.join(cov['uncovered']) or '部分'} 未被现有产品覆盖")
    elif gap > 0:
        reasons.append(f"供给空白 {gap:.0%}：现有产品已覆盖大部分动机，需细分切入")
    else:
        reasons.append("现有产品已全覆盖动机维度：除非有明确差异化，否则不建议新生产")
    wtp = survey_summary.get("wtp_median")
    if wtp and cov["price_max"] and wtp > cov["price_max"]:
        reasons.append(
            f"支付意愿中位数 ¥{wtp:.0f} 高于现有产品价格上限 ¥{cov['price_max']:.0f}：存在定价空间"
        )
    for w in survey_summary.get("warnings", []):
        reasons.append("调研警告：" + w)

    # 生产与运营建议
    if strength >= 0.5 and gap >= 0.5:
        action, ops = "优先生产", "空白维度做主打卖点；用增量实验验证后再扩产能"
    elif strength >= 0.5 and gap < 0.5:
        action, ops = "差异化切入", "不做同质新品；在未覆盖细节或价格带做运营型差异"
    elif strength < 0.5 and gap >= 0.5:
        action, ops = "先补证据再生产", "小范围测试与预售验证付费意愿，量产保持冻结"
    else:
        action, ops = "观察与撤出", "双端都弱：归档认知到失败档案，资源转投其他需求"

    return {
        "demand_id": demand.get("id"),
        "title": demand.get("title", ""),
        "status": demand_snapshot.get("status"),
        "demand_strength": round(strength, 4),
        "completeness": round(completeness, 4),
        "supply_gap": round(gap, 4),
        "coverage": cov,
        "survey": {k: survey_summary[k] for k in (
            "n", "pain_mention_rate", "motivation_distribution",
            "wtp_median", "adequacy_note") if k in survey_summary},
        "opportunity_score": round(score, 4),
        "reasons": reasons,
        "production_action": action,
        "operation_advice": ops,
    }
