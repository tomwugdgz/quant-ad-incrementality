"""需求本体论引擎。

核心理念（需求本体论）：
- 商品是企业提供的答案，需求才是消费者提出的问题。只围绕答案经营，
  容易忘记问题本身正在变化。
- 需求的完整定义 = 特定人群 × 特定情境 × 希望实现的功能 / 情绪 / 身份 /
  社会关系变化 + 愿意为此做出的取舍。不止于"痛点"。
- 需求是一等业务对象：假设、实验、失败档案通过它连接，形成
  「需求 → 假设 → 实验 → 回写验证/证伪」的本体闭环。
- 互联网信号不等于真实需求：1 万条点赞、1000 次搜索、100 笔预售的
  证明力完全不同；算法推荐与付费热度制造的"幻觉"必须打折。
"""
from __future__ import annotations

from typing import Dict, List, Optional

# ---------- 动机四维：消费者为什么买 ----------
MOTIVATION_DIMS: Dict[str, str] = {
    "functional": "功能",      # 想把一件事做好、解决具体问题
    "emotional": "情绪",       # 想让自己感觉更好，从一种情绪进入另一种
    "identity": "身份",        # 想成为某一种人，与生活方式建立联系
    "social": "社会关系",      # 获得认同、归属感，或向他人传递信息
}

# ---------- 证据分级：不同信号能证明什么 ----------
EVIDENCE_TIERS: Dict[str, Dict] = {
    "like": {
        "weight": 0.10, "zh": "点赞 / 互动",
        "proves": "存在注意力，不证明购买意愿",
    },
    "comment": {
        "weight": 0.30, "zh": "评论 / 用户原声",
        "proves": "用户自己陈述了问题（需求存在性）",
    },
    "search": {
        "weight": 0.50, "zh": "主动搜索",
        "proves": "用户主动表达需求",
    },
    "preorder": {
        "weight": 0.80, "zh": "预售 / 加购",
        "proves": "用钱投票的前置承诺",
    },
    "repurchase": {
        "weight": 1.00, "zh": "复购 / 付费",
        "proves": "用钱投票的兑现（最强信号）",
    },
    "experiment": {
        "weight": 1.00, "zh": "增量实验",
        "proves": "受控实验带来的因果证据",
    },
}

# ---------- 信源可靠性：回应"AI 看到的是需求还是幻觉" ----------
SOURCE_TYPES: Dict[str, float] = {
    "organic": 1.0,        # 自然产生：自发评论、真实搜索行为
    "algorithmic": 0.6,    # 算法推荐放大的内容：接触≠表达
    "paid": 0.4,           # 广告 / 水军 / 企业花钱制造的热度
}

# 需求状态机
DEMAND_STATUSES = ["OBSERVED", "HYPOTHESIZED", "TESTING", "VALIDATED", "FALSIFIED"]

# 体积饱和常数：1 万条点赞的价值不是 10 条点赞的 1000 倍
_SATURATION_K = 100.0


def _saturation(volume: float) -> float:
    """信号体积饱和：v/(v+K)，10000 条与 1000 条差距远小于线性。"""
    v = max(float(volume), 0.0)
    return v / (v + _SATURATION_K)


def score_evidence(tier: str, volume: float, source_type: str = "organic",
                   polarity: str = "positive") -> Dict:
    """单条证据的可信度贡献。

    contribution = 层级权重 × 信源折扣 × 体积饱和（负向实验证据不加分）
    """
    if tier not in EVIDENCE_TIERS:
        raise ValueError(f"未知证据层级: {tier}")
    if source_type not in SOURCE_TYPES:
        raise ValueError(f"未知信源类型: {source_type}")
    if polarity not in ("positive", "negative"):
        raise ValueError("polarity 只能是 positive / negative")
    tier_info = EVIDENCE_TIERS[tier]
    if polarity == "negative":
        contribution = 0.0
    else:
        contribution = tier_info["weight"] * SOURCE_TYPES[source_type] * _saturation(volume)
    return {
        "tier": tier,
        "tier_zh": tier_info["zh"],
        "weight": tier_info["weight"],
        "source_type": source_type,
        "source_reliability": SOURCE_TYPES[source_type],
        "polarity": polarity,
        "saturation": round(_saturation(volume), 4),
        "contribution": round(contribution, 4),
        "proves": tier_info["proves"],
    }


def score_demand(evidence_rows: List[Dict]) -> Dict:
    """汇总一个需求的全部证据 → 总可信度 0~1 + 诊断警告。"""
    contributions = []
    total = 0.0
    tiers_seen = set()
    weak_only = True
    for row in evidence_rows:
        try:
            s = score_evidence(
                row.get("tier", "like"),
                row.get("volume", 0),
                row.get("source_type", "organic"),
                row.get("polarity", "positive"),
            )
        except ValueError:
            continue  # 脏数据不参与评分，也不让评分崩溃
        contributions.append(s)
        total += s["contribution"]
        tiers_seen.add(s["tier"])
        if s["tier"] in ("preorder", "repurchase", "experiment"):
            weak_only = False

    total = min(total, 1.0)
    warnings = []
    if weak_only:
        warnings.append("证据全部来自弱信号层（点赞/评论/搜索），尚无付费行为或实验验证——"
                        "存在需求信号，不等于存在商业机会")
    algo_paid = [c for c in contributions
                 if c["source_type"] in ("algorithmic", "paid") and c["polarity"] == "positive"]
    if algo_paid and not any(c["source_type"] == "organic" for c in contributions):
        warnings.append("正向证据全部来自算法放大或付费制造的热度——这可能是幻觉而非需求")
    return {
        "credibility": round(total, 4),
        "contribution_breakdown": contributions,
        "tiers_seen": sorted(tiers_seen),
        "warnings": warnings,
    }


# ---------- 需求完整性：完整定义的五要素 ----------
def demand_completeness(demand: Dict, solutions: List[Dict]) -> Dict:
    """按完整定义检查：人群、情境、动机四维、取舍、解法空间。

    每项 0.2 分；解法空间要求至少 1 个替代品——只看到自家商品，
    就会把生意做窄（雨衣案例：自认做雨衣生意 vs 做雨天通勤问题）。
    """
    checks = []
    checks.append({
        "item": "特定人群", "ok": bool((demand.get("crowd") or "").strip()),
        "hint": "需求必须归属于具体人群，不是'所有人'",
    })
    checks.append({
        "item": "特定情境", "ok": bool((demand.get("situation") or "").strip()),
        "hint": "需求在什么场景下出现？没有情境就没有边界",
    })
    dims = demand.get("motivations") or []
    checks.append({
        "item": "动机维度", "ok": bool(dims),
        "hint": "功能 / 情绪 / 身份 / 社会关系，至少声明一维",
    })
    checks.append({
        "item": "愿意做的取舍", "ok": bool((demand.get("tradeoff") or "").strip()),
        "hint": "消费者愿意付出什么（钱/时间/不便）？没有取舍就没有定价空间",
    })
    has_substitute = any(s.get("kind") == "substitute" for s in solutions)
    checks.append({
        "item": "解法空间（含替代品）", "ok": bool(solutions) and has_substitute,
        "hint": "列出所有能满足该需求的解法与替代品，竞争格局才完整",
    })
    score = 0.2 * sum(1 for c in checks if c["ok"])
    return {
        "score": round(score, 2),
        "checks": checks,
        "missing": [c["item"] for c in checks if not c["ok"]],
    }


# ---------- 状态机 ----------
def derive_status(evidence_rows: List[Dict],
                  hypotheses_count: int = 0,
                  running_experiments: int = 0) -> str:
    """由本体关系推导需求状态，优先级：验证/证伪 > 测试中 > 有假设 > 观察到。"""
    exp_rows = [r for r in evidence_rows if r.get("tier") == "experiment"]
    pos = sum(1 for r in exp_rows if r.get("polarity") == "positive")
    neg = sum(1 for r in exp_rows if r.get("polarity") == "negative")
    if pos > 0:
        return "VALIDATED"
    if exp_rows and neg > 0 and pos == 0:
        return "FALSIFIED"
    if running_experiments > 0:
        return "TESTING"
    if hypotheses_count > 0:
        return "HYPOTHESIZED"
    return "OBSERVED"


STATUS_ZH = {
    "OBSERVED": "观察到信号",
    "HYPOTHESIZED": "已派生假设",
    "TESTING": "实验进行中",
    "VALIDATED": "已验证（实验正向）",
    "FALSIFIED": "已证伪（实验负向）",
}


# ---------- 需求 → 假设草稿：回答"生产什么之前先知道为什么" ----------
def draft_hypothesis(demand: Dict, solutions: List[Dict]) -> Dict:
    """从需求本体自动生成四步法第一步（提出假设）的草稿。

    营销不再"替一个已经存在的商品寻找它存在的理由"，
    而是从需求问题出发选择要测试的答案。
    """
    dims_zh = " / ".join(
        MOTIVATION_DIMS.get(d, d) for d in (demand.get("motivations") or [])
    ) or "未声明"
    subs = [s["name"] for s in solutions if s.get("kind") == "substitute"]
    subs_text = "、".join(subs) if subs else "暂无替代品记录"
    product = next((s["name"] for s in solutions if s.get("kind") == "product"), "待定答案")
    return {
        "title": f"【{demand.get('title', '未命名需求')}】测试：{product}",
        "audience": demand.get("crowd", "未声明人群"),
        "pain_point": f"情境：{demand.get('situation', '未声明情境')}；动机维度：{dims_zh}",
        "selling_point": f"答案={product}；取舍={demand.get('tradeoff', '未声明')}",
        "expected_result": f"在该情境下胜过替代品（{subs_text}），转化率显著高于对照",
    }


def demand_state_text(demand: Dict, credibility: float, completeness: float) -> str:
    """把需求对象压成一段可读状态文本（供快思维层或 LLM 使用）。"""
    dims = "、".join(
        MOTIVATION_DIMS.get(d, d) for d in (demand.get("motivations") or [])
    ) or "未声明"
    return (
        f"需求《{demand.get('title', '')}》：人群={demand.get('crowd', '')}；"
        f"情境={demand.get('situation', '')}；"
        f"动机={dims}；"
        f"取舍={demand.get('tradeoff', '')}；"
        f"证据可信度={credibility:.2f}/1.00；完整性={completeness:.0%}"
    )
