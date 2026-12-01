"""API 数据模型。Pydantic v2。"""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class HypothesisCreate(BaseModel):
    """第一步：提出假设。可关联需求本体，让假设从"需求问题"派生。"""

    title: str
    audience: str                 # 目标人群
    pain_point: str               # 痛点
    selling_point: str            # 卖点
    expected_result: str          # 预期结果
    owner: str = "未指定"
    tags: List[str] = Field(default_factory=list)
    demand_id: Optional[int] = None   # 关联的需求对象（可选）


# ---------- 需求本体 ----------
class DemandCreate(BaseModel):
    """需求 = 特定人群 × 特定情境 × 动机（功能/情绪/身份/社会关系）+ 取舍。"""

    title: str
    crowd: str = Field(..., description="特定人群，不是'所有人'")
    situation: str = Field(..., description="需求在什么情境下出现")
    motivations: List[Literal["functional", "emotional", "identity", "social"]] = (
        Field(default_factory=list)
    )
    tradeoff: str = ""            # 消费者愿意为此做出的取舍


class DemandEvidenceCreate(BaseModel):
    tier: Literal["like", "comment", "search", "preorder", "repurchase", "experiment"]
    description: str = ""
    volume: int = Field(0, ge=0)
    source_type: Literal["organic", "algorithmic", "paid"] = "organic"
    polarity: Literal["positive", "negative"] = "positive"


class DemandSolutionCreate(BaseModel):
    """解法空间：product=企业要卖的答案，substitute=消费者的其他选择。"""

    name: str
    kind: Literal["product", "substitute"] = "product"
    note: str = ""


# ---------- 双端挖掘 ----------
class SurveyResponseItem(BaseModel):
    """一条客户调研记录：谁、在什么情境、什么痛点原声、什么动机、愿付多少。"""

    crowd: str = ""
    situation: str = ""
    pain_quote: str = ""
    motivation: Optional[Literal["functional", "emotional", "identity", "social"]] = None
    wtp: Optional[float] = Field(None, ge=0, description="可接受价格（元）")


class SurveyBatchCreate(BaseModel):
    """客户调研批量导入（用户需求端）。"""

    demand_id: Optional[int] = None
    batch_tag: str = ""
    responses: List[SurveyResponseItem] = Field(..., min_length=1)


class ProductCreate(BaseModel):
    """相关产品盘点（产品端）：竞品与自家候选，声明卖点覆盖的动机维度。"""

    demand_id: Optional[int] = None
    name: str
    relation: Literal["direct", "indirect", "substitute"] = "direct"
    target_crowd: str = ""
    scenario: str = ""
    price: Optional[float] = Field(None, ge=0)
    selling_point: str = ""
    weakness: str = ""
    covered_motivations: List[Literal["functional", "emotional", "identity", "social"]] = (
        Field(default_factory=list)
    )


# ---------- SSR 满意度与混合预测 ----------
class SSRRateRequest(BaseModel):
    """把消费者评价文本转成 5 点李克特概率分布。"""

    texts: List[str] = Field(..., min_length=1)
    reference_set_id: str = Field("mean", description="formal / colloquial / mean")
    temperature: float = Field(1.0, gt=0, le=5)
    epsilon: float = Field(0.0, ge=0)


class SatisfactionPredictRequest(BaseModel):
    """混合预测：LLM 生成评价 → SSR 量化 → Laya 快判 → 保守融合。"""

    demand_id: Optional[int] = None
    product_name: str = "候选产品"
    reviews: List[str] = Field(default_factory=list, description="真实评价优先；为空时才调用 LLM")
    n_synthetic: int = Field(30, ge=1, le=100)
    persona: str = ""
    temperature: float = Field(1.0, gt=0, le=5)
    epsilon: float = Field(0.0, ge=0)
    use_llm: bool = True
    use_laya: bool = True
    save: bool = True


class Hypothesis(HypothesisCreate):
    id: int
    created_at: str


class SampleSizeRequest(BaseModel):
    """第二步：小范围测试前，先算需要多少样本。"""

    baseline_rate: float = Field(..., gt=0, lt=1, description="对照组基线转化率，如 0.008")
    mde: float = Field(..., gt=0, description="最小可检测效应")
    mde_type: Literal["absolute", "relative"] = "absolute"
    alpha: float = Field(0.05, gt=0, lt=1)
    power: float = Field(0.80, gt=0, lt=1)
    allocation: float = Field(1.0, gt=0, description="实验组样本量 / 对照组样本量")


class ExperimentCreate(BaseModel):
    """第三步：建立实验，实验组正常接触广告，对照组不接触或低强度接触。"""

    hypothesis_id: int
    name: str
    planned_n_control: int = Field(..., gt=0)
    planned_n_treatment: int = Field(..., gt=0)
    primary_metric: str = "转化率"
    guardrail_metric: str = ""
    guardrail_degraded: bool = False          # 护栏指标是否恶化
    business_threshold: float = Field(0.003, ge=0)  # 最小业务价值增量（绝对比例）
    campaign_owner: str                       # 投放负责人
    control_owner: str                        # 对照组负责人，必须与投放负责人不同
    start_date: str = ""
    period_days: int = Field(7, gt=0)


class Experiment(ExperimentCreate):
    id: int
    status: str
    created_at: str


class ExperimentResultRequest(BaseModel):
    n_control: int = Field(..., gt=0)
    conv_control: int = Field(..., ge=0)
    n_treatment: int = Field(..., gt=0)
    conv_treatment: int = Field(..., ge=0)
    alpha: float = Field(0.05, gt=0, lt=1)


class ArchiveCreate(BaseModel):
    """两个纪律之一：失败档案。"""

    experiment_id: int
    termination_reason: str
    result_summary: str = ""
    lessons: str
    reusable_tags: List[str] = Field(default_factory=list)


class ArchiveEntry(ArchiveCreate):
    id: int
    title: str
    sample_size: int
    period: str
    created_at: str


class AnalysisResponse(BaseModel):
    statistics: dict
    decision: dict
    ai_interpretation: dict
    demand_writeback: Optional[dict] = None   # 需求本体回写快照（无关联需求时为 null）


class FastJudgeRequest(BaseModel):
    """快思维快判：对一组已完成的实验结果做 Laya 秒级判断。"""

    experiment_id: int
    n_control: int = Field(..., gt=0)
    conv_control: int = Field(..., ge=0)
    n_treatment: int = Field(..., gt=0)
    conv_treatment: int = Field(..., ge=0)
    alpha: float = Field(0.05, gt=0, lt=1)


class SimulationRequest(BaseModel):
    """数据模拟：Monte Carlo 重复抽样，再看决策分布。"""

    baseline_rate: float = Field(0.008, gt=0, lt=1)
    true_lift: float = Field(0.003)
    n_control: int = Field(16412, gt=0)
    n_treatment: int = Field(16412, gt=0)
    trials: int = Field(200, ge=1, le=500)
    alpha: float = Field(0.05, gt=0, lt=1)
    business_threshold: float = Field(0.003, ge=0)
    campaign_owner: str = "投放组-张"
    control_owner: str = "实验平台-李"
    guardrail_degraded: bool = False


# ---------- 37% 最优停止决策 ----------
class StoppingSessionCreate(BaseModel):
    """创建一个候选库：n 个候选按随机顺序到达，只能选一次。"""

    name: str = Field(..., min_length=1, description="候选库名称")
    n: int = Field(..., ge=2, le=1000000, description="候选总数，至少 2")
    metric_name: str = "转化率"


class StoppingCandidateCreate(BaseModel):
    """录入一个候选：数值必须可比较（如预估 ROI、增量、满意度分）。"""

    value: float = Field(..., description="候选指标值")
    label: str = ""


class StoppingSimulateRequest(BaseModel):
    n: int = Field(..., ge=2, le=100000)
    trials: int = Field(10000, ge=1, le=200000)
    seed: int = 42
    k: Optional[int] = None


class StoppingEvaluateRequest(BaseModel):
    """给定已完成序列回测策略表现。"""

    values: List[float] = Field(..., min_length=2)
    k: Optional[int] = None
