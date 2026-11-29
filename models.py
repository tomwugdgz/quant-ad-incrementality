"""API 数据模型。Pydantic v2。"""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class HypothesisCreate(BaseModel):
    """第一步：提出假设。"""

    title: str
    audience: str                 # 目标人群
    pain_point: str               # 痛点
    selling_point: str            # 卖点
    expected_result: str          # 预期结果
    owner: str = "未指定"
    tags: List[str] = Field(default_factory=list)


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
