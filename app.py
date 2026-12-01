"""量化广告系统与 AI 全流程数智化跟踪分析系统 —— API 服务入口。

启动：python app.py  →  http://127.0.0.1:8000
"""
from __future__ import annotations

from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import database as db
from ai_analyzer import analyze
from config import BASE_DIR
from decision_engine import decide
import demand_ontology
import dual_mining
import hybrid_predictor
import optimal_stopping_engine as stopping
import ssr_engine
from fast_decision import quick_decide, simulate
from laya_client import get_client
from models import (
    AnalysisResponse,
    ArchiveCreate,
    DemandCreate,
    DemandEvidenceCreate,
    DemandSolutionCreate,
    ExperimentCreate,
    ExperimentResultRequest,
    FastJudgeRequest,
    HypothesisCreate,
    ProductCreate,
    SampleSizeRequest,
    SatisfactionPredictRequest,
    SimulationRequest,
    SSRRateRequest,
    StoppingCandidateCreate,
    StoppingEvaluateRequest,
    StoppingSessionCreate,
    StoppingSimulateRequest,
    SurveyBatchCreate,
)
from statistics_engine import calculate_sample_size, two_proportion_z_test

app = FastAPI(
    title="量化广告与AI全流程数智化跟踪分析系统",
    version="1.0.0",
    description="假设 → 样本量 → 增量实验 → 决策 → 失败档案的闭环系统",
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


class Message(BaseModel):
    message: str
    id: Optional[int] = None


# ---------- 页面 ----------
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "version": "1.0.0"}


# ---------- 样本量 ----------
@app.post("/api/sample-size")
def api_sample_size(req: SampleSizeRequest):
    try:
        result = calculate_sample_size(
            baseline_rate=req.baseline_rate,
            mde=req.mde,
            mde_type=req.mde_type,
            alpha=req.alpha,
            power=req.power,
            allocation=req.allocation,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return result.to_dict()


# ---------- 需求本体 ----------
@app.post("/api/demands")
def api_create_demand(req: DemandCreate):
    try:
        did = db.create_demand(req.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return db.refresh_demand_status(did)


@app.get("/api/demands")
def api_list_demands():
    return db.list_demands()


@app.post("/api/demands/{demand_id}/evidence")
def api_add_evidence(demand_id: int, req: DemandEvidenceCreate):
    if not db.get_demand(demand_id):
        raise HTTPException(status_code=404, detail="需求不存在")
    db.add_demand_evidence(demand_id, req.model_dump())
    return db.refresh_demand_status(demand_id)


@app.post("/api/demands/{demand_id}/solutions")
def api_add_solution(demand_id: int, req: DemandSolutionCreate):
    if not db.get_demand(demand_id):
        raise HTTPException(status_code=404, detail="需求不存在")
    db.add_demand_solution(demand_id, req.model_dump())
    return db.refresh_demand_status(demand_id)


@app.get("/api/demands/{demand_id}/graph")
def api_demand_graph(demand_id: int):
    graph = db.get_demand_graph(demand_id)
    if not graph:
        raise HTTPException(status_code=404, detail="需求不存在")
    return graph


# ---------- 双端挖掘：客户调研（需求端） + 相关产品（产品端） ----------
@app.post("/api/surveys")
def api_save_surveys(req: SurveyBatchCreate):
    if req.demand_id is not None and not db.get_demand(req.demand_id):
        raise HTTPException(status_code=404, detail="需求不存在")
    n = db.save_survey_batch(
        req.demand_id, req.batch_tag, [r.model_dump() for r in req.responses],
    )
    summary = dual_mining.aggregate_survey([r.model_dump() for r in req.responses])
    return {"saved": n, "summary": summary}


@app.get("/api/surveys")
def api_list_surveys(demand_id: Optional[int] = None):
    responses = db.list_survey_responses(demand_id)
    return {"responses": responses, "summary": dual_mining.aggregate_survey(responses)}


@app.post("/api/products")
def api_create_product(req: ProductCreate):
    if req.demand_id is not None and not db.get_demand(req.demand_id):
        raise HTTPException(status_code=404, detail="需求不存在")
    pid = db.create_related_product(req.model_dump())
    return {**req.model_dump(), "id": pid}


@app.get("/api/products")
def api_list_products(demand_id: Optional[int] = None):
    return db.list_related_products(demand_id)


@app.get("/api/opportunities")
def api_opportunities():
    """机会看板：对每个需求交叉双端，机会分 = 需求强度 × 供给空白。"""
    out = []
    for snap in db.list_demands():
        did = snap["demand"]["id"]
        products = db.list_related_products(did)
        responses = db.list_survey_responses(did)
        survey_summary = dual_mining.aggregate_survey(responses)
        out.append(dual_mining.mine_opportunity(snap, products, survey_summary))
    out.sort(key=lambda x: -x["opportunity_score"])
    return out


# ---------- SSR 满意度与 LLM + Laya 混合预测 ----------
@app.post("/api/ssr/rate")
def api_ssr_rate(req: SSRRateRequest):
    """SSR 评分：文本 → 5 点李克特 PMF + 满意度摘要。不调用任何外部模型。"""
    try:
        result = ssr_engine.rate_responses(
            req.texts, req.reference_set_id, req.temperature, req.epsilon
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"pmf_detail": result, "summary": ssr_engine.summarize(result)}


@app.get("/api/ssr/reference")
def api_ssr_reference():
    return {
        "sets": ssr_engine.LIKERT_REFERENCE_SETS,
        "points": ssr_engine.LIKERT_POINTS,
        "source": "https://github.com/pymc-labs/semantic-similarity-rating (MIT)",
    }


@app.get("/api/satisfaction/status")
def api_satisfaction_status():
    from config import AI_API_KEY, AI_BASE_URL, AI_MODEL, LAYA_BASE_URL
    try:
        embedding_mode = ssr_engine.encode_texts(["测试"])[1]
    except Exception:
        embedding_mode = "error"
    return {
        "llm_configured": bool(AI_API_KEY),
        "llm_model": AI_MODEL,
        "llm_base_url": AI_BASE_URL,
        "laya_available": get_client().health(),
        "laya_base_url": LAYA_BASE_URL,
        "embedding_mode": embedding_mode,
    }


@app.post("/api/satisfaction/predict")
def api_satisfaction_predict(req: SatisfactionPredictRequest):
    demand = None
    if req.demand_id is not None:
        if not db.get_demand(req.demand_id):
            raise HTTPException(status_code=404, detail="需求不存在")
        snap = db.refresh_demand_status(req.demand_id)
        demand = {**snap["demand"], "credibility": snap["credibility"], "status": snap["status"]}
    products = db.list_related_products(req.demand_id) if req.demand_id else []
    product = next((p for p in products if p["name"] == req.product_name), {})
    product = {**product, "name": req.product_name}

    result = hybrid_predictor.hybrid_predict(
        demand or {"title": "", "crowd": "", "situation": "", "status": "", "credibility": None},
        product,
        reviews=req.reviews,
        n_synthetic=req.n_synthetic,
        persona=req.persona,
        temperature=req.temperature,
        epsilon=req.epsilon,
        use_llm=req.use_llm,
        use_laya=req.use_laya,
    )
    result["demand_id"] = req.demand_id
    result["product_name"] = req.product_name
    if req.save:
        result["id"] = db.save_prediction(result)
    return result


@app.get("/api/satisfaction/predictions")
def api_list_predictions(demand_id: Optional[int] = None):
    return db.list_predictions(demand_id)


@app.get("/api/demands/{demand_id}/draft")
def api_demand_draft(demand_id: int):
    """需求 → 假设草稿：回答"生产什么之前先知道为什么"。"""
    graph = db.get_demand_graph(demand_id)
    if not graph:
        raise HTTPException(status_code=404, detail="需求不存在")
    return demand_ontology.draft_hypothesis(graph["demand"], graph["solutions"])


# ---------- 假设 ----------
@app.post("/api/hypotheses", response_model=HypothesisCreate)
def api_create_hypothesis(req: HypothesisCreate):
    if req.demand_id is not None and not db.get_demand(req.demand_id):
        raise HTTPException(status_code=404, detail="关联的需求不存在")
    hid = db.create_hypothesis(req.model_dump())
    if req.demand_id is not None:
        db.refresh_demand_status(req.demand_id)
    return {**req.model_dump(), "id": hid, "created_at": ""}


@app.get("/api/hypotheses")
def api_list_hypotheses():
    return db.list_hypotheses()


# ---------- 实验 ----------
@app.post("/api/experiments")
def api_create_experiment(req: ExperimentCreate):
    if not db.get_experiment(req.hypothesis_id) and not any(
        h["id"] == req.hypothesis_id for h in db.list_hypotheses()
    ):
        raise HTTPException(status_code=404, detail="假设不存在")
    eid = db.create_experiment(req.model_dump())
    return {**req.model_dump(), "id": eid, "status": "RUNNING", "created_at": ""}


@app.get("/api/experiments")
def api_list_experiments():
    return db.list_experiments()


@app.post("/api/experiments/{experiment_id}/analyze", response_model=AnalysisResponse)
def api_analyze(experiment_id: int, req: ExperimentResultRequest):
    exp = db.get_experiment(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    try:
        st = two_proportion_z_test(
            req.n_control, req.conv_control,
            req.n_treatment, req.conv_treatment,
            req.alpha,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    st_dict = st.to_dict()
    dec = decide(
        st_dict,
        planned_n_control=exp["planned_n_control"],
        planned_n_treatment=exp["planned_n_treatment"],
        business_threshold=exp["business_threshold"],
        guardrail_degraded=exp["guardrail_degraded"],
        guardrail_metric=exp["guardrail_metric"],
        campaign_owner=exp["campaign_owner"],
        control_owner=exp["control_owner"],
        alpha=req.alpha,
    )
    # 需求本体回写：实验结论成为需求证据（正向/负向），并重算需求状态
    demand_writeback = None
    hyp = next(
        (h for h in db.list_hypotheses() if h["id"] == exp["hypothesis_id"]),
        None,
    )
    if hyp and hyp.get("demand_id"):
        did = db.write_back_verdict(
            exp["hypothesis_id"], dec.verdict, st_dict["absolute_lift"],
        )
        demand_writeback = db.refresh_demand_status(did) if did else None

    ai = analyze({"statistics": st_dict, "decision": dec.to_dict(), "hypothesis": hyp})

    payload = {**st_dict, "decision": dec.to_dict(), "ai_interpretation": ai}
    db.save_result(experiment_id, payload, dec.verdict)
    if dec.verdict in ("STOP", "ITERATE"):
        db.update_experiment_status(experiment_id, "CLOSED")

    return {
        "statistics": st_dict,
        "decision": dec.to_dict(),
        "ai_interpretation": ai,
        "demand_writeback": (
            {k: demand_writeback[k] for k in ("demand", "credibility", "status",
                                              "completeness", "warnings")}
            if demand_writeback else None
        ),
    }


@app.get("/api/experiments/{experiment_id}/results")
def api_results(experiment_id: int):
    return db.list_results(experiment_id)


# ---------- 失败档案 ----------
@app.post("/api/archive", response_model=ArchiveCreate)
def api_create_archive(req: ArchiveCreate):
    exp = db.get_experiment(req.experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    results = db.list_results(req.experiment_id)
    if results:
        sample_size = results[0]["n_control"] + results[0]["n_treatment"]
    else:
        sample_size = exp["planned_n_control"] + exp["planned_n_treatment"]
    period = f"{exp['start_date'] or '未填'} / {exp['period_days']}天"
    aid = db.create_archive(req.model_dump(), exp["name"], sample_size, period)
    db.update_experiment_status(req.experiment_id, "ARCHIVED")
    return {**req.model_dump(), "id": aid, "title": exp["name"],
            "sample_size": sample_size, "period": period, "created_at": ""}


@app.get("/api/archive")
def api_list_archive(q: str = ""):
    return db.list_archive(q)


# ---------- 快思维：Laya 秒级判断与数据模拟 ----------
@app.get("/api/fast/status")
def api_fast_status():
    client = get_client()
    return {
        "available": client.health(force=True),
        "base_url": client.base_url,
        "endpoint": "/v1/systemone",
        "model": client.model or "auto-router",
        "lang": client.lang,
        "timeout_seconds": client.timeout,
    }


@app.post("/api/fast/judge")
def api_fast_judge(req: FastJudgeRequest):
    exp = db.get_experiment(req.experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="实验不存在")
    try:
        st = two_proportion_z_test(
            req.n_control, req.conv_control,
            req.n_treatment, req.conv_treatment,
            req.alpha,
        ).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    hard = decide(
        st,
        planned_n_control=exp["planned_n_control"],
        planned_n_treatment=exp["planned_n_treatment"],
        business_threshold=exp["business_threshold"],
        guardrail_degraded=exp["guardrail_degraded"],
        guardrail_metric=exp["guardrail_metric"],
        campaign_owner=exp["campaign_owner"],
        control_owner=exp["control_owner"],
        alpha=req.alpha,
    )
    return quick_decide(st, hard.to_dict(), exp)


@app.post("/api/fast/simulate")
def api_fast_simulate(req: SimulationRequest):
    try:
        return simulate(
            baseline_rate=req.baseline_rate,
            true_lift=req.true_lift,
            n_control=req.n_control,
            n_treatment=req.n_treatment,
            trials=req.trials,
            alpha=req.alpha,
            business_threshold=req.business_threshold,
            campaign_owner=req.campaign_owner,
            control_owner=req.control_owner,
            guardrail_degraded=req.guardrail_degraded,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


# ---------- 37% 最优停止决策：从候选里快速选一个，不必反复做测试 ----------
@app.get("/api/stopping/plan")
def api_stopping_plan(n: int):
    """给定候选总数 n，返回理论最优观察数 k、成功率与诚实边界。"""
    try:
        return stopping.plan(n)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/stopping/sessions")
def api_create_stopping_session(req: StoppingSessionCreate):
    p = stopping.plan(req.n)
    sid = db.create_stopping_session(req.model_dump(), p["k_observe"])
    return {
        "id": sid, **req.model_dump(), "k": p["k_observe"],
        "plan": p, "status": "RUNNING", "created_at": "",
    }


@app.get("/api/stopping/sessions")
def api_list_stopping_sessions():
    return db.list_stopping_sessions()


@app.get("/api/stopping/sessions/{session_id}")
def api_stopping_status(session_id: int):
    status = db.get_stopping_status(session_id)
    if not status:
        raise HTTPException(status_code=404, detail="会话不存在")
    return status


@app.post("/api/stopping/sessions/{session_id}/candidates")
def api_add_stopping_candidate(session_id: int, req: StoppingCandidateCreate):
    """录入候选并给出决策动作：OBSERVE_ONLY / SKIP / DECIDE_NOW / SKIP_AFTER_DECISION。"""
    try:
        return db.add_stopping_candidate(session_id, req.value, req.label)
    except ValueError as exc:
        code = 404 if "会话不存在" in str(exc) else 422
        raise HTTPException(status_code=code, detail=str(exc))


@app.post("/api/stopping/simulate")
def api_stopping_simulate(req: StoppingSimulateRequest):
    try:
        return stopping.simulate(req.n, req.trials, req.seed, req.k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/stopping/evaluate")
def api_stopping_evaluate(req: StoppingEvaluateRequest):
    try:
        result = stopping.select_by_rule(req.values, req.k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    result["caveat"] = "回测仅验证策略在此序列上的表现，不代表普适有效性"
    return result


# ---------- 示例数据 ----------
def _run_and_save(exp_id: int, n_c: int, c_c: int, n_t: int, c_t: int, threshold: float = 0.003):
    exp = db.get_experiment(exp_id)
    st = two_proportion_z_test(n_c, c_c, n_t, c_t).to_dict()
    dec = decide(
        st,
        planned_n_control=exp["planned_n_control"],
        planned_n_treatment=exp["planned_n_treatment"],
        business_threshold=threshold,
        guardrail_degraded=exp["guardrail_degraded"],
        guardrail_metric=exp["guardrail_metric"],
        campaign_owner=exp["campaign_owner"],
        control_owner=exp["control_owner"],
    )
    ai = analyze({"statistics": st, "decision": dec.to_dict(), "hypothesis": {}})
    db.save_result(exp_id, {**st, "decision": dec.to_dict(), "ai_interpretation": ai}, dec.verdict)
    if dec.verdict in ("STOP", "ITERATE"):
        db.update_experiment_status(exp_id, "CLOSED")


def seed_demo_data() -> None:
    """仅在空库时写入，重复调用不会产生重复数据。"""
    if db.count_hypotheses() > 0:
        return
    size = calculate_sample_size(0.008, 0.003, "absolute")

    h1 = db.create_hypothesis({
        "title": "价格敏感型用户更在意赠品而非直降",
        "audience": "近90天浏览未购、价格敏感型老客",
        "pain_point": "对单价敏感，加购后犹豫不下单",
        "selling_point": "加赠小样 + 限时券",
        "expected_result": "转化率由 0.8% 提升至 1.1%（+0.3pp）",
        "owner": "增长组",
        "tags": ["价格敏感", "赠品", "老客"],
    })
    h2 = db.create_hypothesis({
        "title": "新客首单免邮降低决策门槛",
        "audience": "首次访问的新客",
        "pain_point": "担心运费与售后成本",
        "selling_point": "首单包邮",
        "expected_result": "转化率提升 0.3pp",
        "owner": "增长组",
        "tags": ["新客", "免邮"],
    })
    h3 = db.create_hypothesis({
        "title": "短视频前3秒突出赠品提升点击",
        "audience": "短视频信息流泛人群",
        "pain_point": "前3秒信息密度低，划走率高",
        "selling_point": "开屏即展示赠品",
        "expected_result": "转化率提升 0.1pp",
        "owner": "内容组",
        "tags": ["短视频", "创意"],
    })

    common = {
        "planned_n_control": size.n_control,
        "planned_n_treatment": size.n_treatment,
        "primary_metric": "转化率",
        "guardrail_metric": "退款率",
        "guardrail_degraded": False,
        "campaign_owner": "投放组-张",
        "control_owner": "实验平台-李",
        "start_date": "2026-10-08",
        "period_days": 14,
    }
    e1 = db.create_experiment({**common, "hypothesis_id": h1, "name": "EXP-001 赠品 vs 直降",
                               "business_threshold": 0.003})
    e2 = db.create_experiment({**common, "hypothesis_id": h2, "name": "EXP-002 首单免邮文案",
                               "business_threshold": 0.003, "start_date": "2026-10-22"})
    e3 = db.create_experiment({**common, "hypothesis_id": h3, "name": "EXP-003 短视频前3秒",
                               "business_threshold": 0.001, "start_date": "2026-11-05",
                               "planned_n_control": 100000, "planned_n_treatment": 100000})

    _run_and_save(e1, 16500, 132, 16500, 182, 0.003)     # 0.8% vs 1.10% → SCALE
    _run_and_save(e2, 16000, 128, 16000, 136, 0.003)     # 0.8% vs 0.85% → STOP
    _run_and_save(e3, 100000, 800, 100000, 890, 0.001)   # 0.8% vs 0.89% → ITERATE

    db.create_archive(
        {
            "experiment_id": e2,
            "termination_reason": "达到计划样本量后 p>0.05，置信区间含 0，无新增销售证据",
            "result_summary": "对照组 0.80%，实验组 0.85%，增量 +0.05pp，不显著",
            "lessons": "免邮权益对新客决策影响弱于预期；下次只改权益表达方式，不同时改落地页",
            "reusable_tags": ["新客", "免邮", "不显著", "权益无效"],
        },
        "EXP-002 首单免邮文案", 32000, "2026-10-22 / 14天",
    )
    db.update_experiment_status(e2, "ARCHIVED")


@app.on_event("startup")
def on_startup():
    db.init_db()
    seed_demo_data()
    seed_demand_ontology()


def seed_demand_ontology() -> None:
    """需求本体示例：雨衣案例（需求本体论的经典开局）。

    问题不是"加长版电脑包雨衣有没有机会"，而是"下雨的工作日骑电瓶车
    准时到办公室，电脑不被淋坏、衣服不狼狈"。加长雨衣、防雨罩、防水
    电脑包、打车、办公室备用电脑都是这个问题的候选答案。
    仅在需求表为空时写入；若假设表已有数据，把现有假设挂到该需求下，
    让老库也能形成完整本体链。
    """
    if db.count_demands() > 0:
        return

    d1 = db.create_demand({
        "title": "雨天电瓶车通勤：准时到办公室且电脑不淋坏、衣服不狼狈",
        "crowd": "骑电瓶车通勤、随身携带电脑的上班族",
        "situation": "下雨的工作日早高峰，通勤距离 3-10 公里",
        "motivations": ["functional", "emotional"],
        "tradeoff": "愿意为防雨与体面支付溢价，但不愿接受携带不便",
    })
    for name, kind, note in [
        ("加长版电脑包雨衣", "product", "自家候选答案"),
        ("背包防雨罩", "product", "更轻的替代解法"),
        ("防水电脑包", "substitute", "一劳永逸但贵"),
        ("打车软件", "substitute", "绕开骑电瓶车场景"),
        ("办公室备用电脑", "substitute", "消灭'电脑不能淋湿'这个约束"),
    ]:
        db.add_demand_solution(d1, {"name": name, "kind": kind, "note": note})
    # 证据分级：同一需求，不同信号证明力完全不同
    for tier, desc, vol, src in [
        ("like", "雨天通勤短视频点赞", 10000, "algorithmic"),
        ("comment", "用户原声：普通雨衣罩不住电脑包", 2000, "organic"),
        ("search", "搜索'雨衣 电脑包'", 1000, "organic"),
        ("preorder", "预售页加购未支付", 100, "organic"),
    ]:
        db.add_demand_evidence(d1, {
            "tier": tier, "description": desc, "volume": vol, "source_type": src,
        })

    # 需求 → 假设：从本体草稿派生，而非硬挂无关假设
    graph = db.get_demand_graph(d1)
    draft = demand_ontology.draft_hypothesis(graph["demand"], graph["solutions"])
    draft.update({"owner": "需求本体", "demand_id": d1,
                  "tags": ["雨天通勤", "本体派生"]})
    db.create_hypothesis(draft)

    # 双端挖掘示例：需求端 = 客户调研批次；产品端 = 相关产品盘点
    db.save_survey_batch(d1, "雨天通勤调研-Q3", [
        {"crowd": "电瓶车上班族", "situation": "雨天早高峰", "pain_quote": "普通雨衣罩不住电脑包",
         "motivation": "functional", "wtp": 99},
        {"crowd": "电瓶车上班族", "situation": "雨天早高峰", "pain_quote": "到公司衣服湿透很狼狈",
         "motivation": "emotional", "wtp": 79},
        {"crowd": "电瓶车上班族", "situation": "小雨通勤", "pain_quote": "雨衣穿上像快递员，不想穿",
         "motivation": "identity", "wtp": 129},
        {"crowd": "电动车接送孩子的家长", "situation": "雨天放学", "pain_quote": "孩子淋湿会感冒",
         "motivation": "social", "wtp": 89},
        {"crowd": "电瓶车上班族", "situation": "暴雨天", "pain_quote": "雨裤没有，下半身全湿",
         "motivation": "functional", "wtp": 149},
        {"crowd": "电瓶车上班族", "situation": "雨天早高峰", "pain_quote": "",
         "motivation": None, "wtp": None},
    ])
    for prod in [
        {"demand_id": d1, "name": "某品牌加长雨衣", "relation": "direct",
         "target_crowd": "电瓶车通勤者", "scenario": "雨天通勤", "price": 89,
         "selling_point": "加长罩住电脑包", "weakness": "像快递制服，携带不便",
         "covered_motivations": ["functional"]},
        {"demand_id": d1, "name": "某品牌分体雨裤套装", "relation": "direct",
         "target_crowd": "摩托车/电瓶车骑手", "scenario": "暴雨通勤", "price": 159,
         "selling_point": "全身防雨", "weakness": "穿脱麻烦，通勤价值低",
         "covered_motivations": ["functional"]},
        {"demand_id": d1, "name": "某品牌防水电脑包", "relation": "substitute",
         "target_crowd": "通勤白领", "scenario": "全天候", "price": 299,
         "selling_point": "电脑安全", "weakness": "不解决衣服狼狈",
         "covered_motivations": ["functional", "emotional"]},
    ]:
        db.create_related_product(prod)
    db.refresh_demand_status(d1)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
