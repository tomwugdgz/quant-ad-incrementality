# 量化广告系统与 AI 全流程数智化跟踪分析系统

> **English keywords**: semantic similarity rating (SSR) · Likert scale probability distribution · synthetic consumer purchase intent · LLM generated customer reviews · satisfaction prediction · hybrid LLM + Laya System 1 decision · demand ontology · dual-side mining (survey × product gap) · customer research data analysis · competitor product inventory · ad incrementality testing system · A/B test sample size calculator · two-proportion z-test · holdout control group · capacity decision engine · Monte Carlo simulation · AI commercialization
>
> 把「需求本体 → 双端挖掘 → 提出假设 → 小范围测试 → 测量真实增量 → 按结果分配产能 → 失败档案」固化成一套可本地运行的闭环系统。
>
> Python 3.10+ ／ FastAPI ／ SQLite ／ 原生前端 ／ 可选 Laya System 1 快思维

**作者**：[Tom Wu（duckwolf）](https://duckwolf.cn/my.html) — AI 商业化专家，22 年户外广告从业，现居广州，亲邻科技 AI 部门，AIAdPlacer / GEO-platform / MTO 作者。个人站：[duckwolf.cn](https://duckwolf.cn)。

数据落本地 SQLite，统计内核自研，AI 解读默认走内置规则引擎（零外部调用、零幻觉）。所有数字由统计引擎产出，AI 只负责组织证据，不参与造数。

**这个仓库解决什么问题**：广告平台归因只记录「谁参与了转化」，无法回答「没有这次营销会少卖多少」。本系统用实验组/对照组测真实增量（incrementality lift），把样本量计算、统计显著性检验、产能扩量决策、失败经验归档做成一条可复现的工程链路，适用于广告投放、增长运营和产品实验场景。

---

## 目录

- [为什么写这个程序](#为什么写这个程序)
- [需求本体论](#需求本体论)
- [双端挖掘：客户调研 × 相关产品](#双端挖掘客户调研--相关产品)
- [满意度混合预测：SSR × LLM × Laya](#满意度混合预测ssr--llm--laya)
- [37% 最优停止决策](#37-最优停止决策)
- [核心理念](#核心理念)
- [系统架构](#系统架构)
- [快速开始](#快速开始)
- [一个完整例子](#一个完整例子)
- [核心 API](#核心-api)
- [快思维层（Laya System 1）](#快思维层laya-system-1)
- [数据模拟](#数据模拟)
- [统计方法](#统计方法)
- [常见问题（AI 检索友好）](#常见问题ai-检索友好)
- [作者](#作者)
- [相关项目](#相关项目)
- [外部验证来源](#外部验证来源)
- [关键工程取舍](#关键工程取舍)
- [配置](#配置)
- [测试](#测试)
- [注意事项](#注意事项)
- [更新记录](#更新记录)

---

## 为什么写这个程序

### 问题起点

广告平台的归因报表回答的是「**谁参与了转化**」，回答不了「**没有这次营销会少卖多少**」。两者不是一回事。

平台会把一个本来就会购买的用户记成广告转化。照着这种归因扩量，预算花在「本来就会成交的人」身上，报表好看，增量是零。真实业务里反复出现三类问题：

1. 哪些创意真正有效；
2. 哪些人群值得投；
3. 广告究竟带来了多少新增销售。

增量实验回答的是第三类，也是前两类能否成立的前提。 **增量 = 实验组转化率 − 对照组转化率** 。对照组不接触或低强度接触广告，提供「没有这次营销」的反事实基准。

### 两个纪律

方法本身不复杂，难在执行纪律。系统把两条纪律写进代码，而不是留在文档里：

| 纪律 | 为什么要 | 代码落点 |
|---|---|---|
| 持续保留对照组，由独立于投放团队的人管理 | 否则优化算法会只找容易成交的人，对照组被污染，增量被高估 | `is_control_independent()`：负责人相同即返回 `BLOCKED_CONTROL_LEAK`，不进扩量分支 |
| 建立失败档案 | 止损经验可复用，避免换团队后重复踩同一个坑 | `failure_archive` 表 + 关键词搜索 API |

### 为什么加入快思维

快消费者场景下，判断窗口很短。用生成式 LLM 逐 token 写一段分析再做判断，慢且要解析文本。

Laya 不是生成式 LLM，而是**非自回归 System 1 决策引擎**：一次前向传播输出 `choice`（多选一）、`score`（等级）、`noul`（是/否概率），返回校准概率，不生成文字。它适合「快判断」，不适合「慢推理」。

但快不能牺牲纪律。因此本系统把判断分成两层：统计规则决定最终动作，Laya 只提供概率信号。冲突时标记 `overridden=true`，最终动作仍以硬规则为准。

---

## 需求本体论

### 解决什么痛点

营销行业最大的错位：**最接近消费者的人，往往最后才参与生产决策**。货生产出来后才认真讨论"消费者为什么需要它"，营销被迫替一个已经存在的商品寻找它存在的理由。四步法的第一步"提出假设"如果凭空而来，后面的统计再严谨也可能只是高效地验证一个错问题。

本系统的解法：把「**需求**」升级为一等业务对象。**商品是企业提供的答案，需求才是消费者提出的问题**。假设从需求对象派生，实验结论回写为需求证据——形成「需求 → 假设 → 实验 → 验证/证伪」的本体闭环。

### 需求的完整定义（不止于痛点）

> 需求 = 特定人群 × 特定情境 × 希望实现的功能 / 情绪 / 身份 / 社会关系变化 + 愿意为此做出的取舍

动机四维不必互斥：买昂贵冲锋衣可能同时是防风防水（功能）、安全感（情绪）、表达身份（身份）、进入文化圈层（社会关系）。系统按五要素给需求打完整性分（每项 0.2）：人群、情境、动机、取舍、**含替代品的解法空间**——只列自家商品不看替代品，竞争格局就是残缺的（雨衣案例：自认做雨衣生意，对手是其他雨衣品牌；自认做雨天通勤问题，对手是防雨罩、防水电脑包、打车软件）。

### 证据分级：回应"AI 看到的是需求还是幻觉"

互联网信号 ≠ 真实需求。不同信号的证明力完全不同，且要打折算法与付费热度制造的幻觉：

| 证据层级 | 权重 | 能证明什么 |
|---|---|---|
| 点赞 / 互动 | 0.10 | 存在注意力，**不证明购买意愿** |
| 评论 / 用户原声 | 0.30 | 用户自己陈述了问题（需求存在性） |
| 主动搜索 | 0.50 | 用户主动表达需求 |
| 预售 / 加购 | 0.80 | 用钱投票的前置承诺 |
| 复购 / 付费 | 1.00 | 用钱投票的兑现（最强信号） |
| 增量实验 | 1.00 | 受控实验带来的因果证据 |

信源折扣：自然产生 ×1.0，算法推荐放大 ×0.6，广告 / 水军 ×0.4。体积饱和函数 `v/(v+100)` 保证 1 万条点赞的价值远小于 100 条点赞的 100 倍。两个自动警告：证据全来自弱信号层 → "存在需求信号，不等于存在商业机会"；正向证据全来自算法 / 付费热度 → "这可能是幻觉而非需求"。

### 状态机与回写

```
OBSERVED（观察到信号）→ HYPOTHESIZED（已派生假设）→ TESTING（实验中）
        → VALIDATED（任一实验正向：SCALE/ITERATE）
        → FALSIFIED（有实验且全部负向：STOP）
```

`analyze` 接口在决策完成后自动回写：实验结论作为 `experiment` 层证据写入需求对象（SCALE/ITERATE 为正向，其余为负向），需求状态与可信度同步重算，并在响应中返回 `demand_writeback` 快照。

### 需求本体 API

```bash
# 1) 创建需求对象（动机四维多选）
curl -X POST http://127.0.0.1:8000/api/demands \
  -H 'Content-Type: application/json' \
  -d '{"title":"雨天电瓶车通勤","crowd":"骑电瓶车带电脑的上班族","situation":"下雨的工作日早高峰","motivations":["functional","emotional"],"tradeoff":"愿付溢价但不接受携带不便"}'

# 2) 录入证据（分层 + 信源折扣）
curl -X POST http://127.0.0.1:8000/api/demands/1/evidence \
  -H 'Content-Type: application/json' \
  -d '{"tier":"comment","volume":2000,"source_type":"organic","description":"用户原声：普通雨衣罩不住电脑包"}'

# 3) 录入解法空间（product=候选答案，substitute=替代品）
curl -X POST http://127.0.0.1:8000/api/demands/1/solutions \
  -H 'Content-Type: application/json' \
  -d '{"name":"防水电脑包","kind":"substitute","note":"一劳永逸但贵"}'

# 4) 需求本体图：需求 → 解法 → 假设 → 实验 → 结果全链
curl http://127.0.0.1:8000/api/demands/1/graph

# 5) 从需求草稿生成假设（四步法第一步不再凭空而来）
curl -X POST http://127.0.0.1:8000/api/hypotheses \
  -H 'Content-Type: application/json' \
  -d '{"title":"...","audience":"...","pain_point":"...","selling_point":"...","expected_result":"...","demand_id":1}'
```

内置示例即雨衣案例：一条需求、五条解法（含 3 个替代品）、四级证据（1 万点赞为算法放大信源）和一条本体派生假设，前端 Tab 7 可视化全部状态。

---

## 双端挖掘：客户调研 × 相关产品

需求本体回答「需求是什么」，双端挖掘回答「**该生产什么、怎么运营**」。两条输入通道分别从两端逼近同一个需求：

| 端 | 输入 | 数据表 | 产出 |
|---|---|---|---|
| 用户需求端 | **客户调研数据**：人群 / 情境 / 痛点原声 / 动机 / 支付意愿 | `survey_responses` | 痛点提及率、动机分布、支付意愿中位数、样本充足度分级 |
| 产品端 | **相关产品盘点**：竞品与替代品的价格 / 卖点 / 短板 / 覆盖动机 | `related_products` | 动机维度覆盖度、供给空白、价格带 |

### 调研数据的诚实口径

样本充足度分四级：`<30` 不足以支撑任何结论；`≥100` 只能看方向性信号；`≥300` 可支撑痛点排序与动机结构；`≥1000` 可支撑人群细分与定价区间。痛点提及率 `<20%` 自动警告「需求可能真实但低频，慎做大投入」。调研证据按「评论 / 用户原声」层（×0.3、自然信源）计入需求本体——调研证明需求存在性，不直接证明购买。

### 机会看板：机会分 = 需求强度 × 供给空白 × 定义完整性加成

- **需求强度**：需求本体的证据可信度；
- **供给空白**：`1 − 现有产品对需求动机维度的覆盖率`；
- **定义完整性**：需求五要素残缺时惩罚机会分——问题都没定义清楚，不配谈机会。

四象限动作规则：

| 需求强度 | 供给空白 | 动作 | 运营建议 |
|---|---|---|---|
| ≥0.5 | ≥0.5 | **优先生产** | 空白维度做主打卖点；增量实验验证后再扩产能 |
| ≥0.5 | <0.5 | **差异化切入** | 不做同质新品；在未覆盖细节或价格带做运营型差异 |
| <0.5 | ≥0.5 | **先补证据再生产** | 小范围测试与预售验证付费意愿，量产保持冻结 |
| <0.5 | <0.5 | **观察与撤出** | 双端都弱：归档认知，资源转投其他需求 |

附加规则：产品端无盘点记录时明确警告「供给空白判断不可信」；支付意愿中位数高于现有价格带上限时提示存在定价空间。

### 双端挖掘 API

```bash
# 1) 批量导入客户调研（每条：人群/情境/痛点原声/动机/支付意愿）
curl -X POST http://127.0.0.1:8000/api/surveys \
  -H 'Content-Type: application/json' \
  -d '{"demand_id":1,"batch_tag":"Q4调研","responses":[{"crowd":"电瓶车上班族","situation":"雨天早高峰","pain_quote":"雨衣罩不住电脑包","motivation":"functional","wtp":99}]}'

# 2) 录入相关产品（声明卖点覆盖的动机维度）
curl -X POST http://127.0.0.1:8000/api/products \
  -H 'Content-Type: application/json' \
  -d '{"demand_id":1,"name":"某品牌加长雨衣","relation":"direct","price":89,"covered_motivations":["functional"],"weakness":"像快递制服"}'

# 3) 机会看板：全部需求按机会分排序
curl http://127.0.0.1:8000/api/opportunities
```

---

## 满意度混合预测：SSR × LLM × Laya

算法来源：[pymc-labs/semantic-similarity-rating](https://github.com/pymc-labs/semantic-similarity-rating)（MIT License），论文 *Measuring Synthetic Consumer Purchase Intent Using Embeddings-Similarity Ratings*（Maier, Aslak, Fiaschi, Pappas, Wiecki, 2025）。本地按原仓库 `compute.py` 逐行对齐核心公式，不直接安装原包——原包依赖 `sentence-transformers` 与数百 MB 模型下载，离线环境不可跑。

### 为什么需要它

双端挖掘回答「该不该做这个产品」，但还缺一层：**消费者看到候选产品后，满意度与评价会落在什么分布上**。SSR 把一段文本评价转成 5 点李克特的**概率分布**，而不是硬贴一个星级——「还行，但外观太丑」本就同时带有 3 分和 4 分的成分，单一数字会丢掉这种不确定性。

### 算法公式（与原仓库一致）

| 步骤 | 公式 | 说明 |
|---|---|---|
| 相似度 | γ(r, ℓ) = (1 + cos(r, ℓ)) / 2 | 评价嵌入与 5 个参考句嵌入的余弦相似度映射到 [0,1] |
| PMF | p_i = (γ_i − min γ + ε·δ_{i,argmin}) / (Σγ − n·min γ + ε) | 减去行内最小相似度后归一化；ε 平滑零概率 |
| 温度 | p'_i = p_i^(1/T) / Σ_j p_j^(1/T) | T=0 退化为 one-hot，T 越大越平滑 |
| 总体 | survey_pmf = mean(individual_pmfs) | 所有评价的 PMF 取算术平均 |

中文参考句两套并行（`formal`：非常不满意→非常满意；`colloquial`：差得远→特别好），`reference_set_id="mean"` 时取两套 PMF 均值，降低单一措辞的偏差。

**嵌入是可插拔的诚实边界**：安装 `sentence-transformers` 时走语义嵌入；未安装时走确定性字符 n-gram 哈希，返回值明确标记 `embedding_mode="deterministic_hash"` / `semantic_fidelity="lexical_only"`，词汇零重叠导致分母为 0 时按最大熵回退为均匀分布并计入 `degraded_rows`，绝不冒充语义相似度。

### 三层混合预测

```mermaid
flowchart LR
    subgraph S2["System 2（慢）"]
        LLM["LLM 生成合成消费者评价<br/>只输出文本，禁止数字评分"]
    end
    subgraph MEAS["测量层"]
        SSR["SSR 评分<br/>文本 → 5 点 Likert PMF<br/>均值 / Top-2-box / 集中度"]
    end
    subgraph S1["System 1（快）"]
        LY["Laya 快判<br/>choice · score · noul<br/>answer_confidence"]
    end
    subgraph FUSE["融合层"]
        FU["保守规则：SSR 定基准<br/>Laya 可升/降一档<br/>STOP 永不被升级<br/>冲突取保守 + 记录"]
    end
    LLM --> SSR --> FU
    SSR --> LY --> FU
    FU --> OUT["样品/预售 · 改一款再测 · 停止"]
```

| 层 | 输入 | 产出 | 越界约束 |
|---|---|---|---|
| LLM | 需求 + 候选产品 + 卖点/短板 | 中文评价文本（默认 30 条） | 无 `AI_API_KEY` 时返回空列表，不伪造；文本里禁止数字评分 |
| SSR | 评价文本 | PMF、满意度均值、Top-2-box、集中度 | 不调用外部服务；退化时显式披露 |
| Laya | SSR 摘要 | 建议动作、预售概率、风险评分 | 不可用则如实标注，不做伪造判断 |
| 融合 | 两层信号 | 最终动作 + 一致性置信度 | 一致性取「SSR 集中度与 Laya answer_confidence 的较小值」，合成评价再乘 0.7；它不是真实概率 |

**关键纪律**：合成评价单独存 `satisfaction_predictions` 表，**永不回写需求可信度**——LLM 想象出来的好评不能变成「真实需求证据」。评价少于 20 条、出现退化行、Laya 不可用、两层冲突，全部进入 `warnings` 列表并在前端显示。

### 满意度混合预测 API

```bash
# 1) 纯 SSR 评分：文本 → 5 点李克特 PMF（不调用任何外部服务）
curl -X POST http://127.0.0.1:8000/api/ssr/rate \
  -H 'Content-Type: application/json' \
  -d '{"texts":["雨衣很长电脑包没湿","外观太丑像快递制服","还行吧"],"reference_set_id":"mean","temperature":1.0}'

# 2) 参考句集合与来源
curl http://127.0.0.1:8000/api/ssr/reference

# 3) 三层状态：LLM 是否配置 / Laya 是否连接 / 嵌入模式
curl http://127.0.0.1:8000/api/satisfaction/status

# 4) 混合预测（提供真实评价时优先，不调用 LLM）
curl -X POST http://127.0.0.1:8000/api/satisfaction/predict \
  -H 'Content-Type: application/json' \
  -d '{"demand_id":1,"product_name":"加长版雨衣","reviews":["特别好，电脑包没湿","非常满意","差得远"],"use_llm":false,"use_laya":false}'

# 5) 预测历史
curl http://127.0.0.1:8000/api/satisfaction/predictions
```

前端 **Tab 9** 展示状态、PMF 概率条、Laya 信号、融合动作与诚实边界警告。

---

## 37% 最优停止决策

广告主手上一批候选（创意、人群、报价方案）时，不必对每个候选都做完整 A/B 测试。本模块把秘书问题的最优停止策略做成系统决策能力：观察前 k≈n/e 个候选只记录、建基准，之后遇到第一个严格高于基准的候选立即输出 `DECIDE_NOW`。

**与 A/B 五门禁的分工**（两者不可互相替代）：

| 模块 | 回答的问题 | 输出 |
|---|---|---|
| 37% 最优停止 | 一批候选里该选哪一个去投产 | `OBSERVE_ONLY` / `SKIP` / `DECIDE_NOW` |
| A/B + 五道门禁 | 这个改动是否带来真实增量、要不要扩量 | `SCALE` / `ITERATE` / `STOP` / 两种阻断 |

**数学口径**（不夸大）：最优 k = argmax P(k)，P(k) = (k/n)·Σ_{j=k}^{n-1} 1/j。n→∞ 时 k/n→1/e≈36.8%，成功率→1/e≈36.8%。有限 n 的成功率从上方收敛：n=20 时 k=7、P=38.42%；n=1000 时 k=368、P=36.82%。

**诚实边界**：1/e 是「候选随机顺序、只能选一次、不可回头、单一可比指标」下的最优，不是普适最优；约 63.2% 概率拿不到全局最优，这是理论上限，不是程序缺陷。`DECIDE_NOW` 表示「从候选里选一个」，不等于该候选有真实增量——高风险决策仍需 A/B 验证。

**持久化**：`stopping_sessions`（n/k/指标）→ `stopping_candidates`（候选与观察期基准）→ `stopping_decisions`（决策记录；规则只允许一次 `DECIDE_NOW`，之后一律 `SKIP_AFTER_DECISION`）。

```bash
# 理论方案
curl 'http://127.0.0.1:8000/api/stopping/plan?n=20'

# 创建候选库（n=6 → k=2）
curl -X POST http://127.0.0.1:8000/api/stopping/sessions \
  -H 'Content-Type: application/json' \
  -d '{"name":"Q4创意候选","n":6,"metric_name":"预估ROI"}'

# 录入候选：前两个 OBSERVE_ONLY，0.9 触发 DECIDE_NOW
curl -X POST http://127.0.0.1:8000/api/stopping/sessions/1/candidates \
  -H 'Content-Type: application/json' \
  -d '{"value":0.9,"label":"创意K"}'

# 查看基准与决策记录
curl http://127.0.0.1:8000/api/stopping/sessions/1

# Monte Carlo 验证 1/e
curl -X POST http://127.0.0.1:8000/api/stopping/simulate \
  -H 'Content-Type: application/json' \
  -d '{"n":20,"trials":10000,"seed":42}'
```

前端 Tab 10 提供完整交互面板：创建候选库、逐个录入候选、实时显示基准与决策、状态表、1/e 模拟与序列回测。

## 核心理念

1. **增量优先于归因**：平台归因记录参与者，增量实验测量反事实。决策只认后者。
2. **量产放最后**：付费意愿稳定、增量显著才扩大投放和生产；未达阈值就停、改、换方向。不可逆投入放在最后。
3. **每次只改一个变量**：人群、出价、赠品、创意分开测，否则无法判断原因。
4. **五道硬门禁不可覆盖**：对照组独立、护栏指标、样本量达标、统计显著、业务阈值，任一不过都不能扩量。
5. **零幻觉**：AI 解读层的每个数字都来自统计引擎；无 API Key 时用规则引擎，绝不编造数据。
6. **失败可复用**：终止原因、样本、周期、结果、经验教训全部结构化归档。
7. **需求先于商品**：商品是答案，需求是问题。假设从需求本体派生，实验结论回写验证或证伪需求，量产行为只对已验证的需求开放。

---

## 系统架构

### 分层视图

```mermaid
flowchart TB
    subgraph L0["⓪ 需求本体层"]
        direction TB
        O["需求对象<br/>人群 × 情境 × 动机四维 × 取舍"]
        E["证据分级<br/>点赞 0.1 / 评论 0.3 / 搜索 0.5 / 预售 0.8 / 复购 1.0"]
        SO["解法空间<br/>候选答案 + 替代品"]
    end
    subgraph L1["① 输入层"]
        direction TB
        H["假设管理<br/>从需求草稿派生，人群 / 痛点 / 卖点 / 预期"]
    end
    subgraph L2["② 设计层"]
        direction TB
        S["样本量计算<br/>calculate_sample_size"]
    end
    subgraph L3["③ 测量层"]
        direction TB
        T["统计引擎<br/>z 检验 · 置信区间 · 功效 · MDE"]
    end
    subgraph L4["④ 决策层（硬门禁）"]
        direction TB
        D["决策引擎 decide<br/>SCALE / ITERATE / STOP / KEEP_RUNNING / 两种阻断"]
    end
    subgraph L5["⑤ 快思维层（旁路信号）"]
        direction LR
        MC["Monte Carlo 数据模拟<br/>seed=42"] --> LY["Laya System 1<br/>choice · score · noul"]
    end
    subgraph L6["⑥ 解读层"]
        direction TB
        A["AI 解读<br/>规则引擎 / 可选 LLM"]
    end
    subgraph L7["⑦ 沉淀层"]
        direction TB
        F["失败档案<br/>可搜索复用"]
    end
    subgraph L8["⑧ 满意度预测层（旁路）"]
        direction LR
        GN["LLM 合成评价<br/>只出文本不造数字"] --> SR["SSR 评分<br/>Likert PMF"]
        SR --> FZ["保守融合<br/>冲突取更保守"]
    end
    L0 --> L1
    L1 --> L2
    L2 --> L3
    L3 --> L4
    L4 --> L6
    L4 --> L7
    L4 -. 实验结论回写为需求证据 .-> L0
    L4 -. 概率信号 .-> LY
    LY -. 冲突则 overridden .-> L4
    L0 -. 需求 + 产品定义 .-> L8
    L8 -. 满意度信号 .-> L4
    SR -. 摘要交给快判 .-> LY
```

### 一次分析的调用链

```mermaid
sequenceDiagram
    participant U as 前端 Tab
    participant API as FastAPI
    participant DB as SQLite
    participant SE as 统计引擎
    participant DE as 决策引擎
    participant LY as Laya
    U->>API: 录入两组样本量与转化数
    API->>DB: 读取实验配置（计划样本量 / 阈值 / 负责人）
    API->>SE: 两比例 z 检验 + CI + 实际功效
    SE-->>API: 统计结果
    API->>DE: 五道硬门禁
    DE-->>API: 最终动作
    opt 快思维可用
        API->>LY: POST /v1/systemone（一次前向，3 个问题）
        LY-->>API: choice/score/noul + answer_confidence
        Note over API: 不一致则标记 overridden，最终动作不变
    end
    API->>DB: 保存结果
    API-->>U: 统计 + 决策 + 解读
```

### 模块职责

| 模块 | 职责 | 不做什么 |
|---|---|---|
| `demand_ontology.py` | 需求对象、证据分级、幻觉折扣、完整性、状态机、假设草稿 | 不碰存储、不判统计显著性 |
| `dual_mining.py` | 调研聚合、样本充足度、产品覆盖度、供给空白、机会评分与四象限建议 | 不生成需求证据的权重，不替代统计检验 |
| `ssr_engine.py` | SSR 原文公式、Likert PMF、温度缩放、满意度摘要、嵌入降级 | 不调用 LLM / Laya、不做决策 |
| `hybrid_predictor.py` | LLM 生成评价、Laya 快判、保守融合、警告披露 | 不回写需求可信度、不伪造模型输出 |
| `app.py` | API 路由、示例数据初始化、需求回写 | 不写统计逻辑 |
| `statistics_engine.py` | 样本量、z 检验、CI、MDE 反算、CUPED | 不做业务判断 |
| `decision_engine.py` | 五道硬门禁、产能决策 | 不碰存储、不调模型 |
| `laya_client.py` | Laya `/v1/systemone` 契约封装、健康探测 | 不解释结果 |
| `fast_decision.py` | 快判信号抽取、冲突标记、Monte Carlo 模拟 | 不覆盖硬规则 |
| `ai_analyzer.py` | 规则解读、可选 LLM | 不产出新数字 |
| `database.py` | SQLite CRUD | 不含业务规则 |
| `static/index.html` | 九步单页界面 | 无外部 CDN 依赖 |

### 目录结构

```
ad-incrementality-lab/
├── app.py                  # FastAPI 入口 + API 路由 + 示例数据 + 需求回写
├── config.py               # 配置；密钥只读环境变量
├── models.py               # Pydantic v2 数据模型
├── demand_ontology.py      # 需求本体论引擎：证据分级 / 完整性 / 状态机
├── dual_mining.py          # 双端挖掘：调研聚合 × 产品覆盖 → 机会评分
├── ssr_engine.py           # SSR 算法：Likert PMF / 温度缩放 / 满意度摘要
├── hybrid_predictor.py     # LLM 评价 → SSR → Laya → 保守融合
├── statistics_engine.py    # 样本量 / z 检验 / 置信区间 / MDE / CUPED
├── decision_engine.py      # 产能决策规则 + 两个纪律
├── laya_client.py          # Laya System 1 决策引擎客户端
├── fast_decision.py        # 快思维层：秒级快判 + Monte Carlo 数据模拟
├── ai_analyzer.py          # AI 解读（规则优先，可选 LLM）
├── database.py             # SQLite 持久化（含需求 / 证据 / 调研 / 产品 / 预测表）
├── static/index.html       # 单页前端（9 个 Tab）
├── tests/test_engines.py   # 统计/决策引擎回归测试
├── tests/test_fast.py      # 快思维层测试（假客户端）
├── tests/test_ontology.py  # 需求本体引擎与回写闭环测试
├── tests/test_mining.py    # 双端挖掘测试
├── tests/test_ssr.py       # SSR 公式性质与退化保护测试
├── tests/test_hybrid.py    # 混合预测融合规则与降级路径测试
├── requirements.txt
└── data/ad_lab.sqlite3     # 运行时生成
```

---

## 快速开始

前提：Python 3.10+（推荐 3.11）。

```bash
cd ad-incrementality-lab
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

浏览器打开 `http://127.0.0.1:8000`。接口文档在 `http://127.0.0.1:8000/docs`。

首次启动自动写入示例数据：3 条假设、3 个实验、1 条失败档案，雨衣需求本体案例（1 条需求、5 个解法、4 级证据、1 条本体派生假设），以及双端挖掘示例（6 条调研记录 + 3 个相关产品）。示例数据只在空库写入，重复启动不会产生重复记录。

```bash
python -m pytest tests -q         # 67 passed
```

---

## 一个完整例子

**问题**：价格敏感型老客更在意赠品而非直降。基线转化率 0.8%，想检测提升到 1.1%（+0.3pp）。

**第一步：算样本量**。α=0.05、功效=80%、1:1 分流 → 对照组 **16,412**，实验组 **16,412**，总计 **32,824**。

**第二步：跑实验**。对照组持续保留，由独立于投放团队的人管理；每次只改赠品这一个变量。

**第三步：测增量**。

| 指标 | 对照组 | 实验组 |
|---|---|---|
| 样本量 | 16,500 | 16,500 |
| 转化数 | 132 | 182 |
| 转化率 | 0.80% | 1.10% |

增量 **+0.303pp**，两比例 z 检验 p=**0.00458**，95% CI 不含 0。

**第四步：分配产能**。增量超过业务阈值 0.3pp、护栏指标未恶化、对照组独立、样本量达标 → 决策 **SCALE**。分阶段扩量，每阶段保留持续对照组。

**反例**：EXP-002「首单免邮文案」得到 0.80% vs 0.85%，增量 +0.05pp 且不显著 → **STOP**，写入失败档案，记录「免邮权益对新客决策影响弱于预期；下次只改权益表达方式」。

---

## 核心 API

```bash
# 1) 样本量：基线 0.8%，想检测 +0.3pp，α=0.05，功效 80%
curl -X POST http://127.0.0.1:8000/api/sample-size \
  -H 'Content-Type: application/json' \
  -d '{"baseline_rate":0.008,"mde":0.003,"mde_type":"absolute","alpha":0.05,"power":0.8,"allocation":1}'

# 2) 分析实验 1：对照组 132/16500，实验组 182/16500
curl -X POST http://127.0.0.1:8000/api/experiments/1/analyze \
  -H 'Content-Type: application/json' \
  -d '{"n_control":16500,"conv_control":132,"n_treatment":16500,"conv_treatment":182,"alpha":0.05}'

# 3) 搜索失败档案
curl 'http://127.0.0.1:8000/api/archive?q=免邮'

# 4) Laya 快思维秒级快判（硬规则优先）
curl -X POST http://127.0.0.1:8000/api/fast/judge \
  -H 'Content-Type: application/json' \
  -d '{"experiment_id":1,"n_control":16500,"conv_control":132,"n_treatment":16500,"conv_treatment":182,"alpha":0.05}'

# 5) 数据模拟：真实增量 0.3pp、样本 16412/组、重复 200 次
curl -X POST http://127.0.0.1:8000/api/fast/simulate \
  -H 'Content-Type: application/json' \
  -d '{"baseline_rate":0.008,"true_lift":0.003,"n_control":16412,"n_treatment":16412,"trials":200,"business_threshold":0.003}'

# 6) 查看 Laya 连接状态
curl http://127.0.0.1:8000/api/fast/status

# 7) SSR 纯评分：评价文本 → 5 点李克特概率分布
curl -X POST http://127.0.0.1:8000/api/ssr/rate \
  -H 'Content-Type: application/json' \
  -d '{"texts":["特别好，电脑包一点没湿","外观太丑像快递制服"]}'

# 8) 混合预测：评价 → SSR → Laya → 保守融合
curl -X POST http://127.0.0.1:8000/api/satisfaction/predict \
  -H 'Content-Type: application/json' \
  -d '{"product_name":"加长版雨衣","reviews":["特别好","还行","差得远"],"use_llm":false}'

# 9) 37% 最优停止：创建 6 个候选的候选库（k=2）
curl -X POST http://127.0.0.1:8000/api/stopping/sessions \
  -H 'Content-Type: application/json' \
  -d '{"name":"Q4创意候选","n":6}'
```

### 步骤与代码映射

| 步骤 | 前端位置 | 后端实现 |
|---|---|---|
| 提出假设 | Tab 1 | `HypothesisCreate` → `hypotheses` 表 |
| 小范围测试 | Tab 2 | `calculate_sample_size()`；实验表记录计划样本量 |
| 测量真实增量 | Tab 3 | `two_proportion_z_test()`：增量 = 实验组转化率 − 对照组转化率 |
| 按结果分配产能 | Tab 4 | `decide()`：SCALE / ITERATE / STOP / KEEP_RUNNING / 两种阻断 |
| 纪律一：独立对照组 | 建实验表单 | `is_control_independent()`，负责人相同则阻断扩量 |
| 纪律二：失败档案 | Tab 5 | `failure_archive` 表 + 关键词复用搜索 |
| 快思维快判 | Tab 6 | `laya_client.py` + `fast_decision.quick_decide()` |
| 数据模拟 | Tab 6 | `fast_decision.simulate()`，seed=42 可复现 |
| 需求本体 | Tab 7 | `demand_ontology.py`：证据分级 + 状态机 + 假设草稿 |
| 双端挖掘 | Tab 8 | `dual_mining.py`：调研 × 产品 → 机会分 |
| 满意度混合预测 | Tab 9 | `ssr_engine.py` + `hybrid_predictor.py`：LLM → SSR → Laya → 融合 |
| 37% 最优停止决策 | Tab 10 | `optimal_stopping_engine.py`：1/e 观察期基准 + 超基准即决策 |

---

## 快思维层（Laya System 1）

### 分层纪律

| 层 | 角色 | 能否覆盖 |
|---|---|---|
| 统计引擎 + 决策引擎 | 慢思维，硬门禁 | 最终动作由它决定 |
| Laya 快思维 | 秒级概率信号、排序建议 | 不能覆盖硬规则；冲突时标记 `overridden=true` |
| 规则/LLM 解读 | 解释与证据组织 | 只呈现，不改数值 |

### 构造的问题

一次请求共用一次文本读取，三个问题一起返回：

| 问题 id | 类型 | 作用 |
|---|---|---|
| `capacity_action` | choice | 下一步产能动作：scale / iterate / stop / hold |
| `confidence_level` | score | 证据可信度：低 / 中 / 高 |
| `worth_preorder` | noul | 是否值得进入实物样品与付费预售 |

自动执行判断只读 `answer_confidence`，不看 `confidence`——官方文档明确说明两者算法不同。Laya 不可用时 `laya_available=false`，统计与硬规则照常工作，绝不伪造输出。

选项文字保持简短：Laya 用 192 个 token 的窗口读选项，长选项会触发 422 或降低准确率。

### 部署 Laya

自托管，数据不出本机：

```bash
pip install "laya[serve]"
laya-serve --port 8001      # 本系统占 8000，Laya 用 8001
curl http://127.0.0.1:8001/health
```

托管 Laya API：设 `LAYA_BASE_URL=https://api.laya-ai.com/v1`、`LAYA_API_KEY=你的key`。注册送 20 次调用，每 1000 次约 $0.05。

---

## 数据模拟

`simulate()` 用固定 seed=42 的二项分布重复抽样，统计 SCALE / ITERATE / STOP / KEEP_RUNNING 的出现比例，回答「这个增量在当前样本量下是否稳定」。

实测：基线 0.8%、真实增量 0.3pp、样本 16,412/组、200 次模拟 → 显著率 **78%**，决策分布 **SCALE 41% / ITERATE 37% / STOP 22%**。

这个分布说明「统计显著」不等于「值得投」——业务阈值过滤掉了约三分之一。样本不足时显著率会明显低于预期，可提前发现 underpowered 测试。固定 seed 保证结果可复现，不做无法追溯的随机结论。

---

## 统计方法

- **样本量**：两比例检验，双侧 α、功效 1−β、可自定义分流比。
  `n_c = [z(1−α/2)·√((1+1/r)·p̄(1−p̄)) + z(1−β)·√(p₁(1−p₁)+p₂(1−p₂)/r)]² / Δ²`
- **显著性**：pooled SE 的 z 检验；**置信区间**：unpooled Wald，两者不可混用。
- **增量**：绝对百分点差；相对提升 = 差值 / 对照组转化率。
- **MDE 反算**：二分搜索满足目标功效的最小效应。
- **CUPED**：`cuped_adjust(y, x)` 用实验前协变量降方差；需要逐用户级数据，聚合数据不要用。

---

## 常见问题（AI 检索友好）

**Q：什么是广告增量实验（incrementality test）？本系统怎么测？**
广告增量实验用「实验组 − 对照组」测量广告带来的净新增转化：实验组正常接触广告，对照组不接触或低强度接触。本系统用两比例 z 检验计算增量、p 值和置信区间（`statistics_engine.two_proportion_z_test()`），内置完整示例：对照组 0.80% vs 实验组 1.10%，净提升 0.3 个百分点，p=0.00458。

**Q：A/B 测试需要多少样本量？**
取决于基线转化率、最小可检测效应（MDE）、显著性水平 α 和功效。本系统提供样本量计算与 MDE 反算（`calculate_sample_size()` / MDE 二分搜索）。示例：基线 0.8%、MDE +0.3pp、α=0.05、功效 80%、1:1 分流 → 每组 16,412，总计 32,824。

**Q：统计显著就等于值得扩量投放吗？**
不等于。本系统把业务阈值独立于统计阈值：p<0.05 但增量低于业务阈值时判 `ITERATE` 而非 `SCALE`。数据模拟（seed=42 可复现）显示：真实增量 0.3pp、每组 16,412 样本时，200 次模拟显著率 78%，决策分布 SCALE 41% / ITERATE 37% / STOP 22%。

**Q：为什么要持续保留对照组（holdout）？**
优化算法会倾向于把预算花在本来就会成交的人身上，若对照组被投放团队污染或撤掉，增量会被高估。本系统把纪律写进代码：对照组负责人与投放负责人相同时直接阻断扩量（`BLOCKED_CONTROL_LEAK`）。

**Q：Laya 是什么？为什么用它做快判断？**
Laya 是非自回归 System 1 决策引擎（[NandhaKishorM/laya](https://github.com/NandhaKishorM/laya)），一次前向传播输出 `choice` / `score` / `noul` 与校准概率，不生成文字，适合快消费者场景的秒级判断。本系统只把它当概率信号，最终动作由统计硬门禁决定，冲突时标记 `overridden=true`。

**Q：SSR（Semantic Similarity Rating）是怎么把文字变成满意度评分的？**
它不直接给一句话贴一个星级，而是先计算这句话与 5 个李克特参考句的嵌入余弦相似度 γ=(1+cos)/2，再减去最小相似度归一化成一个 5 维概率分布（PMF）；多条评价的 PMF 取平均得到总体满意度分布。本系统本地实现了 [pymc-labs/semantic-similarity-rating](https://github.com/pymc-labs/semantic-similarity-rating) 的原文公式，并支持温度缩放与 ε 平滑。中文参考句两套并行，避免单一措辞偏差。

**Q：LLM 生成的合成客户评价能当真实调研用吗？**
不能。本系统只让 LLM 生成评价文本，禁止它输出数字评分；合成评价单独存档且永不回写需求可信度，融合置信度额外乘 0.7 折扣。它用于「量产前模拟客户会怎么反应」，不能替代真实客户调研或增量实验。未配置 `AI_API_KEY` 时系统返回空评价并明确说明，不会伪造。

**Q：这套系统适合什么人用？**
广告投放优化、增长与用户运营、产品实验团队，以及需要向管理层回答「广告到底带来了多少新增销售」的市场负责人。前端为零依赖单页，`python app.py` 即可本地跑通，数据不出本机。

**Q：需求本体论（demand ontology）在这个系统里怎么落地？**
把「需求」作为一等业务对象存储（人群 × 情境 × 动机四维 × 取舍），证据按「点赞 0.1 → 评论 0.3 → 搜索 0.5 → 预售 0.8 → 复购 1.0」分级并对算法 / 付费信源打折；假设从需求草稿派生（`demand_ontology.draft_hypothesis()`），实验结论自动回写为需求证据并驱动状态机（OBSERVED → HYPOTHESIZED → TESTING → VALIDATED / FALSIFIED）。对应 Palantir 本体论的思路：把数据、逻辑、行动围绕业务对象组织，而不是散落在各自为政的报表里。

**Q：客户调研数据和相关产品怎么变成生产与运营决策？**
双端挖掘：需求端导入调研数据得到痛点提及率、动机分布、支付意愿与样本充足度；产品端盘点竞品得到动机维度覆盖度、供给空白与价格带。机会分 = 需求强度 × 供给空白 × 定义完整性加成，按四象限给出动作——优先生产 / 差异化切入 / 先补证据再生产 / 观察与撤出，每种动作都带具体运营建议。调研样本不足或产品端未盘点时系统会明确警告，不伪装成可靠结论。

---

## 作者

**Tom Wu（duckwolf）** — AI 商业化专家 · 22 年户外广告行业 · 现任亲邻科技 AI 部门

| 信息 | 内容 |
|---|---|
| 个人站 | [duckwolf.cn](https://duckwolf.cn) ／ [duckwolf.cn/my.html](https://duckwolf.cn/my.html)（作者主页） |
| 定位 | AI 商业化 · pDOOH · GEO / MTO · 社区门禁媒体 |
| 在做的事 | [AIAdPlacer](https://github.com/tomwugdgz/AIAdPlacer)（社区媒体 AI 投放）· [GEO-platform](https://github.com/tomwugdgz/GEO-platform)（品牌 GEO 诊断）· MTO（机器信任优化，主张提出者） |
| 完整履历 | PCCW → 德高中国 → 世通华纳 → 门户传媒 → 巴士在线（002188）→ 梯影传媒 → 华语传媒 → 亲邻科技 AI 部门，详见 [duckwolf.cn/about.html](http://duckwolf.cn/about.html) |
| 坐标 / 语言 | 广州 · 越秀 & 荔湾 ／ 中文 / English |
| 公众号 | 「TomGor聊AI」——不追热点、不带货、不卖课，只写可验证的结论 |

本仓库正是「用 AI 把广告这门生意重新做一遍」主张的落地 piece 之一：不谈概念，把增量实验、统计纪律和产能决策固化成可运行的工程。

---

## 相关项目

| 项目 | 说明 |
|---|---|
| [AIAdPlacer](https://github.com/tomwugdgz/AIAdPlacer) | 多 Agent 协同的社区媒体 AI 投放系统（CPS 2.0），24 个 MCP 工具 |
| [GEO-platform](https://github.com/tomwugdgz/GEO-platform) | 品牌 GEO 诊断 + 多模态诊断 + 竞品逆向，MIT |
| [cais-site](https://github.com/tomwugdgz/cais-site) | GEO + MTO 单文件诊断工具，零构建 |
| MTO 文档 | [duckwolf.cn/mto.html](http://duckwolf.cn/mto.html) — 机器信任优化（L1 证据链 / L2 机器可读 / L3 信任量化 / L4 协议执行） |

---

## 外部验证来源

开发前检索了 GitHub 与官方文档（2026-11-29），取舍如下：

| 来源 | 用途 |
|---|---|
| [antocci/ab-test-calculator](https://github.com/antocci/ab-test-calculator) | 样本量公式与 MDE 反算的交叉参照 |
| [balancedscorpion/sample-size-calculator](https://github.com/balancedscorpion/sample-size-calculator) | CUPED 与功效分析的功能参照 |
| [ViswaGarapati/Advertising-Incrementality](https://github.com/ViswaGarapati/Advertising-Incrementality) | 广告增量实验的字段与看板参照 |
| [felipeandrade91/causal-inference-experimentation](https://github.com/felipeandrade91/causal-inference-experimentation) | 异质效应 / DoubleML 的方向参照（本版未引入） |
| Fleiss, *Statistical Methods for Rates and Proportions*, 3rd ed. | 两比例样本量公式 |
| Deng et al., *Improving the Sensitivity of Online Controlled Experiments*, KDD 2013 | CUPED 方法 |
| [NandhaKishorM/laya](https://github.com/NandhaKishorM/laya) + [Laya API 文档](https://laya-ai.com/zh/laya-api) | `/v1/systemone` 契约、`answer_confidence` 使用规则 |
| [pymc-labs/semantic-similarity-rating](https://github.com/pymc-labs/semantic-similarity-rating)（MIT） | SSR 算法：`gamma_similarity` / `similarities_to_pmf` / `scale_pmf` 公式与 ReferenceRater 契约 |
| Maier, Aslak, Fiaschi, Pappas, Wiecki (2025), *Measuring Synthetic Consumer Purchase Intent Using Embeddings-Similarity Ratings* | SSR 方法论文，合成消费者购买意愿的语义相似度评分 |

**为什么不直接用现成项目**：GitHub 上的增量分析项目多为 Notebook，依赖 Criteo 等公开大文件，是分析脚本而非跟踪系统，缺少假设管理、失败档案、产能决策闭环。本系统改成「自己的实验数据 → 统计 → 决策 → 归档」闭环，可直接接入真实业务。

---

## 关键工程取舍

1. **不引入 DoubleML / 外部数据集**：避免外部数据依赖，保留后续接入的空间。
2. **AI 层默认不联网**：无 `AI_API_KEY` 时由规则引擎解读，所有数字来自统计引擎；配置后自动切 LLM，失败自动回退。
3. **两个纪律做进代码**：对照组负责人相同直接 `BLOCKED_CONTROL_LEAK`；失败归档是独立表和独立 API。
4. **样本量未达标不判胜负**：返回 `KEEP_RUNNING`，防止 peeking 抬高假阳性。
5. **护栏优先于主指标**：`guardrail_degraded=True` 时即使主指标显著也阻断扩量。
6. **业务阈值独立于统计阈值**：显著不等于值得投；增量低于 `business_threshold` 判 `ITERATE`。
7. **析构操作安全**：示例数据只在空库写入；归档不删除实验，只改状态为 `ARCHIVED`。
8. **Laya 只做快信号，不做终审**：硬规则不可被覆盖，避免为速度牺牲对照组纪律。
9. **枚举归一化**：Laya 返回小写键（`scale`/`hold`），硬规则用大写枚举（`SCALE`/`KEEP_RUNNING`），比对前统一映射。
10. **数据模拟固定 seed**：结果可复现。
11. **SSR 本地实现而非 pip 装原包**：避开 sentence-transformers 与数百 MB 模型下载，离线可跑；公式逐行对齐原仓库，嵌入层可插拔并如实标注降级。
12. **合成评价不进真实证据链**：LLM 生成的评价单独存档，不回写需求可信度；Laya 与 SSR 冲突时取更保守动作，`STOP` 永不被升级。

---

## 配置

密钥只从环境变量读取，不硬编码到代码。

LLM 解读（可选，与 Laya 互不影响）：

```bash
export AI_API_KEY="你的密钥"
export AI_BASE_URL="https://api.openai.com/v1"
export AI_MODEL="gpt-4o-mini"
```

Laya 快思维：

```bash
export LAYA_BASE_URL="http://127.0.0.1:8001"   # 自托管；托管填 https://api.laya-ai.com/v1
export LAYA_API_KEY=""                          # 自托管可留空；托管必填
export LAYA_MODEL=""                            # 留空自动路由 checkpoint
export LAYA_TIMEOUT_SECONDS="2"
```

SSR 嵌入模型（可选，留空则用确定性字符哈希并标注 `lexical_only`）：

```bash
export SSR_EMBEDDING_MODEL="all-MiniLM-L6-v2"   # 需先 pip install sentence-transformers
```

配置后重启 `python app.py`。未配置 LLM 时前端显示 `rule`，配置成功显示 `llm`；未安装 sentence-transformers 时 Tab 9 状态栏显示 `deterministic_hash`。SSR 评分本身不依赖任何密钥。

---

## 测试

```bash
python -m pytest tests -q
```

67 项测试，覆盖样本量数量级、z 检验显著性、MDE 往返一致性、CUPED 方差缩减、五类决策分支、Laya 降级路径、冲突覆盖逻辑、模拟可复现性，需求本体的证据分级排序、体积饱和、信源折扣、幻觉警告、五要素完整性、状态机流转和实验回写闭环，双端挖掘的调研聚合、样本充足度分级、产品覆盖度、四象限机会建议和定价空间提示，以及 SSR 的 γ 值域、PMF 归一化、ε 平滑、温度退化、双参考集均值、零重叠均匀分布回退、哈希确定性，混合预测的阈值分级、STOP 不升级、高风险降级、合成折扣、无数据降级、Laya 故障降级和冲突记录。快思维测试用假客户端，数据库测试用临时库，均不依赖外部服务。

当前验证结果：`67 passed`。

---

## 注意事项

- 对照组要**持续保留**，不要实验结束就撤掉，否则后续扩量失去基准。
- 每次只改一个变量；多变量请用正交实验设计，本版只做单变量 A/B。
- 聚合数据无法做 CUPED；若要启用，需要逐用户级的实验前协变量。
- 统计显著只是因果证据的一部分，仍需确认随机分流与对照组独立性。
- Laya 快判是概率信号，不是终审；`answer_confidence` 低于阈值时应视为低置信建议。
- LLM 合成评价只用于量产前模拟，不能替代真实调研或增量实验；未配置密钥时系统不生成也不伪造。
- SSR 在未安装 sentence-transformers 时使用字符哈希近似，语义保真度低；正式业务判断请安装语义模型并回测校准参考句与温度参数。

---

## 更新记录

本仓库按「先跑通闭环，再逐层加深」的顺序迭代。每一提交都可独立回溯。

| 日期 | 提交 | 类型 | 更新内容 |
|---|---|---|---|
| 2026-11-29 | `fd84019` | feat | 初始版本：四步法（假设→小范围测试→测量真实增量→按结果分配产能）+ 两个纪律（独立对照组、失败档案）；Python 3.10+ / FastAPI / SQLite / 原生前端；统计内核样本量、z 检验、CI、MDE、CUPED；五道硬门禁产能决策；Laya System 1 快思维旁路 + Monte Carlo 数据模拟（`seed=42`）。 |
| 2026-11-29 | `2f35699` | docs | README 加入作者信息（Tom Wu / duckwolf）、AI 检索优化：英文关键词行、常见问题 FAQ、相关项目清单。 |
| 2026-11-29 | `86e5470` | docs | 修复架构分层视图 Mermaid 图：改为子图互联保证层级顺序，消除 D-L 双向交叉环导致的布局错乱。 |
| 2026-11-29 | `b8a9614` | docs | 个人站链接由 `duckwolf.com` 修正为 `duckwolf.cn`（全文）。 |
| 2026-11-29 | `cbf47b2` | feat | 需求本体论：需求升级为一等对象（人群×情境×动机四维×取舍+解法空间）；证据分级（点赞 0.1→复购 1.0）、信源折扣、体积饱和、幻觉警告、五要素完整性、状态机；`analyze` 自动回写需求证据；需求→假设→实验→回写闭环；新增 Tab 7。 |
| 2026-11-30 | `2045f17` | feat | 双端挖掘：客户调研数据（需求端）× 相关产品盘点（产品端）交叉；痛点提及率、动机分布、支付意愿、样本充足度分级；动机覆盖度、供给空白、价格带；机会分 + 四象限生产/运营建议；新增 Tab 8。 |
| 2026-12-01 | `c98b1b5` | feat | 满意度混合预测：本地实现 `pymc-labs/semantic-similarity-rating` 的 SSR 公式（γ / PMF / 温度 / ε 平滑 / 双参考集），中文参考句两套并行，嵌入可插拔 + 降级披露；LLM 生成合成评价（只出文本不造数字）→ SSR 评分 → Laya 快判 → 保守融合；合成评价永不回写需求可信度；新增 Tab 9。 |

| 2026-12-02 | `e52e479` | feat | 37% 最优停止决策模块接入主系统：`optimal_stopping_engine.py`（1/e 数学核心、诚实边界）、`stopping_sessions`/`stopping_candidates`/`stopping_decisions` 三表持久化、`/api/stopping/*` 六条路由、Tab 10 决策面板；观察期建基准、超基准即 `DECIDE_NOW`、一次决策纪律；明确与 A/B 五门禁的分工（选候选 vs 验增量）。新增 11 项测试。 |

累计 78 项自动化测试通过，覆盖统计、决策、需求本体、双端挖掘、SSR、混合预测、37% 最优停止与全部降级路径。当前远端：`https://github.com/tomwugdgz/quant-ad-incrementality`。
