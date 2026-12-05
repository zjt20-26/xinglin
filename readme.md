# 杏林大健康 AI 问答系统

面向大健康咨询场景的智能问答服务：**知识图谱（Neo4j）+ 医学文献向量检索（Milvus Lite）+ LangGraph Agent 编排 + FastAPI**。

> 定位：企业内部咨询辅助工具，输出健康信息参考，**不构成诊断或处方建议**，不面向 C 端开放。

---

## 1. 技术栈

| 层次 | 选型 |
| --- | --- |
| 语言 | Python 3.13 |
| Web | FastAPI + Uvicorn |
| 编排 | LangGraph（StateGraph 8 节点流程） |
| 大模型 | DeepSeek（OpenAI 兼容协议，`langchain-openai`） |
| 结构化知识 | Neo4j（只读 Cypher，参数化绑定） |
| 向量库 | Milvus Lite（`pymilvus`，本地 `.db` 文件，FLAT/COSINE） |
| 检索 | 向量检索 + BM25 关键词检索，多查询 RRF 融合（`domain/lexical.py`） |
| 认证 | 本地账号库（PBKDF2）+ HMAC 签名 Cookie 会话，三角色 RBAC |
| 向量模型 | `paraphrase-multilingual-MiniLM-L12-v2`（384 维，本地 `models/`） |
| 文档解析 | pypdf |
| 测试 | pytest（单元 + 集成 + 验收） |

依赖清单见 `requirements.txt`；`langchain-milvus` 已列入依赖，但运行期向量读写直接使用官方 `pymilvus`，
原因是需要确定性的 COSINE 相似度语义与精确的 flush/load 控制（切换说明见 §7）。

---

## 2. 架构（DDD 分层 + 限界上下文）

```
contexts/
├── shared/                     # 共享内核：配置、日志、异常
├── medical_qa/                 # 限界上下文①：大健康问答（本期完整实现）
│   ├── domain/                 # 领域层：实体、值对象、18类意图、领域服务、仓储接口
│   ├── application/            # 应用层：用例、证据构建、LangGraph Agent（state/nodes/graph/prompts）
│   ├── infrastructure/         # 基础设施：Neo4j 仓储、Milvus 仓储、向量模型、LLM、PDF 解析、缓存
│   └── interfaces/             # 接口层：FastAPI 路由、依赖注入容器、鉴权限流
└── sales_assistant/            # 限界上下文②：销售助手（本期仅骨架，见其 README）
```

依赖方向：`interfaces → application → domain ← infrastructure`（领域层不依赖任何框架）。

### 问答流程（LangGraph）

```
guard（非法查询拦截）
  → classify（意图识别：LLM 结构化输出，失败降级为关键词规则；同时识别症状群）
    ├─ differential（识别到 ≥2 个症状、且问题在问"这是什么病" → 图谱共现反查 → Top-N 候选病）
    ├─ fixed_lookup（18 类固定问答 → 图谱事实 + 文献背景**并行**召回）
    ├─ open_retrieve（多查询改写 + 向量检索 + BM25 + RRF 融合 + 图谱补充）
    ├─ chitchat（直接回答，不查资料）
    └─ reject（拒绝）
  → generate（LLM 生成；失败用确定性模板）
  → verify（依据校验：启发式 + LLM 复核；复核只做降级提示、不阻断，且限定/免责话术豁免）
      ├─ 通过 ────────────────────────────→ finalize
      └─ 不通过 → revise（按审核意见重写/补检索）→ 回到 verify
                  （最多 REACT_MAX_ROUNDS=5 轮；文本没变化或没有具体意见即停）
  → finalize（合规声明、风险提示、长度控制、状态判定）
```

**审核-修订循环（ReAct）**：`verify → revise → verify` 是一个有边界的推理-行动环——
`verify` 给出"哪些断言在材料里找不到"的具体清单（**Reason**），`revise` 先判断证据是否太薄、
必要时补检索，然后带着这份清单重写，只允许删改、不允许新增事实（**Act**），回到 `verify` 复核（**Observation**）。
停止条件有三个：通过、达到 `REACT_MAX_ROUNDS`（默认 5）、本轮文本与上一轮相同（`stalled`，防止空转）。
证据为空时不进循环——没有材料时重写只会变成编造，直接如实拒答。

**关于 `status`（12.5 放宽口径）**：回答里常见的"现有资料未涵盖……""建议咨询专业医生""仅供参考"等
合规话术本身不是事实断言，`HedgeFilter`（`domain/services.py`）会先把这些子句剔除，只用剩下的断言
去比对证据与做 LLM 复核；校验器若把话术列为"无依据"，也会被豁免，不会把正常回答降级成 `partial`。
若整段回答只有话术（等价于拒绝作答），仍判 `partial`——与措辞无关，不会因换个说法而状态漂移。
修订后重新通过校验时，上一轮那条"某句无依据"的提示会被撤掉，避免"已通过校验 + 提示无依据"并存。

### 召回链路（多路）

回答问题用的证据来自 **5 条召回路径**，按问题类型组合参与：

| 路径 | 实现位置 | 参与场景 | 返回 |
| --- | --- | --- | --- |
| 图谱·关系 | `infrastructure/neo4j_graph_repository.py::get_related` | 18 类固定问答、单症状反查、开放问答补充 | 关系对端实体列表 |
| 图谱·属性 | 同上 `get_profile` | 病因/预防/简介/治疗周期等属性类 | 节点属性字典 |
| 图谱·症状共现 | 同上 `find_disease_by_symptoms` + `domain/differential.py` | 识别到 ≥2 个症状 | 候选病 + 吻合症状 |
| 文献·向量 | `infrastructure/milvus_literature_repository.py::search` | 固定问答的文献背景、开放问答 | 切片 + COSINE 相似度 |
| 文献·词法 | 同上 `keyword_search`（`domain/lexical.py` 的 BM25） | 与向量路并行，补专有名词 | 切片 + 词覆盖率 |

**编排在三处**（读代码建议按此顺序）：

1. `application/services/recall.py` —— 多路**并行执行器**。`execute_lanes()` 用线程池同时发起各路，
   任一路异常只记 `lane.error` 并按空结果处理，不阻断其它路；返回顺序固定，便于回归与缓存。
2. `application/services/evidence_builder.py` —— 各路的**召回与合并**。
   `build_fixed()` 图谱 + 文献并行；`search_literature_multi()` 里向量与 BM25 各自成为一路 ranking，
   用 `domain/services.py::RRFFuser` 融合；`build_open()` / `build_differential()` 各自记录轨迹。
3. `domain/recall.py` —— **轨迹值对象**（`RecallRoute` / `RecallLane` / `RecallTrace`），
   只做记账：哪一路、什么查询、命中几条、耗时、是否失败。

**合并策略是分层而不是平权**：图谱给的是权威事实（决定"是什么"），文献是背景解释（决定"为什么"）。
图谱有结果时 `Evidence.literature_as_support=True`，提示词里会追加"文献仅作背景补充，冲突以图谱为准"；
图谱为空时文献自动升级为主要依据——这就是原来的"文献兜底"，只是不再需要等图谱先失败。

**两个防呆规则**：
- 无实体锚点且只召回 1 条、相似度低于 `RETRIEVAL_SINGLE_HIT_MIN_SCORE`（默认 0.70）时视为无依据，
  避免"域外问题恰好捡到一句含关键词的片段就编一段回答"（孤证不定案）；
- 属性型意图（病因/预防）不再因为 `items` 为空被误标成 `degraded`——降级判定改为
  「图谱完全没给东西且只有文献」。

**怎么观测**：`POST /api/v1/ask/debug` 的 `meta.evidence.recall` 有每条 lane 的明细；
普通 `/api/v1/ask` 返回 `recall.summary`（如 `图谱 10 · 文献 5`）；
界面「参考来源」展开后第一行就是检索路径（`?sources=1` 可默认展开）；
`scripts/eval_qa_report.py` 的「召回来源」列也会打印同一行。

---

## 3. 知识源

**Neo4j 图谱**（既有数据，本系统只读）：

| 节点 | 规模 | 关系 |
| --- | --- | --- |
| Disease（亚健康状态） | 8808 | `has_symptom`、`acompany_with`、`do_eat`、`no_eat`、`recommand_eat`、`recommand_drug`、`command_drug`、`need_check`、`belongs_to` |
| Symptom | 5998 | 反向查询入口 |
| Drug（保健品） | 3828 | `drugs_of` → Producer |
| Food | 4870 | 宜吃 / 忌吃 / 推荐食谱 |
| Check | 3353 | 检查项目 |
| Department | 54 | 科室 |
| Producer | 17201 | 厂商 |

Disease 节点属性：`desc`、`cause`、`prevent`、`easy_get`、`cure_lasttime`、`cure_way`、`cure_prob`、`cure_department`。

**医学文献**：`data/pdfs/` 26 篇 PDF → 清洗 → 句级滑窗切片（400 字 / 80 重叠）→ 向量化 → Milvus，共 1402 条切片。

> **PDF 解析采用 PyMuPDF 为主、pypdf 兜底，并逐页择优 + 可读率门禁**（`pdf_loader.py`）。
> 这不是可选项：26 篇里有 7 篇是老式 CID 字体，pypdf 只能抽出乱码（可读率 16.7%~71%），
> 这些乱码切片既污染检索、又可能被当作证据喂给模型。换成 PyMuPDF 后这 7 篇可读率升到 97%+，
> 检索 hit@1 从 77.3% 直接升到 90.9%。可读率低于 55% 的页会被整页丢弃，不入库。

**混合检索**：文献查询同时跑两条路，再按 RRF 融合（`services/evidence_builder.py`）。

| 路径 | 做法 | 负责什么 |
| --- | --- | --- |
| 向量 | Milvus COSINE，保留 `RETRIEVAL_MIN_SCORE` 阈值 | 语义相近（换一种说法也能召回） |
| 关键词 | 内存 BM25（`domain/lexical.py`），中文按单字 + 二元词切分 | 精确术语（药名、检查名、指标） |
| 融合 | 每路各算一路 ranking，`RRFFuser` 合并 | 两路互补，不手工加权 |

关键词侧用「命中词 IDF 覆盖率 ≥ `RETRIEVAL_KEYWORD_MIN_COVERAGE`」兜底：查询主体词在语料里不存在时
覆盖率自然偏低，因此**不会**把域外问题硬凑出结果。实测同一套评测集：
命中率 hit@3 从 90.9% 升到 95.5%，语料外误召仍为 0/5。BM25 索引在首次检索时用库内 1402 条切片构建
（约 1 秒），迁移/重入库后自动重建。

---

## 4. 快速开始

### 4.1 一键启动（推荐）

**双击项目根目录的 `start.bat`**，或在 PowerShell 里执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1
```

它会按顺序做完下面这些事，**每一步都幂等**（已完成的自动跳过，可反复执行）：

| 步骤 | 动作 | 何时会真的做事 |
| --- | --- | --- |
| 0 | 检查服务是否已在运行 | 已在跑 → 直接打开浏览器返回，不会重复启动 |
| 1 | 准备 `.venv` 与依赖 | 虚拟环境不存在 → 创建；依赖缺失 → `pip install -r requirements.txt` |
| 2 | 检查 `.env` 与向量模型 | `.env` 不存在 → 从 `.env.example` 复制；`models/` 缺模型 → 先找 HF 缓存复制，找不到再从 `hf-mirror.com` 下载 |
| 3 | 拉起 Neo4j | 7687 未监听 → 后台启动 Neo4j Desktop 的 DBMS 实例并等它就绪（最长 200s） |
| 4 | 检查文献向量库 | 切片数为 0 → 自动执行 `ingest_literature.py --reset`（26 篇 PDF 约 1-2 分钟） |
| 5 | 启动 API | 端口被占用自动顺延（本机 8000 常被 Docker 占，会落到 8001）；6 秒后自动打开**问答界面** |

常用参数：

```powershell
... \scripts\run.ps1 -Port 8011      # 指定端口
... \scripts\run.ps1 -NoBrowser      # 不自动开浏览器
... \scripts\run.ps1 -SkipNeo4j      # 不启 Neo4j（只用文献检索）
... \scripts\run.ps1 -SkipIngest     # 向量库空也不入库
... \scripts\run.ps1 -InstallOnly    # 只装环境不启动服务（首次部署推荐）
```

停止：在启动窗口按 `Ctrl+C`；或双击 `stop.bat`（只停 API，Neo4j 保持运行；
要连 Neo4j 一起停用 `.\scripts\stop.ps1 -IncludeNeo4j`）。

### 4.2 一键不行时的手动步骤

按顺序执行，每步都能单独验证：

**① 环境**

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
copy .env.example .env        # 然后编辑：LLM_API_KEY、NEO4J_PASSWORD 必填
```

**② 向量模型**（`models/` 下必须是一个完整模型目录，含 `config.json` + `model.safetensors`）

```bash
python scripts/preflight.py --fix-model
# 会自动：先查 ~/.cache/huggingface/hub 有无同名模型 → 有就复制，没有就从 hf-mirror 下载
# 退出码：0 就绪 / 20 模型缺失 / 10 配置错误 / 11 没配 LLM Key
```

**③ Neo4j**（Bolt `localhost:7687`）

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_neo4j.ps1
# 已在运行会直接返回；启动日志在 logs\neo4j_console.log
```

> 为什么不用 Neo4j Desktop 的启动按钮：本机实测其 `bin\neo4j.ps1` 抛
> "已添加了具有相同键的项"（PowerShell 封装 bug）。脚本绕过封装直接启 JVM，
> 数据/配置/端口完全不变。用 Desktop 按钮能起来的话也可以。

**④ 文献入库**（可选，已入库可跳过）

```bash
python scripts/ingest_literature.py --reset     # 全量重建（26 篇 → 1403 切片，约 77s）
python scripts/ingest_literature.py            # 增量
```

**⑤ 启动服务**

```bash
python main.py
# 或：.venv/Scripts/python.exe -m uvicorn contexts.medical_qa.interfaces.api.app:app --port 8000
```

**⑥ 验证**

```bash
curl http://127.0.0.1:8000/health
# {"service":"ok","components":{"knowledge_graph":{...},"literature_index":{"ok":true,"chunks":1403},"llm":{"ok":true}}}
```

### 4.3 调用接口

- **问答界面**：<http://127.0.0.1:8000/>（咨询人员登录后使用）
- **管理后台**：<http://127.0.0.1:8000/admin>（系统管理员）
- **运维台**：<http://127.0.0.1:8000/ops>（系统维护人员）
- Swagger：<http://127.0.0.1:8000/docs>
- 健康检查：`GET /health`（始终 200，用 body 里的 `service` 判断状态；无需登录）
- 能力目录：`GET /api/v1/capabilities`（18 类固定问答 + 示例问法 + 知识规模）

```bash
# 先登录拿会话 Cookie（浏览器里登录同样效果）
curl -c cookies.txt -X POST http://127.0.0.1:8000/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"consult","password":"Consult@2026"}'

curl -b cookies.txt -X POST http://127.0.0.1:8000/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"感冒有哪些症状？"}'
```

> 脚本/联调也可以不登录：在 `.env` 配置 `API_ACCESS_TOKEN` 后带 `X-API-Token` 头即可
> （机器凭证绕过页面会话，但权限仍按"能做什么"校验）。

响应字段：`answer`（全文）、`body`（正文，不含提示与合规声明，便于前端排版）、
`status`（ok/partial/insufficient/degraded/rejected/failed）、`intents`、
`citations`（图谱/文献来源）、`caveats`、`degraded`、`cached`、`trace_id`、`elapsed`。

> Windows 下用 curl 传中文时，建议把 JSON 写入 UTF-8 文件再 `--data-binary @q.json`，
> 否则 Git Bash 的编码转换会让服务端报 `There was an error parsing the body`。

### 4.4 管理端

管理后台（`/admin`，系统管理员）与运维台（`/ops`，系统维护人员）都走登录会话；
接口权限按"能力"划分：

| 接口 | 权限点 | 说明 |
| --- | --- | --- |
| `GET/POST/PATCH /api/v1/admin/users` | `admin.users` | 账号列表、新建、改角色/停用/重置密码 |
| `GET/DELETE /api/v1/admin/incidents` | `admin.incidents` | 最近异常（脱敏：时间/trace/路径/状态/错误码） |
| `POST /api/v1/admin/ingest` | `admin.data` | 触发文献入库（`{"reset":true}` 重建） |
| `GET /api/v1/admin/stats` | `admin.data` | 图谱实体数 / 文献切片数 |
| `GET /api/v1/ops/status` | `ops.status` | 组件状态、知识规模、检索配置、模型与版本 |
| `POST /api/v1/ops/cache/clear` | `ops.maintenance` | 清空回答缓存 |
| `POST /api/v1/ops/lexical/rebuild` | `ops.maintenance` | 重建关键词（BM25）索引 |
| `POST /api/v1/ops/retrieval/probe` | `ops.retrieval` | 同一问题的向量 / 关键词 / 融合三路结果 |
| `GET/PUT /api/v1/ops/config` | `ops.config` | 在线读取 / 修改检索参数（立即生效并落盘，可恢复默认） |
| `GET /api/v1/ops/knowledge` | `ops.knowledge` | 文献文件列表（名称 / 大小 / 修改时间） |
| `POST /api/v1/ops/knowledge/upload` | `ops.knowledge` | 上传 PDF（原始字节流，≤50MB，同名拒绝） |
| `POST /api/v1/ops/knowledge/ingest` | `ops.knowledge` | 触发入库（与管理员入库同一用例） |

配置了 `API_ACCESS_TOKEN` 时，以上接口与 `/api/v1/ask` 也可凭 `X-API-Token` 调用（用于脚本）。

### 4.5 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| 端口 8000 起不来 / 打开是 Docker 页面 | 8000 被 Docker(Attu) 占用。一键脚本会自动顺延到 8001；或在 `.env` 设 `API_PORT=8011` |
| `Open local milvus failed` | Milvus Lite 是**单进程独占**文件库：已有服务在跑时，另开进程（含跑测试、跑入库脚本）会抢锁失败。先用 `stop.bat` 停服务 |
| Neo4j 启动超时 | 看 `logs\neo4j_console.log`；确认 Neo4j Desktop 里已创建过 DBMS 实例；或先用 Desktop 手动启动一次 |
| 模型下载卡住 | 默认走 `hf-mirror.com`；也可手动把模型目录放进 `models/`，再跑 `python scripts/preflight.py` 确认 |
| 问答返回"没有找到足够依据" | 检索相似度低于 `RETRIEVAL_MIN_SCORE`（默认 0.65）时的诚实兜底，不是故障 |
| 刚改完代码那一次提问偶发"依据不足"，再问就正常 | 开了 `API_RELOAD=1` 热重载：重载会在请求中途重建容器，证据集为空。默认已关闭，只在开发时手动打开 |

### 4.6 咨询人员界面

启动后浏览器打开 <http://127.0.0.1:8000/> 即是工作台（端口被占则顺延）。**原生 HTML/CSS/JS，无构建、无 CDN、无外网依赖**，离线可用；文件在 `contexts/medical_qa/interfaces/api/static/`，由 FastAPI 直接托管。

界面结构（简约单栏）：

- **左栏**：品牌、服务状态、历史会话（可一键切回之前的对话）、「能问什么」（可折叠，按常用与能力类别
  分组列出示例问法，点一条即填入输入框）、最近提问（localStorage，最多 12 条）、「我的后台」入口卡片
  （资料缺口 / 提问记录 / 账号设置）。
- **顶栏**：依赖状态、知识规模（亚健康状态数 / 文献片段数）、当前用户（姓名 · 角色）、`退出`。
- **回答卡片**：状态徽标（依据充分 / 部分依据 / 依据不足 / 降级回答 / 已拒绝）、意图名、
  正文、提示区（黄色左边线，对应 `caveats`）、`参考来源 N 条`可展开、耗时、复制回答、
  `有用 / 没用`（投一次即锁定，服务端同样只计一次）、`回答有误？上报`（内联说明框，与资料缺口分开统计）。
- **输入区**：Enter 发送、Shift + Enter 换行、最多 500 字、自动增高；失败时卡片内给出可读原因并可一键重问。

几个使用细节：

| 操作 | 说明 |
| --- | --- |
| `/?q=问题` | 直接带问题打开（方便把某个问题发给同事，也方便自测） |
| 左栏「能问什么」 | 展开后按类别列出示例问法，点一条**只填入不发送**，避免误触产生调用 |
| 首页推荐问法 | 每次打开从池中随机抽 6 条，不再是固定 6 个 |
| 刷新 / 重开页面 | 当前对话自动恢复（`localStorage`），不会因为刷新丢记录 |
| `新会话` | 当前对话存入左栏「历史会话」，再清空开始新的一段 |
| 左栏「历史会话」 | 每条显示标题、时间（刚刚 / N 分钟前 / MM-DD HH:mm）与问数；点标题即切回，切换前先把当前对话存档（最多 20 段） |
| 窄屏（≤920px） | 左栏收起，仅保留顶栏状态与对话区 |

> 会话历史只存在**本机浏览器**（localStorage），不上传服务端，换浏览器/清缓存即消失。
> 另外，历史仅用于前端展示：每次提问仍是**独立**处理（需求第 17 章排除多轮上下文），
> 指代式追问（"那它呢"）不会自动接上文。

### 4.7 登录与三种角色

三个角色三个入口，未登录一律跳 `/login`；越权访问会跳回自己的首页。

| 角色 | 入口 | 初始账号 | 初始密码 |
| --- | --- | --- | --- |
| 咨询人员 | `/` | `consult` | `Consult@2026` |
| 系统管理员 | `/admin` | `admin` | `Admin@2026` |
| 系统维护人员 | `/ops` | `maint` | `Maint@2026` |

> 初始密码由 `INIT_*_PASSWORD` 决定，**首次部署后请立即修改**：登录后在左栏「我的后台 → 账号设置」
> （或后台左栏底部的「账号设置」）里改密码、补个人资料；外观（亮 / 暗 / 跟随系统）在后台左栏底部单独一项。
> 也可用管理后台"重置密码"或命令行
> `python scripts/manage_users.py reset admin`。

实现要点：

- **账号库**：`data/security/users.json`（已在 `.gitignore`），PBKDF2-SHA256 + 盐，
  只存摘要；`data/security/secret.key` 为会话签名密钥，两文件都不入库。
- **会话**：HMAC 签名的 Cookie（HttpOnly、SameSite=Lax、生产环境加 Secure），默认 8 小时；
  会话里带「密码版本」，改密/重置后旧会话立即失效，停用账号即时生效。
- **权限**：路由声明权限点（`ask` / `admin.users` / `ops.knowledge` …），不直接判断角色；
  权限点分布见 `domain/identity.py`。咨询人员只有 `ask` + `capabilities`，**不能新增用户**，
  但可以改自己的密码。
- **后台布局**：`/admin`、`/ops` 均为「左侧分区导航 + 右侧内容」，分区按职责分组，
  刷新后停在原分区（`#hash` 路由），不再是一屏到底。
- **管理后台**：服务概览、账号增改停/重置密码、知识规模、文献入库、异常记录（脱敏，最近 200 条）。
- **运维台**：组件状态、版本与模型、文献列表与上传、缓存清理、关键词索引重建、
  **检索参数在线调整**、检索三路探针、问题归集（含「回答有误上报」明细）。
- **检索参数热更新**：`GET/PUT /api/v1/ops/config`，落盘 `data/config/retrieval.json`（已 gitignore），
  启动时覆盖 `.env` 同名项；可改 Top-K、向量阈值、关键词开关与覆盖率门槛、孤证阈值、图谱条目上限。
  越界值直接拒绝，不会写坏配置。
- **危险动作都有确认**：清空缓存、重建索引、文献入库、停用账号、重置密码都会弹确认框，
  并在完成后回显耗时（如"关键词索引已重建（1402 条切片，耗时 0.53 秒）"）。
- **命令行**：`python scripts/manage_users.py list | reset <用户名> | create ... | disable/enable <用户名>`。


---

## 5. 18 类固定问答映射

| 编号 | 类型 | intent_key | 图谱实现 |
| --- | --- | --- | --- |
| 1 | 亚健康状态—症状 | `disease_symptom` | `has_symptom` → |
| 2 | 症状—亚健康状态 | `symptom_disease` | `has_symptom` ← |
| 3 | 病因 | `disease_cause` | 属性 `cause` |
| 4 | 预防 | `disease_prevent` | 属性 `prevent` |
| 5 | 治疗周期 | `disease_cure_period` | 属性 `cure_lasttime` |
| 6 | 治疗方式 | `disease_cure_way` | 属性 `cure_way` + `cure_prob` |
| 7 | 治愈相关 | `disease_cure_prob` | 属性 `cure_prob` |
| 8 | 易感人群 | `disease_easy_get` | 属性 `easy_get` |
| 9 | 描述 | `disease_desc` | 属性 `desc` + `cure_department` |
| 10 | 并发症 | `disease_complication` | `acompany_with` |
| 11 | 忌吃食品 | `disease_no_eat` | `no_eat` |
| 12 | 宜吃食品 | `disease_do_eat` | `do_eat` + `recommand_eat`（食材与推荐食谱） |
| 13 | 食品—亚健康（限制） | `food_disease_limit` | `no_eat` ← |
| 14 | 食品—亚健康（推荐） | `food_disease_recommend` | `do_eat` + `recommand_eat` ← |
| 15 | 亚健康—保健品 | `disease_drug` | `recommand_drug` |
| 16 | 保健品—亚健康 | `drug_disease` | `recommand_drug` ← |
| 17 | 亚健康—检查 | `disease_check` | `need_check` |
| 18 | 检查—亚健康 | `check_disease` | `need_check` ← |

扩展意图（需求允许新增）：`disease_department`（所属科室）、`drug_producer`（厂商）。
宜吃/忌吃判定遵循业务规则 10.1：命中"不能吃/忌吃/避免…"→ 忌吃，否则 → 宜吃。

**症状群 → 候选病（不在 18 类之内，独立分支）**：问题里出现 2 个以上症状时，不再抽单一主体，
而是走 `differential` 节点：

1. 用图谱的 5998 个症状名派生**症状词表**（组合名按"伴/及/和/与/、"切分），把"发热"这类没有同名节点的
   常见主诉也匹配出来；再叠一张口语同义词表（`SYMPTOM_SYNONYMS`：发烧↔发热、**嗓子疼/喉咙痛→咽痛**、
   拉肚子→腹泻、想吐→恶心、喘不上气→呼吸困难…）。图谱里没有"嗓子疼"这个节点，靠这张表才能落到
   "咽痛"（挂着 132 个疾病）——否则"嗓子疼还发烧是啥病"会被当成域外问题拒答；
2. 按**区间包含**遮蔽疾病名：`糖尿病合并高血压…` 里的"糖尿""血压"不算症状，
   但图谱里的病名"热咳"不能按字替换，否则会把"发热""咳嗽"一起毁掉；
3. `MATCH (d:Disease)-[:has_symptom]->(s:Symptom) WHERE ANY(p IN $patterns WHERE s.name CONTAINS p)`
   取命中数前 200 条，再按「吻合词数 → 吻合率 → 常见病先验 → Jaccard → 疾病症状总数」排序；
4. 门槛：至少 2 个症状词、吻合率 ≥ 0.6，否则如实回"没有找到同时包含这些症状的亚健康状态"，
   并列出哪个症状词在候选里没对应上。

> 这条路**只用图谱，不查文献**：26 篇文献是研究论文，不含"症状—疾病"对照，
> 放进来只会把"痛风用药"召回到"迷走神经刺激"这类噪声。
> 同时它只是**共现排序**，不是鉴别诊断——回答固定附一句"候选顺序不代表患病概率或诊断优先级"。

> **「推荐」是两条关系的并集**：图谱里食材走 `do_eat`，成菜走 `recommand_eat`。
> 只查 `do_eat` 会漏掉大量食谱——实测「感冒」在库里只有 `recommand_eat`，
> 「海带粥」有 16 条 `recommand_eat`，旧实现会误报"依据不足"。
> 现在 `Intent.extra_relations` 声明补充关系，Cypher 用 `[r:do_eat|recommand_eat]` 取并集，
> 再用 `type(r)` 回填每条结果的关系名，文案不会把食谱标成食材。

---

## 6. 关键设计决策

| 决策 | 原因 |
| --- | --- |
| 图谱查询全部参数化 + 标签/关系白名单 | 防 Cypher 注入；只读，不出现 CREATE/DELETE/SET |
| 向量索引用 FLAT 而非 AUTOINDEX(HNSW) | Milvus Lite(Windows) 下 HNSW 批量 load 会 native crash；万级切片 FLAT 足够 |
| Milvus 路径强制 ASCII 校验 | faiss 中文路径无法落盘 |
| 回答缓存：TTL + SingleFlight | 重复问题复用（FR-028）；并发同题只算一次（FR-029）；缓存故障自动忽略 |
| 每个 Agent 节点内部吞异常 | 单点失败不导致整条问答失败（NFR-AVA-01） |
| LLM 全挂时用关键词规则兜底 | 仍能命中固定意图并查图谱，而不是直接降级为纯检索 |
| 全链路错误脱敏 | 只回 `code`+`message`+`trace_id`，不暴露堆栈/密钥（ACC-030/031） |
| 症状群分支不走向量检索 | 语料是研究论文，没有"症状—疾病"对照，参与排序只会引入噪声（D2） |
| 疾病名遮蔽按区间包含判断 | 图谱病名"热咳"只是"发热咳嗽"的偶然相邻片段，按字替换会破坏真实症状 |
| 关键词检索不引 jieba | 单字 + 二元词配合 IDF，在千级切片上够用；少一个依赖，也不用维护医疗词典 |
| 混合检索用 RRF 而非加权求和 | 两路分数量纲不同（余弦 0~1 / BM25 无界），RRF 只吃排名，无需调权重 |
| 会话历史只存浏览器 | 需求排除多轮记忆；本地存储避免引入账号体系与数据留存责任 |
| 自研签名 Cookie 而非 JWT | 少一个依赖，也避免 JWT 常见的"无法即时失效"；会话里带密码版本，改密即踢下线 |
| 权限点而非角色判断 | 新增角色/调整职责时只改权限表，不用在路由里到处加 `if role == ...` |
| 账号用 JSON 文件而非数据库 | 内网单实例、账号量小；换数据库的边界已隔离在 `UserStore` 一个类里 |
| 检索参数落 JSON 并直接改 Settings 实例 | 只影响 6 个数值项，改动立即生效；换数据库/配置中心时只需替换 `runtime_config` |
| 上传用原始字节流而非 multipart | 少一个依赖（python-multipart），前端直接 `fetch(body: file)`；代价是不能一次传多文件 |
| 危险动作一律二次确认并回显耗时 | 清缓存/重建索引/入库都是不可撤销的，误触成本高于一次点击 |

---

## 7. 关于 `langchain-milvus`

依赖已安装，运行期使用 `pymilvus.MilvusClient`。如需切换：

```python
from langchain_milvus import Milvus

store = Milvus(
    embedding_function=get_embeddings(),
    collection_name=settings.milvus_collection,
    connection_args={"uri": settings.milvus_uri},
    index_params={"metric_type": "COSINE", "index_type": "FLAT"},
)
```

注意其 `similarity_search_with_score` 返回的是**距离**语义，需自行转换后再做阈值过滤。

---

## 8. 测试与验收

```bash
pytest                      # 全量（约 5~6 分钟，需 Neo4j + 文献库 + LLM）
pytest -m "not integration" # 仅单元测试（秒级）
```

| 测试文件 | 覆盖 |
| --- | --- |
| `tests/test_config.py` | 配置加载、路径校验、密钥不外泄 |
| `tests/test_domain.py` | 18 类意图注册表、10.1 宜忌规则、回答组织、依据校验 |
| `tests/test_verify_hedge.py` | 依据校验放宽：限定/免责话术豁免、校验器误判不降级 |
| `tests/test_differential.py` | 症状群：症状词表、疾病名遮蔽、候选排序与门槛、路由 |
| `tests/test_hybrid_retrieval.py` | 混合检索：分词/BM25/覆盖率门槛、两路融合、关键词路可关可降级 |
| `tests/test_auth.py` | 登录/会话签名/改密踢人/三角色页面与接口权限/异常记录 |
| `tests/test_ops.py` | 检索参数热更新与校验、文献上传（类型/重名/路径穿越/权限） |
| `tests/test_recall_routes.py` | 多路召回：并行执行、单路失败降级、轨迹记账、孤证门控、去重口径 |
| `tests/test_ui.py` | 前端页面与静态资源、能力目录（18 类全覆盖 + 示例）、正文拆分 |
| `tests/test_embeddings.py` | 本地模型维度/归一化/语义相似度 |
| `tests/test_graph_repository.py` | 13 项图谱查询 |
| `tests/test_literature.py` | PDF 解析、切片、入库、向量检索 |
| `tests/test_retrieval.py` | RRF 融合、多查询检索、证据构建、实体锚定 |
| `tests/test_qa_graph.py` | 意图识别、固定/开放/闲聊/空结果、非法拦截 |
| `tests/test_api.py` | 接口契约、参数校验、错误脱敏、token 鉴权 |
| `tests/test_cache.py` | TTL/LRU、并发合并、缓存故障不影响问答 |
| `tests/test_fault_tolerance.py` | 图谱/文献/LLM 故障注入 |
| `tests/test_acceptance.py` | 需求文档第 16 章验收矩阵 ACC-001~035 |
| `tests/test_pdf_parsing.py` | PDF 解析质量：乱码识别、逐页择优、低可读页丢弃 |

### 8.1 检索质量评测（换模型/调阈值前必跑）

```bash
python scripts/eval_retrieval.py                    # 当前配置
python scripts/eval_retrieval.py --json-out logs/eval.json
```

评测集在 `data/eval/retrieval_queries.json`：22 道语料内题（论文主题式提问）+ 5 道语料外题（应拒答）。
输出 hit@1/3/5/10/20/50、MRR，以及**相关题最低分与无关题最高分之间的“可分离间隙”**——
间隙越大，拒答阈值越好定。

实测对比（同一套题、同一批切片）：

| 配置 | hit@1 | MRR | 相关最低 | 无关最高 | 间隙 |
| --- | --- | --- | --- | --- | --- |
| pypdf 解析 + MiniLM | 77.3% | 0.773 | 0.688 | 0.610 | +0.078 |
| **PyMuPDF 解析 + MiniLM（默认）** | **90.9%** | **0.913** | 0.688 | 0.610 | +0.078 |
| PyMuPDF 解析 + BGE-M3 | 95.5% | 0.955 | 0.781 | 0.576 | **+0.206** |

结论：**解析质量是最大瓶颈**（+13.6pt），换模型只多 +4.6pt。故默认保留 MiniLM（入库 80 秒），
BGE-M3 作为可选档位：`python scripts/switch_embedding.py bge`（入库约 25 分钟，慢 18 倍）。

### 8.2 医务人员视角临床用例（版本验收必跑）

`tests/` 验证代码行为，这套用例验证**回答是否符合临床预期**。共 49 条，覆盖症状群→疾病、
用药、检查、饮食、科室、合并症/特殊人群、急症安全、术语归一、边界对抗。

```bash
python scripts/run_clinical_cases.py              # 全量，明细写 logs/clinical_baseline.md
python scripts/run_clinical_cases.py --tier P0    # 只跑 P0
python scripts/run_clinical_cases.py --id B-06,B-07 --workers 1
```

数据集 `data/eval/clinical_cases.json`，用例说明与缺陷清单见
[`docs/03_医务人员视角测试用例.md`](docs/03_医务人员视角测试用例.md)。

基线：**35/49（71%）**，单次波动 ±2。历史参照：D2 症状群实现前 32/49，D2 实现后 35/49。
关系型问题（检查/饮食/科室）基本全过；用药方案、合并症/特殊人群仍基本全挂——这是**知识结构**决定的，
不是代码 bug。已定位 7 项缺陷（D1~D7）：**D1/D2/D3/D4/D5/D6/D7 已实现**，其中 D5（术语归一，内置别名表）
与 D7（文献实体一致性校验）是最后补的两项；D5 的表外别名仍需继续补，D7 只做"主体名是否出现在片段中"的
包含校验，尚未引入 rerank 模型。

> 本轮（D1/D3/D4/D6 落地后）尚未重跑全量临床用例。该脚本走 HTTP，**先重启服务**让新代码生效，
> 再 `python scripts/run_clinical_cases.py -b http://127.0.0.1:8000`（默认端口是 8001，按实际改）。
> 预期 A 组（急症前置）、B-06（用药意图）、H-01（胸痛）会有变化，数字以重跑结果为准，不要引用旧基线。

### 8.3 召回与回答评估（调检索/改提示词时看）

8.2 判对错，这个脚本看**依据了什么、答了什么**，输出三列表格：问题｜召回来源｜模型回答。

```bash
python scripts/eval_qa_report.py                        # 默认 39 题（data/eval/eval_set.json）
python scripts/eval_qa_report.py --group 症状群推理      # 按组跑
python scripts/eval_qa_report.py --id F01,F12 --workers 1
python scripts/eval_qa_report.py --limit 5              # 先试跑
```

输出：

- `logs/eval_report.md`：问题｜召回来源｜模型回答，可直接阅读
- `logs/eval_report.csv`：UTF-8 BOM，Excel 双击可开，另含状态/意图/耗时/提示/流程步骤

召回来源取自 `POST /api/v1/ask/debug`（不进 OpenAPI 文档）返回的 `meta.evidence`，包含：

- 图谱命中：主体、按关系分组的实体名、节点属性
- 文献命中：标题、页码、**向量相似度**、摘要片段

测试集 `data/eval/eval_set.json` 共 39 条：20 类固定问答各 1 条、症状群 4 条、开放式 6 条、
用药安全 5 条、边界 4 条。要换成自己的题，改 json 里的 `question`/`group`/`intent` 即可；
脚本也兼容 `clinical_cases.json` 的 `input` 字段（用 `--set` 指定）。




---

## 9. 已知限制

- Milvus Lite 为**进程内单文件库**：部署须 `workers=1`；多实例请改用独立 Milvus Server。
- 文献检索阈值 `RETRIEVAL_MIN_SCORE=0.65`：实测相关题 top1 最低 0.688、无关题最高 0.610，
  0.65 落在间隙中间。换向量模型后必须重跑 `eval_retrieval.py` 重新标定。
- 26 篇里有 2 篇（冠心病造影、尿酸与 RAS）字体映射缺失，pypdf / PyMuPDF 都只能还原到 ~78%，
  剩余乱码需 OCR 才能救；这两篇的检索表现仍偏弱。
- 语料是**生物医学论文**而非大众科普：问「感冒有哪些症状」这类问题，文献层召回应为空
  （已由阈值保证），答案主要来自知识图谱。扩充大众科普语料才能提升开放问答的文献支撑率。
- BGE-M3 档位在纯 CPU 上入库 24.4 分钟（MiniLM 80 秒），单次查询编码 0.30s（MiniLM 0.02s）；
  没有 GPU 时建议仅在精度优先场景启用。
- 图谱无「保健品厂商 ↔ 亚健康」直达关系，`drug_producer` 需先定位到保健品。
- 症状群推理只按**共现吻合度**排序：没有患病概率、症状权重、病程与人群差异，
  因此"上腹痛 3 年、空腹加重"这类需要权重表的组合仍会拒答（图谱里没有"溃疡"的对应边）。
- 症状词表靠症状名切分派生，跨词边界的写法会漏配（如"咳铁锈色痰"拆不出"咳痰"）；
  图谱的异体字（"湿啰音"vs"湿罗音"）已用同义词表兜住这两种，其它异体需继续补表。
- 会话无多轮长期记忆（需求明确排除），每次提问独立处理；前端「历史会话」只是**本地展示**，
  不会作为上下文发给模型，指代式追问（"那它呢"）接不上上文。
- 账号体系是**本地文件 + 单实例**实现：不支持 SSO/LDAP/多租户，多实例部署需把 `AUTH_SECRET`
  设成同一个值（否则各实例会话互不认）。账号库并发写仅靠进程内锁，多进程部署需换数据库。
- 目前**没有"谁问过什么"的审计留痕**（隐私与合规折中）：异常记录只有接口级错误，
  不含提问内容；若需审计，应单独设计日志留存与访问控制。
- 上传只做**扩展名与大小**校验，没有病毒扫描/OCR；扫描版 PDF 入库后仍取不到文字，
  需要先外部 OCR。上传不自动入库，必须人工确认后触发（入库会全量重建索引）。
- 检索参数改动是**全局生效**的（不分用户/不分场景），也没有变更审计；多人同时调参时
  以最后一次保存为准。参数落盘在 `data/config/`，换环境需重新调。
- 运维台的缓存清理只会清掉**本进程**内存缓存；多实例部署时其它实例的缓存不受影响。
- 关键词索引是全量常驻内存的 BM25（1402 条切片，首次检索构建约 1 秒），切片量到十万级需换成
  Milvus 原生稀疏检索或外部搜索引擎。
- 关键词检索对同义改写无能为力（"降糖药" vs "口服降糖药"），这类召回仍依赖向量或同义词表。
- 回答缓存为进程内实现，重启即失效；多实例部署需替换为 Redis（`AnswerCache` 端口已抽象）。
- 前端未内置凭证输入：配置 `API_ACCESS_TOKEN` 后页面调用 `/api/v1/ask` 会被 401 拒绝，
  需由网关/反向代理注入 `X-API-Token`，否则只能在内网无 token 模式下使用。
- **术语归一（D5）已实现，但依赖内置别名表**：`domain/aliases.py::entity_variants` 负责简称 ↔ 通用名 ↔ 剂型
  （「2 型糖尿病」→「糖尿病」，「二甲双胍」→「盐酸二甲双胍片」），`EntityResolver` 再按别名回落到图谱标准名。
  表里没有的别名仍会掉进开放式检索，新增别名只改这一处；补剂型只对含药名词根的名字生效，
  不会给「感冒」造出「感冒片」。
- **检索污染（D7）已做主体一致性校验，未做 rerank**：`evidence_builder.py::_keep_consistent` 要求文献片段里
  出现问题主体（含别名/剂型变体），否则丢弃；开关 `RETRIEVAL_ENTITY_CHECK`（默认 true）。
  它能挡住「痛风用药」召回到「迷走神经刺激」这类无关论文，但挡不住"主体名恰好出现、结论却无关"的片段——
  那一步要 rerank 模型，仍未做。
- 急症兜底（D6）是**词表命中**，不是分诊：只保证「胸痛/大汗/意识障碍/过量服药」等红色信号一定会先提示就医，
  不判断病情严重程度，也不替代 120。

---

## 10. 需求覆盖（本期范围：咨询人员）

需求原文只要求**咨询人员**一个角色；在此基础上补了登录与三角色入口（对应 14.11 / 14.12 的
管理员与维护人员能力），因此验收既有固定问答，也覆盖"谁能进哪个入口"。详见 §4.7。

| 需求条款 | 实现位置 | 验收方式 |
| --- | --- | --- |
| FR-001 自然语言提问 | `interfaces/api/routers/qa.py` + `app.js` | `test_api.py::test_ask_fixed`、`test_acceptance.py` ACC-001 |
| FR-002 问题理解 / FR-003 问题分类 | `agent/nodes.py::classify`、`domain/intents.py` | `test_qa_graph.py`、ACC-013 |
| FR-004~FR-020 18 类固定问答 | `domain/intents.py`（注册表）+ `neo4j_graph_repository.get_related` | `test_graph_repository.py` 13 项查询、`test_ui.py` 18 类全覆盖 |
| FR-016 食品→亚健康状态（推荐/限制） | `food_disease_limit` / `food_disease_recommend` 两个意图 | `test_domain.py` 10.1 宜忌规则 |
| FR-021 开放式问答 | `agent/nodes.py::open_retrieve`（多查询改写 + RRF） | `test_retrieval.py`、ACC-011 |
| 症状群 → 候选病（能力扩展） | `domain/differential.py` + `agent/nodes.py::differential` | `test_differential.py`、临床用例 A-01/A-02/A-07/A-08 |
| FR-022 多来源综合 | `application/services/evidence_builder.py`（图谱 + 文献） | ACC-015 |
| FR-023 回答可靠性提示 | `domain/services.py`（SupportChecker / HedgeFilter / StatusResolver）+ `verify` 节点 | `test_verify_hedge.py`、ACC-018/020/021 |
| FR-024 自动判断是否查资料 | `agent/graph.py` 路由（闲聊不查、固定类型只查图谱） | ACC-014、ACC-017 |
| FR-025 多次信息查询 | `open_retrieve` 的 `open:retry_broader` 二轮回补 | `test_retrieval.py`、`test_recall_routes.py`（ACC-016 未单独编号） |
| FR-026/027 备用回答 | 节点级兜底 + `AskQuestionUseCase._run` 异常兜底 | `test_fault_tolerance.py`（ACC-022~027 未逐条编号） |
| FR-028/029 重复问题处理 | `memory_cache`（TTL/LRU + SingleFlight） | `test_cache.py`（ACC-024 未单独编号） |
| FR-030 健康检查 | `GET /health` | `test_api.py::test_health` |
| 登录与三角色 RBAC（本期扩展） | `routers/auth.py`、`api/security.py`、`domain/identity.py` | `test_auth.py` |
| 系统管理后台（账号/数据/异常） | `routers/admin.py`、`static/admin.*` | `test_auth.py`、`test_api.py::test_stats` |
| 系统运维台（状态/缓存/索引/探针） | `routers/ops.py`、`static/ops.*` | `test_auth.py::test_maintainer_status_shape` |
| 10.1 宜吃/忌吃判定 | `intents.resolve_eat_intent`；药物问题用 `looks_like_drug_question` 先分流（D1） | `test_domain.py`（含药物/食品反例） |
| 10.2 默认问题处理 | `_rule_based_analysis` + 分类提示词（药物选择优先判 `disease_drug`，D3） | `test_qa_graph.py`、`test_domain.py` |
| 10.3 信息不足 / 10.4 风险提示 | `INSUFFICIENT_NOTE`、`RISK_NOTE`、`DISCLAIMER`；`StatusResolver` 遇缺口措辞降级（D4） | ACC-034/035、`test_domain.py::test_status_resolver_downgrades_gap_answer` |
| 急症兜底（D6） | `RiskAdvisor.EMERGENCY_WORDS` + `finalize` 前置急诊提示 | `test_domain.py`、`test_qa_graph.py::test_finalize_prepends_emergency_note` |
| 12.1~12.6 异常与容错 | 各节点 try/except + 降级状态 | `test_fault_tolerance.py` |
| 13.1~13.3 查询安全 | 非法模式拦截、Cypher 只读 + 参数绑定、配置脱敏 | `test_api.py`、ACC-028/030/031 |
| 14.8 来源可追溯 | `build_citations`（图谱 + 文献文件名/页码/片段） | 前端「参考来源」、ACC-015 |
| 14.13 接口请求/响应 | `AskRequest` / `AskResponse`（含 `body`） | `test_api.py::test_ask_body_excludes_notes` |
| 14.14 健康检查接口 | `GET /health`、`GET /api/v1/health` | `test_api.py` |
| 5.2 / 14.10 咨询人员能力 | 前端工作台 + `/api/v1/capabilities` | `test_ui.py` |

明确排除（需求书第 17 章 / §6.2）：多轮长期记忆、语音输入输出、在线诊断与处方、个性化健康服务、
面向患者的 C 端入口、`contexts/sales_assistant` 业务上下文。

> 需求书把「注册登录与账号体系」「管理/维护管理台」列为范围外，但本期**作为扩展做了**（见上表三行及 §4.7），
> 上一版本此处写成"未实现"属于笔误，已更正。

验收编号说明：需求书共 35 条 ACC，`tests/test_acceptance.py` 覆盖其中 26 条编号；
ACC-022~027 由 `test_fault_tolerance.py` 按场景覆盖、ACC-029 由 `test_analytics.py` 的只读断言覆盖，
均未逐条编号——引用时不要写成"ACC-016 已验收"。
