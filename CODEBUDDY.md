# CODEBUDDY.md

本文件为 AI 助手提供本仓库的工作约定，详细产品说明见 `readme.md`，需求见 `docs/01_杏林大健康智能平台需求规格说明书.md`。

## 项目概览

杏林大健康 AI 问答系统：Neo4j 知识图谱 + Milvus Lite 文献向量检索 + LangGraph 8 节点 Agent + FastAPI。
定位是企业内部健康咨询辅助，输出信息参考，**不做诊断/处方**，不面向 C 端。

- 语言：Python 3.13（Windows，PowerShell）
- 大模型：DeepSeek（OpenAI 兼容，`langchain-openai`）
- 向量模型：本地 `models/paraphrase-multilingual-MiniLM-L12-v2`（384 维，CPU）；BGE-M3 为可选档位
- 向量库：Milvus Lite（本地单文件 `.db`，路径必须纯 ASCII）

## 常用命令

```powershell
# 一键启动（幂等：环境/模型/Neo4j/入库/API 全自动，端口占用自动顺延）
powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1
.\stop.bat                       # 只停 API；加 -IncludeNeo4j 连 Neo4j 一起停

# 手动启动
.venv/Scripts/python.exe main.py # 等价 uvicorn contexts.medical_qa.interfaces.api.app:app --port 8000

# 测试
pytest                            # 全量（约 5~6 分钟，需 Neo4j + 文献库 + LLM）
pytest -m "not integration"       # 仅单元测试（秒级）

# 文献入库
python scripts/ingest_literature.py --reset     # 26 篇 PDF → ~1400 切片，约 80s

# 账号（三角色：consult / admin / maint，首次启动自动建库）
python scripts/manage_users.py list
python scripts/manage_users.py reset admin      # 交互输入新密码，旧会话立即失效

# 质量评测
python scripts/eval_retrieval.py                # 检索 hit@1/MRR/拒答间隙
python scripts/run_clinical_cases.py            # 医务人员视角 49 条临床用例

# 环境自检（退出码 0 就绪 / 20 模型缺失 / 10 配置错误 / 11 缺 LLM Key）
python scripts/preflight.py --fix-model
```

## 目录结构

```
contexts/
├── shared/                      # 共享内核：config（pydantic-settings）、logging、errors
├── medical_qa/                  # 限界上下文①：问答（本期完整实现）
│   ├── domain/                  # 纯领域：entities、value_objects、intents（18 类意图注册表）、
│   │                            #   services（SupportChecker/HedgeFilter/回答组织）、repositories（端口）
│   ├── application/
│   │   ├── agent/               # state / nodes / graph / prompts / memory（短期记忆：追问消解）
│   │   ├── services/            # evidence_builder（图谱+文献融合）、capabilities、
│   │   │                        #   analytics（大盘与资料缺口的纯计算聚合）
│   │   └── use_cases/           # ask_question、ingest_literature
│   ├── infrastructure/          # neo4j_graph_repository、milvus_literature_repository、
│   │                            #   embeddings、llm、pdf_loader、memory_cache、user_store（账号库）、
│   │                            #   activity_store（会话流水）、metrics_store（运营指标）、
│   │                            #   audit_store（权限审计）、gap_store（资料缺口）
│   └── interfaces/
│       ├── api/                 # app.py、schemas、reporting（指标+活动+缺口装配）、
│       │                        #   routers/{qa,ops,meta,auth,admin,activity,report,gaps}、
│       │                        #   security（会话/权限）、incidents（异常）；
│       │                        #   static/（登录页 + 咨询台 + /report 只读报表 + /admin + /ops）
│       ├── container.py         # 组合根：唯一允许 new 基础设施的地方（懒加载单例）
│       └── deps.py              # 鉴权 / 限流依赖
└── sales_assistant/             # 限界上下文②：骨架，仅占位

scripts/    # run.ps1 / start_neo4j.ps1 / stop.ps1 / preflight / ingest / eval / clinical cases
tests/      # 单元 + 集成 + 验收（ACC-001~035）
data/       # pdfs/（26 篇文献）、eval/（检索集、临床用例）
models/     # 本地向量模型（完整目录：config.json + model.safetensors）
```

依赖方向严格单向：`interfaces → application → domain ← infrastructure`。领域层不导入任何框架/DB 库。

## 核心流程（改动前必读）

LangGraph 图在 `application/agent/graph.py`：

```
resolve（多轮追问消解：有上文时才调 LLM，失败降级拼接；不产生证据）
  → guard（非法指令拦截；原话与改写后的问句都要查）
  → classify（LLM 结构化输出；失败降级关键词规则；同时识别症状群）
    ├─ differential（≥2 个症状 → 图谱共现反查 → Top-N 候选病，只用图谱不用文献）
    ├─ fixed_lookup（18 类意图 → Neo4j；主关系空 → 走 open_retrieve 兜底）
    ├─ open_retrieve（多查询改写 → 向量检索 → RRF 融合 → 图谱补充 → 二轮回补）
    ├─ chitchat → END
    └─ reject   → END
  → generate（LLM；失败用确定性模板）
  → verify（SupportChecker 启发式 + LLM 复核，只降级提示不阻断）
      ├─ 通过 → finalize
      └─ 不通过 → revise（按审核意见补检索/重写，只删不增）→ 回到 verify
                  （最多 REACT_MAX_ROUNDS=5；文本没变、无具体意见、证据为空都直接收口）
  → finalize（合规声明、风险提示、长度控制、status 判定）
```

## 不变量（改代码时不要破坏）

- **图谱只读 + 全参数化**：Cypher 不允许拼接用户输入；标签/关系走白名单；代码里不出现 CREATE/DELETE/SET。
- **每个节点内部吞异常**：单点失败不得让整条问答失败，只降级并记录。
- **修订循环只删不增**：`revise` 只能删改被审核点名的断言、用"现有资料未涵盖"兜底，不允许引入新材料里没有的事实；
  停止条件（通过 / 轮次上限 / 文本未变 / 证据为空）必须都保留，否则会在"证据本身不足"的问题上空转。
- **`status` 语义**：`ok/partial/insufficient/degraded/rejected/failed`。合规话术（"未涵盖""建议就医""仅供参考"）要先被 `HedgeFilter` 剔除再校验，不能因为话术被降级；但整段只有话术 → `partial`。
- **错误脱敏**：对外只回 `code + message + trace_id`，不回堆栈/密钥/连接串。
- **密钥只走环境变量**：`contexts/shared/config.py` 是唯一配置入口，禁止硬编码；日志用 `settings.safe_summary()`。
- **Milvus 单进程独占**：`workers=1`；路径必须 ASCII（`Settings` 有 validator 拦截）；索引固定 FLAT + COSINE（HNSW 在 Windows Milvus Lite 会 native crash）。
- **新增 18 类固定问答**：只在 `domain/intents.py` 的 `INTENTS` 注册表追加一条（含 `keywords` 兜底与 `description` 给 LLM），检索/生成链路自动支持。
- **身份与权限**：角色与权限点写在 `domain/identity.py`（`PERMISSIONS` 是唯一事实来源）。
  新增接口必须声明权限点（`Depends(require_permission("..."))`），页面必须走 `page_guard`；
  不要在路由里硬编码 `if role == "admin"`。
- **账号与会话**：`data/security/users.json`（PBKDF2 摘要）与 `secret.key` 已被 `.gitignore` 排除，
  **严禁**把密码、盐、签名密钥写进代码/日志/响应；`UserOut` 只能输出非敏感字段。
- **统计口径**：大盘 = 演示基线 + 真实累加。`metrics_store` 返回值带 `baseline=true` 时，
  页面**必须**写明「含演示基线数据」，不能把基线当成真实流量汇报。
- **报表只读**：`/report` 与 `/api/v1/report/*` 只有 GET，不导入上传/入库/配置用例；
  咨询人员改配置、动知识库必须 403（由 `PERMISSIONS` 保证，不在路由里判角色）。
- **权限审计只追加**：`audit_store` 无删除接口；知识的上传/删除/入库、检索参数变更都要 `_audit(...)`，
  审计写失败只降级，不能让上传或入库失败。
- **资料缺口按账号隔离**：咨询人员只用 `collect_gaps(username)` 看自己的；
  维护人员看全量并用 `gaps.resolve` 归档；同一问题按 `gap_id(归一化文本)` 合并计数。
- **异常记录必须脱敏**：只存 时间/路径/状态/错误码/用户可读文案，不存请求体与堆栈，
  且只在进程内保留最近 200 条。
- **检索参数热更新**（`infrastructure/runtime_config.py`）：只有 `EDITABLE` 白名单里的 6 项可改，
  越界直接 400；写入 `data/config/retrieval.json` 后 `setattr` 到全局 Settings 实例——
  EvidenceBuilder 每次调用都重新读，所以立即生效。改字段时同时更新 `EDITABLE` 与 `.env.example`。
- **文献上传**走原始字节流（`POST /ops/knowledge/upload?filename=...`，不依赖 multipart）：
  必须 `Path(filename).name` 去目录、限 PDF/50MB/同名拒绝；上传不等于入库，入库需人工确认。
- **后台页面结构**：`/admin`、`/ops`、`/report` 都是「左侧 `.console-nav` + 右侧 `.section`」，
  新增面板要同时加 `data-section` 按钮和 `sec-<id>` 区块，`initNav()` 才能切换（切区带淡入动效）。
  顶栏只放 **品牌 + `.btn-back` 返回咨询台 + 当前用户 + 退出**；不要再写「账号 · 数据 · 异常」这类功能罗列副标题。
  左栏底部 `.console-account` 只有 **外观（`data-theme-toggle`，点击循环）+ 账号设置（`data-section="account"`）**，
  一律用 `.nav-item` 样式；跨后台入口由 `console.js` 的 `renderConsoleLinks()` 注入（`/report` 上的管理员补
  「管理后台」、维护人员补「运维台」，`/admin` 上的管理员补「我的报表」；**`/ops` 不放报表入口**，那里有自己的数据面板）。
  **左栏不再有全局刷新**：刷新按钮贴着各面板的 `.section-head`（`/report` 四个、`/ops` 的版本信息一个）。
  退出必须 `window.confirm` 二次确认（`console.js` 的 `bindLogout` 与 `app.js` 的 `#logout` 各一处）。
- **账号设置（个人资料 + 改密）**：三个后台页只放一个空的 `<section id="sec-account" hidden>`，
  内容由 `console.js` 的 `mountAccountSection()` 统一装配——**不要写弹窗**（`password.js` 已删除），
  也不要在各页另开一套按钮。改密 POST `/api/v1/auth/password`（服务端会重签会话，当前登录不掉）；
  个人资料 PATCH `/api/v1/auth/profile`（姓名/电话/邮箱/科室），回填复用 `loadMe()` 的 `/auth/me` 结果。
- **咨询台首页结构**：左栏 `.rail-block#caps` 是**唯一**的问法入口「能问什么」
  （`#capsToggle` / `#capsBody` / `#capsGroups`，状态 `xl:caps:open`，默认收起）：按「常用 + 能力类别」
  分组渲染成 `.example-item` 竖排条目，点一条填进输入框。**不要再单独做「示例问法」模块**（两者内容重叠），
  也不要放回底部输入坞；能力清单（一行一类）已合并到这里，`/report#caps` 保留完整目录。
  左栏后台入口是 `.rail-item` 卡片（标题 + 副标题 + 箭头），不要退回裸链接。
  动效统一走 `styles.css` 末尾的 `page-in` / `rise-in` / `section-in`，并遵守 `prefers-reduced-motion`。
- **主题（亮 / 暗 / 跟随系统）**：颜色**只能**用 `:root` 变量，禁止写死色值——写死的色值在暗色下就是白斑。
  首屏防闪白靠各页面 `<head>` 里的内联脚本先写 `data-theme`，`static/theme.js` 只管切换与记忆（`xl:theme`）。
  **主题切换只保留两个入口**：后台左栏底部一项 `data-theme-toggle`（`console.js` 挂载，点击循环
  跟随系统 → 浅色 → 深色）、登录页一项（`login.js` 挂载）；咨询台左栏**不放**主题/改密按钮，只 `mount(null)`
  沿用已存模式，要改就去「我的后台 → 账号设置」所在的后台。
  hover 背景用 `--hover`（不要拿 `--surface` 当 hover，暗色下会变白块）；
  图表系列色用 `--brand` / `--chart-2`，卡片与弹窗阴影用 `--shadow-card` / `--shadow-modal`，
  SVG 里的 `fill="var(--surface)"` 才算正解（写 `#fff` 的圆点在暗色下是白点）。
- **左栏布局**：可收起（`xl:sidebar:collapsed`，`.app.sidebar-collapsed`）；「新对话」是左栏主按钮，
  顶栏右侧**只保留当前用户与退出**；管理后台/运维台入口在左栏账号区，改密与主题**不在咨询台出现**，
  只通过「我的后台 → 账号设置」进后台改。
- **回答评价**：只有「有用 / 没用」，**服务端幂等**——`MetricsStore.record_vote` 用
  `sha1(账号|session_id|问题)` 去重，重复投票返回 `counted=false` 且不改计数、不改判；
  前端同时用 `xl:votes:<账号>` 记住状态（刷新后仍锁）。没有 `session_id` 时不 dedupe（判不出是不是同一条回答）。
- **回答有误上报**：走独立接口 `POST /api/v1/feedback/report`（`question` + `detail` ≤200 字），
  **不要写进资料缺口**——缺口是「知识没覆盖」，上报是「回答错了」，处理人与统计口径都不同。
  明细进 `metrics_store.record_report`，在 `/report` 统计报表与 `/ops` 问题归集里各有一张表（`#reportTable`）。
  前端用卡片内联说明框，不要用 `window.prompt`。
- **静态资源缓存**：`app.py` 的中间件给 `/static/*` 加 `Cache-Control: no-cache, must-revalidate`，
  浏览器每次带 ETag 回来（没改就 304）。改了前端**不需要**再要求用户硬刷新。
- **历史会话删除**：咨询人员只能删自己的（`POST /api/v1/activity/sessions/delete`，用户名取自会话）；
  管理员看全量并删任意账号（`POST /api/v1/admin/activity/{username}/sessions/delete`），**必须**记
  `history_delete` 审计；不要给咨询人员开"传 username 删别人"的口子。
- **「宜吃/推荐」是两条关系并集**：`do_eat` + `recommand_eat`，用 `Intent.extra_relations` 声明，不要只查一条。
- **饮食意图前的药物分流（D1）**：`_guess_intent_by_keywords` 必须先用 `looks_like_drug_question()`
  判断是不是药物问题，是则跳过 `EAT_INTENT_KEYS` 的打分——否则「吃什么药」「一次吃了 20 片」会被「吃」字
  劫持成宜吃食品。新增药物词请加到 `domain/intents.py` 的 `DRUG_SIGNALS` / `DRUG_SUFFIXES`，
  食品词（山药/药膳）已单独剔除。
- **药物选择归属（D3）**：问「用什么药 / 首选什么药 / 抗生素怎么选」判 `disease_drug`，
  只有问「怎么治 / 治疗方式 / 要不要手术」才判 `disease_cure_way`；分类提示词里有对应规则，
  改 `keywords` 时两边要一起看。
- **急症兜底（D6）**：`RiskAdvisor.EMERGENCY_WORDS` 命中即由 `finalize` 把 `EMERGENCY_NOTE`
  **前置**到回答最前面（与证据是否充分无关），并记 `finalize:emergency_note`。新增红色信号词只改这个元组。
- **状态语义（D4）**：`StatusResolver.resolve(..., answer_text=...)`——正文出现「未涵盖/暂时无法」等
  `GAP_ANSWER_MARKERS` 且 `grounded=False` 时降到 `insufficient`，不能让前端显示「依据充分 + 未涵盖」。
- **混合检索**：向量（余弦阈值 `RETRIEVAL_MIN_SCORE`）+ 关键词（BM25，IDF 覆盖率门槛）
  各算一路 ranking，由 `RRFFuser` 融合；关键词路失败/关停都不得影响问答。
  BM25 索引在首次检索时从库内切片构建并缓存，入库后必须重建（`index_chunks` 已自动置空）。
- **短期记忆只在"读题"阶段用**：前端把当前会话最近 3 轮（≤6 条、每条 ≤300 字）放进
  `AskRequest.history`；服务端 `agent/memory.py` 只在「有上文 + 看着像追问」时把问题改写成独立问句
  （LLM 失败→`上一轮问题；追问：当前问` 拼接），缓存键用**消解后的问题**。
  - 上文**不得作为证据**，回答仍完全来自本次检索；
  - `guard` 必须同时查 `state["raw_question"]`，否则改写会把非法指令洗白；
  - 不落服务端、不跨会话记忆；前端只存本机草稿（`xl:thread:<账号>`）与本机会话镜像
    （`xl:sessions:<账号>`，服务端历史不可用时兜底左栏与回填）。
- **症状群分支**（`domain/differential.py`）：
  - 触发条件：≥2 个症状词，且问题里没有"完整包住症状词"的疾病名（否则按病名走常规检索）；
  - 疾病名遮蔽必须按**区间包含**判断，不能按字替换——图谱有病名"热咳"，会毁掉"发热""咳嗽"；
  - 候选门槛：吻合词数 ≥ 2、吻合率 ≥ 0.6；排序含"常见病先验"，只影响并列；
  - 该分支**不检索文献**（语料是论文，没有症状—疾病对照），回答必须附"候选不代表患病概率"提示。
- **`API_RELOAD` 默认 false**：热重载会在请求中途重建容器导致空证据、误报"依据不足"。
- **静态页面实时读盘、接口要重启进程**：改了 `static/` 刷新即生效，但新增/改动的接口在旧进程里是 404，
  会出现"服务概览正常、统计大盘 404"这种看似矛盾的现象。前端 `apiErrorHint()` 已把 404 翻成
  "服务还是旧版本，请重启"，遇到时先 `stop.bat` 再 `run.ps1`，不要当成路由写错。

## 已知坑

- 8000 端口常被 Docker/Attu 占用 → 用 8001 或设 `API_PORT`。
- Milvus Lite 抢锁：已有服务在跑时另起进程（跑测试、跑入库）会报 `Open local milvus failed`，先 `stop.bat`。
- Windows 下用 curl 传中文 JSON 会解析失败 → 写 UTF-8 文件后 `--data-binary @q.json`。
- `MILVUS_DB_PATH` 默认 `D:/milvus_lite/medical.db`；项目路径含中文（`d:/杏林`）本身没问题，但 DB 文件不能在中文路径。
- 检索阈值 `RETRIEVAL_MIN_SCORE` 默认 0.65（`.env.example` 与 readme 口径；`config.py` 兜底默认 0.55）。**换向量模型必须重跑 `eval_retrieval.py` 重新标定**。
- 2 篇 PDF（冠心病造影、尿酸与 RAS）字体映射缺失，可读率约 78%，检索表现偏弱，需 OCR 才能救。
- 语料是生物医学论文而非大众科普：大众化提问（"感冒有哪些症状"）文献层召回应为空，答案来自图谱，属于预期行为。
- 前端（`interfaces/api/static/`）无 CDN、无构建（原生 JS + 内联 SVG 图表）；页面登录走 Cookie 会话，
  配置了 `API_ACCESS_TOKEN` 时页面内的 fetch 仍需带 Cookie，否则会被 401。

## 测试与验收

- `tests/` 验证代码行为；`data/eval/clinical_cases.json`（49 条）+ `scripts/run_clinical_cases.py` 验证答案是否符合临床预期
  （基线 35/49；D1/D2/D3/D4/D6 已实现、D5/D7 未做，见 `docs/03_医务人员视角测试用例.md`）。
  **该脚本走 HTTP**（默认 `-b http://127.0.0.1:8001`）：跑之前先重启服务加载新代码并核对端口，
  它不会抢 Milvus 锁；抢锁的是 `pytest`/入库脚本这类进程内调用。
- 需求覆盖矩阵在 `readme.md` §10，验收用例编号 ACC-001~035 对应 `tests/test_acceptance.py`（实际覆盖 26 条，
  ACC-022~027/029 由别的测试文件按场景覆盖、未逐条编号，引用时别说成"已验收"）。
- 写断言词时需排除问题自带的词与"未涵盖/医生/资料"等拒答词，否则拒答会被误判为通过（历史上假通过 17 条）。
