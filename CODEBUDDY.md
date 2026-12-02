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
│   │   ├── agent/               # state / nodes / graph / prompts（LangGraph）
│   │   ├── services/            # evidence_builder（图谱+文献融合）、capabilities
│   │   └── use_cases/           # ask_question、ingest_literature
│   ├── infrastructure/          # neo4j_graph_repository、milvus_literature_repository、
│   │                            #   embeddings、llm、pdf_loader、memory_cache
│   └── interfaces/
│       ├── api/                 # app.py、schemas、routers/{qa,ops,meta}、static/（原生 HTML/CSS/JS）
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
guard（非法指令拦截）
  → classify（LLM 结构化输出；失败降级关键词规则）
    ├─ fixed_lookup（18 类意图 → Neo4j；主关系空 → 走 open_retrieve 兜底）
    ├─ open_retrieve（多查询改写 → 向量检索 → RRF 融合 → 图谱补充 → 二轮回补）
    ├─ chitchat → END
    └─ reject   → END
  → generate（LLM；失败用确定性模板）
  → verify（SupportChecker 启发式 + LLM 复核，只降级提示不阻断）
  → finalize（合规声明、风险提示、长度控制、status 判定）
```

## 不变量（改代码时不要破坏）

- **图谱只读 + 全参数化**：Cypher 不允许拼接用户输入；标签/关系走白名单；代码里不出现 CREATE/DELETE/SET。
- **每个节点内部吞异常**：单点失败不得让整条问答失败，只降级并记录。
- **`status` 语义**：`ok/partial/insufficient/degraded/rejected/failed`。合规话术（"未涵盖""建议就医""仅供参考"）要先被 `HedgeFilter` 剔除再校验，不能因为话术被降级；但整段只有话术 → `partial`。
- **错误脱敏**：对外只回 `code + message + trace_id`，不回堆栈/密钥/连接串。
- **密钥只走环境变量**：`contexts/shared/config.py` 是唯一配置入口，禁止硬编码；日志用 `settings.safe_summary()`。
- **Milvus 单进程独占**：`workers=1`；路径必须 ASCII（`Settings` 有 validator 拦截）；索引固定 FLAT + COSINE（HNSW 在 Windows Milvus Lite 会 native crash）。
- **新增 18 类固定问答**：只在 `domain/intents.py` 的 `INTENTS` 注册表追加一条（含 `keywords` 兜底与 `description` 给 LLM），检索/生成链路自动支持。
- **「宜吃/推荐」是两条关系并集**：`do_eat` + `recommand_eat`，用 `Intent.extra_relations` 声明，不要只查一条。
- **`API_RELOAD` 默认 false**：热重载会在请求中途重建容器导致空证据、误报"依据不足"。

## 已知坑

- 8000 端口常被 Docker/Attu 占用 → 用 8001 或设 `API_PORT`。
- Milvus Lite 抢锁：已有服务在跑时另起进程（跑测试、跑入库）会报 `Open local milvus failed`，先 `stop.bat`。
- Windows 下用 curl 传中文 JSON 会解析失败 → 写 UTF-8 文件后 `--data-binary @q.json`。
- `MILVUS_DB_PATH` 默认 `D:/milvus_lite/medical.db`；项目路径含中文（`d:/杏林`）本身没问题，但 DB 文件不能在中文路径。
- 检索阈值 `RETRIEVAL_MIN_SCORE` 默认 0.65（`.env.example` 与 readme 口径；`config.py` 兜底默认 0.55）。**换向量模型必须重跑 `eval_retrieval.py` 重新标定**。
- 2 篇 PDF（冠心病造影、尿酸与 RAS）字体映射缺失，可读率约 78%，检索表现偏弱，需 OCR 才能救。
- 语料是生物医学论文而非大众科普：大众化提问（"感冒有哪些症状"）文献层召回应为空，答案来自图谱，属于预期行为。
- 前端（`interfaces/api/static/`）无登录、无 CDN、无构建；配置了 `API_ACCESS_TOKEN` 后页面调用会被 401。

## 测试与验收

- `tests/` 验证代码行为；`data/eval/clinical_cases.json`（49 条）+ `scripts/run_clinical_cases.py` 验证答案是否符合临床预期（当前基线 32/49，D1~D7 缺陷见 `docs/03_医务人员视角测试用例.md`）。
- 需求覆盖矩阵在 `readme.md` §10，验收用例编号 ACC-001~035 对应 `tests/test_acceptance.py`。
- 写断言词时需排除问题自带的词与"未涵盖/医生/资料"等拒答词，否则拒答会被误判为通过（历史上假通过 17 条）。
