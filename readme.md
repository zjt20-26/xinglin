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
  → classify（意图识别：LLM 结构化输出，失败降级为关键词规则）
    ├─ fixed_lookup（18 类固定问答 → 图谱 → 空则文献兜底）
    ├─ open_retrieve（多查询改写 + 向量检索 + RRF 融合 + 图谱补充）
    ├─ chitchat（直接回答，不查资料）
    └─ reject（拒绝）
  → generate（LLM 生成；失败用确定性模板）
  → verify（依据校验：启发式 + LLM 复核；复核只做降级提示、不阻断，且限定/免责话术豁免）
  → finalize（合规声明、风险提示、长度控制、状态判定）
```

**关于 `status`（12.5 放宽口径）**：回答里常见的"现有资料未涵盖……""建议咨询专业医生""仅供参考"等
合规话术本身不是事实断言，`HedgeFilter`（`domain/services.py`）会先把这些子句剔除，只用剩下的断言
去比对证据与做 LLM 复核；校验器若把话术列为"无依据"，也会被豁免，不会把正常回答降级成 `partial`。
若整段回答只有话术（等价于拒绝作答），仍判 `partial`——与措辞无关，不会因换个说法而状态漂移。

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

- **问答界面**：<http://127.0.0.1:8000/>（咨询人员日常使用）
- Swagger：<http://127.0.0.1:8000/docs>
- 健康检查：`GET /health`（始终 200，用 body 里的 `service` 判断状态）
- 能力目录：`GET /api/v1/capabilities`（18 类固定问答 + 示例问法 + 知识规模）

```bash
curl -X POST http://127.0.0.1:8000/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"感冒有哪些症状？"}'
```

响应字段：`answer`（全文）、`body`（正文，不含提示与合规声明，便于前端排版）、
`status`（ok/partial/insufficient/degraded/rejected/failed）、`intents`、
`citations`（图谱/文献来源）、`caveats`、`degraded`、`cached`、`trace_id`、`elapsed`。

> Windows 下用 curl 传中文时，建议把 JSON 写入 UTF-8 文件再 `--data-binary @q.json`，
> 否则 Git Bash 的编码转换会让服务端报 `There was an error parsing the body`。

### 4.4 管理端

| 接口 | 说明 |
| --- | --- |
| `POST /api/v1/admin/ingest` | 触发文献入库（`{"reset":true}` 重建） |
| `GET /api/v1/admin/stats` | 图谱实体数 / 文献切片数 |

配置了 `API_ACCESS_TOKEN` 时，以上接口与 `/api/v1/ask` 需带 `X-API-Token` 头。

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

- **左栏**：品牌、服务状态、按主体分组的能力清单（点条目即把示例问法填进输入框）、最近提问（localStorage，最多 12 条）。
- **顶栏**：依赖状态、知识规模（亚健康状态数 / 文献片段数）、`新会话`。
- **回答卡片**：状态徽标（依据充分 / 部分依据 / 依据不足 / 降级回答 / 已拒绝）、意图名、
  正文、提示区（黄色左边线，对应 `caveats`）、`参考来源 N 条`可展开、耗时、复制回答。
- **输入区**：Enter 发送、Shift + Enter 换行、最多 500 字、自动增高；失败时卡片内给出可读原因并可一键重问。

几个使用细节：

| 操作 | 说明 |
| --- | --- |
| `/?q=问题` | 直接带问题打开（方便把某个问题发给同事，也方便自测） |
| 左栏能力条目 | 只填入示例问法，不自动发送，避免误触产生调用 |
| `新会话` | 清空当前对话，历史记录保留 |
| 窄屏（≤920px） | 左栏收起，仅保留顶栏状态与对话区 |

> 界面不做登录：需求 6.2 / 17 明确本版本不含用户账号体系。若部署到公网，按 13.4 配置
> `API_ACCESS_TOKEN`，此时需由调用方携带 `X-API-Token`（当前页面未内置凭证输入）。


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

基线：32/49 通过。关系型问题（检查/饮食/科室）基本全过，判断型问题（鉴别/用药方案/特殊人群）
基本全挂——这是**知识结构**决定的，不是代码 bug。已定位 7 项缺陷（D1~D7），其中 4 项不改知识库即可修。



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
- 会话无多轮长期记忆（需求明确排除），每次提问独立处理。
- 回答缓存为进程内实现，重启即失效；多实例部署需替换为 Redis（`AnswerCache` 端口已抽象）。
- 前端未内置凭证输入：配置 `API_ACCESS_TOKEN` 后页面调用 `/api/v1/ask` 会被 401 拒绝，
  需由网关/反向代理注入 `X-API-Token`，否则只能在内网无 token 模式下使用。

---

## 10. 需求覆盖（本期范围：咨询人员）

本期只实现**咨询人员**一个角色；系统管理员（14.11）与系统维护人员（14.12）的界面与角色化权限
不在本期，运维用的 `POST /api/v1/admin/ingest`、`GET /api/v1/admin/stats` 仍保留为接口层能力
（需 token），但前端不暴露。

| 需求条款 | 实现位置 | 验收方式 |
| --- | --- | --- |
| FR-001 自然语言提问 | `interfaces/api/routers/qa.py` + `app.js` | `test_api.py::test_ask_fixed`、`test_acceptance.py` ACC-001 |
| FR-002 问题理解 / FR-003 问题分类 | `agent/nodes.py::classify`、`domain/intents.py` | `test_qa_graph.py`、ACC-013 |
| FR-004~FR-020 18 类固定问答 | `domain/intents.py`（注册表）+ `neo4j_graph_repository.get_related` | `test_graph_repository.py` 13 项查询、`test_ui.py` 18 类全覆盖 |
| FR-016 食品→亚健康状态（推荐/限制） | `food_disease_limit` / `food_disease_recommend` 两个意图 | `test_domain.py` 10.1 宜忌规则 |
| FR-021 开放式问答 | `agent/nodes.py::open_retrieve`（多查询改写 + RRF） | `test_retrieval.py`、ACC-011 |
| FR-022 多来源综合 | `services/evidence_builder.py`（图谱 + 文献） | ACC-015 |
| FR-023 回答可靠性提示 | `domain/services.py`（SupportChecker / HedgeFilter）+ `verify` 节点 | `test_verify_hedge.py`、ACC-018~021 |
| FR-024 自动判断是否查资料 | `agent/graph.py` 路由（闲聊不查、固定类型只查图谱） | ACC-014、ACC-017 |
| FR-025 多次信息查询 | `open_retrieve` 的 `open:retry_broader` 二轮回补 | ACC-016 |
| FR-026/027 备用回答 | 节点级兜底 + `AskQuestionUseCase._run` 异常兜底 | `test_fault_tolerance.py`、ACC-012/023/025 |
| FR-028/029 重复问题处理 | `memory_cache`（TTL/LRU + SingleFlight） | `test_cache.py`、ACC-024 |
| FR-030 健康检查 | `GET /health` | `test_api.py::test_health` |
| 10.1 宜吃/忌吃判定 | `intents.resolve_eat_intent` | `test_domain.py` |
| 10.2 默认问题处理 | `_rule_based_analysis` + 分类提示词 | `test_qa_graph.py` |
| 10.3 信息不足 / 10.4 风险提示 | `INSUFFICIENT_NOTE`、`RISK_NOTE`、`DISCLAIMER` | ACC-019/034/035 |
| 12.1~12.6 异常与容错 | 各节点 try/except + 降级状态 | `test_fault_tolerance.py` |
| 13.1~13.3 查询安全 | 非法模式拦截、Cypher 只读 + 参数绑定、配置脱敏 | `test_api.py`、ACC-028~031 |
| 14.8 来源可追溯 | `build_citations`（图谱 + 文献文件名/页码/片段） | 前端「参考来源」、ACC-015 |
| 14.13 接口请求/响应 | `AskRequest` / `AskResponse`（含 `body`） | `test_api.py::test_ask_body_excludes_notes` |
| 14.14 健康检查接口 | `GET /health`、`GET /api/v1/health` | `test_api.py` |
| 5.2 / 14.10 咨询人员能力 | 前端工作台 + `/api/v1/capabilities` | `test_ui.py` |

未实现（明确排除）：用户注册登录与账号体系（第 17 章）、多轮长期记忆、语音输入输出、
在线诊断与处方、管理员/维护人员管理台。
