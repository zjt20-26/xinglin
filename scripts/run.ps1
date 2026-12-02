# 杏林大健康智能平台 —— 一键启动
#
# 流程（每步幂等，已完成的自动跳过）：
#   0. 若服务已在运行，直接打开浏览器返回
#   1. 准备 Python 环境（虚拟环境 + 依赖）
#   2. 准备配置与向量模型（.env / models/，缺就自动补）
#   3. 拉起依赖（Neo4j）
#   4. 检查向量库，为空则自动入库
#   5. 启动 API 服务并打开浏览器
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1
#   powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Port 8011 -NoBrowser
#   powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1 -SkipNeo4j -SkipIngest
#   powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1 -InstallOnly
#
# 停止：在本窗口按 Ctrl+C（Neo4j 会保持运行，如需一起停用 .\scripts\stop.ps1 -IncludeNeo4j）

param(
    [int]$Port = 0,
    [switch]$SkipNeo4j,
    [switch]$SkipIngest,
    [switch]$NoBrowser,
    [switch]$InstallOnly
)

$ErrorActionPreference = "Stop"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }
try { $OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }
$ProgressPreference = "SilentlyContinue"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Venv = Join-Path $Root ".venv"
$VenvPy = Join-Path $Venv "Scripts\python.exe"
$LogDir = Join-Path $Root "logs"
$EnvFile = Join-Path $Root ".env"

function Write-Step([string]$n, [string]$msg) {
    Write-Host ""
    Write-Host "[$n] $msg" -ForegroundColor Cyan
}
function Write-Ok([string]$msg) { Write-Host "    OK  $msg" -ForegroundColor Green }
function Write-Note([string]$msg) { Write-Host "    --  $msg" -ForegroundColor DarkGray }
function Write-Warn2([string]$msg) { Write-Host "    !!  $msg" -ForegroundColor Yellow }
function Write-Fail([string]$msg) { Write-Host "    XX  $msg" -ForegroundColor Red }

function Test-Port {
    param([int]$P, [string]$TargetHost = "127.0.0.1", [int]$TimeoutMs = 700)
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $iar = $client.BeginConnect($TargetHost, $P, $null, $null)
        if (-not $iar.AsyncWaitHandle.WaitOne($TimeoutMs)) { return $false }
        $client.EndConnect($iar)
        return $true
    } catch {
        return $false
    } finally {
        try { $client.Close() } catch { }
    }
}

function Get-FreePort {
    param([int]$Preferred)
    $candidates = @()
    if ($Preferred -gt 0) { $candidates += $Preferred }
    $candidates += (8000..8099)
    foreach ($p in ($candidates | Select-Object -Unique)) {
        if (-not (Test-Port -P $p)) { return $p }
    }
    return 0
}

# 该端口上是不是"我们自己的服务"（用 openapi.json 判别，避开 Docker 等同端口程序）
function Test-IsOurService {
    param([int]$P)
    if (-not (Test-Port -P $P)) { return $false }
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$P/openapi.json" -UseBasicParsing -TimeoutSec 3
        if ($resp.StatusCode -eq 200 -and $resp.Content -match '"openapi"' -and $resp.Content -match "ask") {
            return $true
        }
    } catch { }
    return $false
}

function Open-Docs {
    param([string]$Url)
    if ($NoBrowser) { return }
    # 延迟 6 秒再开，避免浏览器抢在服务就绪前刷新
    $cmd = "Start-Sleep -Seconds 6; [System.Diagnostics.Process]::Start('$Url')"
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = "powershell.exe"
    $psi.Arguments = "-NoProfile -WindowStyle Hidden -Command " + '"' + $cmd + '"'
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    [System.Diagnostics.Process]::Start($psi) | Out-Null
}

Write-Host ""
Write-Host "==============================================" -ForegroundColor Cyan
Write-Host "  杏林大健康 AI 问答系统 · 一键启动" -ForegroundColor Cyan
Write-Host "==============================================" -ForegroundColor Cyan
Write-Host "  项目目录: $Root"

# ---------------------------------------------------------------- .env 与端口
if (-not (Test-Path $EnvFile)) {
    if (Test-Path (Join-Path $Root ".env.example")) {
        Copy-Item (Join-Path $Root ".env.example") $EnvFile
        Write-Warn2 "已从 .env.example 生成 .env，请填写 LLM_API_KEY 后重跑"
    } else {
        Write-Fail "缺少 .env 与 .env.example，无法启动"
        exit 1
    }
}

$preferred = $Port
if ($preferred -le 0) {
    $line = Select-String -Path $EnvFile -Pattern "^\s*API_PORT\s*=\s*(\d+)" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($line) { $preferred = [int]$line.Matches[0].Groups[1].Value } else { $preferred = 8000 }
}

# 服务已经在跑：别重复启动（milvus-lite 是单进程独占文件，启第二个会抢锁失败）
# 先看上次启动留下的运行标记，再退化到端口探测（端口可能因占用被顺延过）
$Marker = Join-Path $LogDir "server.json"
$runningPort = 0
if (Test-Path $Marker) {
    try { $runningPort = [int](Get-Content $Marker -Raw -ErrorAction Stop | ConvertFrom-Json).port } catch { $runningPort = 0 }
}
if (-not ($runningPort -gt 0 -and (Test-IsOurService -P $runningPort))) {
    $runningPort = 0
    if (Test-IsOurService -P $preferred) {
        $runningPort = $preferred
    } else {
        foreach ($p in (8000..8010)) {
            if ($p -ne $preferred -and (Test-IsOurService -P $p)) { $runningPort = $p; break }
        }
    }
}

if ($runningPort -gt 0) {
    $runningUrl = "http://127.0.0.1:$runningPort/"
    $runningDocs = "http://127.0.0.1:$runningPort/docs"
    Write-Host ""
    Write-Ok "服务已在 $runningPort 端口运行，无需重复启动"
    Write-Host ""
    Write-Host "  问答界面: $runningUrl" -ForegroundColor Green
    Write-Host "  接口文档: $runningDocs" -ForegroundColor DarkGray
    Write-Host "  停止服务: 关闭原窗口，或运行 stop.bat" -ForegroundColor DarkGray
    Open-Docs -Url $runningUrl
    exit 0
}

# ---------------------------------------------------------------- 1. Python 环境
Write-Step "1/5" "检查 Python 环境与依赖"

if (Test-Path $VenvPy) {
    Write-Ok "虚拟环境已存在"
} else {
    Write-Note "未发现虚拟环境，正在创建 .venv ..."
    $sysPython = $null
    foreach ($cmd in @("py", "python")) {
        $exe = Get-Command $cmd -ErrorAction SilentlyContinue
        if (-not $exe) { continue }
        if ($cmd -eq "py") {
            $ver = & py -3 -c "import sys;print(sys.version_info[0])" 2>$null
            if ($ver -eq "3") { $sysPython = @("py", "-3"); break }
        } else {
            $ver = & python -c "import sys;print(sys.version_info[0])" 2>$null
            if ($ver -eq "3") { $sysPython = @("python", ""); break }
        }
    }
    if (-not $sysPython) {
        Write-Fail "未找到 Python 3，请先安装 Python 3.10+ 并勾选 Add to PATH"
        exit 1
    }
    if ($sysPython[1]) {
        & $sysPython[0] $sysPython[1] -m venv $Venv
    } else {
        & $sysPython[0] -m venv $Venv
    }
    if (-not (Test-Path $VenvPy)) { Write-Fail "创建虚拟环境失败"; exit 1 }
    Write-Ok "虚拟环境已创建"
}

$depsMark = Join-Path $Venv ".deps_ok"
$depsOk = $false
if (Test-Path $depsMark) {
    $depsOk = $true
} else {
    & $VenvPy -c "import fastapi,uvicorn,langgraph,pymilvus,sentence_transformers,neo4j,pypdf,pydantic_settings" 2>$null
    if ($LASTEXITCODE -eq 0) { $depsOk = $true }
}
if (-not $depsOk) {
    Write-Note "依赖不完整，开始安装（首次约 3-8 分钟，请耐心等待）..."
    & $VenvPy -m pip install -q --upgrade pip
    & $VenvPy -m pip install -r (Join-Path $Root "requirements.txt")
    if ($LASTEXITCODE -ne 0) { Write-Fail "依赖安装失败，请检查网络（可设置 PIP_INDEX_URL 换源）"; exit 1 }
    & $VenvPy -c "import fastapi,uvicorn,langgraph,pymilvus,sentence_transformers,neo4j,pypdf,pydantic_settings"
    if ($LASTEXITCODE -eq 0) { Set-Content -Path $depsMark -Value (Get-Date).ToString("s") -Encoding ascii }
    Write-Ok "依赖安装完成"
} else {
    Write-Ok "依赖齐全"
}

$py = $VenvPy

# ---------------------------------------------------------------- 2. 配置与模型
Write-Step "2/5" "检查配置与向量模型"

$modelDir = Join-Path $Root "models"
if (-not (Test-Path $modelDir)) { New-Item -ItemType Directory -Force -Path $modelDir | Out-Null }

& $py -u (Join-Path $Root "scripts\preflight.py") --fix-model --skip-neo4j --skip-index
$code = $LASTEXITCODE
if ($code -eq 20) { Write-Fail "向量模型缺失且自动补齐失败，请手动把模型放入 models\ 目录"; exit 1 }
elseif ($code -eq 10) { Write-Fail "配置有误，请检查 .env"; exit 1 }
elseif ($code -eq 11) { Write-Warn2 "未配置 LLM_API_KEY，问答将降级为纯检索模式" }

if ($InstallOnly) {
    Write-Host ""
    Write-Host "环境准备完成（-InstallOnly 到此结束）。" -ForegroundColor Green
    exit 0
}

# ---------------------------------------------------------------- 3. Neo4j
Write-Step "3/5" "检查图数据库 Neo4j (bolt 7687)"

if ($SkipNeo4j) {
    Write-Note "已跳过（-SkipNeo4j）"
} elseif (Test-Port -P 7687) {
    Write-Ok "Neo4j 已在运行"
} else {
    Write-Note "Neo4j 未启动，正在后台拉起..."
    $starter = Join-Path $Root "scripts\start_neo4j.ps1"
    & $starter -WaitSeconds 200
    if ($LASTEXITCODE -ne 0 -or -not (Test-Port -P 7687)) {
        Write-Fail "Neo4j 启动失败"
        Write-Host "    排查：① Neo4j Desktop 里是否已有 DBMS 实例；② 手动执行 scripts\start_neo4j.ps1 看报错" -ForegroundColor Yellow
        Write-Host "    临时绕过：加 -SkipNeo4j 参数，只用文献检索（功能受限）" -ForegroundColor Yellow
        exit 1
    }
    Write-Ok "Neo4j 已就绪"
}

# ---------------------------------------------------------------- 4. 向量库
Write-Step "4/5" "检查向量库 Milvus Lite"

$jsonOut = & $py -u (Join-Path $Root "scripts\preflight.py") --json 2>$null
$pf = $null
try { $pf = ($jsonOut | Select-Object -Last 1) | ConvertFrom-Json } catch { $pf = $null }

$chunkCount = -1
if ($pf -and $pf.checks.milvus -and ($null -ne $pf.checks.milvus.count)) {
    $chunkCount = [int]$pf.checks.milvus.count
}

if ($chunkCount -gt 0) {
    Write-Ok "已有 $chunkCount 条文献切片"
} elseif ($chunkCount -eq 0) {
    if ($SkipIngest) {
        Write-Warn2 "向量库为空，已指定 -SkipIngest，本次只在图谱范围内作答"
    } else {
        $pdfCount = (Get-ChildItem (Join-Path $Root "data\pdfs") -Filter *.pdf -ErrorAction SilentlyContinue | Measure-Object).Count
        if ($pdfCount -eq 0) {
            Write-Warn2 "data\pdfs 下没有 PDF，跳过入库"
        } else {
            Write-Note "向量库为空，开始入库 $pdfCount 篇 PDF（约 1-2 分钟）..."
            & $py -u (Join-Path $Root "scripts\ingest_literature.py") --reset
            if ($LASTEXITCODE -ne 0) { Write-Fail "文献入库失败，将只用图谱作答" }
            else { Write-Ok "文献入库完成" }
        }
    }
} else {
    Write-Warn2 "读不到向量库统计（可能被其它进程占用），跳过入库检查"
    Write-Note "若确认库是空的，先关掉占用进程，再执行: $py scripts\ingest_literature.py --reset"
}

# ---------------------------------------------------------------- 5. 启动 API
Write-Step "5/5" "启动 API 服务"

$usePort = Get-FreePort -Preferred $preferred
if ($usePort -eq 0) { Write-Fail "8000-8099 端口全部被占用"; exit 1 }
if ($usePort -ne $preferred) {
    Write-Warn2 "端口 $preferred 被其它程序占用（本机 Docker 常占 8000），改用 $usePort"
}

$env:API_PORT = "$usePort"
$env:API_HOST = "127.0.0.1"
$url = "http://127.0.0.1:$usePort/"
$docsUrl = "http://127.0.0.1:$usePort/docs"

# 记下运行标记，方便下次一键启动识别“已在运行”与 stop 脚本定位端口
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Force -Path $LogDir | Out-Null }
$markerBody = [ordered]@{
    port       = $usePort
    pid        = $PID
    started_at = (Get-Date).ToString("s")
} | ConvertTo-Json -Compress
Set-Content -Path $Marker -Value $markerBody -Encoding utf8

Write-Host ""
Write-Host "==============================================" -ForegroundColor Green
Write-Host "  问答界面: $url" -ForegroundColor Green
Write-Host "  接口文档: $docsUrl" -ForegroundColor Green
Write-Host "  健康检查: http://127.0.0.1:$usePort/health" -ForegroundColor Green
Write-Host "  停止服务: 在本窗口按 Ctrl+C" -ForegroundColor Green
Write-Host "==============================================" -ForegroundColor Green
Write-Host ""

Open-Docs -Url $url

try {
    & $py -m uvicorn contexts.medical_qa.interfaces.api.app:app --host 127.0.0.1 --port $usePort --log-level info
} finally {
    # 正常停止（Ctrl+C）或被回收时清掉运行标记，避免下次误判“已在运行”
    if (Test-Path $Marker) { Remove-Item $Marker -Force -ErrorAction SilentlyContinue }
}
