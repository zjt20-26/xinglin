# 停止本项目的服务
#
# 默认只停 API（python 进程），Neo4j 保持运行（数据库习惯常驻，重启代价高）。
# 需要连 Neo4j 一起停：  .\scripts\stop.ps1 -IncludeNeo4j
#
# 用法：powershell -ExecutionPolicy Bypass -File .\scripts\stop.ps1

param(
    [int]$Port = 0,
    [switch]$IncludeNeo4j
)

$ErrorActionPreference = "Continue"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Get-ListenerPid {
    param([int]$P)
    $conn = Get-NetTCPConnection -State Listen -LocalPort $P -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($conn) { return [int]$conn.OwningProcess }
    return 0
}

function Stop-ByPid {
    param([int]$ProcId, [string]$Label)
    if ($ProcId -le 0) { return $false }
    $proc = Get-Process -Id $ProcId -ErrorAction SilentlyContinue
    if (-not $proc) { return $false }
    Write-Host "  停止 $Label (PID $ProcId / $($proc.ProcessName)) ..." -NoNewline
    try {
        Stop-Process -Id $ProcId -Force -ErrorAction Stop
        Write-Host " 已停止" -ForegroundColor Green
        return $true
    } catch {
        Write-Host " 失败: $($_.Exception.Message)" -ForegroundColor Red
        return $false
    }
}

# ---- 1. 找 API 端口：显式传入 > 运行标记 > .env > 8000..8010 ----
$candidates = @()
if ($Port -gt 0) {
    $candidates += $Port
} else {
    $marker = Join-Path $Root "logs\server.json"
    if (Test-Path $marker) {
        try {
            $mp = [int](Get-Content $marker -Raw -ErrorAction Stop | ConvertFrom-Json).port
            if ($mp -gt 0) { $candidates += $mp }
        } catch { }
    }
    $envFile = Join-Path $Root ".env"
    if (Test-Path $envFile) {
        $line = Select-String -Path $envFile -Pattern "^\s*API_PORT\s*=\s*(\d+)" | Select-Object -First 1
        if ($line) { $candidates += [int]$line.Matches[0].Groups[1].Value }
    }
    $candidates += (8000..8010)
}

$stopped = $false
foreach ($p in ($candidates | Select-Object -Unique)) {
    $procId = Get-ListenerPid -P $p
    if ($procId -le 0) { continue }
    $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue
    # 只停 python/uvicorn，避免误伤 Docker 等其它程序
    if ($proc -and ($proc.ProcessName -match "python|uvicorn")) {
        if (Stop-ByPid -ProcId $procId -Label "API 服务(:$p)") { $stopped = $true }
    } else {
        Write-Host "  端口 $p 被 $($proc.ProcessName) 占用，但不像本项目服务，跳过" -ForegroundColor Yellow
    }
}
if (-not $stopped) { Write-Host "  未发现运行中的 API 服务" -ForegroundColor DarkGray }

# ---- 2. Neo4j（可选） ----
if ($IncludeNeo4j) {
    $neoPid = Get-ListenerPid -P 7687
    if ($neoPid -gt 0) {
        $proc = Get-Process -Id $neoPid -ErrorAction SilentlyContinue
        if ($proc -and $proc.ProcessName -eq "java") {
            Write-Host "  注意：将强制结束 Neo4j（数据为只读使用，风险低但非优雅关闭）" -ForegroundColor Yellow
            Stop-ByPid -ProcId $neoPid -Label "Neo4j(:7687)" | Out-Null
        }
    } else {
        Write-Host "  Neo4j 未在运行" -ForegroundColor DarkGray
    }
} else {
    Write-Host "  Neo4j 保持运行（如需停止加 -IncludeNeo4j）" -ForegroundColor DarkGray
}

# ---- 3. 清理运行标记 ----
if ($stopped) {
    $marker = Join-Path $Root "logs\server.json"
    if (Test-Path $marker) { Remove-Item $marker -Force -ErrorAction SilentlyContinue }
}

Write-Host ""
Write-Host "完成。" -ForegroundColor Green
