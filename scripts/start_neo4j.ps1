# 后台启动本机 Neo4j Desktop 的 DBMS 实例（可反复执行，端口已开则直接返回）
#
# 为什么不用 bin\neo4j.ps1：
#   1) Desktop 自带脚本在本机报 "已添加了具有相同键的项"（PowerShell 封装 bug）；
#   2) Start-Process + 输出重定向在 PS 5.1 下遇到 HTTPS_PROXY/https_proxy 同时存在会崩。
# 这里改用 .NET Process 调 cmd 做输出重定向，进程完全脱离当前会话，关窗口不影响数据库。
#
# 用法：
#   powershell -ExecutionPolicy Bypass -File .\scripts\start_neo4j.ps1
#   ... -WaitSeconds 240     # 自定义等待就绪时间
#
# 停止：.\scripts\stop.ps1 -IncludeNeo4j（或在 Neo4j Browser 执行 :server shutdown）

param(
    [int]$WaitSeconds = 180,
    [int]$Port = 7687
)

$ErrorActionPreference = "Stop"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

$Root = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $Root "logs"
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Force -Path $LogDir | Out-Null }
$LogFile = Join-Path $LogDir "neo4j_console.log"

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

if (Test-Port -P $Port) {
    Write-Host "Neo4j 已在运行（端口 $Port 已监听），无需重复启动" -ForegroundColor Green
    exit 0
}

# ---- 定位 DBMS 实例 ----
$dbmsRoot = Join-Path $env:USERPROFILE ".Neo4jDesktop2\Data\dbmss"
if (-not (Test-Path $dbmsRoot)) {
    Write-Host "未找到 Neo4j Desktop 数据目录: $dbmsRoot" -ForegroundColor Red
    Write-Host "请先用 Neo4j Desktop 创建并启动一次数据库实例" -ForegroundColor Yellow
    exit 1
}
$dbms = Get-ChildItem $dbmsRoot -Directory -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $dbms) {
    Write-Host "未找到 DBMS 实例，请先在 Neo4j Desktop 中创建并启动一次" -ForegroundColor Red
    exit 1
}
$home_ = $dbms.FullName

# ---- 定位 JRE（Neo4j 2025+ 需 JDK 17/21+，系统自带 Java 8 不可用）----
$jreRoot = Join-Path $env:USERPROFILE ".Neo4jDesktop2\Cache\runtime"
$jre = $null
if (Test-Path $jreRoot) {
    $jre = Get-ChildItem $jreRoot -Directory | Where-Object { $_.Name -like "zulu2*" } | Sort-Object Name -Descending | Select-Object -First 1
    if (-not $jre) { $jre = Get-ChildItem $jreRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1 }
}
if (-not $jre) {
    Write-Host "未找到 Neo4j Desktop 自带的 JRE: $jreRoot" -ForegroundColor Red
    exit 1
}
$java = Join-Path $jre.FullName "bin\java.exe"
if (-not (Test-Path $java)) {
    Write-Host "JRE 不可用: $java" -ForegroundColor Red
    exit 1
}

$tmp = Join-Path $home_ "data\tmp"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

Write-Host "DBMS : $home_"
Write-Host "JRE  : $($jre.Name)"
Write-Host "日志 : $LogFile"

# ---- 用 cmd 做输出重定向，进程脱离当前 PowerShell ----
$inner = '""' + $java + '" -cp "' + $home_ + '\lib\*" -Dfile.encoding=UTF-8' +
         ' -Djava.io.tmpdir="' + $tmp + '" -Dneo4j.home="' + $home_ + '"' +
         ' org.neo4j.server.startup.Neo4jCommand console > "' + $LogFile + '" 2>&1"'

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = Join-Path $env:SystemRoot "System32\cmd.exe"
$psi.Arguments = "/c " + $inner
$psi.WorkingDirectory = $home_
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $true
# 用当前进程的环境变量传递（子进程继承），比 ProcessStartInfo.EnvironmentVariables 兼容性更好
$env:NEO4J_HOME = $home_
$env:NEO4J_CONF = (Join-Path $home_ "conf")

try {
    $proc = [System.Diagnostics.Process]::Start($psi)
} catch {
    Write-Host "启动进程失败: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
Write-Host "已在后台启动（PID $($proc.Id)），等待 Bolt 端口 $Port 就绪..." -NoNewline

$deadline = (Get-Date).AddSeconds($WaitSeconds)
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 2
    Write-Host "." -NoNewline
    if (Test-Port -P $Port) { break }
    if ($proc.HasExited) { break }
}

if (Test-Port -P $Port) {
    Write-Host ""
    Write-Host "Neo4j 已就绪：bolt://localhost:$Port" -ForegroundColor Green
    exit 0
}

Write-Host ""
Write-Host "Neo4j 启动失败或超时。日志最后 20 行：" -ForegroundColor Red
if (Test-Path $LogFile) {
    Get-Content $LogFile -Tail 20 -Encoding UTF8 | ForEach-Object { Write-Host "  $_" -ForegroundColor DarkGray }
}
exit 1
