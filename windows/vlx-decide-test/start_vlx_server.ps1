param([ValidateSet('start','stop','status','health')] [string]$Action='status')
$ErrorActionPreference = 'Stop'
$base = 'http://localhost:18432'
$file = Join-Path $PSScriptRoot 'vlx_server.pid'
function Health { Invoke-RestMethod "$base/health" -TimeoutSec 2 }
if ($Action -eq 'health') { Health; return }
$worker = if (Test-Path $file) { Get-Process -Id ([int](Get-Content $file)) -ErrorAction SilentlyContinue }
if ($Action -eq 'status') {
    if ($worker) { Health } else { 'Stopped' }
    return
}
if ($Action -eq 'stop') {
    if ($worker) {
        if ((Health).pid -ne $worker.Id) { throw 'PID mismatch' }
        Invoke-RestMethod "$base/shutdown" -Method Post | Out-Null
        if (!$worker.WaitForExit(30000)) { throw 'Shutdown timed out' }
    }
    Remove-Item -LiteralPath $file -ErrorAction SilentlyContinue
    'Stopped'
    return
}
if ($worker) { Health; return }
$timer = [Diagnostics.Stopwatch]::StartNew()
$process = Start-Process (Join-Path $PSScriptRoot '.venv\Scripts\python.exe') -WorkingDirectory $PSScriptRoot -ArgumentList '-X utf8 -u vlx_server.py' -WindowStyle Hidden -PassThru
while (!$process.HasExited -and $timer.Elapsed.TotalSeconds -lt 180) {
    try { $ready = Health } catch { Start-Sleep -Milliseconds 150; continue }
    $ready.pid | Set-Content $file -Encoding ascii
    $ready
    "Startup: $($timer.ElapsedMilliseconds) ms"
    return
}
throw 'Startup failed; check vlx_server.log'
