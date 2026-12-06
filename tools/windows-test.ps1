<#
.SYNOPSIS
  Windows test of the real install path: install_win.ps1 -> bootstrap (uv, Python,
  GPU detection, deps, weights) -> server -> /health, /samples, /tts.

.DESCRIPTION
  Runs ON the Windows PC, one engine per call. Normally started by tools/windows-test-all.ps1,
  which tools/windows-test.sh (from the Mac over ssh) and AMD-Test.bat (the tester kit) both run.
  The first call installs into wrapper/ (.uv/.venv/.state/models); later calls in the same
  folder reuse that install. -Cold also points uv's wheel cache into the folder.

  Windows PowerShell 5.1 compatible.
#>
param(
    [Parameter(Mandatory = $true)][ValidateSet("xtts", "f5", "moss", "pocket", "qwen-0.6b", "qwen-1.7b", "omnivoice")] [string] $Backend,
    [int]    $Port           = 18765,  # not 8765: that is the Echokraut plugin's own wrapper
    [int]    $ReadyMinutes   = 120,
    [string] $ExpectBackend  = "",   # detection.json "backend", e.g. "cuda"; empty = don't check
    [string] $ExpectDevice   = "",   # /health "device", e.g. "cuda"; empty = don't check
    [switch] $Cold,
    [string] $Extra          = "",   # further bootstrap args, space-separated (e.g. "--pocket-layers 6")
    [string] $Label          = "",   # name in result-<label>.json and the driver's summary; default: the tag
    [string] $EnvVars        = ""    # NAME=value;NAME=value set for the wrapper process (settings variants)
)

$ErrorActionPreference = "Stop"
$repo    = Split-Path -Parent $PSScriptRoot
$wrapper = Join-Path $repo "wrapper"
$out     = Join-Path $repo "windows-test-out"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$base    = "http://127.0.0.1:$Port"

function Step($msg) { Write-Host "==> $msg" }

# Keep the PC awake while this script runs (a desktop goes to sleep mid-install otherwise).
Add-Type -Namespace Ci -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);
'@
[Ci.Power]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

Step "Environment"
Get-PSDrive -PSProvider FileSystem | Format-Table -AutoSize Name, @{n="FreeGB";e={[math]::Round($_.Free/1GB,1)}}
$gpus = @(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -notmatch 'Basic Display|Remote' })
$gpus | Format-Table -AutoSize Name, DriverVersion
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv }
$gpuText = ($gpus | ForEach-Object { "$($_.Name) (driver $($_.DriverVersion))" }) -join "; "

# uv's managed Python must live in a folder this (elevated, ssh) process created itself: uv links
# cpython-3.11-… as a junction, and Windows refuses to let an elevated process traverse a junction a
# non-elevated process made (os error 448 "untrusted mount point") — the user's normal
# %APPDATA%\uv\python is exactly that. Small (~30 MB), re-downloaded with every fresh test folder.
$env:UV_PYTHON_INSTALL_DIR = Join-Path $repo ".windows-test-cache\python"
$env:UV_PYTHON_BIN_DIR     = Join-Path $repo ".windows-test-cache\bin"   # not %USERPROFILE%\.local\bin (same junction issue)
$env:UV_PYTHON_PREFERENCE  = "only-managed"                              # ignore pythons found on PATH

if ($Cold) {
    $env:UV_CACHE_DIR = Join-Path $repo ".windows-test-cache\uv"
    Step "Cold run: UV_CACHE_DIR=$env:UV_CACHE_DIR"
}

$tag    = if ($Extra) { "$Backend" + ($Extra -replace '[^A-Za-z0-9]+', '_') } else { $Backend }
if ($Label) { $tag = $Label -replace '[^A-Za-z0-9.+_-]+', '_' } else { $Label = $tag }

# Each run gets its own, empty MIOpen databases and kernel cache, so a variant neither profits
# from nor pays for what an earlier one compiled; their size afterwards shows what MIOpen built.
$miopenDir = Join-Path $repo ".windows-test-cache\miopen\$tag"
if (Test-Path $miopenDir) { Remove-Item $miopenDir -Recurse -Force }
New-Item -ItemType Directory -Force -Path (Join-Path $miopenDir "db"), (Join-Path $miopenDir "cache") | Out-Null
$env:MIOPEN_USER_DB_PATH     = Join-Path $miopenDir "db"
$env:MIOPEN_CUSTOM_CACHE_DIR = Join-Path $miopenDir "cache"
foreach ($pair in @($EnvVars -split ';' | Where-Object { $_ })) {
    $name, $value = $pair -split '=', 2
    Set-Item -Path "env:$name" -Value $value
    Step "env $name=$value"
}

$result = [ordered]@{ label = $Label; backend = $Backend; extra = $Extra; env = $EnvVars; gpu = $gpuText; status = "FAIL"
                      error = $null; detected = $null; device = $null; rocm_conv = $null; rocm_aotriton = $null; audio = $null; cold = $null
                      warm = @(); miopen_mb = $null }
function Save-Result {
    $result.miopen_mb = [math]::Round(((Get-ChildItem $miopenDir -Recurse -File -ErrorAction SilentlyContinue |
        Measure-Object Length -Sum).Sum) / 1MB, 1)
    $result | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 (Join-Path $out "result-$tag.json") }
Save-Result
$stdout = Join-Path $out "bootstrap-$tag.ndjson"
$stderr = Join-Path $out "bootstrap-$tag.err.log"
$proc = $null

function Stop-Server {
    if (-not $proc) { return }   # never send /shutdown to a server this script did not start
    try { Invoke-RestMethod -Method Post -Uri "$base/shutdown" -TimeoutSec 10 | Out-Null } catch { }
    if (-not $proc.WaitForExit(30000)) { & taskkill /PID $proc.Id /T /F | Out-Null }
}

function Fail($msg) {
    Write-Host "FAIL: $msg" -ForegroundColor Red
    $result.error = "$msg"
    Save-Result
    Write-Host "--- last bootstrap events ---"
    if (Test-Path $stdout) { Get-Content $stdout -Tail 40 }
    Write-Host "--- stderr ---"
    if (Test-Path $stderr) { Get-Content $stderr -Tail 60 }
    Stop-Server
    exit 1
}

$busy = $true
try { Invoke-RestMethod -Uri "$base/health" -TimeoutSec 3 | Out-Null } catch { $busy = $false }
if ($busy) { Fail "port $Port already serves a wrapper; stop it or pass -Port" }

Step "Starting install_win.ps1 --tts-backend $Backend $Extra"
$installArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "bootstrap\install_win.ps1",
                 "--start", "--tts-backend", $Backend, "--host", "127.0.0.1", "--port", "$Port") +
               @($Extra -split ' ' | Where-Object { $_ })
$proc = Start-Process -FilePath "powershell.exe" -PassThru -NoNewWindow `
    -WorkingDirectory $wrapper `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr `
    -ArgumentList $installArgs
$null = $proc.Handle   # without touching Handle, Start-Process -PassThru never reports ExitCode

try {
    Step "Waiting for /health (max $ReadyMinutes min)"
    $deadline = (Get-Date).AddMinutes($ReadyMinutes)
    $health = $null
    $lastLine = ""
    while ((Get-Date) -lt $deadline) {
        if ($proc.HasExited) { Fail "bootstrap exited with $($proc.ExitCode) before the server was ready" }
        try { $health = Invoke-RestMethod -Uri "$base/health" -TimeoutSec 5; break } catch { }
        if (Test-Path $stdout) {
            $line = Get-Content $stdout -Tail 1
            if ($line -and $line -ne $lastLine) { Write-Host "   $line"; $lastLine = $line }
        }
        Start-Sleep -Seconds 10
    }
    if (-not $health) { Fail "server not ready after $ReadyMinutes min" }
    $health | ConvertTo-Json -Depth 5 | Tee-Object -FilePath (Join-Path $out "health-$tag.json")

    $result.device = $health.device
    $result.rocm_conv = $health.rocm_conv
    $result.rocm_aotriton = $health.rocm_aotriton
    $det = $null
    $detFile = Join-Path $wrapper ".state\detection.json"
    if (Test-Path $detFile) {
        Copy-Item $detFile (Join-Path $out "detection-$tag.json")
        $det = Get-Content $detFile -Raw | ConvertFrom-Json
        $result.detected = $det.backend
    }
    if ($ExpectBackend) {
        if (-not $det) { Fail "no .state\detection.json (is another server on port $Port?)" }
        if ($det.backend -ne $ExpectBackend) { Fail "GPU detection chose '$($det.backend)', expected '$ExpectBackend' ($($det.detail))" }
    }
    if ($ExpectDevice -and $health.device -ne $ExpectDevice) {
        Fail "/health device is '$($health.device)', expected '$ExpectDevice'"
    }
    if ($health.backend -eq "rocm_win" -and $Extra -match '--rocm-conv\s+(\S+)' -and $health.rocm_conv -ne $Matches[1]) {
        Fail "/health rocm_conv is '$($health.rocm_conv)', expected '$($Matches[1])'"
    }
    if ($health.backend -eq "rocm_win") {
        # The bootstrap sets 1 unless the run set its own value.
        $aotriton = if ($EnvVars -match 'TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=([^;]*)') { $Matches[1] } else { "1" }
        if ($health.rocm_aotriton -ne $aotriton) { Fail "/health rocm_aotriton is '$($health.rocm_aotriton)', expected '$aotriton'" }
    }
    if ($health.tts_backend -ne $Backend) { Fail "/health tts_backend is '$($health.tts_backend)', expected '$Backend'" }
    if ($Backend -eq "omnivoice") {
        $steps = if ($Extra -match '--omnivoice-steps\s+(\d+)') { [int]$Matches[1] } else { 16 }
        if ($health.omnivoice_steps -ne $steps) { Fail "/health omnivoice_steps is '$($health.omnivoice_steps)', expected $steps" }
    }

    Step "GET /samples"
    $samples = (Invoke-RestMethod -Uri "$base/samples" -TimeoutSec 30).samples
    if (-not $samples -or $samples.Count -eq 0) {
        # A native install ships no voices by design (the Echokraut plugin installs them; only the
        # Docker entrypoint fetches the pack). Do what the plugin would: fetch the pack once.
        # samples/ is read live per request, so the running server sees it without a restart.
        Step "samples/ empty -> python -m src.voicepack (as the plugin would provide voices)"
        Push-Location $wrapper
        # Each engine group has its own venv (.venv, .venv-qwen, .venv-omnivoice); Pocket on rocm_win
        # lives in .venv-cpu instead of .venv. Only venvs of installed engines exist.
        $venv = switch -Wildcard ($Backend) { "qwen-*" { ".venv-qwen" } "omnivoice" { ".venv-omnivoice" } default { ".venv" } }
        if ($Backend -eq "pocket" -and (Test-Path (Join-Path $wrapper ".venv-cpu\Scripts\python.exe"))) { $venv = ".venv-cpu" }
        # Three attempts: a short DNS or GitHub hiccup must not fail an engine after a long install.
        try {
            foreach ($attempt in 1..3) {
                & (Join-Path $wrapper "$venv\Scripts\python.exe") -m src.voicepack
                $samples = (Invoke-RestMethod -Uri "$base/samples" -TimeoutSec 30).samples
                if ($samples -and $samples.Count -gt 0) { break }
                if ($attempt -lt 3) { Write-Host "   voice pack not installed, retrying in 30 s"; Start-Sleep -Seconds 30 }
            }
        } finally { Pop-Location }
    }
    if (-not $samples -or $samples.Count -eq 0) { Fail "no samples, even after fetching the voice pack" }
    $sample = [System.IO.Path]::GetFileNameWithoutExtension([string]$samples[0])
    Write-Host "   $($samples.Count) samples, using '$sample'"

    Step "POST /tts"
    $body = @{ sample = $sample; text = "Dies ist ein kurzer Test der Sprachausgabe."; language = "de"; format = "wav" } | ConvertTo-Json
    $wavPath = Join-Path $out "tts-$tag.wav"
    $sw = [Diagnostics.Stopwatch]::StartNew()
    Invoke-WebRequest -UseBasicParsing -Method Post -Uri "$base/tts" -ContentType "application/json; charset=utf-8" `
        -Body ([Text.Encoding]::UTF8.GetBytes($body)) -OutFile $wavPath -TimeoutSec 1800
    $sw.Stop()
    $bytes = [IO.File]::ReadAllBytes($wavPath)
    if ($bytes.Length -lt 44 -or [Text.Encoding]::ASCII.GetString($bytes, 0, 4) -ne "RIFF") { Fail "/tts did not return a WAV" }
    $rate    = [BitConverter]::ToInt32($bytes, 24)
    $seconds = ($bytes.Length - 44) / (2.0 * $rate)
    Write-Host ("   {0:N2} s audio at {1} Hz in {2:N1} s" -f $seconds, $rate, $sw.Elapsed.TotalSeconds)
    $result.audio = [math]::Round($seconds, 2)
    $result.cold  = [math]::Round($sw.Elapsed.TotalSeconds, 2)
    if ($seconds -lt 0.5) { Fail "audio too short ($seconds s)" }

    # Warm requests, same voice: the first one pays for lazy init and the voice's
    # conditioning (cached afterwards). The long line comes twice: the repeat shows the
    # steady state once every tensor shape of that line has been seen. The engine logs
    # first/rtf/parts per request ("tts request done") into the NDJSON log copied to windows-test-out.
    Step "POST /tts x3 (warm, same voice, the last one repeats the second)"
    $long = "Hinter dem Wasserfall liegt ein Gang, der tief unter den Berg führt. Folgt immer dem kalten Luftzug und rührt nichts an, was glänzt."
    foreach ($text in @("Hört mir gut zu, denn ich sage es nur einmal.", $long, $long)) {
        # no_cache: the repeat must be generated again, not answered by the response cache.
        $warm = @{ sample = $sample; text = $text; language = "de"; format = "wav"; no_cache = $true } | ConvertTo-Json
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $r = Invoke-WebRequest -UseBasicParsing -Method Post -Uri "$base/tts" -ContentType "application/json; charset=utf-8" `
            -Body ([Text.Encoding]::UTF8.GetBytes($warm)) -TimeoutSec 1800
        $sw.Stop()
        $len = $r.RawContentLength
        $warmAudio = ($len - 44) / (2.0 * $rate)
        Write-Host ("   {0:N2} s audio in {1:N1} s" -f $warmAudio, $sw.Elapsed.TotalSeconds)
        $result.warm += @{ audio = [math]::Round($warmAudio, 2); seconds = [math]::Round($sw.Elapsed.TotalSeconds, 2) }
    }

    $result.status = "OK"
    Save-Result
    Step "OK"
} catch {
    # An HTTP error from /tts or any other throw would otherwise end the script without a result file.
    Fail $_.Exception.Message
} finally {
    Stop-Server
}
exit 0
