<#
.SYNOPSIS
  Runs tools/windows-test.ps1 for several engines in one install folder and prints a summary.

.DESCRIPTION
  Runs ON the Windows PC. Two callers:
    - tools/windows-test.sh (from the Mac over ssh) after copying the working tree;
    - AMD-Test.bat at the root of the AMD test kit (build-release-zip.py --amd-test-kit),
      double-clicked by a tester; -Pack then zips the results for sending back, refreshed after
      every engine so an aborted run still leaves a sendable file.
  Besides the per-engine files the results hold console.log (everything shown in the window),
  system.txt (OS, CPU, RAM, GPU, VRAM, driver) and packages-<venv>.txt (torch probe + packages).
  An engine entry may carry settings variants: "xtts+native", "f5+aotriton+native" (see
  $Variants); each entry is its own run with its own result, so one run compares settings.
  bench-<venv>.txt holds a CPU/GPU speed probe per venv (windows-test-env.py --bench).
  Expects <root>/wrapper and <root>/tools side by side. Windows PowerShell 5.1 compatible, ASCII only
  (5.1 reads a BOM-less file as ANSI).
#>
param(
    [string[]] $Engines       = @("xtts", "f5", "moss", "pocket", "qwen-0.6b", "qwen-1.7b", "omnivoice"),
    [string]   $ExpectBackend = "cuda",   # detection.json "backend": cuda (NVIDIA) or rocm_win (AMD)
    [switch]   $Cold,
    [switch]   $Pack
)

$ErrorActionPreference = "Stop"
$root   = Split-Path -Parent $PSScriptRoot
$out    = Join-Path $root "windows-test-out"
$single = Join-Path $PSScriptRoot "windows-test.ps1"
$envProbe = Join-Path $PSScriptRoot "windows-test-env.py"
$wrapper = Join-Path $root "wrapper"
$console = Join-Path $out "console.log"
$zip     = Join-Path $root "test-result.zip"
$minFreeGb = 60

# The ssh driver joins the list into one string; split it here so both callers work.
$Engines = @($Engines | ForEach-Object { $_ -split '[,\s]+' } | Where-Object { $_ })

# Settings variants for native-Windows ROCm, appended to an engine with "+". Since 2026-12-06
# the wrapper defaults to native + aotriton there; miopen/noaotriton bring back the old behaviour.
#   native     convolutions without MIOpen (wrapper option rocm_conv)
#   miopen     convolutions through MIOpen, torch's default
#   bench      MIOpen with torch's benchmark mode, which hands it a workspace
#   findfast   MIOpen's quick find mode
#   aotriton   flash/mem-efficient attention, which torch calls experimental on RDNA
#   noaotriton the math attention path instead
$Variants = @{
    "native"     = @{ Extra = "--rocm-conv native" }
    "miopen"     = @{ Extra = "--rocm-conv miopen" }
    "bench"      = @{ Extra = "--rocm-conv miopen-benchmark" }
    "findfast"   = @{ Env = "MIOPEN_FIND_MODE=FAST" }
    "aotriton"   = @{ Env = "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1" }
    "noaotriton" = @{ Env = "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=0" }
}
foreach ($e in $Engines) {
    foreach ($v in @($e -split '\+' | Select-Object -Skip 1)) {
        if (-not $Variants.ContainsKey($v)) { throw "unknown variant '$v' in '$e' (known: $($Variants.Keys -join ', '))" }
    }
}

if (Test-Path $out) { Remove-Item $out -Recurse -Force }
New-Item -ItemType Directory -Force -Path $out | Out-Null
Start-Transcript -Path $console | Out-Null

function Write-SystemInfo {
    $os  = Get-CimInstance Win32_OperatingSystem
    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
    $lines = @(
        "os: $($os.Caption) $($os.Version) build $($os.BuildNumber)",
        "cpu: $($cpu.Name.Trim()) ($($cpu.NumberOfCores) cores, $($cpu.NumberOfLogicalProcessors) threads)",
        ("ram: {0:N1} GB" -f ($os.TotalVisibleMemorySize / 1MB)),
        "powershell: $($PSVersionTable.PSVersion)", "")
    # Win32_VideoController.AdapterRAM is a uint32 (caps at 4 GB) and names no Adrenalin version;
    # the display class keys in the registry have both.
    $class = "HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    Get-ChildItem $class -ErrorAction SilentlyContinue | Where-Object { $_.PSChildName -match '^\d{4}$' } | ForEach-Object {
        $k = Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue
        if (-not $k.DriverDesc) { return }
        $vram = $k.'HardwareInformation.qwMemorySize'
        $vramText = if ($vram) { "{0:N1} GB" -f ([double]$vram / 1GB) } else { "?" }
        $lines += "gpu: $($k.DriverDesc), VRAM $vramText, driver $($k.DriverVersion)" +
                  $(if ($k.RadeonSoftwareVersion) { ", Adrenalin $($k.RadeonSoftwareVersion)" } else { "" })
    }
    $lines | Set-Content -Encoding UTF8 (Join-Path $out "system.txt")
}

function Write-Packages {
    # Warnings a broken torch prints to stderr must land in the report, not stop the run (PS 5.1
    # turns redirected native stderr into errors).
    $ErrorActionPreference = "Continue"
    Get-ChildItem $wrapper -Directory -Filter ".venv*" -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -ne ".venv-test" } | ForEach-Object {
            $py = Join-Path $_.FullName "Scripts\python.exe"
            if (-not (Test-Path $py)) { return }
            $name = $_.Name.TrimStart('.')
            $report = & $py -I $envProbe 2>&1 | ForEach-Object { "$_" }
            $report | Set-Content -Encoding UTF8 (Join-Path $out "packages-$name.txt")
            # Once per venv; it uses the GPU, so it runs between engines, never next to a server.
            $benchFile = Join-Path $out "bench-$name.txt"
            if (Test-Path $benchFile) { return }
            $benchCache = Join-Path $root ".windows-test-cache\miopen\bench-$name"
            if (Test-Path $benchCache) { Remove-Item $benchCache -Recurse -Force }
            $env:MIOPEN_USER_DB_PATH     = Join-Path $benchCache "db"
            $env:MIOPEN_CUSTOM_CACHE_DIR = Join-Path $benchCache "cache"
            $bench = & $py -I $envProbe --bench 2>&1 | ForEach-Object { "$_" }
            Remove-Item env:MIOPEN_USER_DB_PATH, env:MIOPEN_CUSTOM_CACHE_DIR -ErrorAction SilentlyContinue
            $bench | Set-Content -Encoding UTF8 $benchFile
        }
}

function Update-ResultZip {
    Write-Packages
    # The transcript keeps console.log open; pause it so the archive can read the file.
    Stop-Transcript | Out-Null
    try {
        if (Test-Path $zip) { Remove-Item $zip -Force }
        Compress-Archive -Path (Join-Path $out "*") -DestinationPath $zip
    } finally {
        Start-Transcript -Path $console -Append | Out-Null
    }
}

Write-SystemInfo

$drive = (Get-Item $root).PSDrive
$freeGb = [math]::Round($drive.Free / 1GB, 1)
Write-Host "==> Test folder $root ($freeGb GB free on ${drive}:)"
if ($freeGb -lt $minFreeGb) {
    Write-Host "WARNING: all engines together need roughly $minFreeGb GB; the install may run out of space." -ForegroundColor Yellow
}

foreach ($e in $Engines) {
    $parts = @($e -split '\+')
    $backend = $parts[0]; $extra = ""; $envVars = @()
    if ($backend -eq "pocket-6") { $backend = "pocket"; $extra = "--pocket-layers 6" }
    if ($backend -match '^omnivoice-(\d+)$') { $backend = "omnivoice"; $extra = "--omnivoice-steps $($Matches[1])" }
    foreach ($v in @($parts | Select-Object -Skip 1)) {
        if ($Variants[$v].Extra) { $extra = ("$extra " + $Variants[$v].Extra).Trim() }
        if ($Variants[$v].Env) { $envVars += $Variants[$v].Env }
    }

    $testArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $single,
                  "-Backend", $backend, "-Label", $e, "-ExpectBackend", $ExpectBackend)
    # GPU engines must really run on the GPU (HIP reports itself as cuda too), so a silent CPU
    # fallback fails the test. MOSS and Pocket run on the CPU on purpose.
    if ($backend -ne "moss" -and $backend -ne "pocket") { $testArgs += @("-ExpectDevice", "cuda") }
    if ($extra) { $testArgs += @("-Extra", $extra) }
    if ($envVars) { $testArgs += @("-EnvVars", ($envVars -join ';')) }
    if ($Cold) { $testArgs += "-Cold" }
    $Cold = $false   # only the first engine installs cold, the others reuse the install

    Write-Host ""
    Write-Host "==> Engine $e"
    # A separate process: windows-test.ps1 ends with exit, which would end this runner too.
    # Out-Host routes its output through this host, so the transcript records it.
    & powershell.exe @testArgs | Out-Host
    if ($LASTEXITCODE -eq 0) { Write-Host "==> ${e}: OK" } else { Write-Host "==> ${e}: FAILED" -ForegroundColor Red }
    if ($Pack) { Update-ResultZip }
}

$results = @{}
Get-ChildItem $out -Filter "result-*.json" | ForEach-Object {
    $r = Get-Content $_.FullName -Raw | ConvertFrom-Json
    $results[$r.label] = $r
}
$gpu = ($results.Values | Where-Object { $_.gpu } | Select-Object -First 1).gpu
$failed = @()
$rows = foreach ($e in $Engines) {
    $r = $results[$e]
    if (-not $r -or $r.status -ne "OK") { $failed += $e }
    if (-not $r) {
        [pscustomobject]@{ Engine = $e; Status = "MISSING"; Detected = ""; Device = ""; Audio = ""; Cold = ""; Warm = ""
                           MIOpenMB = ""; Error = "no result: the test script stopped before writing one" }
        continue
    }
    [pscustomobject]@{
        Engine   = $e
        Status   = $r.status
        Detected = $r.detected
        Device   = $r.device
        Audio    = $r.audio
        Cold     = $r.cold
        Warm     = (@($r.warm) | Where-Object { $_ } | ForEach-Object { "{0}/{1}" -f $_.audio, $_.seconds }) -join ", "
        MIOpenMB = $r.miopen_mb
        Error    = $r.error
    }
}

Write-Host ""
Write-Host "GPU: $gpu"
Write-Host "(Audio = seconds of audio, Cold = seconds for the first request, Warm = audio/seconds)"
$rows | Format-Table -AutoSize -Wrap Engine, Status, Detected, Device, Audio, Cold, Warm, MIOpenMB, Error | Out-String -Width 200 | Write-Host

$exitCode = if ($failed.Count -gt 0) { 1 } else { 0 }
if ($failed.Count -gt 0) { Write-Host "Failed: $($failed -join ' ')" -ForegroundColor Red }
else { Write-Host "All engines OK: $($Engines -join ' ')" -ForegroundColor Green }

if ($Pack) {
    Update-ResultZip
    Write-Host "Results: $zip"
    Write-Host "Please send this file back. Nothing else is needed."
    try { Start-Process explorer.exe -ArgumentList "/select,`"$zip`"" } catch { }   # no desktop over ssh
}

if (-not $Pack) { Write-Packages }
Stop-Transcript | Out-Null
exit $exitCode
