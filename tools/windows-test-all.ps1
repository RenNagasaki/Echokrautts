<#
.SYNOPSIS
  Runs tools/windows-test.ps1 for several engines in one install folder and prints a summary.

.DESCRIPTION
  Runs ON the Windows PC. Two callers:
    - tools/windows-test.sh (from the Mac over ssh) after copying the working tree;
    - AMD-Test.bat at the root of the AMD test kit (build-release-zip.py --amd-test-kit),
      double-clicked by a tester; -Pack then zips the results for sending back.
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
$minFreeGb = 60

# The ssh driver joins the list into one string; split it here so both callers work.
$Engines = @($Engines | ForEach-Object { $_ -split '[,\s]+' } | Where-Object { $_ })

if (Test-Path $out) { Remove-Item $out -Recurse -Force }
New-Item -ItemType Directory -Force -Path $out | Out-Null

$drive = (Get-Item $root).PSDrive
$freeGb = [math]::Round($drive.Free / 1GB, 1)
Write-Host "==> Test folder $root ($freeGb GB free on ${drive}:)"
if ($freeGb -lt $minFreeGb) {
    Write-Host "WARNING: all engines together need roughly $minFreeGb GB; the install may run out of space." -ForegroundColor Yellow
}

foreach ($e in $Engines) {
    $backend = $e; $extra = ""
    if ($e -eq "pocket-6") { $backend = "pocket"; $extra = "--pocket-layers 6" }
    if ($e -match '^omnivoice-(\d+)$') { $backend = "omnivoice"; $extra = "--omnivoice-steps $($Matches[1])" }

    $testArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $single,
                  "-Backend", $backend, "-Label", $e, "-ExpectBackend", $ExpectBackend)
    # GPU engines must really run on the GPU (HIP reports itself as cuda too), so a silent CPU
    # fallback fails the test. MOSS and Pocket run on the CPU on purpose.
    if ($backend -ne "moss" -and $backend -ne "pocket") { $testArgs += @("-ExpectDevice", "cuda") }
    if ($extra) { $testArgs += @("-Extra", $extra) }
    if ($Cold) { $testArgs += "-Cold" }
    $Cold = $false   # only the first engine installs cold, the others reuse the install

    Write-Host ""
    Write-Host "==> Engine $e"
    # A separate process: windows-test.ps1 ends with exit, which would end this runner too.
    & powershell.exe @testArgs
    if ($LASTEXITCODE -eq 0) { Write-Host "==> ${e}: OK" } else { Write-Host "==> ${e}: FAILED" -ForegroundColor Red }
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
                           Error = "no result: the test script stopped before writing one" }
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
        Error    = $r.error
    }
}

Write-Host ""
Write-Host "GPU: $gpu"
Write-Host "(Audio = seconds of audio, Cold = seconds for the first request, Warm = audio/seconds)"
$rows | Format-Table -AutoSize -Wrap Engine, Status, Detected, Device, Audio, Cold, Warm, Error | Out-String -Width 200 | Write-Host

if ($Pack) {
    $zip = Join-Path $root "test-result.zip"
    if (Test-Path $zip) { Remove-Item $zip -Force }
    Compress-Archive -Path (Join-Path $out "*") -DestinationPath $zip
    Write-Host "Results: $zip"
    Write-Host "Please send this file back. Nothing else is needed."
    try { Start-Process explorer.exe -ArgumentList "/select,`"$zip`"" } catch { }   # no desktop over ssh
}

if ($failed.Count -gt 0) { Write-Host "Failed: $($failed -join ' ')" -ForegroundColor Red; exit 1 }
Write-Host "All engines OK: $($Engines -join ' ')" -ForegroundColor Green
exit 0
