[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Serial,
    [Parameter(Mandatory=$true)][string]$OutputPath,
    # adb executable; when omitted: adb on PATH, else platform-tools under ANDROID_HOME or ANDROID_SDK_ROOT.
    [string]$AdbPath
)
$ErrorActionPreference = 'Stop'
if (-not $AdbPath) {
    $onPath = Get-Command adb -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($onPath) {
        $AdbPath = $onPath.Source
    } else {
        foreach ($sdkRoot in @($env:ANDROID_HOME, $env:ANDROID_SDK_ROOT)) {
            if (-not $sdkRoot) { continue }
            $candidate = Join-Path $sdkRoot 'platform-tools/adb.exe'
            if (Test-Path -LiteralPath $candidate) { $AdbPath = $candidate; break }
        }
    }
}
if (-not $AdbPath) { throw 'adb not found: pass -AdbPath, put adb on PATH, or set ANDROID_HOME or ANDROID_SDK_ROOT' }
$adb = $AdbPath
$config = Get-Content -Raw (Join-Path $PSScriptRoot 'fixtures/strict_sco_evaluation.json') | ConvertFrom-Json
$marker = [Guid]::NewGuid().ToString()
& $adb -s $Serial shell log -t strict_sco_marker $marker
if ($LASTEXITCODE -ne 0) { throw 'Cannot mark evaluator log' }
& $adb -s $Serial shell am start -n io.github.tensorlord.rubato/.MainActivity | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Cannot start evaluation activity' }
$deadline = [DateTime]::UtcNow.AddSeconds($config.timeoutSeconds + 30)
do {
    Start-Sleep -Seconds 2
    $lines = @(& $adb -s $Serial logcat -d -v raw -s 'strict_sco_marker:I' 'flutter:I' '*:S')
    if ($LASTEXITCODE -ne 0) { throw 'Cannot read evaluator log' }
    $markerIndex = [Array]::LastIndexOf($lines, $marker)
    if ($markerIndex -lt 0) { throw 'Evaluator log marker unavailable' }
    $records = @($lines | Select-Object -Skip ($markerIndex + 1) | Where-Object { $_ -match '^\[strict-sco-(window|result)\] ' })
    if (@($records | Where-Object { $_ -like '[[]strict-sco-result]*' }).Count -gt 0) {
        $records | Set-Content -Encoding utf8 -LiteralPath $OutputPath
        exit 0
    }
} while ([DateTime]::UtcNow -lt $deadline)
throw 'Evaluator result unavailable before deadline'
