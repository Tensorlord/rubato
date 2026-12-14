# Runs the app in debug mode with the build secrets read from Doppler
# (tool/build_secrets.ps1) and injected as --dart-define flags.
#
# Usage:
#   .\tool\run_dev.ps1                    # run on the only ready device
#   .\tool\run_dev.ps1 -Device <serial>   # run on this device (see adb devices)
#   .\tool\run_dev.ps1 -Mock              # point API_BASE_URL at the mock server
#   .\tool\run_dev.ps1 -Build             # build a debug APK only, no device
#   .\tool\run_dev.ps1 -WakeModel <release number | alias> [...]
#                                         # build with this promoted wake model
#
# -WakeModel pulls the promoted model from the artifact store, checks its files
# against the version's hashes and builds with it (tool/wake_model_assets.ps1).
# A model the registry of this checkout does not name, or a failed check, ends
# the run before Flutter starts.
#
# A run never removes the installed app or its data. It does not use
# "flutter run", which uninstalls the app when its install fails. It builds a
# debug APK with the build number of the installed app, installs it with
# "adb install -r" (tool/android_device.ps1), starts it and runs
# "flutter attach" for hot reload. A failed step ends the run.
#
# All four build secrets are required: the run fails closed and names what is
# missing (a value is never printed). The personal wake
# manifest key is a required non-secret current-process setting so Flutter and
# the Gradle asset preflight receive one value. With -WakeModel the script sets
# it itself, for the Flutter runs only.
#
# NOTE: keep this file pure ASCII. PowerShell 5.1 parses .ps1 as ANSI unless
# the file has a UTF-8 BOM, so a non-ASCII character (e.g. an em dash) breaks
# the parser.

param(
    [string]$Device = "",
    [string]$WakeModel = "",
    [switch]$Mock,
    [switch]$Build
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "build_secrets.ps1")
. (Join-Path $PSScriptRoot "android_device.ps1")
. (Join-Path $PSScriptRoot "wake_model_assets.ps1")
$personalWakeWordConfigAssetName = "PERSONAL_WAKE_WORD_CONFIG_ASSET"
$applicationId = "io.github.tensorlord.rubato"
$launchComponent = "$applicationId/.MainActivity"
$debugApkRelativePath = "build\app\outputs\flutter-apk\app-debug.apk"

$callerWakeWordConfigAsset = [Environment]::GetEnvironmentVariable(
    $personalWakeWordConfigAssetName,
    [EnvironmentVariableTarget]::Process
)
$useWakeModel = $PSBoundParameters.ContainsKey("WakeModel")
if (-not $useWakeModel) {
    $personalWakeWordConfigAsset = $callerWakeWordConfigAsset
    if ([string]::IsNullOrWhiteSpace($personalWakeWordConfigAsset)) {
        throw "Missing required local build configuration: $personalWakeWordConfigAssetName"
    }
} elseif ([string]::IsNullOrWhiteSpace($WakeModel)) {
    throw "-WakeModel needs a release number or an alias of a promoted model"
}

# The device is checked before the secrets are read and the app is built.
$installedVersionCode = $null
if (-not $Build) {
    $adb = Get-AdbPath
    $serial = Select-AdbDevice -Adb $adb -Serial $Device
    $installedVersionCode = Get-InstalledVersionCode -Adb $adb -Serial $serial -ApplicationId $applicationId
}

# Before the secrets are read: the store commands have no use for them.
if ($useWakeModel) {
    $promotedWakeModel = Import-PromotedWakeModel -Root $root -Reference $WakeModel
    $personalWakeWordConfigAsset = $promotedWakeModel.ConfigAsset
    Write-Host "Wake model $($promotedWakeModel.Release) ($($promotedWakeModel.ContentId)) verified." -ForegroundColor Cyan
}

$buildSecrets = Get-BuildSecrets
$defines = @()
foreach ($buildSecretName in $BuildSecretNames) {
    $defines += "--dart-define=$buildSecretName=$($buildSecrets[$buildSecretName])"
}
$defines += "--dart-define=$personalWakeWordConfigAssetName=$personalWakeWordConfigAsset"

# Point the Spotify Web API base URL at the local mock server.
if ($Mock) {
    $defines += "--dart-define=API_BASE_URL=http://127.0.0.1:8080/v1"
}

Write-Host "Injected $(@($defines).Count) --dart-define flag(s)." -ForegroundColor Cyan

# The dart-defines are baked into the APK, so a manual install carries the
# build secrets, which a plain `flutter build apk` would omit.
$buildArgs = @("build", "apk", "--debug")
if ($null -ne $installedVersionCode) {
    # Android refuses a lower build number than the installed one.
    Write-Host "Installed on ${serial}: build $installedVersionCode. Building with the same number." -ForegroundColor Cyan
    $buildArgs += "--build-number=$installedVersionCode"
}
$buildArgs += $defines

Set-Location $root
# With DEBUG set, the Gradle wrapper echoes its command line, which carries the
# encoded dart-defines.
$debugWasPresent = Test-Path -LiteralPath Env:DEBUG
$previousDebugValue = $env:DEBUG
try {
    Remove-Item -Path Env:DEBUG -ErrorAction SilentlyContinue
    [Environment]::SetEnvironmentVariable($personalWakeWordConfigAssetName, $personalWakeWordConfigAsset, "Process")
    & flutter @buildArgs
    $flutterExitCode = $LASTEXITCODE
    if ($flutterExitCode -eq 0 -and -not $Build) {
        Install-ApkKeepingData -Adb $adb -Serial $serial -ApkPath (Join-Path $root $debugApkRelativePath)
        Start-DebugActivity -Adb $adb -Serial $serial -Component $launchComponent
        # attach recompiles for hot reload and restart, so it needs the defines.
        $attachArgs = @("attach", "-d", $serial) + $defines
        & flutter @attachArgs
        $flutterExitCode = $LASTEXITCODE
    }
} finally {
    # A caller without the variable has none afterwards.
    [Environment]::SetEnvironmentVariable($personalWakeWordConfigAssetName, $callerWakeWordConfigAsset, "Process")
    if ($debugWasPresent) {
        $env:DEBUG = $previousDebugValue
    }
}
exit $flutterExitCode
