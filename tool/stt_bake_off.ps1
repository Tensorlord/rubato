# Runs the STT bake-off (tool/stt_bake_off.dart) with the provider keys read
# from Doppler by tool/build_secrets.ps1: values are never printed and the
# process variables are removed at the end.
#
# Usage:
#   .\tool\stt_bake_off.ps1 -Corpus <utterances.jsonl> -Config <bake_off.json> `
#       -Vocabulary <terms.txt> -OutDir <directory> [-Limit 5] `
#       [-MinRequestIntervalMs 3500] `
#       [-DeviceTranscripts @{ 'android-system' = '<android-system.jsonl>' }]
#
# A candidate with a device_recognizer section (the Android system recognizer)
# runs on the phone, not here: tool/system_recognizer_bake_off.ps1 produces its
# transcripts from the same recordings, and -DeviceTranscripts names the file
# of each such candidate (the runner stops before any request when one is
# missing).
#
# -MinRequestIntervalMs pauses between consecutive requests (all candidates).
# Groq limits requests per minute per model (20 observed: the 21st request
# of a model within a minute is answered 429), and the engines then wait and
# retry, so an unpaced run of 60 utterances measures the wait, not the
# recognition. 3500 keeps a run under 20 requests a minute.
#
# Corpus, configuration, vocabulary, recordings and the output directory hold
# personal data and live outside the repository.
# GROQ_API_KEY is required. ELEVENLABS_API_KEY is loaded when Doppler has it;
# the runner stops by itself, naming the variable, when a candidate needs a key
# that is not set.
#
# NOTE: keep this file pure ASCII (PowerShell 5.1 parses .ps1 as ANSI).

param(
    [Parameter(Mandatory = $true)][string]$Corpus,
    [Parameter(Mandatory = $true)][string]$Config,
    [Parameter(Mandatory = $true)][string]$Vocabulary,
    [Parameter(Mandatory = $true)][string]$OutDir,
    [int]$Limit = 0,
    [int]$MinRequestIntervalMs = 0,
    [hashtable]$DeviceTranscripts = @{}
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'build_secrets.ps1')
$requiredSecrets = @('GROQ_API_KEY')
$optionalSecrets = @('ELEVENLABS_API_KEY')
$debugWasPresent = Test-Path -LiteralPath Env:DEBUG
$previousDebugValue = $env:DEBUG
Remove-Item -Path Env:DEBUG -ErrorAction SilentlyContinue

try {
    $buildSecrets = Get-BuildSecrets -Required $requiredSecrets -Optional $optionalSecrets
    foreach ($name in $buildSecrets.Keys) {
        Set-Item -Path "Env:$name" -Value $buildSecrets[$name]
    }
    Write-Host ('Keys loaded (names only): ' + ($buildSecrets.Keys -join ', '))

    if (-not (Get-Command dart -ErrorAction SilentlyContinue)) {
        throw 'dart was not found on PATH; add the Flutter SDK bin directory to PATH'
    }
    $arguments = @(
        'run', 'tool/stt_bake_off.dart',
        '--corpus', $Corpus, '--config', $Config,
        '--vocabulary', $Vocabulary, '--out-dir', $OutDir
    )
    if ($Limit -gt 0) { $arguments += @('--limit', "$Limit") }
    if ($MinRequestIntervalMs -gt 0) {
        $arguments += @('--min-request-interval-ms', "$MinRequestIntervalMs")
    }
    foreach ($id in $DeviceTranscripts.Keys) {
        $arguments += @('--device-transcripts', "$id=$($DeviceTranscripts[$id])")
    }
    Push-Location $root
    # Dart writes progress lines ("Running build hooks...") to stderr; in
    # Windows PowerShell 5.1 strict mode that becomes a NativeCommandError
    # before the exit code is read, so the exact invocation runs in Continue.
    $strictPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & dart @arguments
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $strictPreference
        Pop-Location
    }
    if ($exitCode -ne 0) {
        throw "stt_bake_off failed with exit code $exitCode"
    }
} finally {
    foreach ($name in ($requiredSecrets + $optionalSecrets)) {
        Remove-Item -Path "Env:$name" -ErrorAction SilentlyContinue
    }
    if ($debugWasPresent) {
        Set-Item -Path Env:DEBUG -Value $previousDebugValue
    } else {
        Remove-Item -Path Env:DEBUG -ErrorAction SilentlyContinue
    }
}
