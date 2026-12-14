# Runs the Android system speech recognizer over the bake-off recordings on the
# phone and brings back a transcripts file for tool/stt_bake_off.ps1
# (-DeviceTranscripts). Capability: the same WAV recordings, the same terms as
# biasing strings, one transcript row per utterance in the scorer's format.
#
# The phone needs a DEBUG build of the app: the harness
# (RecordedAudioRecognitionActivity) exists only there.
#
# Usage:
#   .\tool\system_recognizer_bake_off.ps1 -Preflight [-Serial <id>]
#   .\tool\system_recognizer_bake_off.ps1 -Corpus <utterances.jsonl> `
#       -Vocabulary <terms.txt> -Config <bake_off.json> `
#       -OutFile <android-system.jsonl> [-CandidateId android-system] `
#       [-Limit 5] [-Serial <id>] [-DryRun]
#
# -Preflight only reads from the phone (devices, package, harness, permission).
# -DryRun checks the inputs and prints the commands without running any adb.
# A real run does, in this order: remove the harness folders on the phone, push
# each recording as <id>.wav and the terms, start the harness, wait for its
# status file, pull its output, remove the harness folders again. It never
# installs, uninstalls or clears the app.
#
# Corpus, vocabulary, recordings and the output are personal data and stay
# outside every repository.
#
# NOTE: keep this file pure ASCII (PowerShell 5.1 parses .ps1 as ANSI).

param(
    [string]$Corpus,
    [string]$Vocabulary,
    [string]$Config,
    [string]$OutFile,
    [string]$CandidateId = 'android-system',
    [int]$Limit = 0,
    [string]$Serial = '',
    [string]$Adb = 'adb',
    [switch]$Preflight,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

# Names the harness fixes (RecordedAudioRecognitionActivity); not settings.
$package = 'io.github.tensorlord.rubato'
$component = "$package/.RecordedAudioRecognitionActivity"
$phoneBase = "/sdcard/Android/data/$package/files"
$phoneInput = "$phoneBase/recognizer_input"
$phoneOutput = "$phoneBase/recognizer_output"
$idGrammar = '^[A-Za-z0-9_-]+$'

function Invoke-Adb {
    param([string[]]$Arguments)
    $prefix = @()
    if ($script:resolvedSerial) { $prefix = @('-s', $script:resolvedSerial) }
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = & $Adb @prefix @Arguments
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($code -ne 0) { throw "adb $($Arguments -join ' ') failed with exit code $code" }
    return $output
}

function Resolve-Device {
    $lines = @(& $Adb devices | Select-Object -Skip 1 | Where-Object { $_ -match '\sdevice$' })
    $ids = @($lines | ForEach-Object { ($_ -split '\s+')[0] })
    if ($Serial) {
        if ($ids -notcontains $Serial) { throw "device $Serial is not attached" }
        return $Serial
    }
    if ($ids.Count -ne 1) { throw "expected one attached device, found $($ids.Count); pass -Serial" }
    return $ids[0]
}

function Test-HarnessInstalled {
    $found = Invoke-Adb @('shell', "cmd package resolve-activity --brief -n $component")
    return (($found | Out-String) -match [regex]::Escape($component))
}

function Test-MicrophoneGranted {
    $dump = Invoke-Adb @('shell', "dumpsys package $package")
    return (($dump | Out-String) -match 'android\.permission\.RECORD_AUDIO: granted=true')
}

if ($Preflight) {
    if (-not (Test-Path -LiteralPath $Adb)) { throw "adb not found at $Adb" }
    $script:resolvedSerial = Resolve-Device
    Write-Host "device: $script:resolvedSerial"
    $listed = Invoke-Adb @('shell', "pm list packages $package") | Out-String
    $installed = $listed -match [regex]::Escape("package:$package")
    Write-Host "app installed: $installed"
    $harness = $false
    if ($installed) { $harness = Test-HarnessInstalled }
    Write-Host "debug harness present: $harness"
    if ($installed) { Write-Host "microphone granted: $(Test-MicrophoneGranted)" }
    if (-not $harness) {
        Write-Host 'The harness exists only in a debug build: install one first.'
        exit 1
    }
    exit 0
}

foreach ($required in @('Corpus', 'Vocabulary', 'Config', 'OutFile')) {
    if (-not (Get-Variable $required -ValueOnly)) { throw "missing -$required" }
}

# Candidate settings: the same file the host runner reads.
$document = Get-Content -LiteralPath $Config -Raw -Encoding UTF8 | ConvertFrom-Json
$candidate = @($document.candidates | Where-Object { $_.id -eq $CandidateId })
if ($candidate.Count -ne 1) { throw "candidate $CandidateId not found in $Config" }
$device = $candidate[0].device_recognizer
if ($null -eq $device) { throw "candidate $CandidateId has no device_recognizer section" }
$detect = (@($device.detect_languages) -join ',')
$useVocabulary = if ($candidate[0].use_vocabulary) { 'true' } else { 'false' }
foreach ($required in @('segmented_session', 'partial_results')) {
    if ($null -eq $device.$required) { throw "device_recognizer of $CandidateId has no $required" }
}
$segmentedSession = if ($device.segmented_session) { 'true' } else { 'false' }
$partialResults = if ($device.partial_results) { 'true' } else { 'false' }
# FLAG_ACTIVITY_NEW_TASK | FLAG_ACTIVITY_CLEAR_TASK (0x10008000): a harness activity left
# on screen by an earlier run is singleTop and would swallow a second start command
# (onNewIntent is ignored by design), so every start begins from a fresh instance.
$start = "am start -W -f 0x10008000 -n $component" +
    " --es mode $($device.mode)" +
    " --es language_tag $($device.language_tag)" +
    " --es detect_languages '$detect'" +
    " --ez use_vocabulary $useVocabulary" +
    " --ei vocabulary_limit $($device.vocabulary_limit)" +
    " --ei trailing_silence_ms $($device.trailing_silence_ms)" +
    " --ei result_timeout_s $($device.result_timeout_s)" +
    " --ez segmented_session $segmentedSession" +
    " --ez partial_results $partialResults"

# Recordings of the corpus rows, named by id so the transcripts carry the ids.
$corpusDirectory = Split-Path -Parent (Resolve-Path -LiteralPath $Corpus)
$rows = @(Get-Content -LiteralPath $Corpus -Encoding UTF8 |
    Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json })
if ($Limit -gt 0) { $rows = @($rows | Select-Object -First $Limit) }
if ($rows.Count -eq 0) { throw 'the corpus has no rows' }
$recordings = @()
foreach ($row in $rows) {
    if ($row.id -notmatch $idGrammar) { throw "utterance id '$($row.id)' is not letters, digits, - or _" }
    $path = $row.audio_path
    if (-not [System.IO.Path]::IsPathRooted($path)) { $path = Join-Path $corpusDirectory $path }
    if (-not (Test-Path -LiteralPath $path)) { throw "recording of $($row.id) not found" }
    $recordings += [pscustomobject]@{ Id = $row.id; Path = $path }
}
if (-not (Test-Path -LiteralPath $Vocabulary)) { throw 'vocabulary file not found' }
$outParent = Split-Path -Parent ([System.IO.Path]::GetFullPath($OutFile))
$repositoryRoot = Split-Path -Parent $PSScriptRoot
if ($outParent.TrimEnd('\').ToLower().StartsWith($repositoryRoot.TrimEnd('\').ToLower())) {
    throw 'the output is inside the repository; transcripts hold personal speech'
}

Write-Host "candidate $CandidateId ($($device.mode), $($device.language_tag)), $($recordings.Count) recordings"
if ($DryRun) {
    Write-Host "would run: adb shell rm -rf $phoneInput $phoneOutput; mkdir -p both"
    Write-Host "would run: adb push <recording> $phoneInput/<id>.wav  (x$($recordings.Count)) and terms.txt"
    Write-Host "would run: adb shell $start"
    Write-Host "would poll $phoneOutput/status.json, then adb pull $phoneOutput"
    exit 0
}

if (-not (Test-Path -LiteralPath $Adb)) { throw "adb not found at $Adb" }
$script:resolvedSerial = Resolve-Device
if (-not (Test-HarnessInstalled)) { throw 'the debug harness is not installed (debug build needed)' }
if (-not (Test-MicrophoneGranted)) { throw 'RECORD_AUDIO is not granted: open the app once and allow it' }

$workDirectory = Join-Path ([System.IO.Path]::GetTempPath()) ("recognizer_pull_" + [guid]::NewGuid().ToString('N'))
try {
    Invoke-Adb @('shell', "rm -rf $phoneInput $phoneOutput; mkdir -p $phoneInput") | Out-Null
    foreach ($recording in $recordings) {
        Invoke-Adb @('push', $recording.Path, "$phoneInput/$($recording.Id).wav") | Out-Null
    }
    Invoke-Adb @('push', $Vocabulary, "$phoneInput/terms.txt") | Out-Null
    Write-Host 'recordings pushed; starting the harness (keep the phone unlocked, screen on, room quiet)'
    Invoke-Adb @('shell', $start) | Out-Null

    $deadline = (Get-Date).AddSeconds($recordings.Count * ($device.result_timeout_s + 2) + 60)
    $state = ''
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 3
        $status = (Invoke-Adb @('shell', "cat $phoneOutput/status.json 2>/dev/null || true") | Out-String).Trim()
        if (-not $status) { continue }
        $parsed = $status | ConvertFrom-Json
        $state = $parsed.state
        Write-Host "harness: $state $($parsed.done)/$($parsed.total)"
        if ($state -eq 'done') { break }
        if ($state -eq 'failed') { throw "the harness failed: $($parsed.message)" }
    }
    if ($state -ne 'done') { throw 'the harness did not finish in time; nothing was removed from the phone' }

    New-Item -ItemType Directory -Force $workDirectory | Out-Null
    Invoke-Adb @('pull', $phoneOutput, $workDirectory) | Out-Null
    $pulled = Join-Path $workDirectory 'recognizer_output'
    $transcripts = Join-Path $pulled 'transcripts.jsonl'
    if (-not (Test-Path -LiteralPath $transcripts)) { throw 'the harness wrote no transcripts' }
    New-Item -ItemType Directory -Force $outParent | Out-Null
    Copy-Item -Force -LiteralPath $transcripts -Destination $OutFile
    foreach ($extra in @('diagnostics.jsonl', 'callbacks.jsonl', 'support.json', 'status.json')) {
        $source = Join-Path $pulled $extra
        if (Test-Path -LiteralPath $source) {
            $name = [System.IO.Path]::GetFileNameWithoutExtension($OutFile) + '.' + $extra
            Copy-Item -Force -LiteralPath $source -Destination (Join-Path $outParent $name)
        }
    }
    Invoke-Adb @('shell', "rm -rf $phoneInput $phoneOutput") | Out-Null
    Write-Host "transcripts: $OutFile (diagnostics and support next to it); phone folders removed"
} finally {
    if (Test-Path -LiteralPath $workDirectory) { Remove-Item -Recurse -Force $workDirectory }
}
