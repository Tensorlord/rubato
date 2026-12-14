[CmdletBinding()]
param(
    [string]$OutputPath = 'tmp/headset-route-probe.jsonl',
    [string]$FixturePath,
    [string]$LastWorkingApkPath,
    [string]$LastWorkingSettingsPath,
    [switch]$Synthetic,
    [switch]$PrepareDevice,
    [switch]$DeviceRun,
    [switch]$AuthorizeDeviceStep
)

$ErrorActionPreference = 'Stop'
$schema = 'voice-audio-routing-fixtures-v1'
$resultSchema = 'voice-audio-routing-probe-result-v3'
$resultVersion = 3
$supportedVersion = 2
$maxTrials = 64
$maxFramesPerTrial = 8
$maxReadDeadlineMs = 10000
$maxTeardownDeadlineMs = 5000
$maxDelayedConsumptionMs = 2000
$maxHoldMs = 60000
$maxPostClearObservationMs = 10000
$maxAddressLength = 64
$allowedRoutes = @('builtIn', 'bluetoothSco')
$allowedStartOffsetsMs = @(0, 100, 250, 500)
$allowedForcedDeadlinesMs = @(50, 150, 300)
$crossingThresholds = @(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
$allowedScenarios = @(
    'normalModeSco', 'callAlreadyActive', 'routeRelease', 'playbackContinuity', 'delayedConsumption',
    'coldAcquisition', 'requestAfterClear', 'builtInAfterClear', 'forcedActivationExpiry'
)
$configPath = if ($FixturePath) { $FixturePath } else { Join-Path $PSScriptRoot 'fixtures/headset_route_probe.json' }
$output = if ([IO.Path]::IsPathRooted($OutputPath)) {
    [IO.Path]::GetFullPath($OutputPath)
} else {
    Join-Path (Get-Location) $OutputPath
}
$outputDir = Split-Path -Parent $output
if ($outputDir) {
    New-Item -ItemType Directory -Force -Path $outputDir | Out-Null
}

function Write-Metadata($value) {
    $value | ConvertTo-Json -Depth 12 -Compress | Set-Content -Path $output -Encoding utf8
}

function New-UnavailableEvidence([string]$source, [string]$reason) {
    [ordered]@{
        status = 'unavailable'
        source = $source
        reason = $reason
        present = $false
    }
}

function Test-WholeNumber($value) {
    return ($value -is [int] -or $value -is [long])
}

function Read-AndValidateConfig {
    $config = Get-Content -Raw $configPath | ConvertFrom-Json
    if ($config.schema -ne $schema -or $config.version -ne $supportedVersion) {
        throw 'Probe fixture schema/version is not supported'
    }
    if (-not (Test-WholeNumber $config.postClearObservationMs) -or
        $config.postClearObservationMs -lt 1 -or $config.postClearObservationMs -gt $maxPostClearObservationMs) {
        throw "Probe postClearObservationMs must be an integer from 1 to $maxPostClearObservationMs"
    }
    if ($config.readDeadlineMs -lt 1 -or $config.readDeadlineMs -gt $maxReadDeadlineMs) {
        throw 'Probe read deadline is outside the configured bound'
    }
    if ($config.teardownDeadlineMs -lt 1 -or $config.teardownDeadlineMs -gt $maxTeardownDeadlineMs) {
        throw 'Probe teardown deadline is outside the configured bound'
    }
    if ($config.maxFramesPerTrial -lt 1 -or $config.maxFramesPerTrial -gt $maxFramesPerTrial) {
        throw 'Probe frame bound is outside the configured bound'
    }
    $address = $config.PSObject.Properties['builtInMicrophoneAddress']
    if ($null -ne $address -and ($address.Value -isnot [string] -or [string]::IsNullOrWhiteSpace($address.Value) -or $address.Value.Length -gt $maxAddressLength)) {
        throw 'Probe builtInMicrophoneAddress must be a non-empty string within its bound'
    }
    if ($null -eq $config.trials -or $config.trials.Count -lt 1 -or $config.trials.Count -gt $maxTrials) {
        throw 'Probe trial count is outside the configured bound'
    }
    $ids = @{}
    foreach ($trial in $config.trials) {
        if ([string]::IsNullOrWhiteSpace($trial.id) -or $ids.ContainsKey($trial.id)) {
            throw 'Probe trial ids must be non-empty and unique'
        }
        $ids[$trial.id] = $true
        if ($trial.requestedRoute -ceq 'builtIn' -and $null -eq $address) {
            throw "Probe builtInMicrophoneAddress is required for a builtIn trial: $($trial.id)"
        }
        if ($allowedScenarios -notcontains $trial.scenario) {
            throw "Probe scenario is not supported: $($trial.scenario)"
        }
        if ($allowedRoutes -cnotcontains $trial.requestedRoute) {
            throw "Probe requestedRoute must be builtIn or bluetoothSco: $($trial.id)"
        }
        $hasOffset = $null -ne $trial.PSObject.Properties['startOffsetMs']
        switch -CaseSensitive ($trial.startCondition) {
            'afterClearOffset' {
                if (-not $hasOffset -or -not (Test-WholeNumber $trial.startOffsetMs) -or
                    $allowedStartOffsetsMs -notcontains $trial.startOffsetMs) {
                    throw "Probe startOffsetMs must be one of $($allowedStartOffsetsMs -join ', '): $($trial.id)"
                }
            }
            { $_ -ceq 'releaseEdge' -or $_ -ceq 'observationWindowEnd' } {
                if ($hasOffset) { throw "Probe startOffsetMs applies only to afterClearOffset: $($trial.id)" }
            }
            default { throw "Probe startCondition must be afterClearOffset, releaseEdge or observationWindowEnd: $($trial.id)" }
        }
        if ($null -ne $trial.holdMs -and (
            -not (Test-WholeNumber $trial.holdMs) -or
            $trial.holdMs -lt 1 -or $trial.holdMs -gt $maxHoldMs
        )) { throw "Probe holdMs must be an integer from 1 to ${maxHoldMs}: $($trial.id)" }
        if ($null -ne $trial.forcedActivationDeadlineMs) {
            if (-not (Test-WholeNumber $trial.forcedActivationDeadlineMs) -or
                $allowedForcedDeadlinesMs -notcontains $trial.forcedActivationDeadlineMs) {
                throw "Probe forcedActivationDeadlineMs must be one of $($allowedForcedDeadlinesMs -join ', '): $($trial.id)"
            }
            if ($trial.requestedRoute -cne 'bluetoothSco' -or $null -ne $trial.holdMs) {
                throw "Probe forced activation expiry needs a bluetoothSco trial without holdMs: $($trial.id)"
            }
        }
        if (-not (Test-WholeNumber $trial.delayedConsumptionMs) -or
            $trial.delayedConsumptionMs -lt 0 -or $trial.delayedConsumptionMs -gt $maxDelayedConsumptionMs) {
            throw "Probe delayed-consumption bound is invalid: $($trial.id)"
        }
    }
    return $config
}

function New-SyntheticTrial($trial) {
    $unavailable = @{ status = 'unavailable'; reason = 'synthetic-no-device' }
    $crossings = [ordered]@{}
    foreach ($threshold in $crossingThresholds) { $crossings["$threshold"] = $null }
    $offset = if ($trial.startCondition -ceq 'afterClearOffset') { $trial.startOffsetMs } else { $null }
    [ordered]@{
        id = $trial.id
        scenario = $trial.scenario
        requestedRoute = $trial.requestedRoute
        status = 'synthetic'
        start = [ordered]@{ condition = $trial.startCondition; offsetMs = $offset; status = 'notStarted'; reason = 'synthetic-no-device' }
        origin = [ordered]@{ event = if ($trial.requestedRoute -ceq 'builtIn') { 'recorderStart' } else { 'request' }; elapsedRealtimeMs = $null; wallClockMs = $null; localTime = $null }
        eventLog = [ordered]@{ events = @(); eventsDropped = 0 }
        edges = [ordered]@{ requestReadSco = $null; connectEdgeMs = $null; lossEdgeMs = $null; clearMs = $null; releaseEdgeMs = $null }
        postClear = [ordered]@{ status = 'notCleared'; observationMs = $null }
        forcedExpiry = if ($null -ne $trial.forcedActivationDeadlineMs) { [ordered]@{ deadlineMs = $trial.forcedActivationDeadlineMs; status = 'notReached' } } else { $null }
        request = if ($trial.requestedRoute -ceq 'builtIn') { @{ status = 'notRequired'; reason = 'routeNotRequested' } } else { @{ status = 'notAttempted'; reason = 'synthetic-no-device' } }
        readiness = $unavailable
        clientFormat = $unavailable
        hold = if ($null -ne $trial.holdMs) { [ordered]@{ requestedMs = $trial.holdMs; elapsedMs = $null; firstNonSilentMs = $null; observedSilentIntervalMs = $null; observedFrames = 0; status = 'unavailable' } } else { $null }
        silencing = [ordered]@{ status = 'unavailable'; reason = 'synthetic-no-device'; firstCrossingMs = $crossings; firstNonSilentMs = $null }
        readerTeardown = @{ status = 'notRequired'; reason = 'synthetic-no-device' }
        recorder = @{ status = 'notRequired'; reason = 'synthetic-no-device' }
        routeRelease = @{ status = 'notRequired'; source = 'AudioManager.clearCommunicationDevice'; reason = 'synthetic-no-device' }
        communicationSink = New-UnavailableEvidence 'AudioManager.communicationDevice' 'synthetic-no-device'
        actualInput = New-UnavailableEvidence 'AudioRecord.routedDevice' 'synthetic-no-device'
        playback = @{ status = 'notObserved'; destination = 'operatorMustRecordSeparately'; scenario = $trial.scenario; delayedConsumptionMs = $trial.delayedConsumptionMs }
        stoppedByOperator = $false
        postClearObservationMs = $config.postClearObservationMs
    }
}

function Assert-PreservedWorkingState {
    if (-not $LastWorkingApkPath -or -not $LastWorkingSettingsPath) {
        throw 'A separately authorized device step requires both the last working APK and settings paths'
    }
    if (-not (Test-Path -LiteralPath $LastWorkingApkPath -PathType Leaf)) {
        throw "Last working APK was not found: $LastWorkingApkPath"
    }
    if (-not (Test-Path -LiteralPath $LastWorkingSettingsPath -PathType Leaf)) {
        throw "Last working settings snapshot was not found: $LastWorkingSettingsPath"
    }
    [ordered]@{
        apkPathProvided = $true
        apkSha256 = (Get-FileHash -LiteralPath $LastWorkingApkPath -Algorithm SHA256).Hash
        settingsPathProvided = $true
        settingsSha256 = (Get-FileHash -LiteralPath $LastWorkingSettingsPath -Algorithm SHA256).Hash
    }
}

$config = Read-AndValidateConfig

if ($Synthetic) {
    Write-Metadata ([ordered]@{
        schema = $resultSchema
        version = $resultVersion
        fixtureVersion = $config.version
        status = 'synthetic'
        metadataOnly = $true
        pcmRetained = $false
        transcriptRetained = $false
        appUid = $null
        postClearObservationMs = $config.postClearObservationMs
        communicationListener = New-UnavailableEvidence 'AudioManager.OnCommunicationDeviceChangedListener' 'synthetic-no-device'
        communicationSink = New-UnavailableEvidence 'AudioManager.communicationDevice' 'synthetic-no-device'
        trials = @($config.trials | ForEach-Object { New-SyntheticTrial $_ })
        systemRecognizerTeardown = @{ status = 'releaseUnavailable'; releaseEvidence = 'unavailable' }
        cleanup = @{ status = 'completed'; routeRequestReleased = $true; rawArtifactsRemoved = $true }
    })
    exit 0
}

if (-not $PrepareDevice -and -not $DeviceRun) {
    $PrepareDevice = $true
}

if ($DeviceRun) {
    if (-not $AuthorizeDeviceStep) {
        throw 'Device work requires explicit -AuthorizeDeviceStep; no app deployment or package stop is performed by this script'
    }
    $preserved = Assert-PreservedWorkingState
    Write-Metadata ([ordered]@{
        schema = $resultSchema
        version = $resultVersion
        status = 'deviceStepNotExecuted'
        metadataOnly = $true
        configValidated = $true
        preservedWorkingState = $preserved
        cleanup = @{ status = 'completed'; routeRequestReleased = $true; rawArtifactsRemoved = $true }
        nextStep = 'Run the device step by hand; this script does not run it'
    })
    throw 'Guided device work is separate from this script; preparation completed without deployment or package stop'
}

if ($PrepareDevice) {
    $preserved = $null
    if ($LastWorkingApkPath -or $LastWorkingSettingsPath) {
        $preserved = Assert-PreservedWorkingState
    }
    Write-Metadata ([ordered]@{
        schema = $resultSchema
        version = $resultVersion
        status = 'prepared'
        metadataOnly = $true
        configValidated = $true
        preservedWorkingState = $preserved
        deviceStep = 'notExecuted'
        cleanup = @{ status = 'completed'; routeRequestReleased = $true; rawArtifactsRemoved = $true }
        nextStep = 'Run any device step by hand; this script does not run one'
    })
}
