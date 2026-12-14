# Exercises real Gradle APK/AAB packaging task graphs and asset preflight
# without a private manifest, model, artifact build, or device, and what
# tool/run_dev.ps1 hands to Flutter, with and without -WakeModel, against
# substitute doppler, flutter and artifact store commands. All fixture files
# are disposable sanitized text.

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "build_secrets.ps1")
$gradleWrapper = Join-Path $root "android\gradlew.bat"
$fixtureDirectory = Join-Path $root "tmp\device-candidate-asset-preflight-regression"
$fixturePersonalAssetDirectory = Join-Path $root "assets\models\personal\test-fixtures"
$fixtureVadAsset = Join-Path $root "assets\models\silero_vad.onnx"
$fixturePersonalManifestRelativePath = "assets/models/personal/test-fixtures/manifest.json"
$fixturePersonalManifest = Join-Path $root ($fixturePersonalManifestRelativePath.Replace("/", "\"))
$retiredFixturePersonalManifestRelativePath = "assets/models/openwakeword/device-candidate-preflight-fixtures/manifest.json"
$personalWakeWordConfigAssetName = "PERSONAL_WAKE_WORD_CONFIG_ASSET"
$flutterDartDefinesPropertyName = "dart-defines"
$runDevCapturePath = Join-Path $fixtureDirectory "run-dev-arguments.txt"
$runDevFlutterShimPath = Join-Path $fixtureDirectory "flutter.cmd"
$runDevDopplerManifestRelativePath = "assets/models/personal/test-fixtures/from-doppler.json"
$runDevDopplerResponsePath = Join-Path $fixtureDirectory "doppler-response.json"
$runDevDopplerShimPath = Join-Path $fixtureDirectory "doppler.cmd"
$runDevStoreCallsPath = Join-Path $fixtureDirectory "store-calls.txt"
$runDevStoreShimPath = Join-Path $fixtureDirectory "python.cmd"
$runDevStoreStubPath = Join-Path $fixtureDirectory "artifact-store-stub.ps1"
$runDevStoreDirectory = Join-Path $fixtureDirectory "store"
# -WakeModel writes into the checkout run_dev lies in, so it runs from a
# disposable one and leaves the models of this checkout alone.
$wakeModelCheckout = Join-Path $fixtureDirectory "wake-model-checkout"
$wakeModelAssetDirectory = "assets/models/personal/promoted"
$wakeModelContentId = "model-0123abcd"
$wakeModelRelease = "1.1.0"
$wakeModelManifestName = "personal_wake_word_runtime.json"
$wakeModelConfigAsset = "$wakeModelAssetDirectory/$wakeModelManifestName"
$preflightGradleTask = ":app:verifyDeviceCandidateAssets"
$deviceCandidatePackagingRoutes = @(
    [PSCustomObject]@{
        Description = "debug APK packaging"
        GradleTask = ":app:packageDebug"
        IncludesNegativeConfigurationGraph = $true
    },
    [PSCustomObject]@{
        Description = "release APK packaging"
        GradleTask = ":app:packageRelease"
        IncludesNegativeConfigurationGraph = $false
    },
    [PSCustomObject]@{
        Description = "release AAB package task"
        GradleTask = ":app:packageReleaseBundle"
        IncludesNegativeConfigurationGraph = $false
    },
    [PSCustomObject]@{
        Description = "release AAB packaging"
        GradleTask = ":app:bundleRelease"
        IncludesNegativeConfigurationGraph = $true
    }
)

function Get-EncodedFlutterDartDefine {
    param([Parameter(Mandatory = $true)][string]$Define)

    return [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Define))
}

function Get-GradleOutputLines {
    param([Parameter(Mandatory = $true)][string]$Output)

    return @($Output.Replace("`r", "").Split([char]10))
}

function Test-GradleTaskOutputLine {
    param(
        [Parameter(Mandatory = $true)][AllowEmptyString()][string]$Line,
        [Parameter(Mandatory = $true)][string]$TaskMarker
    )

    return $Line -eq $TaskMarker -or $Line.StartsWith("$TaskMarker ")
}

function Invoke-GradleAssetPreflight {
    param(
        [Parameter(Mandatory = $true)][string]$Scenario,
        [Parameter(Mandatory = $true)][bool]$ExpectedSuccess,
        [string]$EncodedDartDefines = ""
    )

    $gradleArguments = @("--no-daemon", $preflightGradleTask, "--console=plain")
    if ($EncodedDartDefines -ne "") {
        $gradleArguments += "-P$flutterDartDefinesPropertyName=$EncodedDartDefines"
    }

    $priorErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        Push-Location (Split-Path -Parent $gradleWrapper)
        try {
            $gradleOutput = & .\gradlew.bat @gradleArguments 2>&1 | Out-String
            $exitCode = $LASTEXITCODE
        } finally {
            Pop-Location
        }
    } finally {
        $ErrorActionPreference = $priorErrorActionPreference
    }

    $preflightExecutionMarker = "> Task $preflightGradleTask"
    $preflightOutputLines = @(
        (Get-GradleOutputLines -Output $gradleOutput) |
            Where-Object {
                Test-GradleTaskOutputLine -Line $_ -TaskMarker $preflightExecutionMarker
            }
    )
    if ($preflightOutputLines.Count -eq 0) {
        throw "Asset preflight did not execute for sanitized $Scenario"
    }
    $preflightFailed = @(
        $preflightOutputLines | Where-Object { $_.EndsWith(" FAILED") }
    ).Count -ne 0
    if ($ExpectedSuccess -and ($exitCode -ne 0 -or $preflightFailed)) {
        throw "Asset preflight rejected the sanitized valid $Scenario fixture"
    }
    if (-not $ExpectedSuccess -and ($exitCode -eq 0 -or -not $preflightFailed)) {
        throw "Asset preflight did not reject the sanitized $Scenario fixture"
    }
}

function Invoke-GradlePackagingTaskGraphCheck {
    param(
        [Parameter(Mandatory = $true)]$PackagingRoute,
        [Parameter(Mandatory = $true)][string]$Scenario,
        [string]$EncodedDartDefines = ""
    )

    $gradleArguments = @("--no-daemon", $PackagingRoute.GradleTask, "--dry-run", "--console=plain")
    if ($EncodedDartDefines -ne "") {
        $gradleArguments += "-P$flutterDartDefinesPropertyName=$EncodedDartDefines"
    }

    $priorErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        Push-Location (Split-Path -Parent $gradleWrapper)
        try {
            # Gradle wrapper echo can expose encoded Dart-define arguments;
            # retain the sanitized fixture output only long enough to assert
            # task wiring, and never render it.
            $gradleOutput = & .\gradlew.bat @gradleArguments 2>&1 | Out-String
            $exitCode = $LASTEXITCODE
        } finally {
            Pop-Location
        }
    } finally {
        $ErrorActionPreference = $priorErrorActionPreference
    }

    if ($exitCode -ne 0) {
        throw "Gradle task graph did not resolve for sanitized $Scenario $($PackagingRoute.Description)"
    }
    $gradleOutputLines = Get-GradleOutputLines -Output $gradleOutput
    $preflightTaskIndex = -1
    $packagingTaskIndex = -1
    for ($lineIndex = 0; $lineIndex -lt $gradleOutputLines.Count; $lineIndex++) {
        $line = $gradleOutputLines[$lineIndex]
        if (
            (Test-GradleTaskOutputLine -Line $line -TaskMarker $preflightGradleTask) -and
            $preflightTaskIndex -lt 0
        ) {
            $preflightTaskIndex = $lineIndex
        }
        if (
            (Test-GradleTaskOutputLine -Line $line -TaskMarker $PackagingRoute.GradleTask) -and
            $packagingTaskIndex -lt 0
        ) {
            $packagingTaskIndex = $lineIndex
        }
    }
    if ($preflightTaskIndex -lt 0) {
        throw "Gradle task graph omitted asset preflight for sanitized $Scenario $($PackagingRoute.Description)"
    }
    if ($packagingTaskIndex -lt 0) {
        throw "Gradle task graph omitted sanitized $Scenario $($PackagingRoute.Description)"
    }
    if ($preflightTaskIndex -gt $packagingTaskIndex) {
        throw "Gradle task graph schedules asset preflight after sanitized $Scenario $($PackagingRoute.Description)"
    }
}

function Assert-True {
    param([bool]$Condition, [Parameter(Mandatory = $true)][string]$Failure)

    if (-not $Condition) {
        throw $Failure
    }
}

function Get-ExpectedFlutterBuildArguments {
    param([Parameter(Mandatory = $true)][string]$ManifestAsset)

    $arguments = @("build", "apk", "--debug")
    foreach ($buildSecretName in $BuildSecretNames) {
        $arguments += "--dart-define=$buildSecretName=sanitized-fixture-only"
    }
    $arguments += "--dart-define=$personalWakeWordConfigAssetName=$ManifestAsset"
    return $arguments -join " "
}

# The artifact store the substitute serves: one promoted model package and the
# version document "show" prints for it. A fault changes one thing about it.
function Reset-WakeModelFixture {
    param([string]$Fault = "")

    foreach ($path in $runDevStoreDirectory, $wakeModelCheckout, $runDevStoreCallsPath, $runDevCapturePath) {
        if (Test-Path -LiteralPath $path) {
            Remove-Item -LiteralPath $path -Recurse -Force
        }
    }

    $package = Join-Path $runDevStoreDirectory "package"
    New-Item -ItemType Directory -Path (Join-Path $package "run") | Out-Null
    $manifest = [ordered]@{
        schema = "personal-wake-word-runtime"
        version = 2
        modelVersion = "0.0.0"
        melAsset = "assets/models/personal/melspectrogram.tflite"
        embeddingAsset = "assets/models/personal/embedding_model.tflite"
        classifierAsset = "assets/models/personal/classifier.tflite"
        threshold = 0.6
        warmupSteps = 33
        cooldownSamples = 16000
    }
    if ($Fault -eq "earlier manifest schema") {
        $manifest["schema"] = "personal-wake-word-runtime-v1"
        $manifest.Remove("version")
        $manifest.Remove("modelVersion")
    }
    [IO.File]::WriteAllText((Join-Path $package $wakeModelManifestName), ($manifest | ConvertTo-Json))
    foreach ($relativePath in "melspectrogram.tflite", "embedding_model.tflite", "classifier.tflite", "run\checkpoint.npz") {
        [IO.File]::WriteAllText((Join-Path $package $relativePath), "sanitized $relativePath")
    }

    $files = @(
        foreach ($file in (Get-ChildItem -LiteralPath $package -Recurse -File)) {
            [ordered]@{
                path = $file.FullName.Substring($package.Length + 1).Replace("\", "/")
                bytes = $file.Length
                sha256 = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
            }
        }
    )
    $release = $wakeModelRelease
    if ($Fault -eq "no release") {
        $release = $null
    }
    $version = [ordered]@{
        kind = "model"
        content_id = $wakeModelContentId
        files = $files
        release = $release
        aliases = @("on-phone")
    }
    [IO.File]::WriteAllText((Join-Path $runDevStoreDirectory "version.json"), ($version | ConvertTo-Json -Depth 4))

    # An earlier build left a file in the asset directory.
    $assetDirectory = Join-Path $wakeModelCheckout $wakeModelAssetDirectory
    New-Item -ItemType Directory -Path (Join-Path $wakeModelCheckout "tool"), $assetDirectory | Out-Null
    foreach ($script in "run_dev.ps1", "build_secrets.ps1", "android_device.ps1", "wake_model_assets.ps1") {
        Copy-Item -LiteralPath (Join-Path $root "tool\$script") -Destination (Join-Path $wakeModelCheckout "tool")
    }
    [IO.File]::WriteAllText((Join-Path $assetDirectory ".gitkeep"), "")
    [IO.File]::WriteAllText((Join-Path $assetDirectory "earlier.tflite"), "sanitized earlier model")
}

function Get-WakeModelAssetNames {
    $assetDirectory = Join-Path $wakeModelCheckout $wakeModelAssetDirectory
    return (@(Get-ChildItem -LiteralPath $assetDirectory -Force | ForEach-Object { $_.Name } | Sort-Object) -join " ")
}

# Runs inside Invoke-RunDevBuildForwardingCheck, which provides the substitute
# doppler and flutter commands.
function Invoke-RunDevWakeModelCheck {
    [IO.File]::WriteAllLines(
        $runDevStoreStubPath,
        @(
            'param([string]$Command, [string]$Reference, [string]$Destination)',
            "`$store = '$runDevStoreDirectory'",
            'function Deny($Refusal) { [Console]::Error.WriteLine("refused: $Refusal"); exit 1 }',
            'if ($Command -eq "show") {',
            "    if (`$Reference -cne 'model@$wakeModelRelease' -and `$Reference -cne 'model@on-phone') { Deny `"reference_unknown: `$Reference`" }",
            '    Get-Content -LiteralPath "$store\version.json" -Raw',
            '    exit 0',
            '}',
            'if ($Command -eq "pull") {',
            '    if ($env:RUN_DEV_STORE_PULL -eq "refused") { Deny "object_digest_mismatch: classifier.tflite" }',
            '    New-Item -ItemType Directory -Force -Path $Destination | Out-Null',
            '    Copy-Item -Path "$store\package\*" -Destination $Destination -Recurse -Force',
            '    if ($env:RUN_DEV_STORE_PULL) { [IO.File]::AppendAllText((Join-Path $Destination $env:RUN_DEV_STORE_PULL), "corrupted") }',
            '    "{}"',
            '    exit 0',
            '}',
            'exit 99'
        )
    )
    [IO.File]::WriteAllLines(
        $runDevStoreShimPath,
        @(
            "@echo off",
            ">> `"$runDevStoreCallsPath`" echo %*",
            "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$runDevStoreStubPath`" %4 %5 %6",
            "exit /b %ERRORLEVEL%"
        )
    )
    $resolvedPython = (Get-Command python -CommandType Application | Select-Object -First 1).Source
    Assert-True ($resolvedPython -eq $runDevStoreShimPath) "The substitute artifact store is not the python on PATH: $resolvedPython"

    $runDevScript = Join-Path $wakeModelCheckout "tool\run_dev.ps1"
    $package = Join-Path $wakeModelCheckout "assets\models\personal\packages\$wakeModelContentId"

    # By release number with a manifest configured by the caller, by alias without one.
    $builds = @(
        @{ Reference = $wakeModelRelease; CallerAsset = $fixturePersonalManifestRelativePath },
        @{ Reference = "on-phone"; CallerAsset = "" }
    )
    foreach ($wakeModelBuild in $builds) {
        Reset-WakeModelFixture
        $reference = $wakeModelBuild.Reference
        [Environment]::SetEnvironmentVariable($personalWakeWordConfigAssetName, $wakeModelBuild.CallerAsset, "Process")
        $output = @(
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "& '$runDevScript' -Build -WakeModel $reference; 'run-dev-exit=' + `$LASTEXITCODE; 'caller-asset-after=' + `$env:$personalWakeWordConfigAssetName"
        )
        Assert-True ($output -contains "run-dev-exit=0") "run_dev -WakeModel $reference failed: $($output -join "`n")"
        Assert-True ($output -contains "caller-asset-after=$($wakeModelBuild.CallerAsset)") "run_dev -WakeModel $reference did not restore the caller's $personalWakeWordConfigAssetName"

        $captured = @(Get-Content -LiteralPath $runDevCapturePath | ForEach-Object { $_.TrimEnd() })
        Assert-True ($captured[0] -ceq (Get-ExpectedFlutterBuildArguments $wakeModelConfigAsset)) "run_dev -WakeModel $reference passed other arguments to Flutter"
        Assert-True ($captured -ccontains "flutter-config-asset=[$wakeModelConfigAsset]") "run_dev -WakeModel $reference did not set $personalWakeWordConfigAssetName for Flutter"

        $storeCalls = @(Get-Content -LiteralPath $runDevStoreCallsPath | ForEach-Object { $_.TrimEnd() }) -join "`n"
        $expectedStoreCalls = @(
            "-B -m tool.artifact_store show model@$reference",
            "-B -m tool.artifact_store pull $wakeModelContentId $package"
        ) -join "`n"
        Assert-True ($storeCalls -ceq $expectedStoreCalls) "run_dev -WakeModel $reference called the artifact store otherwise: $storeCalls"

        $assetNames = Get-WakeModelAssetNames
        Assert-True ($assetNames -ceq ".gitkeep classifier.tflite embedding_model.tflite melspectrogram.tflite $wakeModelManifestName") "run_dev -WakeModel $reference left these assets: $assetNames"
        $manifest = Get-Content -LiteralPath (Join-Path $wakeModelCheckout $wakeModelConfigAsset) -Raw | ConvertFrom-Json
        $expectedMembers = [ordered]@{
            schema = "personal-wake-word-runtime"
            version = 2
            modelVersion = $wakeModelRelease
            melAsset = "$wakeModelAssetDirectory/melspectrogram.tflite"
            embeddingAsset = "$wakeModelAssetDirectory/embedding_model.tflite"
            classifierAsset = "$wakeModelAssetDirectory/classifier.tflite"
            threshold = 0.6
            warmupSteps = 33
            cooldownSamples = 16000
        }
        $memberNames = @($manifest.PSObject.Properties | ForEach-Object { $_.Name } | Sort-Object) -join " "
        Assert-True ($memberNames -ceq (@($expectedMembers.Keys | Sort-Object) -join " ")) "run_dev -WakeModel $reference wrote these manifest members: $memberNames"
        foreach ($member in $expectedMembers.Keys) {
            Assert-True ($manifest.$member -ceq $expectedMembers[$member]) "run_dev -WakeModel $reference wrote another $member into the manifest: $($manifest.$member)"
        }
        foreach ($modelName in "melspectrogram.tflite", "embedding_model.tflite", "classifier.tflite") {
            $assetText = [IO.File]::ReadAllText((Join-Path $wakeModelCheckout "$wakeModelAssetDirectory\$modelName"))
            Assert-True ($assetText -ceq "sanitized $modelName") "run_dev -WakeModel $reference did not copy $modelName"
        }
        Write-Host "ok: -WakeModel $reference"
    }

    # Each refusal ends the run before Flutter and leaves the assets as they were.
    $refusals = @(
        @{ Scenario = "an unpromoted model"; Reference = "trial"; Fault = ""; Pull = ""; Name = "reference_unknown" },
        @{ Scenario = "a version without a release"; Reference = $wakeModelRelease; Fault = "no release"; Pull = ""; Name = "wake_model_not_promoted" },
        @{ Scenario = "a pull the store refuses"; Reference = $wakeModelRelease; Fault = ""; Pull = "refused"; Name = "object_digest_mismatch" },
        @{ Scenario = "a changed model file"; Reference = $wakeModelRelease; Fault = ""; Pull = "classifier.tflite"; Name = "wake_model_hash_mismatch" },
        @{ Scenario = "a changed file outside the build"; Reference = $wakeModelRelease; Fault = ""; Pull = "run\checkpoint.npz"; Name = "wake_model_hash_mismatch" },
        @{ Scenario = "an earlier manifest schema"; Reference = $wakeModelRelease; Fault = "earlier manifest schema"; Pull = ""; Name = "wake_model_manifest_unsupported" }
    )
    foreach ($case in $refusals) {
        Reset-WakeModelFixture -Fault $case.Fault
        $env:RUN_DEV_STORE_PULL = $case.Pull
        try {
            $refusal = (& cmd.exe /c "powershell.exe -NoProfile -ExecutionPolicy Bypass -File ""$runDevScript"" -Build -WakeModel $($case.Reference) 2>&1") -join "`n"
            $refusalExitCode = $LASTEXITCODE
        } finally {
            Remove-Item -Path Env:RUN_DEV_STORE_PULL -ErrorAction SilentlyContinue
        }
        Assert-True ($refusalExitCode -ne 0) "run_dev built with $($case.Scenario)"
        # PowerShell wraps long error text at the console width.
        $unwrapped = $refusal.Replace("`r", "").Replace("`n", "")
        Assert-True ($unwrapped.Contains("refused: $($case.Name)")) "run_dev refused $($case.Scenario) without naming $($case.Name): $refusal"
        Assert-True (-not $refusal.Contains("sanitized-fixture-only")) "run_dev refusal printed a configured value"
        Assert-True (-not (Test-Path -LiteralPath $runDevCapturePath)) "run_dev started Flutter with $($case.Scenario)"
        $assetNames = Get-WakeModelAssetNames
        Assert-True ($assetNames -ceq ".gitkeep earlier.tflite") "run_dev changed the assets for $($case.Scenario): $assetNames"
        Write-Host "ok: refuses $($case.Scenario)"
    }
}

# What -WakeModel writes must be bundled into the app and ignored by Git.
function Invoke-WakeModelAssetDeclarationCheck {
    $declaration = "    - $wakeModelAssetDirectory/"
    Assert-True (@(Get-Content -LiteralPath (Join-Path $root "pubspec.yaml")) -ccontains $declaration) "pubspec.yaml does not bundle $wakeModelAssetDirectory/"
    # A fresh checkout has the declared directory only while a file in it is tracked.
    $tracked = @(& git -C $root ls-files -- $wakeModelAssetDirectory)
    Assert-True ($tracked -ccontains "$wakeModelAssetDirectory/.gitkeep") "$wakeModelAssetDirectory/.gitkeep is not tracked"
    foreach ($generated in $wakeModelConfigAsset, "$wakeModelAssetDirectory/classifier.tflite", "assets/models/personal/packages/$wakeModelContentId/classifier.tflite") {
        & git -C $root check-ignore -q $generated
        Assert-True ($LASTEXITCODE -eq 0) "Git does not ignore $generated"
    }
    Write-Host "ok: the app bundles $wakeModelAssetDirectory/ and Git ignores the models in it"
}

function Invoke-RunDevBuildForwardingCheck {
    param([Parameter(Mandatory = $true)][string]$ProcessManifestPath)

    $dopplerResponse = [ordered]@{
        ELEVENLABS_API_KEY = "sanitized-fixture-only"
        GROQ_API_KEY = "sanitized-fixture-only"
        OPENAI_API_KEY = "sanitized-fixture-only"
        SPOTIFY_CLIENT_ID = "sanitized-fixture-only"
        $personalWakeWordConfigAssetName = $runDevDopplerManifestRelativePath
    }
    [IO.File]::WriteAllText($runDevDopplerResponsePath, ($dopplerResponse | ConvertTo-Json))
    [IO.File]::WriteAllLines(
        $runDevDopplerShimPath,
        @(
            "@echo off",
            "type `"$runDevDopplerResponsePath`"",
            "exit /b 0"
        )
    )
    [IO.File]::WriteAllLines(
        $runDevFlutterShimPath,
        @(
            "@echo off",
            "> `"%RUN_DEV_CAPTURE_PATH%`" echo %*",
            ">> `"%RUN_DEV_CAPTURE_PATH%`" echo flutter-debug=[%DEBUG%]",
            ">> `"%RUN_DEV_CAPTURE_PATH%`" echo flutter-config-asset=[%$personalWakeWordConfigAssetName%]",
            "exit /b 0"
        )
    )

    # Without -WakeModel nothing may reach the artifact store.
    [IO.File]::WriteAllLines(
        $runDevStoreShimPath,
        @(
            "@echo off",
            ">> `"$runDevStoreCallsPath`" echo %*",
            "exit /b 99"
        )
    )

    $previousPath = $env:Path
    $previousCapturePath = $env:RUN_DEV_CAPTURE_PATH
    $previousLocalAppData = $env:LOCALAPPDATA
    $previousDebug = $env:DEBUG
    try {
        $env:Path = "$fixtureDirectory;$previousPath"
        $env:RUN_DEV_CAPTURE_PATH = $runDevCapturePath
        Set-Item -Path "Env:$personalWakeWordConfigAssetName" -Value $ProcessManifestPath
        $env:LOCALAPPDATA = Join-Path $fixtureDirectory "local-app-data"
        Save-DopplerServiceToken -Token (ConvertTo-SecureString "dp.st.dev.sanitized-fixture-token" -AsPlainText -Force)

        $env:DEBUG = "caller-debug"
        $runDevScript = Join-Path $root "tool\run_dev.ps1"
        $runDevOutput = @(
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "& '$runDevScript' -Build; 'run-dev-exit=' + `$LASTEXITCODE; 'caller-debug-after=' + `$env:DEBUG"
        )
        if ($runDevOutput -notcontains "run-dev-exit=0") {
            throw "run_dev build forwarding fixture failed"
        }
        if ($runDevOutput -notcontains "caller-debug-after=caller-debug") {
            throw "run_dev did not restore the caller's DEBUG"
        }

        $capturedArguments = [IO.File]::ReadAllText($runDevCapturePath)
        if (-not $capturedArguments.Contains("flutter-debug=[]")) {
            throw "run_dev started Flutter with DEBUG set"
        }
        $expectedProcessDefine = "--dart-define=$personalWakeWordConfigAssetName=$ProcessManifestPath"
        $unexpectedDopplerDefine = "--dart-define=$personalWakeWordConfigAssetName=$runDevDopplerManifestRelativePath"
        if (-not $capturedArguments.Contains($expectedProcessDefine)) {
            throw "run_dev did not forward the current-process personal manifest configuration"
        }
        if ($capturedArguments.Contains($unexpectedDopplerDefine)) {
            throw "run_dev used the Doppler personal manifest configuration"
        }
        foreach ($buildSecretName in $BuildSecretNames) {
            if (-not $capturedArguments.Contains("--dart-define=$buildSecretName=sanitized-fixture-only")) {
                throw "run_dev did not forward $buildSecretName"
            }
        }
        $buildLine = @(Get-Content -LiteralPath $runDevCapturePath)[0].TrimEnd()
        Assert-True ($buildLine -ceq (Get-ExpectedFlutterBuildArguments $ProcessManifestPath)) "run_dev without -WakeModel changed the Flutter arguments"
        Assert-True (-not (Test-Path -LiteralPath $runDevStoreCallsPath)) "run_dev without -WakeModel called the artifact store"

        Invoke-RunDevWakeModelCheck
        Set-Item -Path "Env:$personalWakeWordConfigAssetName" -Value $ProcessManifestPath

        # The winner STT key is mandatory: without a value run_dev refuses
        # before Flutter starts, names the variable and prints no value.
        $dopplerResponse["ELEVENLABS_API_KEY"] = ""
        [IO.File]::WriteAllText($runDevDopplerResponsePath, ($dopplerResponse | ConvertTo-Json))
        Remove-Item -LiteralPath $runDevCapturePath -Force -ErrorAction SilentlyContinue
        $refusal = (& cmd.exe /c "powershell.exe -NoProfile -ExecutionPolicy Bypass -File ""$runDevScript"" -Build 2>&1") -join "`n"
        $refusalExitCode = $LASTEXITCODE
        if ($refusalExitCode -eq 0) {
            throw "run_dev built without ELEVENLABS_API_KEY"
        }
        if (-not $refusal.Contains("ELEVENLABS_API_KEY")) {
            throw "run_dev refusal did not name ELEVENLABS_API_KEY"
        }
        if ($refusal.Contains("sanitized-fixture-only")) {
            throw "run_dev refusal printed a configured value"
        }
        if (Test-Path -LiteralPath $runDevCapturePath) {
            throw "run_dev started Flutter without ELEVENLABS_API_KEY"
        }
    } finally {
        $env:Path = $previousPath
        $env:LOCALAPPDATA = $previousLocalAppData
        if ($null -eq $previousDebug) {
            Remove-Item -Path Env:DEBUG -ErrorAction SilentlyContinue
        } else {
            $env:DEBUG = $previousDebug
        }
        if ($null -eq $previousCapturePath) {
            Remove-Item -Path Env:RUN_DEV_CAPTURE_PATH -ErrorAction SilentlyContinue
        } else {
            $env:RUN_DEV_CAPTURE_PATH = $previousCapturePath
        }
    }
}

if (-not (Test-Path -LiteralPath $gradleWrapper)) {
    throw "Gradle wrapper is unavailable for the preflight regression"
}
if (Test-Path -LiteralPath $fixtureDirectory) {
    throw "Preflight fixture directory already exists"
}
if (Test-Path -LiteralPath $fixtureVadAsset) {
    throw "Preflight fixture must not overwrite an existing VAD asset"
}
if (Test-Path -LiteralPath $fixturePersonalManifest) {
    throw "Preflight fixture must not overwrite an existing personal manifest"
}
if (Test-Path -LiteralPath $fixturePersonalAssetDirectory) {
    throw "Preflight fixture directory already exists"
}

$previousPersonalWakeWordConfigAsset = [Environment]::GetEnvironmentVariable(
    $personalWakeWordConfigAssetName,
    [EnvironmentVariableTarget]::Process
)
$resolvedFixtureDirectory = [IO.Path]::GetFullPath($fixtureDirectory)
$resolvedTemporaryRoot = [IO.Path]::GetFullPath((Join-Path $root "tmp"))
$resolvedPersonalFixtureDirectory = [IO.Path]::GetFullPath($fixturePersonalAssetDirectory)
$resolvedPersonalAssetRoot = [IO.Path]::GetFullPath((Join-Path $root "assets\models\personal"))
$temporaryRootPrefix = "$resolvedTemporaryRoot$([IO.Path]::DirectorySeparatorChar)"
$personalAssetRootPrefix = "$resolvedPersonalAssetRoot$([IO.Path]::DirectorySeparatorChar)"

if (-not $resolvedFixtureDirectory.StartsWith($temporaryRootPrefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Preflight fixture cleanup target is outside tmp"
}
if (-not $resolvedPersonalFixtureDirectory.StartsWith($personalAssetRootPrefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Personal fixture cleanup target is outside the personal asset root"
}

try {
    New-Item -ItemType Directory -Path $fixtureDirectory | Out-Null
    New-Item -ItemType Directory -Path $fixturePersonalAssetDirectory | Out-Null
    [IO.File]::WriteAllText($fixtureVadAsset, "sanitized-vad-fixture")
    [IO.File]::WriteAllText($fixturePersonalManifest, "sanitized-personal-manifest-fixture")

    $validDartDefines = Get-EncodedFlutterDartDefine "$personalWakeWordConfigAssetName=$fixturePersonalManifestRelativePath"
    $invalidDartDefines = Get-EncodedFlutterDartDefine "$personalWakeWordConfigAssetName=$retiredFixturePersonalManifestRelativePath"

    Set-Item -Path "Env:$personalWakeWordConfigAssetName" -Value $retiredFixturePersonalManifestRelativePath
    Invoke-GradleAssetPreflight -Scenario "Flutter-defined valid configuration" -ExpectedSuccess $true -EncodedDartDefines $validDartDefines
    foreach ($packagingRoute in $deviceCandidatePackagingRoutes) {
        Invoke-GradlePackagingTaskGraphCheck -PackagingRoute $packagingRoute -Scenario "Flutter-defined valid configuration" -EncodedDartDefines $validDartDefines
    }

    Remove-Item -Path "Env:$personalWakeWordConfigAssetName" -ErrorAction SilentlyContinue
    Invoke-GradleAssetPreflight -Scenario "missing configuration" -ExpectedSuccess $false
    foreach ($packagingRoute in @($deviceCandidatePackagingRoutes | Where-Object { $_.IncludesNegativeConfigurationGraph })) {
        Invoke-GradlePackagingTaskGraphCheck -PackagingRoute $packagingRoute -Scenario "missing configuration"
    }

    Set-Item -Path "Env:$personalWakeWordConfigAssetName" -Value $fixturePersonalManifestRelativePath
    Invoke-GradleAssetPreflight -Scenario "invalid Flutter-defined configuration" -ExpectedSuccess $false -EncodedDartDefines $invalidDartDefines
    foreach ($packagingRoute in @($deviceCandidatePackagingRoutes | Where-Object { $_.IncludesNegativeConfigurationGraph })) {
        Invoke-GradlePackagingTaskGraphCheck -PackagingRoute $packagingRoute -Scenario "invalid Flutter-defined configuration" -EncodedDartDefines $invalidDartDefines
    }

    Invoke-WakeModelAssetDeclarationCheck
    Invoke-RunDevBuildForwardingCheck -ProcessManifestPath $fixturePersonalManifestRelativePath
    Write-Host "PASS: Gradle APK/AAB routes and run_dev use the sanitized personal manifest configuration contract, and -WakeModel builds a verified promoted model."
} finally {
    Remove-Item -LiteralPath $fixtureVadAsset -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $fixturePersonalManifest -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $fixturePersonalAssetDirectory -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $fixtureDirectory -Recurse -Force -ErrorAction SilentlyContinue
    $remainingFixturePaths = @(
        $fixtureVadAsset,
        $fixturePersonalManifest,
        $fixturePersonalAssetDirectory,
        $fixtureDirectory
    ) | Where-Object { Test-Path -LiteralPath $_ }
    if ($remainingFixturePaths.Count -ne 0) {
        throw "Preflight fixture cleanup did not remove every disposable path"
    }
    if ($null -eq $previousPersonalWakeWordConfigAsset) {
        Remove-Item -Path "Env:$personalWakeWordConfigAssetName" -ErrorAction SilentlyContinue
    } else {
        Set-Item -Path "Env:$personalWakeWordConfigAssetName" -Value $previousPersonalWakeWordConfigAsset
    }
}
