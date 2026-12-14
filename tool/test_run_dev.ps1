# Exercises how tool/run_dev.ps1 reaches a device, with substitute adb, flutter
# and doppler commands: no device, Flutter SDK, account or network. The test
# PATH holds the substitutes and Windows only, LOCALAPPDATA is a fixture and the
# device serials do not exist, so no real device can be reached.
#
# Each case compares the complete list of adb and flutter calls, so a call that
# is not listed (an uninstall, a flutter run) fails it.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File tool/test_run_dev.ps1
#
# NOTE: keep this file pure ASCII (PowerShell 5.1 parses .ps1 as ANSI).

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "build_secrets.ps1")
$runDevScript = Join-Path $root "tool\run_dev.ps1"
$fixtureDirectory = Join-Path $root "tmp\run-dev-regression"
$adbDirectory = Join-Path $fixtureDirectory "adb"
$callsPath = Join-Path $fixtureDirectory "calls.txt"
$debugPath = Join-Path $fixtureDirectory "flutter-debug.txt"
$devicesPath = Join-Path $fixtureDirectory "devices.txt"
$packagesPath = Join-Path $fixtureDirectory "packages.txt"
$installPath = Join-Path $fixtureDirectory "install.txt"
$startPath = Join-Path $fixtureDirectory "start.txt"

$phone = "FIXTUREPHONE01"
$emulator = "fixture-emulator-5554"
$applicationId = "io.github.tensorlord.rubato"
$manifestAsset = "assets/models/personal/fixture/manifest.json"
$fixtureValue = "disposable-fixture-value"
$apkPath = Join-Path $root "build\app\outputs\flutter-apk\app-debug.apk"

$secretDefines = @(
    "--dart-define=ELEVENLABS_API_KEY=$fixtureValue",
    "--dart-define=GROQ_API_KEY=$fixtureValue",
    "--dart-define=OPENAI_API_KEY=$fixtureValue",
    "--dart-define=SPOTIFY_CLIENT_ID=$fixtureValue",
    "--dart-define=PERSONAL_WAKE_WORD_CONFIG_ASSET=$manifestAsset"
) -join " "
$mockDefines = "$secretDefines --dart-define=API_BASE_URL=http://127.0.0.1:8080/v1"

function Get-DevicesCall {
    return "adb devices"
}

function Get-VersionCall {
    param([string]$Serial)

    return "adb -s $Serial shell pm list packages --show-versioncode $applicationId"
}

function Get-BuildCall {
    param([string]$BuildNumber = "", [string]$Defines = $secretDefines)

    $number = ""
    if ($BuildNumber) {
        $number = "--build-number=$BuildNumber "
    }
    return "flutter build apk --debug $number$Defines"
}

function Get-InstallCall {
    param([string]$Serial)

    return "adb -s $Serial install -r $apkPath"
}

function Get-StartCall {
    param([string]$Serial)

    return "adb -s $Serial shell am start -W -a android.intent.action.MAIN -c android.intent.category.LAUNCHER --ez enable-checked-mode true --ez verify-entry-points true -n $applicationId/.MainActivity"
}

function Get-AttachCall {
    param([string]$Serial, [string]$Defines = $secretDefines)

    return "flutter attach -d $Serial $Defines"
}

function Set-DeviceList {
    param([string[]]$Lines)

    [IO.File]::WriteAllLines($devicesPath, @("List of devices attached") + $Lines + @(""))
}

# One ready phone that has the app installed and a successful run.
function Reset-Fixture {
    Set-DeviceList @("$phone`tdevice")
    # The package filter of pm matches substrings, so a neighbour is listed too.
    [IO.File]::WriteAllLines($packagesPath, @(
            "package:$applicationId.companion versionCode:900",
            "package:$applicationId versionCode:616"
        ))
    [IO.File]::WriteAllLines($installPath, @("Performing Streamed Install", "Success"))
    [IO.File]::WriteAllLines($startPath, @("Starting: Intent { }", "Status: ok", "Complete"))
    $env:FAKE_ADB_VERSION_EXIT = "0"
    $env:FAKE_ADB_INSTALL_EXIT = "0"
    $env:FAKE_FLUTTER_BUILD_EXIT = "0"
    Remove-Item -LiteralPath $callsPath, $debugPath -Force -ErrorAction SilentlyContinue
}

function Assert-True {
    param([bool]$Condition, [Parameter(Mandatory = $true)][string]$Failure)

    if (-not $Condition) {
        throw $Failure
    }
}

function Invoke-RunDevCase {
    param(
        [Parameter(Mandatory = $true)][string]$Scenario,
        [string]$Arguments = "",
        [Parameter(Mandatory = $true)][AllowEmptyCollection()][string[]]$ExpectedCalls,
        [bool]$ExpectedSuccess = $true,
        [string]$ExpectedText = ""
    )

    $output = (& cmd.exe /c "powershell.exe -NoProfile -ExecutionPolicy Bypass -File ""$runDevScript"" $Arguments 2>&1") -join "`n"
    $exitCode = $LASTEXITCODE
    $calls = @()
    if (Test-Path -LiteralPath $callsPath) {
        $calls = @(Get-Content -LiteralPath $callsPath | ForEach-Object { $_.TrimEnd() })
    }
    $actual = $calls -join "`n"
    $expected = $ExpectedCalls -join "`n"
    Assert-True ($actual -ceq $expected) "${Scenario}: unexpected calls.`nExpected:`n$expected`nActual:`n$actual`nOutput:`n$($output.Replace($fixtureValue, '<fixture>'))"
    if ($ExpectedSuccess) {
        Assert-True ($exitCode -eq 0) "${Scenario}: run_dev failed with exit code $exitCode"
    } else {
        Assert-True ($exitCode -ne 0) "${Scenario}: run_dev reported success"
        # PowerShell wraps long error text at the console width.
        $unwrapped = $output.Replace("`r", "").Replace("`n", "")
        Assert-True ($unwrapped.Contains($ExpectedText)) "${Scenario}: failed for another reason: $($output.Replace($fixtureValue, '<fixture>'))"
        Assert-True (-not $output.Contains($fixtureValue)) "${Scenario}: printed a secret value"
    }
    if (Test-Path -LiteralPath $debugPath) {
        foreach ($line in (Get-Content -LiteralPath $debugPath)) {
            Assert-True ($line.TrimEnd() -ceq "[]") "${Scenario}: Flutter started with DEBUG set"
        }
    }
    Write-Host "ok: $Scenario"
}

if (Test-Path -LiteralPath $fixtureDirectory) {
    throw "run_dev fixture directory already exists: $fixtureDirectory"
}

$environmentNames = @(
    "Path", "LOCALAPPDATA", "DEBUG", "ANDROID_SERIAL", "PERSONAL_WAKE_WORD_CONFIG_ASSET",
    "FAKE_ADB_VERSION_EXIT", "FAKE_ADB_INSTALL_EXIT", "FAKE_FLUTTER_BUILD_EXIT"
)
$previousEnvironment = @{}
foreach ($name in $environmentNames) {
    $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
}

try {
    New-Item -ItemType Directory -Path $adbDirectory | Out-Null
    [IO.File]::WriteAllLines((Join-Path $adbDirectory "adb.cmd"), @(
            "@echo off",
            ">> `"$callsPath`" echo adb %*",
            "if `"%1`"==`"devices`" goto devices",
            "if `"%3`"==`"install`" goto install",
            "if `"%4`"==`"pm`" goto version",
            "if `"%4`"==`"am`" goto start",
            "exit /b 99",
            ":devices",
            "type `"$devicesPath`"",
            "exit /b 0",
            ":version",
            "type `"$packagesPath`"",
            "exit /b %FAKE_ADB_VERSION_EXIT%",
            ":install",
            "type `"$installPath`"",
            "exit /b %FAKE_ADB_INSTALL_EXIT%",
            ":start",
            "type `"$startPath`"",
            "exit /b 0"
        ))
    [IO.File]::WriteAllLines((Join-Path $fixtureDirectory "flutter.cmd"), @(
            "@echo off",
            ">> `"$callsPath`" echo flutter %*",
            ">> `"$debugPath`" echo [%DEBUG%]",
            "if `"%1`"==`"build`" exit /b %FAKE_FLUTTER_BUILD_EXIT%",
            "exit /b 0"
        ))
    $dopplerResponsePath = Join-Path $fixtureDirectory "doppler-response.json"
    $dopplerResponse = [ordered]@{}
    foreach ($name in $BuildSecretNames) {
        $dopplerResponse[$name] = $fixtureValue
    }
    [IO.File]::WriteAllText($dopplerResponsePath, ($dopplerResponse | ConvertTo-Json))
    [IO.File]::WriteAllLines((Join-Path $fixtureDirectory "doppler.cmd"), @(
            "@echo off",
            "type `"$dopplerResponsePath`"",
            "exit /b 0"
        ))

    $windowsPath = "$env:SystemRoot\System32;$env:SystemRoot\System32\WindowsPowerShell\v1.0"
    $env:Path = "$adbDirectory;$fixtureDirectory;$windowsPath"
    $env:LOCALAPPDATA = Join-Path $fixtureDirectory "local-app-data"
    $env:ANDROID_SERIAL = "fixture-no-such-device"
    $env:PERSONAL_WAKE_WORD_CONFIG_ASSET = $manifestAsset
    $env:DEBUG = "caller-debug"
    foreach ($command in @("adb", "flutter", "doppler")) {
        $resolved = (Get-Command $command -CommandType Application | Select-Object -First 1).Source
        Assert-True ($resolved.StartsWith($fixtureDirectory, [StringComparison]::OrdinalIgnoreCase)) "The substitute $command is not the one on PATH: $resolved"
    }
    Save-DopplerServiceToken -Token (ConvertTo-SecureString "dp.st.dev.disposable-fixture-token" -AsPlainText -Force)

    # A run keeps the installed build number and installs in place.
    Reset-Fixture
    Set-DeviceList @("$phone`tdevice", "FIXTUREPHONE02`tunauthorized", "$emulator`toffline")
    Invoke-RunDevCase "run without -Device" -ExpectedCalls @(
        (Get-DevicesCall), (Get-VersionCall $phone), (Get-BuildCall "616"),
        (Get-InstallCall $phone), (Get-StartCall $phone), (Get-AttachCall $phone)
    )

    Reset-Fixture
    Set-DeviceList @("$phone`tdevice", "$emulator`tdevice")
    Invoke-RunDevCase "run against the mock server with -Device" "-Mock -Device $emulator" -ExpectedCalls @(
        (Get-DevicesCall), (Get-VersionCall $emulator), (Get-BuildCall "616" $mockDefines),
        (Get-InstallCall $emulator), (Get-StartCall $emulator), (Get-AttachCall $emulator $mockDefines)
    )

    Reset-Fixture
    [IO.File]::WriteAllText($packagesPath, "")
    Invoke-RunDevCase "run on a device without the app" -ExpectedCalls @(
        (Get-DevicesCall), (Get-VersionCall $phone), (Get-BuildCall),
        (Get-InstallCall $phone), (Get-StartCall $phone), (Get-AttachCall $phone)
    )

    # A refused install ends the run: no uninstall, second install or start.
    $installFailures = @(
        @{ Reason = "INSTALL_FAILED_VERSION_DOWNGRADE"; Exit = "1" },
        @{ Reason = "INSTALL_FAILED_UPDATE_INCOMPATIBLE"; Exit = "1" },
        @{ Reason = "INSTALL_FAILED_INSUFFICIENT_STORAGE"; Exit = "1" },
        @{ Reason = "INSTALL_FAILED_USER_RESTRICTED"; Exit = "0" }
    )
    foreach ($failure in $installFailures) {
        foreach ($deviceArguments in @("", "-Device $phone")) {
            Reset-Fixture
            [IO.File]::WriteAllLines($installPath, @("Performing Streamed Install", "Failure [$($failure.Reason)]"))
            $env:FAKE_ADB_INSTALL_EXIT = $failure.Exit
            Invoke-RunDevCase "$($failure.Reason), adb exit $($failure.Exit), arguments '$deviceArguments'" $deviceArguments -ExpectedCalls @(
                (Get-DevicesCall), (Get-VersionCall $phone), (Get-BuildCall "616"), (Get-InstallCall $phone)
            ) -ExpectedSuccess $false -ExpectedText "Nothing was uninstalled"
        }
    }

    Reset-Fixture
    $env:FAKE_FLUTTER_BUILD_EXIT = "1"
    Invoke-RunDevCase "failed build" -ExpectedCalls @(
        (Get-DevicesCall), (Get-VersionCall $phone), (Get-BuildCall "616")
    ) -ExpectedSuccess $false

    Reset-Fixture
    [IO.File]::WriteAllLines($startPath, @("Starting: Intent { }", "Error: Activity class does not exist."))
    Invoke-RunDevCase "app that does not start" -ExpectedCalls @(
        (Get-DevicesCall), (Get-VersionCall $phone), (Get-BuildCall "616"),
        (Get-InstallCall $phone), (Get-StartCall $phone)
    ) -ExpectedSuccess $false -ExpectedText "did not start"

    Reset-Fixture
    $env:FAKE_ADB_VERSION_EXIT = "1"
    Invoke-RunDevCase "unreadable installed version" -ExpectedCalls @(
        (Get-DevicesCall), (Get-VersionCall $phone)
    ) -ExpectedSuccess $false -ExpectedText "installed version"

    Reset-Fixture
    Set-DeviceList @("$phone`tdevice", "$emulator`tdevice")
    Invoke-RunDevCase "two devices without -Device" -ExpectedCalls @((Get-DevicesCall)) -ExpectedSuccess $false -ExpectedText "-Device"

    Reset-Fixture
    Set-DeviceList @("$phone`tunauthorized")
    Invoke-RunDevCase "no ready device" -ExpectedCalls @((Get-DevicesCall)) -ExpectedSuccess $false -ExpectedText "found 0"

    Reset-Fixture
    Invoke-RunDevCase "-Device that is not ready" "-Device $emulator" -ExpectedCalls @((Get-DevicesCall)) -ExpectedSuccess $false -ExpectedText "is not ready"

    Reset-Fixture
    Invoke-RunDevCase "-Build touches no device" "-Build -Device $phone" -ExpectedCalls @((Get-BuildCall))

    Reset-Fixture
    $env:Path = "$fixtureDirectory;$windowsPath"
    Invoke-RunDevCase "adb not found" -ExpectedCalls @() -ExpectedSuccess $false -ExpectedText "adb not found"

    Write-Host "PASS: run_dev installs in place and never uninstalls the app."
} finally {
    foreach ($name in $environmentNames) {
        [Environment]::SetEnvironmentVariable($name, $previousEnvironment[$name], "Process")
    }
    Remove-Item -LiteralPath $fixtureDirectory -Recurse -Force -ErrorAction SilentlyContinue
}
