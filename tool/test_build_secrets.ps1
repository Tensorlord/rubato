# Exercises tool/build_secrets.ps1 against a substitute doppler command with
# disposable values: no Doppler account, network or real token. The saved token
# goes to a fixture LOCALAPPDATA, so the owner's token file is not touched.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File tool/test_build_secrets.ps1
#
# NOTE: keep this file pure ASCII (PowerShell 5.1 parses .ps1 as ANSI).

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "build_secrets.ps1")

$fixtureDirectory = Join-Path $root "tmp\build-secrets-regression"
$responsePath = Join-Path $fixtureDirectory "response.json"
$argumentsPath = Join-Path $fixtureDirectory "arguments.txt"
$seenTokenPath = Join-Path $fixtureDirectory "seen-token.txt"
$fixtureToken = "dp.st.dev.disposable-fixture-token"
$fixtureValue = "disposable-fixture-value"

function ConvertTo-FixtureToken {
    param([Parameter(Mandatory = $true)][string]$Text)

    return ConvertTo-SecureString $Text -AsPlainText -Force
}

function New-ValidResponse {
    $response = [ordered]@{ DOPPLER_PROJECT = "fixture"; UNREQUESTED_NAME = $fixtureValue }
    foreach ($name in $BuildSecretNames) {
        $response[$name] = "$fixtureValue-$name"
    }
    return $response
}

function Set-DopplerResponse {
    param([Parameter(Mandatory = $true)][string]$Text, [int]$ExitCode = 0)

    [IO.File]::WriteAllText($responsePath, $Text)
    $env:FAKE_DOPPLER_EXIT = "$ExitCode"
    Remove-Item -LiteralPath $argumentsPath, $seenTokenPath -Force -ErrorAction SilentlyContinue
}

function Assert-True {
    param([bool]$Condition, [Parameter(Mandatory = $true)][string]$Failure)

    if (-not $Condition) {
        throw $Failure
    }
}

function Assert-Refusal {
    param(
        [Parameter(Mandatory = $true)][string]$Scenario,
        [Parameter(Mandatory = $true)][scriptblock]$Action,
        [Parameter(Mandatory = $true)][string]$ExpectedText
    )

    $message = $null
    try {
        & $Action | Out-Null
    } catch {
        $message = $_.Exception.Message
    }
    Assert-True ($null -ne $message) "$Scenario was accepted"
    Assert-True ($message.Contains($ExpectedText)) "$Scenario was refused for another reason: $message"
    Assert-True (-not $message.Contains($fixtureValue)) "$Scenario printed a secret value"
    Assert-True (-not $message.Contains("disposable-fixture-token")) "$Scenario printed the token"
}

if (Test-Path -LiteralPath $fixtureDirectory) {
    throw "Build secrets fixture directory already exists: $fixtureDirectory"
}

$previousPath = $env:Path
$previousLocalAppData = $env:LOCALAPPDATA
$previousDopplerToken = $env:DOPPLER_TOKEN
try {
    New-Item -ItemType Directory -Path $fixtureDirectory | Out-Null
    [IO.File]::WriteAllLines(
        (Join-Path $fixtureDirectory "doppler.cmd"),
        @(
            "@echo off",
            "> `"$argumentsPath`" echo %*",
            "> `"$seenTokenPath`" echo %DOPPLER_TOKEN%",
            "type `"$responsePath`"",
            "exit /b %FAKE_DOPPLER_EXIT%"
        )
    )
    $env:Path = "$fixtureDirectory;$previousPath"
    $env:LOCALAPPDATA = Join-Path $fixtureDirectory "local-app-data"
    Remove-Item -Path Env:DOPPLER_TOKEN -ErrorAction SilentlyContinue
    $tokenPath = Get-DopplerTokenPath
    $validJson = New-ValidResponse | ConvertTo-Json

    Set-DopplerResponse $validJson
    Assert-Refusal "A missing token file" { Get-BuildSecrets } "Missing Doppler service token file"
    Assert-True (-not (Test-Path -LiteralPath $argumentsPath)) "doppler ran without a token file"

    Assert-Refusal "A personal token" {
        Save-DopplerServiceToken -Token (ConvertTo-FixtureToken "dp.pt.disposable-fixture-token")
    } "Not a Doppler service token"
    Assert-True (-not (Test-Path -LiteralPath $tokenPath)) "A personal token was saved"

    Set-DopplerResponse $validJson -ExitCode 1
    Assert-Refusal "A token Doppler rejects" {
        Save-DopplerServiceToken -Token (ConvertTo-FixtureToken $fixtureToken)
    } "exit code 1"
    Assert-True (-not (Test-Path -LiteralPath $tokenPath)) "A rejected token was saved"

    Set-DopplerResponse $validJson
    Save-DopplerServiceToken -Token (ConvertTo-FixtureToken $fixtureToken)
    Assert-True (-not [IO.File]::ReadAllText($tokenPath).Contains("disposable-fixture-token")) "The token file holds the token as plain text"

    Set-DopplerResponse $validJson
    $secrets = Get-BuildSecrets
    Assert-True ($secrets.Count -eq 4) "Expected the four build secrets only"
    foreach ($name in $BuildSecretNames) {
        Assert-True ($secrets[$name] -ceq "$fixtureValue-$name") "Wrong value returned for $name"
    }
    $arguments = [IO.File]::ReadAllText($argumentsPath)
    foreach ($flag in @("secrets download", "--no-file", "--no-fallback")) {
        Assert-True ($arguments.Contains($flag)) "doppler was called without $flag"
    }
    Assert-True (-not $arguments.Contains("disposable-fixture-token")) "The token was passed on the command line"
    Assert-True ([IO.File]::ReadAllText($seenTokenPath).Trim() -ceq $fixtureToken) "doppler did not receive the saved token"
    Assert-True (-not (Test-Path -LiteralPath Env:DOPPLER_TOKEN)) "DOPPLER_TOKEN was left set"

    $env:DOPPLER_TOKEN = "caller-token"
    Get-BuildSecrets | Out-Null
    Assert-True ($env:DOPPLER_TOKEN -ceq "caller-token") "The caller's DOPPLER_TOKEN was not restored after success"
    Set-DopplerResponse $validJson -ExitCode 1
    Assert-Refusal "A failed download (unreachable Doppler or revoked token)" { Get-BuildSecrets } "exit code 1"
    Assert-True ($env:DOPPLER_TOKEN -ceq "caller-token") "The caller's DOPPLER_TOKEN was not restored after failure"
    Remove-Item -Path Env:DOPPLER_TOKEN

    $absent = New-ValidResponse
    $absent.Remove("OPENAI_API_KEY")
    Set-DopplerResponse ($absent | ConvertTo-Json)
    Assert-Refusal "An absent secret" { Get-BuildSecrets } "OPENAI_API_KEY"

    $blank = New-ValidResponse
    $blank["GROQ_API_KEY"] = " "
    Set-DopplerResponse ($blank | ConvertTo-Json)
    Assert-Refusal "A blank secret" { Get-BuildSecrets } "GROQ_API_KEY"

    Set-DopplerResponse "not json $fixtureValue"
    Assert-Refusal "Output that is not JSON" { Get-BuildSecrets } "did not return JSON"

    Set-DopplerResponse ($absent | ConvertTo-Json)
    $partial = Get-BuildSecrets -Required @("GROQ_API_KEY") -Optional @("OPENAI_API_KEY")
    Assert-True ($partial.Count -eq 1 -and $partial.ContainsKey("GROQ_API_KEY")) "An absent optional secret changed the result"

    $env:Path = Join-Path $env:SystemRoot "System32"
    Assert-Refusal "A missing Doppler CLI" { Get-BuildSecrets } "Doppler CLI not found"
    $env:Path = "$fixtureDirectory;$previousPath"

    [IO.File]::WriteAllText($tokenPath, "damaged")
    Assert-Refusal "A damaged token file" { Get-BuildSecrets } "Unreadable Doppler service token file"

    Write-Host "PASS: build secrets are read from Doppler only and refusals carry no value."
} finally {
    $env:Path = $previousPath
    $env:LOCALAPPDATA = $previousLocalAppData
    if ($null -eq $previousDopplerToken) {
        Remove-Item -Path Env:DOPPLER_TOKEN -ErrorAction SilentlyContinue
    } else {
        $env:DOPPLER_TOKEN = $previousDopplerToken
    }
    Remove-Item -Path Env:FAKE_DOPPLER_EXIT -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $fixtureDirectory -Recurse -Force -ErrorAction SilentlyContinue
}
