# Reads the app build secrets from Doppler. Dot-source it:
#
#   . (Join-Path $PSScriptRoot "build_secrets.ps1")
#   $buildSecrets = Get-BuildSecrets
#
# The credential is a read-only Doppler service token for one config, saved by
# tool/save_doppler_token.ps1 as a DPAPI-protected file that only the same
# Windows account can read.
#
# Doppler is the only source: no .env and no Doppler fallback file. Errors name
# what is missing and never carry a value.
#
# NOTE: keep this file pure ASCII (PowerShell 5.1 parses .ps1 as ANSI).

$BuildSecretNames = @("ELEVENLABS_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "SPOTIFY_CLIENT_ID")

function Get-DopplerTokenPath {
    return Join-Path $env:LOCALAPPDATA "rubato\doppler_service_token.clixml"
}

function Read-DopplerSecrets {
    param(
        [Parameter(Mandatory = $true)][securestring]$Token,
        [Parameter(Mandatory = $true)][string[]]$Required,
        [string[]]$Optional = @()
    )

    $doppler = Get-Command doppler -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($null -eq $doppler) {
        throw "Doppler CLI not found on PATH"
    }

    $tokenWasPresent = Test-Path -LiteralPath Env:DOPPLER_TOKEN
    $previousToken = $env:DOPPLER_TOKEN
    try {
        # The token goes through the environment, never the command line.
        $env:DOPPLER_TOKEN = (New-Object System.Net.NetworkCredential("", $Token)).Password
        # Doppler reports failures on stderr, which strict mode would turn into
        # a NativeCommandError before the exit code is read.
        $ErrorActionPreference = "Continue"
        $output = & $doppler.Source secrets download --no-file --no-fallback --format=json --no-check-version
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = "Stop"
        if ($tokenWasPresent) {
            $env:DOPPLER_TOKEN = $previousToken
        } else {
            Remove-Item -Path Env:DOPPLER_TOKEN -ErrorAction SilentlyContinue
        }
    }
    if ($exitCode -ne 0) {
        throw "Doppler secrets download failed with exit code $exitCode"
    }

    # The parser's own message can quote its input, so it is replaced.
    try {
        $document = ($output -join "`n") | ConvertFrom-Json
    } catch {
        $document = $null
    }
    if ($null -eq $document) {
        throw "Doppler secrets download did not return JSON"
    }

    $secrets = @{}
    $missing = @()
    foreach ($name in (@($Required) + @($Optional))) {
        $property = $document.PSObject.Properties[$name]
        if ($null -ne $property -and -not [string]::IsNullOrWhiteSpace([string]$property.Value)) {
            $secrets[$name] = [string]$property.Value
        } elseif ($Required -contains $name) {
            $missing += $name
        }
    }
    if ($missing.Count -ne 0) {
        throw "Missing required build secrets in Doppler: $($missing -join ', ')"
    }
    return $secrets
}

# Returns a hashtable of name to value holding the requested names only.
function Get-BuildSecrets {
    param(
        [string[]]$Required = $BuildSecretNames,
        [string[]]$Optional = @()
    )

    $tokenPath = Get-DopplerTokenPath
    if (-not (Test-Path -LiteralPath $tokenPath)) {
        throw "Missing Doppler service token file: $tokenPath (run tool\save_doppler_token.ps1)"
    }
    try {
        $token = Import-Clixml -LiteralPath $tokenPath
    } catch {
        $token = $null
    }
    if ($token -isnot [securestring]) {
        throw "Unreadable Doppler service token file: $tokenPath (run tool\save_doppler_token.ps1)"
    }
    return Read-DopplerSecrets -Token $token -Required $Required -Optional $Optional
}

# Saves the token only after it has returned every build secret, so a wrong
# token does not replace a working one.
function Save-DopplerServiceToken {
    param([Parameter(Mandatory = $true)][securestring]$Token)

    # Personal and CLI tokens can write; the build takes a service token only.
    $plainToken = (New-Object System.Net.NetworkCredential("", $Token)).Password
    if (-not $plainToken.StartsWith("dp.st.", [StringComparison]::Ordinal)) {
        throw "Not a Doppler service token (expected the dp.st. prefix)"
    }
    Read-DopplerSecrets -Token $Token -Required $BuildSecretNames | Out-Null

    $tokenPath = Get-DopplerTokenPath
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $tokenPath) | Out-Null
    $Token | Export-Clixml -LiteralPath $tokenPath
}
