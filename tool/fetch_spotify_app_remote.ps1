# Downloads the Spotify App Remote SDK (version 0.8.0) from Spotify's official
# GitHub release (spotify/android-sdk) into android/app/libs/, where the Gradle
# build expects it. The AAR is not part of this repository: Spotify's developer
# terms do not allow redistributing it, so every checkout fetches its own copy.
#
# Usage (PowerShell 5.1 or later), from any directory:
#   .\tool\fetch_spotify_app_remote.ps1
#
# The download is verified against a pinned SHA-256 before it replaces the
# file; a mismatch leaves any existing file untouched and fails. An existing
# file with the right hash is kept as it is.

$ErrorActionPreference = 'Stop'

$releaseTag = 'v0.8.0-appremote_v2.1.0-auth'
$assetName = 'spotify-app-remote-release-0.8.0.aar'
$downloadUrl = "https://github.com/spotify/android-sdk/releases/download/$releaseTag/$assetName"
$expectedSha256 = 'b5a6dd880eaf01f63a871cba9ef7af77c341f8a94ffc8fdf2e9021f9a9d4c198'

$repositoryRoot = Split-Path -Parent $PSScriptRoot
$libsDirectory = Join-Path $repositoryRoot 'android\app\libs'
$target = Join-Path $libsDirectory 'spotify-app-remote.aar'

function Get-FileSha256([string]$Path) {
    return (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
}

if ((Test-Path -LiteralPath $target) -and (Get-FileSha256 $target) -eq $expectedSha256) {
    Write-Host "Spotify App Remote SDK already present and verified: $target"
    exit 0
}

New-Item -ItemType Directory -Force -Path $libsDirectory | Out-Null
$download = Join-Path $libsDirectory 'spotify-app-remote.aar.download'
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    Write-Host "Downloading $downloadUrl"
    Invoke-WebRequest -Uri $downloadUrl -OutFile $download -UseBasicParsing
    $actual = Get-FileSha256 $download
    if ($actual -ne $expectedSha256) {
        throw "SHA-256 mismatch for $assetName (expected $expectedSha256, got $actual); nothing was installed"
    }
    Move-Item -Force -LiteralPath $download -Destination $target
    Write-Host "Installed and verified: $target"
} finally {
    if (Test-Path -LiteralPath $download) { Remove-Item -Force -LiteralPath $download }
}
