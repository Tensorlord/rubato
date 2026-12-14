# One-time setup, run by the owner in an interactive terminal: asks for the
# read-only Doppler service token, checks that it returns every build secret and
# saves it for tool/build_secrets.ps1. Prints names only.
#
# Usage:
#   .\tool\save_doppler_token.ps1
#
# NOTE: keep this file pure ASCII (PowerShell 5.1 parses .ps1 as ANSI).

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "build_secrets.ps1")

$token = Read-Host "Doppler service token (read-only)" -AsSecureString
Save-DopplerServiceToken -Token $token
Write-Host "Token saved to $(Get-DopplerTokenPath)"
Write-Host "Build secrets readable (names only): $($BuildSecretNames -join ', ')"
