# Installs and starts an app on an Android device without removing the installed
# app or its data. Dot-source it:
#
#   . (Join-Path $PSScriptRoot "android_device.ps1")
#
# The only install command is "adb install -r", which keeps the app's data and,
# when it fails, leaves the installed app in place. Nothing here uninstalls or
# clears. "flutter run" and "flutter install" are not substitutes: both can
# uninstall the app.
#
# NOTE: keep this file pure ASCII (PowerShell 5.1 parses .ps1 as ANSI).

function Get-AdbPath {
    $onPath = Get-Command adb -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($null -ne $onPath) {
        return $onPath.Source
    }
    $sdkAdb = Join-Path $env:LOCALAPPDATA "Android\Sdk\platform-tools\adb.exe"
    if (Test-Path -LiteralPath $sdkAdb) {
        return $sdkAdb
    }
    throw "adb not found on PATH or at $sdkAdb"
}

function Invoke-Adb {
    param(
        [Parameter(Mandatory = $true)][string]$Adb,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )

    # adb reports on stderr, which strict mode would turn into a
    # NativeCommandError before the exit code is read.
    $ErrorActionPreference = "Continue"
    $lines = @(& $Adb @Arguments 2>&1 | ForEach-Object { "$_".Trim() })
    return [PSCustomObject]@{ ExitCode = $LASTEXITCODE; Lines = $lines }
}

# Returns the serial to use: the requested one, or the only ready device.
function Select-AdbDevice {
    param(
        [Parameter(Mandatory = $true)][string]$Adb,
        [string]$Serial = ""
    )

    $result = Invoke-Adb -Adb $Adb -Arguments @("devices")
    if ($result.ExitCode -ne 0) {
        throw "adb devices failed with exit code $($result.ExitCode)"
    }
    # A device line is the serial, a tab and the state.
    $ready = @()
    foreach ($line in $result.Lines) {
        $fields = $line.Split([char]9)
        if ($fields.Count -eq 2 -and $fields[1] -ceq "device") {
            $ready += $fields[0]
        }
    }
    if ($Serial) {
        if ($ready -cnotcontains $Serial) {
            throw "Device $Serial is not ready in adb devices (ready: $($ready -join ', '))"
        }
        return $Serial
    }
    if ($ready.Count -ne 1) {
        throw "Expected one ready device, found $($ready.Count) ($($ready -join ', ')); pass -Device <serial>"
    }
    return $ready[0]
}

# Returns the versionCode of the installed app, or $null when it is not installed.
function Get-InstalledVersionCode {
    param(
        [Parameter(Mandatory = $true)][string]$Adb,
        [Parameter(Mandatory = $true)][string]$Serial,
        [Parameter(Mandatory = $true)][string]$ApplicationId
    )

    $result = Invoke-Adb -Adb $Adb -Arguments @(
        "-s", $Serial, "shell", "pm", "list", "packages", "--show-versioncode", $ApplicationId
    )
    if ($result.ExitCode -ne 0) {
        throw "Could not read the installed version from $Serial (adb exit code $($result.ExitCode))"
    }
    # Lines are "package:<id> versionCode:<number>". The filter argument matches
    # substrings, so the package is compared whole.
    $versionPrefix = "versionCode:"
    foreach ($line in $result.Lines) {
        $fields = $line.Split([char]' ')
        if ($fields.Count -eq 2 -and $fields[0] -ceq "package:$ApplicationId" -and
            $fields[1].StartsWith($versionPrefix, [StringComparison]::Ordinal)) {
            return [long]$fields[1].Substring($versionPrefix.Length)
        }
    }
    return $null
}

function Install-ApkKeepingData {
    param(
        [Parameter(Mandatory = $true)][string]$Adb,
        [Parameter(Mandatory = $true)][string]$Serial,
        [Parameter(Mandatory = $true)][string]$ApkPath
    )

    $result = Invoke-Adb -Adb $Adb -Arguments @("-s", $Serial, "install", "-r", $ApkPath)
    $result.Lines | Write-Host
    # Some adb versions exit 0 on a failed install, so "Success" is required too.
    if ($result.ExitCode -ne 0 -or $result.Lines -cnotcontains "Success") {
        throw "Install on $Serial failed (adb exit code $($result.ExitCode), reason above). Nothing was uninstalled."
    }
}

function Start-DebugActivity {
    param(
        [Parameter(Mandatory = $true)][string]$Adb,
        [Parameter(Mandatory = $true)][string]$Serial,
        [Parameter(Mandatory = $true)][string]$Component
    )

    # The extras are those flutter run passes to a debug build. -W waits for the
    # launch, so the app has logged its VM service address when flutter attach
    # reads the log.
    $result = Invoke-Adb -Adb $Adb -Arguments @(
        "-s", $Serial, "shell", "am", "start", "-W",
        "-a", "android.intent.action.MAIN", "-c", "android.intent.category.LAUNCHER",
        "--ez", "enable-checked-mode", "true", "--ez", "verify-entry-points", "true",
        "-n", $Component
    )
    # am can exit 0 on a failure that it reports as an Error line.
    $errorLines = @($result.Lines | Where-Object { $_.StartsWith("Error", [StringComparison]::Ordinal) })
    if ($result.ExitCode -ne 0 -or $errorLines.Count -ne 0) {
        $result.Lines | Write-Host
        throw "The app did not start on $Serial (adb exit code $($result.ExitCode), output above)"
    }
}
