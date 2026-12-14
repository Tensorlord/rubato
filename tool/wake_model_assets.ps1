# Puts one promoted wake model into the app assets of a checkout. Dot-source it:
#
#   . (Join-Path $PSScriptRoot "wake_model_assets.ps1")
#   $wakeModel = Import-PromotedWakeModel -Root $root -Reference "1.1.0"
#
# The artifact store command line (python -m tool.artifact_store) resolves the
# reference through the registry of the checkout and pulls the model package
# into a Git-ignored directory of its own. Every file of the package is checked
# against the sha256 the version records. Only then are the frontends, the
# classifier and the runtime manifest, with the release number as modelVersion,
# put into the asset directory that pubspec.yaml bundles. A refusal throws
# "refused: <name>: ..." and leaves that directory as it was; a refusal of the
# store itself is printed above it.
#
# The store keys are read by the command line from its own secret storage; none is passed
# to it here.
#
# NOTE: keep this file pure ASCII (PowerShell 5.1 parses .ps1 as ANSI).

# Both lie below the personal asset root, the only one the app reads a model
# from. Flutter bundles the files directly in a declared directory only, so a
# pulled package, with its training run files, stays out of the app.
$WakeModelPackageDirectory = "assets/models/personal/packages"
$WakeModelAssetDirectory = "assets/models/personal/promoted"
# The runtime manifest, under the same name in a model package and in the app.
$WakeModelManifestFile = "personal_wake_word_runtime.json"
$WakeModelManifestSchema = "personal-wake-word-runtime"
$WakeModelManifestVersion = 2
$WakeModelAssetMembers = @("melAsset", "embeddingAsset", "classifierAsset")
# The tracked file that keeps the declared asset directory in a fresh checkout.
$WakeModelKeptFile = ".gitkeep"

# Runs one command of the artifact store and returns the document it prints.
function Invoke-ArtifactStore {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )

    $python = Get-Command python -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($null -eq $python) {
        throw "refused: wake_model_store_unavailable: python not found on PATH"
    }
    Push-Location -LiteralPath $Root
    try {
        # The store reports a refusal on stderr, which strict mode would turn
        # into a NativeCommandError before the exit code is read.
        $ErrorActionPreference = "Continue"
        $output = & $python.Source -B -m tool.artifact_store @Arguments
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = "Stop"
        Pop-Location
    }
    if ($exitCode -ne 0) {
        throw "refused: wake_model_store_failed: artifact store '$($Arguments[0])' exited with $exitCode"
    }
    return ($output -join "`n") | ConvertFrom-Json
}

# Returns the release number, the content id and the asset path of the runtime
# manifest to build with. Reference is a release number or an alias of a model.
function Import-PromotedWakeModel {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$Reference
    )

    $version = Invoke-ArtifactStore -Root $Root -Arguments @("show", "model@$Reference")
    $release = [string]$version.release
    if ($release -eq "") {
        throw "refused: wake_model_not_promoted: model@$Reference has no release number"
    }
    $contentId = [string]$version.content_id
    $package = [IO.Path]::GetFullPath((Join-Path $Root "$WakeModelPackageDirectory/$contentId"))
    # By content id, so that the pulled version is the one shown.
    Invoke-ArtifactStore -Root $Root -Arguments @("pull", $contentId, $package) | Out-Null

    # What goes into the build is checked here against the version, whatever the
    # pull reported.
    $listed = @()
    foreach ($file in $version.files) {
        $path = Join-Path $package $file.path
        if (-not (Test-Path -LiteralPath $path -PathType Leaf) -or
            (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $file.sha256) {
            throw "refused: wake_model_hash_mismatch: $($file.path) of $contentId is missing or differs from the version"
        }
        $listed += [string]$file.path
    }

    if ($listed -cnotcontains $WakeModelManifestFile) {
        throw "refused: wake_model_file_missing: $contentId holds no $WakeModelManifestFile"
    }
    $manifest = [IO.File]::ReadAllText((Join-Path $package $WakeModelManifestFile)) | ConvertFrom-Json
    if ($manifest.schema -cne $WakeModelManifestSchema -or $manifest.version -ne $WakeModelManifestVersion) {
        throw "refused: wake_model_manifest_unsupported: the app reads $WakeModelManifestSchema version $WakeModelManifestVersion, which $contentId does not hold"
    }
    $assetNames = @()
    foreach ($member in $WakeModelAssetMembers) {
        # The manifest names an asset by its path in the app; the package holds
        # it under its file name.
        $assetName = ([string]$manifest.$member).Split("/")[-1]
        if ($listed -cnotcontains $assetName) {
            throw "refused: wake_model_file_missing: $contentId holds no file for $member"
        }
        $manifest.$member = "$WakeModelAssetDirectory/$assetName"
        $assetNames += $assetName
    }
    $manifest | Add-Member -NotePropertyName modelVersion -NotePropertyValue $release -Force

    $assetDirectory = Join-Path $Root $WakeModelAssetDirectory
    New-Item -ItemType Directory -Force -Path $assetDirectory | Out-Null
    # A file of an earlier build would ship with this one. The manifest is
    # written last, so an interrupted copy leaves none.
    Get-ChildItem -LiteralPath $assetDirectory -File -Force |
        Where-Object { $_.Name -ne $WakeModelKeptFile } |
        Remove-Item -Force
    foreach ($assetName in $assetNames) {
        Copy-Item -LiteralPath (Join-Path $package $assetName) -Destination $assetDirectory -Force
    }
    [IO.File]::WriteAllText(
        (Join-Path $assetDirectory $WakeModelManifestFile),
        ($manifest | ConvertTo-Json)
    )

    return [PSCustomObject]@{
        Release = $release
        ContentId = $contentId
        ConfigAsset = "$WakeModelAssetDirectory/$WakeModelManifestFile"
    }
}
