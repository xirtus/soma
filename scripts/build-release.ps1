# SPDX-License-Identifier: Apache-2.0
# Build pure-Rust Soma release binaries on Windows, stage them with docs and
# licenses, create dist/soma-<version>-<target>.zip, and update SHA256SUMS.

[CmdletBinding()]
param(
    [string]$Version = "0.1.0",
    [string]$Target = "x86_64-pc-windows-msvc",
    [string]$OutDir = "dist",
    [switch]$SkipBuild
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..")
$Version = $Version.TrimStart("v")

$Binaries = @(
    "soma-daemon.exe",
    "soma-distill.exe",
    "soma-solve.exe",
    "soma-review.exe",
    "soma-bench.exe",
    "soma-gauntlet.exe",
    "fnords.exe",
    "fnords-quant.exe",
    "soma-hub.exe"
)

$Docs = @(
    "README.md",
    "LICENSE.md",
    "LICENSE-APACHE-2.0.txt",
    "CONTRACT.md"
)

$OutPath = if ([System.IO.Path]::IsPathRooted($OutDir)) {
    $OutDir
} else {
    Join-Path $RepoRoot $OutDir
}
New-Item -ItemType Directory -Force -Path $OutPath | Out-Null
$OutPath = (Resolve-Path $OutPath).Path

$CargoTargetDir = if ($env:CARGO_TARGET_DIR) {
    $env:CARGO_TARGET_DIR
} else {
    Join-Path $RepoRoot "target"
}

$HostLine = (rustc -vV | Where-Object { $_ -like "host:*" } | Select-Object -First 1)
$HostTarget = ($HostLine -split "\s+")[1].Trim()

if ($Target -eq $HostTarget) {
    $BinSrcDir = Join-Path $CargoTargetDir "release"
    $CargoArgs = @("build", "--release", "--workspace")
} else {
    $BinSrcDir = Join-Path (Join-Path $CargoTargetDir $Target) "release"
    $CargoArgs = @("build", "--release", "--workspace", "--target", $Target)
}

if (-not $SkipBuild) {
    Write-Host "==> Building pure-Rust workspace (release, target=$Target)"
    Push-Location $RepoRoot
    try {
        & cargo @CargoArgs
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }
} else {
    Write-Host "==> Skipping cargo build; reusing binaries from $BinSrcDir"
}

$PkgName = "soma-$Version-$Target"
$StageRoot = Join-Path $OutPath ".stage-$PkgName"
$StageDir = Join-Path $StageRoot $PkgName
$StageBin = Join-Path $StageDir "bin"

if (Test-Path $StageRoot) {
    Remove-Item -Recurse -Force $StageRoot
}
New-Item -ItemType Directory -Force -Path $StageBin | Out-Null

foreach ($bin in $Binaries) {
    $src = Join-Path $BinSrcDir $bin
    if (-not (Test-Path $src)) {
        throw "expected binary missing: $src"
    }
    Copy-Item -Path $src -Destination (Join-Path $StageBin $bin) -Force
}

foreach ($doc in $Docs) {
    $src = Join-Path $RepoRoot $doc
    if (-not (Test-Path $src)) {
        throw "expected doc/license missing: $src"
    }
    Copy-Item -Path $src -Destination (Join-Path $StageDir $doc) -Force
}

$ZipPath = Join-Path $OutPath "$PkgName.zip"
if (Test-Path $ZipPath) {
    Remove-Item -Force $ZipPath
}

Write-Host "==> Creating archive $ZipPath"
Compress-Archive -Path $StageDir -DestinationPath $ZipPath -CompressionLevel Optimal
Remove-Item -Recurse -Force $StageRoot

$ChecksumFiles = Get-ChildItem -Path $OutPath -File | Where-Object {
    $_.Name -like "soma-*.zip" -or $_.Name -like "soma-*.tar.gz" -or $_.Name -like "soma_*.deb"
} | Sort-Object Name

$SumLines = foreach ($file in $ChecksumFiles) {
    $hash = (Get-FileHash -Path $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $($file.Name)"
}
$ChecksumPath = Join-Path $OutPath "SHA256SUMS"
Set-Content -Path $ChecksumPath -Value $SumLines -Encoding ascii

Write-Host "==> Release artifacts in ${OutPath}:"
Get-Item $ZipPath, $ChecksumPath | Format-Table Name, Length -AutoSize
