param(
    [string]$VisualStudioRoot = '',
    [string]$OutputName = 'libfast_kernels.dll'
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$buildRoot = Join-Path $projectRoot 'results/build'
$sourcePath = Join-Path $projectRoot 'models/fast_kernels.c'
$outputPath = Join-Path (Join-Path $projectRoot 'models') $OutputName

if (-not $VisualStudioRoot) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) { throw 'Visual Studio locator vswhere.exe was not found.' }
    $VisualStudioRoot = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $VisualStudioRoot) { throw 'An MSVC x64 C compiler installation was not found.' }
}
$vcvars = Join-Path $VisualStudioRoot 'VC/Auxiliary/Build/vcvars64.bat'
if (-not (Test-Path -LiteralPath $vcvars)) { throw "Compiler environment script was not found: $vcvars" }
New-Item -ItemType Directory -Path $buildRoot -Force | Out-Null

$wrapperPath = Join-Path $buildRoot 'fast_kernels_windows.c'
$definitionPath = Join-Path $buildRoot 'fast_kernels_windows.def'
$objectPath = Join-Path $buildRoot 'fast_kernels_windows.obj'
$importLibraryPath = Join-Path $buildRoot 'fast_kernels_windows.lib'
$sourceText = Get-Content -LiteralPath $sourcePath -Raw
$exportNames = [regex]::Matches($sourceText, '(?m)^void\s+(\w+)\s*\(') | ForEach-Object { $_.Groups[1].Value }
if (-not $exportNames) { throw 'No public kernel entry points were found.' }

@'
/* Windows compilation adapter; the numerical kernels remain in their original source. */
#ifndef __builtin_expect
#define __builtin_expect(value, expected) (value)
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
extern "C" {
#include "../../models/fast_kernels.c"
}
'@ | Set-Content -LiteralPath $wrapperPath -Encoding utf8
(@('EXPORTS') + $exportNames) | Set-Content -LiteralPath $definitionPath -Encoding ascii

$compileCommand = 'call "{0}" && cl /nologo /O2 /TP /std:c++17 /utf-8 /openmp:experimental /LD /MD /Fo"{1}" "{2}" /link /OUT:"{3}" /IMPLIB:"{4}" /DEF:"{5}"' -f $vcvars, $objectPath, $wrapperPath, $outputPath, $importLibraryPath, $definitionPath
& $env:ComSpec /d /s /c $compileCommand
if ($LASTEXITCODE -ne 0) { throw "MSVC kernel build failed with exit code $LASTEXITCODE" }
Write-Output "Built $outputPath with $($exportNames.Count) exported kernel functions."
