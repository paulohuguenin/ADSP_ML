<#
.SYNOPSIS
    Compila o motor C++ de Decomposição Atômica (decomp.exe) usando MinGW-w64 g++ (64 bits)
    e copia as DLLs necessárias (FFTW3 e libsndfile) para 03_decomposicao_cpp/bin/.
#>
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $Root "build"
$BinDir   = Join-Path $Root "bin"
New-Item -ItemType Directory -Force -Path $BuildDir, $BinDir | Out-Null

$Includes = @(
    "-I$Root\libadsp\src",
    "-I$Root\libcomtrade\src",
    "-I$Root\third_party\fftw64",
    "-I$Root\third_party\libsndfile64\include"
)
$Flags = @("-O2", "-Wno-write-strings", "-Wno-conversion-null", "-Wno-deprecated-declarations")

$Sources = @()
$Sources += Get-ChildItem "$Root\libcomtrade\src\*.cpp" | ForEach-Object { @{ Prefix = "ct_"; File = $_ } }
$Sources += Get-ChildItem "$Root\libadsp\src\*.cpp"     | ForEach-Object { @{ Prefix = "adsp_"; File = $_ } }
$Sources += Get-ChildItem "$Root\program\decomp\src\*.cpp" | ForEach-Object { @{ Prefix = "dec_"; File = $_ } }

$Objs = @()
foreach ($item in $Sources) {
    $src = $item.File.FullName
    $obj = Join-Path $BuildDir ($item.Prefix + $item.File.BaseName + ".o")
    $Objs += $obj
    Write-Host "Compilando $($item.File.Name)..."
    & g++ @Flags @Includes -c $src -o $obj
    if ($LASTEXITCODE -ne 0) {
        throw "Erro de compilação em $src"
    }
}

$OutExe = Join-Path $BinDir "decomp.exe"
$Libs = @(
    "$Root\third_party\fftw64\libfftw3-3.lib",
    "$Root\third_party\libsndfile64\lib\libsndfile-1.lib"
)

Write-Host "Linkando $OutExe..."
& g++ -O2 @Objs @Libs -o $OutExe
if ($LASTEXITCODE -ne 0) {
    throw "Erro na etapa de linkagem."
}

Copy-Item "$Root\third_party\fftw64\libfftw3-3.dll" $BinDir -Force
Copy-Item "$Root\third_party\libsndfile64\bin\libsndfile-1.dll" $BinDir -Force

Write-Host "Build concluído com sucesso: $OutExe" -ForegroundColor Green
