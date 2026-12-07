@echo off
REM SPDX-License-Identifier: Apache-2.0
REM build.cmd - dkv_core: CPU oracle DLL + CUDA bench binaries.
REM CUDA 13.3 + VS 2022 BuildTools. Compiles sm_89 (RTX 4070 SUPER) and
REM sm_120 (RTX 5060 Ti) into both binaries.
REM   dkv_bench.exe      : parity  (no fast-math, -fmad=false)
REM   dkv_bench_fast.exe : throughput (-O3, FMAD allowed)
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
cd /d "%~dp0"
if not exist build mkdir build

set CUDA=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin
set GEN=-gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120

echo [1/4] dkv_cpu.dll (MSVC cl /O2 /fp:strict)
cl /nologo /O2 /W3 /fp:strict /LD dkv_cpu.c /Fo:build\dkv_cpu.obj /Fe:build\dkv_cpu.dll
if errorlevel 1 exit /b 1

echo [2/4] dkv_cpu_ref.obj (in-binary CPU oracle, /fp:strict)
cl /nologo /O2 /W3 /fp:strict /c dkv_cpu.c /Fo:build\dkv_cpu_ref.obj
if errorlevel 1 exit /b 1

echo [3/4] dkv_bench.exe (parity: -O2 sm_89+sm_120 -fmad=false)
"%CUDA%\nvcc.exe" -O2 -std=c++17 -fmad=false -Xcompiler "/MD" -I. %GEN% ^
  -o build\dkv_bench.exe dkv_bench.cu dkv_kernels.cu dkv_selftest.cu build\dkv_cpu_ref.obj
if errorlevel 1 exit /b 1

echo [4/4] dkv_bench_fast.exe (throughput: -O3 sm_89+sm_120, FMAD on)
"%CUDA%\nvcc.exe" -O3 -std=c++17 -Xcompiler "/MD" -I. %GEN% ^
  -o build\dkv_bench_fast.exe dkv_bench.cu dkv_kernels.cu dkv_selftest.cu build\dkv_cpu_ref.obj
if errorlevel 1 exit /b 1

echo.
echo OK
echo   dkv_core\build\dkv_cpu.dll
echo   dkv_core\build\dkv_bench.exe       (parity)
echo   dkv_core\build\dkv_bench_fast.exe  (throughput)
echo Run --gpu only on GPU 0: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
