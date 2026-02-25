@echo on
setlocal

call "C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1

set DISTUTILS_USE_SDK=1

call D:\code\condabin\conda.bat activate pidg
if errorlevel 1 exit /b 1

set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"
set "PATH=%CUDA_HOME%\bin;%PATH%"

where cl
where nvcc
where ninja

echo Building hashencoder JIT extension via import...
set "LOG=%~dp0tmp_build_hashencoder.log"
del /q "%LOG%" 2>nul

pushd "%~dp0.."
set "PYTHONPATH=%CD%"
python -c "import os; os.environ['TORCH_EXTENSIONS_DIR']=r'%CD%\tmp_build'; import hashencoder.backend as b; print('OK')" > "%LOG%" 2>&1
popd
set ERR=%ERRORLEVEL%

powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-Content -Path '%LOG%' -Tail 200"
exit /b %ERR%
