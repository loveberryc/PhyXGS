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
python -c "import shutil; print('cl=', shutil.which('cl')); print('nvcc=', shutil.which('nvcc'))"
if errorlevel 1 exit /b 1

set "BUILD_LOG=%CD%\build_simple_knn.log"
del /q "%BUILD_LOG%" 2>nul

pip install -v --no-build-isolation --no-deps . > "%BUILD_LOG%" 2>&1
set ERR=%ERRORLEVEL%

powershell -NoProfile -Command "Get-Content -Path '%BUILD_LOG%' -Tail 200"
exit /b %ERR%
