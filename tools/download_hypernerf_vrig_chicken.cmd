@echo on
setlocal enableextensions

set "ROOT=D:\gitcode\Physics-Informed-Deformable-Gaussian-Splatting\data\HyperNeRF"
set "URL=https://github.com/google/hypernerf/releases/download/v0.1/vrig_chicken.zip"

if not exist "%ROOT%\_zips" mkdir "%ROOT%\_zips"
set "ZIP=%ROOT%\_zips\vrig_chicken.zip"

echo Downloading:
echo   %URL%
echo To:
echo   %ZIP%

if exist "%ZIP%" (
  echo Zip already exists, skipping download.
) else (
  curl.exe -L -o "%ZIP%" "%URL%"
  if errorlevel 1 exit /b 1
)

echo Extracting...
set "EXTRACT=%ROOT%\_extract_vrig_chicken"
if exist "%EXTRACT%" rmdir /s /q "%EXTRACT%"
mkdir "%EXTRACT%"

powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath '%ZIP%' -DestinationPath '%EXTRACT%' -Force"
if errorlevel 1 exit /b 1

echo Placing dataset...
set "TARGET=%ROOT%\vrig\chicken-single"
if exist "%TARGET%" (
  echo Target already exists:
  echo   %TARGET%
  echo Please remove/rename it then rerun.
  exit /b 1
)
if not exist "%ROOT%\vrig" mkdir "%ROOT%\vrig"

rem Most likely zip contains a folder named vrig_chicken
if exist "%EXTRACT%\vrig_chicken" (
  move "%EXTRACT%\vrig_chicken" "%TARGET%"
) else (
  rem Fallback: if it contains a single directory, move that
  for /f "delims=" %%D in ('dir /b /ad "%EXTRACT%"') do (
    move "%EXTRACT%\%%D" "%TARGET%"
    goto :moved
  )
)

:moved
echo Done.
echo Dataset path:
echo   %TARGET%
exit /b 0
