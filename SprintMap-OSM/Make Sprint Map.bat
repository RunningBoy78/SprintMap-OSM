@echo off
rem Builds a 1:4000 ISSprOM sprint base map from OpenStreetMap (+ LiDAR) for OpenOrienteering Mapper.
rem Double-click and type the area name, or drag an area .yaml file onto this file.
setlocal
cd /d "%~dp0"
title Sprint map from OpenStreetMap

set "CFG=%~1"
if not "%CFG%"=="" goto havecfg
echo.
echo Map areas in the "areas" folder:
for %%f in (areas\*.yaml) do echo     %%~nf
echo.
set "AREA="
set /p "AREA=Type the name of the area to build and press Enter: "
if "%AREA%"=="" goto end
set "CFG=areas\%AREA%"
if /i not "%CFG:~-5%"==".yaml" set "CFG=%CFG%.yaml"
:havecfg
if not exist "%CFG%" (
  echo.
  echo Can't find "%CFG%".
  goto end
)

rem ---- one-off setup: a private Python environment with the packages the tool needs
if exist ".venv\setup_done.txt" goto run
echo.
echo Setting up Python packages - first run only, this takes a few minutes ...
set "PYCMD="
py -V:3.13-64 -c "pass" >nul 2>&1 && set "PYCMD=py -V:3.13-64" && goto havepy
py -V:3.12-64 -c "pass" >nul 2>&1 && set "PYCMD=py -V:3.12-64" && goto havepy
py -3 -c "pass" >nul 2>&1 && set "PYCMD=py -3" && goto havepy
python -c "pass" >nul 2>&1 && set "PYCMD=python" && goto havepy
echo.
echo Python was not found. Install Python 3.13 from https://www.python.org/downloads/
echo (tick "Add python.exe to PATH" in the installer), then run this again.
goto end
:havepy
echo Using %PYCMD%
if exist .venv rmdir /s /q .venv
%PYCMD% -m venv .venv
if errorlevel 1 (
  echo Could not create the Python environment.
  goto end
)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r tool\requirements.txt
if errorlevel 1 (
  echo.
  echo Installing the Python packages failed - see the messages above and Instructions.html.
  goto end
)
echo done> .venv\setup_done.txt

:run
echo.
.venv\Scripts\python.exe tool\build_osm.py "%CFG%"
if errorlevel 1 (
  echo.
  echo The map was NOT made - see the messages above.
) else (
  echo.
  echo Finished. Open the .omap file in OpenOrienteering Mapper.
  for /f "delims=" %%d in ('dir /b /ad /o-d output 2^>nul') do (
    start "" "output\%%d"
    goto end
  )
)
:end
echo.
pause
