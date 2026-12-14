@echo off
setlocal
cd /d "%~dp0"
set "SCRIPT=%~dp01.py"

rem Prefer the bundled virtual environment, fall back to whatever python is on PATH.
set "PY=%~dp0..\venv\Scripts\python.exe"
if exist "%PY%" goto :run

where python >nul 2>nul
if errorlevel 1 goto :nopython
set "PY=python"

:run
"%PY%" "%SCRIPT%"
if errorlevel 1 pause
goto :eof

:nopython
echo Python was not found.
echo Create the environment first:
echo     python -m venv venv
echo     venv\Scripts\pip install -r requirements.txt
pause
